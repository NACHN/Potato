"""RG-Potato v1.0: Wilsonian Renormalization-Group Zero-Tokenizer Dual-Field LM.

Eliminates fixed BPE tokenization completely (raw UTF-8 bytes, vocab=256) WITHOUT paying
the 4x flat-byte sequence-length compute tax:
  Stage 1 (Microscopic Byte Field, d_micro=256, window=16):
    - Lightweight strictly-causal byte encoder + microscopic TDGL Slow Field Psi_micro.
    - Computes native TDGL Vacuum-Melt boundary probability p_t in (0, 1) strictly causally.
    - Emits emergent macroscopic quasiparticles ONLY at detected Domain Walls (m_t = I[p_t > 0.5]),
      compressing sequence length by ~4x (R_target = 4.0 via differentiable H-Net ratio loss;
      ZERO fixed tokenizer, ZERO external entropy model, ZERO boundary supervision!).
  Stage 2 (Macroscopic Heavy Potato v3.1 Dual-Field Core, alpha_mode="none"):
    - Runs full-capacity TDGL Slow Field Psi + Exact WY Householder-Delta Stiefel Fast Field W
      + Local F_PP + SwiGLU strictly on the ~4x compressed emergent quasiparticle sequence!
    - Same FLOPs & same effective semantic horizon as BPE-Potato v3.1!
  Stage 3 (Strictly-Causal Chunk-Parallel EMA Upsampling + Micro Byte Decoder):
    - Maps each byte t strictly causally to the most recent emitted quasiparticle t_k <= t,
      smoothly blended via exact chunk-parallel EMA driven by p_t (full end-to-end gradients
      to the boundary detector + straight-through scaling on emitted quasiparticles!).
    - Lightweight causal micro byte decoder predicts the next raw UTF-8 byte (0..255).

Guaranteed:
  - Strict zero-leakage causality: verify_strict_causality(...) == 0.0e+00!
  - Supports patch_mode="rg_tdgl" (dynamic TDGL RG) and patch_mode="fixed_4" (ablation control).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_tf import RMSNorm
from causal_pfd_net import verify_strict_causality
from causal_pfd_v13 import SinusoidalStepEmbed
from causal_pfd_v3_fast import ChunkParallelTDGLSlowField, ChunkParallelWYStiefelField
from pfd_net import ParticleDirectAttn, SwiGLUKernel


def chunk_parallel_ema(
    x: torch.Tensor,
    p: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact strictly-causal chunk-parallel EMA: y_t = (1 - p_t) * y_{t-1} + p_t * x_t.

    Args:
        x: [B, L, D] input signal
        p: [B, L] update probability in (0, 1], with p[:, 0] == 1.0
    Returns:
        y: [B, L, D] strictly causal smoothed output (exact vs sequential byte loop!)
    """
    B, L, D = x.shape
    C = chunk_size
    rem = L % C
    pad = (C - rem) if rem != 0 else 0
    if pad > 0:
        x_in = F.pad(x, (0, 0, 0, pad))
        p_in = F.pad(p, (0, pad), value=0.5)
    else:
        x_in, p_in = x, p
    Lp = x_in.shape[1]
    K = Lp // C

    p_c = p_in.float().clamp(1e-6, 1.0 - 1e-6)                 # [B, Lp]
    a_c = (1.0 - p_c).clamp(1e-6, 1.0)
    log_a = torch.log(a_c).view(B, K, C)                       # [B, K, C], <= 0
    gamma = torch.cumsum(log_a, dim=-1)                        # [B, K, C]

    causal = torch.tril(torch.ones((C, C), device=x.device, dtype=torch.bool))
    diff = (gamma.unsqueeze(-1) - gamma.unsqueeze(-2)).clamp(max=0.0)   # [B, K, C, C]
    decay_m = (torch.exp(diff) * causal).to(x.dtype)           # [B, K, C, C]

    inp = (p_in.to(x.dtype).unsqueeze(-1) * x_in).view(B, K, C, D)      # [B, K, C, D]
    intra = torch.matmul(decay_m, inp)                         # [B, K, C, D]

    cd_k = torch.exp(gamma[:, :, -1]).permute(1, 0).unsqueeze(-1).contiguous().unbind(0)  # K x [B, 1]
    ce_k = intra[:, :, -1, :].float().permute(1, 0, 2).contiguous().unbind(0)             # K x [B, D]

    s = torch.zeros((B, D), device=x.device, dtype=torch.float32)
    s_prev_list: List[torch.Tensor] = []
    for c in range(K):
        s_prev_list.append(s)
        s = cd_k[c] * s + ce_k[c]
    s_prev = torch.stack(s_prev_list, dim=1).to(x.dtype)       # [B, K, D]

    exp_g = torch.exp(gamma.clamp(max=0.0)).to(x.dtype).unsqueeze(-1)   # [B, K, C, 1]
    y = (intra + exp_g * s_prev.unsqueeze(2)).reshape(B, Lp, D)
    return y[:, :L] if pad > 0 else y


class MicroCausalBlock(nn.Module):
    """Fast strictly-causal microscopic local byte block (window=16 + SwiGLU)."""

    def __init__(self, dim: int, n_heads: int = 4, window: int = 16, mlp_dim: int = 512) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = ParticleDirectAttn(
            qk_dim=dim, v_dim=dim, hidden_dim=dim, n_heads=n_heads, window=window, is_causal=True
        )
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLUKernel(dim, mlp_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h)
        x = x + self.mlp(self.norm2(x))
        return x


class MacroPotatoV3Core(nn.Module):
    """Heavy Potato v3.1 Dual-Field Core operating on continuous emergent quasiparticles."""

    def __init__(
        self,
        d_inv: int = 384,
        h_state: int = 512,
        d_psi: int = 64,
        n_psi_heads: int = 4,
        n_heads: int = 8,
        n_field_heads: int = 6,
        field_dim: int = 48,
        chunk_size: int = 32,
        window: int = 64,
        mlp_x_dim: int = 6080,
        step_dim: int = 64,
        default_steps: int = 4,
        stiefel_every: int = 2,
        alpha_mode: str = "none",
    ) -> None:
        super().__init__()
        self.d_inv = d_inv
        self.h_state = h_state
        self.d_psi = d_psi
        self.chunk_size = chunk_size
        self.default_steps = default_steps
        self.barrier_scale = 1.0

        self.norm_z = RMSNorm(d_inv)
        self.init_x = nn.Linear(d_inv, h_state, bias=False)
        self.z_force = nn.Linear(d_inv, h_state, bias=False)

        self.step_emb = SinusoidalStepEmbed(step_dim)
        self.step_mlp = nn.Sequential(
            nn.Linear(step_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 5 * h_state),
        )

        self.slow_field = ChunkParallelTDGLSlowField(
            h_state + d_inv, d_psi=d_psi, n_psi_heads=n_psi_heads, chunk_size=chunk_size
        )
        self.norm_psi = RMSNorm(d_psi)
        self.psi_gauge = nn.Sequential(
            nn.Linear(d_psi, 128),
            nn.SiLU(),
            nn.Linear(128, 4 * h_state),
        )

        self.fast_field = ChunkParallelWYStiefelField(
            in_dim=h_state + d_inv,
            out_dim=h_state,
            d_psi=d_psi,
            n_heads=n_field_heads,
            head_dim=field_dim,
            chunk_size=chunk_size,
            use_stiefel=True,
            stiefel_every=stiefel_every,
            use_householder=True,
            gauge_coupling=True,
            alpha_mode=alpha_mode,
        )

        self.pp_attn = ParticleDirectAttn(
            qk_dim=h_state + d_inv,
            v_dim=h_state,
            hidden_dim=h_state,
            n_heads=n_heads,
            window=window,
            is_causal=True,
        )

        self.norm_x = RMSNorm(h_state)
        self.norm_mid = RMSNorm(h_state)
        self.gate_decay = nn.Linear(h_state + d_inv, h_state)
        self.mlp_x = SwiGLUKernel(h_state, mlp_x_dim, h_state)
        self.out_norm = RMSNorm(h_state)

    def _evo_step(
        self,
        x: torch.Tensor,
        psi: torch.Tensor,
        zn: torch.Tensor,
        z_drive: torch.Tensor,
        t: int,
        zero_phi: bool,
        zero_psi: bool,
        need_w: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        xn = self.norm_x(x)
        xz = torch.cat([xn, zn], dim=-1)

        psi_next, _, _ = self.slow_field(xz, psi, barrier_scale=self.barrier_scale, zero_psi=zero_psi)
        psi_norm = self.norm_psi(psi_next) if not zero_psi else torch.zeros_like(psi_next)

        f_w, w_fin = self.fast_field(
            xz, psi_norm=psi_norm, barrier_scale=self.barrier_scale, zero_w=zero_phi, return_final_w=need_w
        )
        f_pp = self.pp_attn(xz, x)

        s_emb = self.step_emb(t, x.device, x.dtype)
        gamma_s, beta_s, dg_pf, dg_pp, dg_z = self.step_mlp(s_emb).view(5, 1, 1, self.h_state).unbind(dim=0)
        gp_m, bp_m, dgp_w, dgp_pp = self.psi_gauge(psi_norm).view(x.shape[0], x.shape[1], 4, self.h_state).unbind(dim=2)

        x_mid = (
            x
            + (1.0 + dg_pf) * (1.0 + 0.5 * torch.tanh(dgp_w)) * f_w
            + (1.0 + dg_pp) * (1.0 + 0.5 * torch.tanh(dgp_pp)) * f_pp
            + (0.25 + dg_z) * z_drive
        )
        h_mod = self.norm_mid(x_mid) * (1.0 + gamma_s + 0.5 * torch.tanh(gp_m)) + (beta_s + 0.5 * torch.tanh(bp_m))
        decay = torch.sigmoid(self.gate_decay(torch.cat([h_mod, zn], dim=-1)))
        x_next = (1.0 - decay) * x_mid + self.mlp_x(h_mod)
        return x_next, psi_next, w_fin

    def forward(
        self,
        z_macro: torch.Tensor,
        steps: Optional[int] = None,
        zero_phi: bool = False,
        zero_psi: bool = False,
        return_diagnostics: bool = False,
    ) -> Dict[str, object]:
        T = self.default_steps if steps is None else steps
        B, M_orig, _ = z_macro.shape
        C = self.chunk_size
        rem = M_orig % C
        pad = (C - rem) if rem != 0 else 0
        z_pad = F.pad(z_macro, (0, 0, 0, pad)) if pad > 0 else z_macro

        zn = self.norm_z(z_pad)
        z_drive = self.z_force(zn)
        x = self.init_x(zn)
        psi = torch.zeros((B, z_pad.shape[1], self.d_psi), device=z_macro.device, dtype=x.dtype)

        prev_x = x
        last_w = None
        for t in range(T):
            prev_x = x
            need_w = return_diagnostics and (t == T - 1)
            x, psi, w_fin = self._evo_step(x, psi, zn, z_drive, t, zero_phi, zero_psi, need_w)
            if w_fin is not None:
                last_w = w_fin

        out: Dict[str, object] = {
            "h_macro": self.out_norm(x[:, :M_orig]),
            "eq_loss": F.mse_loss(x[:, :M_orig], prev_x[:, :M_orig]),
        }
        if return_diagnostics:
            out["macro_psi"] = psi[:, :M_orig].detach()
            out["macro_x"] = x[:, :M_orig].detach()
            out["w_final"] = last_w
        return out


class RGPotatoLM(nn.Module):
    """Wilsonian Renormalization-Group Zero-Tokenizer Potato v3.1 (vocab=256)."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_micro: int = 256,
        micro_heads: int = 4,
        micro_window: int = 16,
        micro_mlp_dim: int = 512,
        d_psi_micro: int = 32,
        d_inv_macro: int = 384,
        h_state_macro: int = 512,
        d_psi_macro: int = 64,
        macro_heads: int = 8,
        macro_field_heads: int = 6,
        macro_field_dim: int = 48,
        macro_chunk_size: int = 32,
        macro_window: int = 64,
        macro_mlp_dim: int = 6080,
        default_steps: int = 4,
        stiefel_every: int = 2,
        patch_mode: str = "rg_tdgl",      # "rg_tdgl" or "fixed_4"
        target_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        if patch_mode not in ("rg_tdgl", "fixed", "fixed_4"):
            raise ValueError(f"Unsupported patch_mode: {patch_mode}")
        self.vocab_size = vocab_size
        self.d_micro = d_micro
        self.patch_mode = patch_mode
        self.target_ratio = target_ratio
        self.default_steps = default_steps
        self.barrier_scale = 1.0

        # Stage 1: Lightweight Microscopic Byte Encoder + Native TDGL Slow Field
        self.emb = nn.Embedding(vocab_size, d_micro)
        self.micro_enc_1 = MicroCausalBlock(d_micro, micro_heads, micro_window, micro_mlp_dim)
        self.micro_enc_2 = MicroCausalBlock(d_micro, micro_heads, micro_window, micro_mlp_dim)
        self.micro_slow = ChunkParallelTDGLSlowField(
            in_dim=2 * d_micro, d_psi=d_psi_micro, n_psi_heads=4, chunk_size=64
        )
        self.rg_head = nn.Linear(d_micro + d_psi_micro, 1)

        # Projection micro -> macro emergent quasiparticle
        self.micro_to_macro = nn.Linear(d_micro + d_psi_micro, d_inv_macro, bias=False)

        # Stage 2: Heavy Macroscopic Potato v3.1 Dual-Field Core (runs at ~1/4 sequence length!)
        self.macro_core = MacroPotatoV3Core(
            d_inv=d_inv_macro,
            h_state=h_state_macro,
            d_psi=d_psi_macro,
            n_psi_heads=4,
            n_heads=macro_heads,
            n_field_heads=macro_field_heads,
            field_dim=macro_field_dim,
            chunk_size=macro_chunk_size,
            window=macro_window,
            mlp_x_dim=macro_mlp_dim,
            default_steps=default_steps,
            stiefel_every=stiefel_every,
            alpha_mode="none",
        )

        # Stage 3: Causal Upsampling + Lightweight Micro Byte Decoder
        self.macro_to_micro = nn.Linear(h_state_macro, d_micro, bias=False)
        self.fusion_gate = nn.Linear(2 * d_micro, d_micro)
        self.micro_dec_1 = MicroCausalBlock(d_micro, micro_heads, micro_window, micro_mlp_dim)
        self.micro_dec_2 = MicroCausalBlock(d_micro, micro_heads, micro_window, micro_mlp_dim)
        self.norm_out = RMSNorm(d_micro)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        # Macro core special inits (exact match to CausalPFDLMv3Fast)
        nn.init.zeros_(self.macro_core.step_mlp[-1].weight)
        nn.init.zeros_(self.macro_core.step_mlp[-1].bias)
        nn.init.constant_(self.macro_core.gate_decay.bias, -2.5)
        nn.init.constant_(self.macro_core.slow_field.w_ret.bias, 2.5)
        nn.init.constant_(self.macro_core.slow_field.w_mu.bias, -0.05)
        nn.init.zeros_(self.macro_core.psi_gauge[-1].weight)
        nn.init.zeros_(self.macro_core.psi_gauge[-1].bias)
        self.macro_core.fast_field._init_gate_biases()
        if self.macro_core.fast_field.psi_to_beta is not None:
            nn.init.zeros_(self.macro_core.fast_field.psi_to_beta.weight)
            nn.init.zeros_(self.macro_core.fast_field.psi_to_beta.bias)

        # Micro TDGL & RG boundary init: slight variance around 0.5 so step-0 already emits quasiparticles,
        # and differentiable H-Net ratio_loss immediately tunes average compression to target_ratio!
        nn.init.constant_(self.micro_slow.w_ret.bias, 2.5)   # initial melt ~0.076 (logit -2.5)
        nn.init.constant_(self.micro_slow.w_mu.bias, -0.05)
        nn.init.normal_(self.rg_head.weight, mean=0.0, std=0.06)
        nn.init.constant_(self.rg_head.bias, 1.65)           # logit(-2.5 + 1.65) = -0.85 -> p ~ 0.30, safe M_max from step 1!
        nn.init.constant_(self.fusion_gate.bias, 0.0)

    def _compute_boundaries(
        self, h_micro: torch.Tensor, psi_micro: torch.Tensor, a_psi_micro: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute strictly causal boundary probabilities p_t, hard mask m_t, and H-Net ratio loss."""
        B, L, _ = h_micro.shape
        if self.patch_mode in ("fixed", "fixed_4"):
            stride = max(1, int(round(self.target_ratio)))
            pos = torch.arange(L, device=h_micro.device)
            m_1d = ((pos % stride) == 0).float()
            m = m_1d.unsqueeze(0).expand(B, L)
            p = m.clone()
            return p, m, torch.zeros((), device=h_micro.device, dtype=torch.float32)

        # Native TDGL Vacuum-Melt boundary logit + learned microscopic refinement
        melt = (1.0 - a_psi_micro.float().mean(dim=-1)).clamp(1e-4, 1.0 - 1e-4)  # [B, L]
        rg_feat = torch.cat([h_micro, psi_micro], dim=-1)
        rg_logit = torch.logit(melt) + self.rg_head(rg_feat).float().squeeze(-1)
        p = torch.sigmoid(rg_logit)                                              # [B, L] in (0, 1)

        # Position 0 ALWAYS emits the anchor quasiparticle (strictly causal, guarantees chunk_id >= 0!)
        ones_0 = torch.ones((B, 1), device=h_micro.device, dtype=p.dtype)
        p = torch.cat([ones_0, p[:, 1:]], dim=1)
        m = (p > 0.5).float()

        # Differentiable H-Net Ratio Loss targeting average compression ratio R (e.g. 4.0)
        # Only compute over t >= 1 (since t=0 is fixed anchor)
        F_frac = m[:, 1:].mean().detach()
        G_prob = p[:, 1:].mean()
        R = self.target_ratio
        ratio_loss = (R / (R - 1.0)) * ((R - 1.0) * F_frac * G_prob + (1.0 - F_frac) * (1.0 - G_prob)) - 1.0
        return p, m, ratio_loss

    def _pack_quasiparticles(
        self, q_all: torch.Tensor, p: torch.Tensor, m: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Pack selected boundary quasiparticles [B, L, D] -> dense [B, M_max, D] strictly causally."""
        B, L, D = q_all.shape
        # chunk_id[b, t] = index of most recent boundary <= t (in 0 .. M_b - 1)
        chunk_id = m.long().cumsum(dim=1) - 1                                    # [B, L], strictly >= 0!
        counts = chunk_id[:, -1] + 1                                             # [B]
        M_max = int(counts.max().item())

        # Straight-through confidence scaling on emitted quasiparticles so Macro gradients flow into p_t!
        st_w = (1.0 + (p - p.detach())).to(q_all.dtype).unsqueeze(-1)           # [B, L, 1], value == 1.0!
        q_weighted = q_all * st_w

        # Vectorized scatter into dense packed [B, M_max, D] (only m==1 positions write!)
        # For non-boundary positions (m==0), write into a dummy extra slot M_max and slice [:M_max]
        q_packed = torch.zeros((B, M_max + 1, D), device=q_all.device, dtype=q_all.dtype)
        dst_idx = torch.where(m > 0.5, chunk_id, torch.full_like(chunk_id, M_max))  # [B, L]
        q_packed.scatter_(1, dst_idx.unsqueeze(-1).expand(B, L, D), q_weighted)
        return q_packed[:, :M_max], chunk_id, M_max

    def forward(
        self,
        tokens: torch.Tensor,
        steps: Optional[int] = None,
        zero_phi: bool = False,
        zero_psi: bool = False,
        return_diagnostics: bool = False,
    ) -> Dict[str, object]:
        B, L = tokens.shape
        self.macro_core.barrier_scale = self.barrier_scale

        # 1. Microscopic Byte Field Encoder (vocab=256, strictly causal!)
        z_byte = self.emb(tokens)
        h = self.micro_enc_1(z_byte)
        h = self.micro_enc_2(h)

        # Pad for chunk-64 micro TDGL slow field, slice back to L
        C_m = 64
        rem = L % C_m
        pad = (C_m - rem) if rem != 0 else 0
        hz = torch.cat([h, z_byte], dim=-1)
        hz_pad = F.pad(hz, (0, 0, 0, pad)) if pad > 0 else hz
        psi0 = torch.zeros((B, hz_pad.shape[1], self.micro_slow.d_psi), device=tokens.device, dtype=h.dtype)
        psi_m, mu_m, a_m = self.micro_slow(hz_pad, psi0, barrier_scale=self.barrier_scale)
        psi_m, mu_m, a_m = psi_m[:, :L], mu_m[:, :L], a_m[:, :L]

        # 2. Native TDGL RG Boundary Detection + Dynamic Quasiparticle Packing (~4x compression!)
        p_bnd, m_bnd, ratio_loss = self._compute_boundaries(h, psi_m, a_m)
        q_cand = self.micro_to_macro(torch.cat([h, psi_m], dim=-1))              # [B, L, d_inv_macro]
        q_packed, chunk_id, M_max = self._pack_quasiparticles(q_cand, p_bnd, m_bnd)

        # 3. Heavy Macroscopic Potato v3.1 Dual-Field Core on compressed quasiparticles!
        macro_out = self.macro_core(
            q_packed, steps=steps, zero_phi=zero_phi, zero_psi=zero_psi, return_diagnostics=return_diagnostics
        )
        h_macro_packed = macro_out["h_macro"]                                    # [B, M_max, h_state_macro]

        # 4. Strictly-Causal Gather + Differentiable Chunk-Parallel EMA Upsampling back to Bytes!
        h_macro_at_byte = torch.gather(
            h_macro_packed, 1, chunk_id.unsqueeze(-1).expand(B, L, h_macro_packed.shape[-1])
        )
        m_proj = self.macro_to_micro(h_macro_at_byte)                            # [B, L, d_micro]
        if self.patch_mode == "rg_tdgl":
            m_smooth = chunk_parallel_ema(m_proj, p_bnd, chunk_size=64)          # exact causal EMA!
        else:
            m_smooth = m_proj

        # 5. Lightweight Microscopic Byte Decoder + Tied 256-way Readout
        g = torch.sigmoid(self.fusion_gate(torch.cat([h, m_smooth], dim=-1)))
        dec = h + g * m_smooth
        dec = self.micro_dec_1(dec)
        dec = self.micro_dec_2(dec)
        logits = F.linear(self.norm_out(dec), self.emb.weight)

        comp_ratio = float(L / max(1.0, float(m_bnd.sum(dim=1).float().mean().item())))
        out: Dict[str, object] = {
            "logits": logits,
            "eq_loss": macro_out["eq_loss"],
            "ratio_loss": ratio_loss,
            "compression_ratio": comp_ratio,
            "m_max": M_max,
        }
        if return_diagnostics:
            out["p_bnd"] = p_bnd.detach()
            out["m_bnd"] = m_bnd.detach()
            out["micro_psi"] = psi_m.detach()
            out["micro_a_psi"] = a_m.detach()
            out["w_final"] = macro_out.get("w_final")
        return out

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.emb.weight.numel()
        return total, total - emb


def self_test_rg_potato() -> None:
    """Verify strict causality (leak == 0.0), exact EMA, grad flow, and RTX 4060 15.7M speed."""
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    # 1. Exact equivalence of chunk_parallel_ema vs sequential byte loop
    B, L, D = 2, 160, 32
    x = torch.randn(B, L, D, device=device)
    p = torch.rand(B, L, device=device).clamp(0.05, 0.95)
    p[:, 0] = 1.0
    y_fast = chunk_parallel_ema(x, p, chunk_size=64)
    y_ref = []
    s = torch.zeros(B, D, device=device)
    for t in range(L):
        pt = p[:, t : t + 1]
        s = (1.0 - pt) * s + pt * x[:, t]
        y_ref.append(s)
    y_ref_t = torch.stack(y_ref, dim=1)
    ema_err = float((y_fast - y_ref_t).abs().max().item())
    print(f"[RG Self-Test 1] chunk_parallel_ema vs Sequential max_abs_diff = {ema_err:.2e}")
    assert ema_err < 1e-4

    # 2. Strict Causality & Gradient Flow + RTX 4060 15.7M Speed Benchmark!
    torch.set_float32_matmul_precision("high")
    for pmode in ("rg_tdgl", "fixed_4"):
        m = RGPotatoLM(patch_mode=pmode).to(device)
        tot, ne = m.count_parameters()
        leak = verify_strict_causality(m, seq_len=192, steps=4)
        print(f"[RG Self-Test 2 | {pmode:7s}] tot={tot:,} non_emb={ne:,} | STRICT CAUSAL LEAK = {leak:.1e}")
        assert leak == 0.0, f"CAUSALITY LEAK in {pmode}: {leak}"

        opt = torch.optim.AdamW(m.parameters(), lr=6e-4)
        xb = torch.randint(0, 256, (8, 1024), device=device)
        yb = torch.randint(0, 256, (8, 1024), device=device)

        # Verify gradient reaches rg_head and micro_slow!
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(xb, steps=4)
            loss = F.cross_entropy(out["logits"].reshape(-1, 256), yb.reshape(-1)) + 0.03 * out["ratio_loss"]
        loss.backward()
        if pmode == "rg_tdgl":
            rg_gn = float(m.rg_head.weight.grad.norm().item())
            ms_gn = float(m.micro_slow.w_ret.weight.grad.norm().item())
            print(f"  [Grad Check] rg_head.grad_norm={rg_gn:.4e} | micro_slow.w_ret.grad_norm={ms_gn:.4e} | init_ratio={out['compression_ratio']:.2f}x (M_max={out['m_max']})")
            assert rg_gn > 0.0 and ms_gn > 0.0
        opt.step()

        # Throughput benchmark: B=8, GA=4, L=1024 raw bytes (= 32,768 bytes/step = ~8,250 BPE-equiv tok/step!)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            for _ in range(4):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = m(xb, steps=4)
                    l = F.cross_entropy(o["logits"].reshape(-1, 256), yb.reshape(-1)) + 0.03 * o["ratio_loss"]
                (l / 4).backward()
            opt.step()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 5
        bps = (8 * 4 * 1024) / dt
        vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"  [Bench 15.7M {pmode:7s}] {bps:,.0f} bytes/s (~{bps/3.969:,.0f} BPE-tok/s equiv) | peak_VRAM={vram:.2f}GB | ratio={o['compression_ratio']:.2f}x")
        del m, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    self_test_rg_potato()
