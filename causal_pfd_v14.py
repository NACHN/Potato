"""Causal PFD-Net v1.4: Invariant Landscape Upgrade (implementing embeddingcheck.md).

Adds all four non-iterated, O(1)-cost Background Invariant Z upgrades on top of
the proven Causal PFD-Net v1.3 dynamical core (strictly zero future leakage):

  1. Asymmetric Wide Invariant (d_inv >> h_state): stores static lexical/world
     knowledge in a wide non-iterated Z space projected ONCE before the T-step
     loop, keeping iterated dynamics compact and fast (~1x FLOPs, ~8x lower
     Decode HBM bandwidth).
  2. Causal Molecular Particle Composer (left-padded 1D depthwise Conv + gate):
     fuses BPE subword fragments (tokens[i-k+1..i]) into semantically stable
     "molecular" particles BEFORE locking them as invariant Z.
  3. Hypersphere Normalization + In-Batch Uniformity Regularizer: places Z on
     a balanced sphere to prevent narrow-cone anisotropy and frequency-norm bias.
  4. Untied Dual Space (E_in != E_out): decouples source-charge input invariant
     from output probe lattice to break self-attraction loops.
  5. Optional O(1) Causal Bigram Molecular Table: hashes (tok_{i-1}, tok_i) into
     a static lookup table (1 row read per token, zero extra matrix FLOPs, zero
     future leakage) to absorb static multi-token facts without growing W_dyn.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_tf import RMSNorm
from causal_pfd_net import verify_strict_causality
from causal_pfd_v13 import SinusoidalStepEmbed
from pfd_net import MultiHeadCrossAttn, ParticleDirectAttn, SwiGLUKernel


class CausalMolecularComposer(nn.Module):
    """Strictly causal left-padded 1D depthwise conv + gated fusion (BPE -> molecular Z)."""

    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.dw_conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim, bias=True)
        self.gate = nn.Linear(dim, dim, bias=True)
        self.norm = RMSNorm(dim)
        # Initialize close to identity so early training starts cleanly from token Z
        nn.init.zeros_(self.dw_conv.weight)
        with torch.no_grad():
            self.dw_conv.weight[:, 0, -1] = 1.0  # identity tap on current token
        nn.init.zeros_(self.dw_conv.bias)
        nn.init.constant_(self.gate.bias, -1.5)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: [B, L, D] -> strictly causal left padding (kernel_size - 1, 0)
        z_t = z.transpose(1, 2)  # [B, D, L]
        z_pad = F.pad(z_t, (self.kernel_size - 1, 0))
        conv_out = self.dw_conv(z_pad).transpose(1, 2)  # [B, L, D]
        g = torch.sigmoid(self.gate(z))
        return self.norm(z + g * F.silu(conv_out))


class CausalPFDLMv14(nn.Module):
    """Causal PFD-Net v1.4 with Asymmetric Invariant Landscape + Compact Shared Dynamics."""

    def __init__(
        self,
        vocab_size: int = 4096,
        d_inv: int = 768,
        h_state: int = 320,
        h_phi: int = 128,
        n_heads: int = 5,
        n_phi_heads: int = 4,
        n_modes: int = 32,
        chunk_size: int = 32,
        window: int = 64,
        mlp_x_dim: int = 2304,
        mlp_phi_dim: int = 256,
        step_dim: int = 64,
        default_steps: int = 3,
        conv_kernel: int = 4,
        bigram_buckets: int = 0,
        bigram_dim: int = 256,
        out_dim: int = 384,
    ) -> None:
        super().__init__()
        assert window >= chunk_size
        self.vocab_size = vocab_size
        self.d_inv = d_inv
        self.h_state = h_state
        self.h_phi = h_phi
        self.n_heads = n_heads
        self.n_phi_heads = n_phi_heads
        self.n_modes = n_modes
        self.chunk_size = chunk_size
        self.window = window
        self.default_steps = default_steps
        self.bigram_buckets = bigram_buckets
        self.bigram_dim = bigram_dim
        self.out_dim = out_dim
        self.use_phi = True

        # --- Non-Iterated Background Invariant Landscape Z (executed ONCE per token) ---
        self.emb_in = nn.Embedding(vocab_size, d_inv)
        if bigram_buckets > 0:
            self.bigram_emb = nn.Embedding(bigram_buckets, bigram_dim)
            self.bigram_proj = nn.Linear(bigram_dim, d_inv, bias=False)
        else:
            self.bigram_emb = None
            self.bigram_proj = None

        self.mol_composer = CausalMolecularComposer(d_inv, kernel_size=conv_kernel)
        # Single upfront projection d_inv -> h_state (zero d_inv matmuls inside T-step loop!)
        self.z_to_state = nn.Linear(d_inv, h_state, bias=False)
        self.norm_z_dyn = RMSNorm(h_state)
        self.init_x = nn.Linear(h_state, h_state, bias=False)
        self.z_force = nn.Linear(h_state, h_state, bias=False)

        # --- Continuous Step-Adaptive FiLM / AdaLN ---
        self.step_emb = SinusoidalStepEmbed(step_dim)
        self.step_mlp = nn.Sequential(
            nn.Linear(step_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 5 * h_state),
        )

        # --- Track 1: Compact Low-Dim Causal Modal Field Phi ---
        self.phi_base = nn.Parameter(torch.randn(1, n_modes, h_phi) * 0.02)
        self.cross_write = MultiHeadCrossAttn(
            q_dim=h_phi,
            kv_dim=2 * h_state,
            out_dim=h_phi,
            n_heads=n_phi_heads,
        )
        self.norm_phi_s = RMSNorm(h_phi)
        self.norm_u_phi = RMSNorm(h_phi)
        self.gate_phi = nn.Linear(2 * h_phi, h_phi)
        self.mlp_phi = SwiGLUKernel(2 * h_phi, mlp_phi_dim, h_phi)
        self.norm_phi_cand = RMSNorm(h_phi)
        self.cross_read = MultiHeadCrossAttn(
            q_dim=2 * h_state,
            kv_dim=h_phi,
            out_dim=h_state,
            n_heads=n_heads,
        )

        # --- Track 2: Local Causal Sliding-Window Force F_PP ---
        self.pp_attn = ParticleDirectAttn(
            qk_dim=2 * h_state,
            v_dim=h_state,
            hidden_dim=h_state,
            n_heads=n_heads,
            window=window,
            is_causal=True,
        )

        # --- Step 3: Force Superposition + Unclipped Damped SwiGLU State Corrector ---
        self.norm_x = RMSNorm(h_state)
        self.norm_mid = RMSNorm(h_state)
        self.gate_decay = nn.Linear(2 * h_state, h_state)
        self.mlp_x = SwiGLUKernel(h_state, mlp_x_dim, h_state)

        # --- Step 5: Untied Dual-Space Probe Readout (E_in != E_out) ---
        self.readout_c = nn.Linear(h_state, out_dim, bias=False)
        self.readout_d = nn.Linear(d_inv, out_dim, bias=False)
        self.norm_y = RMSNorm(out_dim)
        self.emb_out = nn.Linear(out_dim, vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        # Re-apply specialized inits
        nn.init.zeros_(self.mol_composer.dw_conv.weight)
        with torch.no_grad():
            self.mol_composer.dw_conv.weight[:, 0, -1] = 1.0
        nn.init.zeros_(self.mol_composer.dw_conv.bias)
        nn.init.constant_(self.mol_composer.gate.bias, -1.5)
        nn.init.zeros_(self.step_mlp[-1].weight)
        nn.init.zeros_(self.step_mlp[-1].bias)
        nn.init.constant_(self.gate_phi.bias, -2.2)
        nn.init.constant_(self.gate_decay.bias, -2.5)

    def _compute_bigram_hash(self, tokens: torch.Tensor) -> torch.Tensor:
        """Strictly causal deterministic hash of (tok_{i-1}, tok_i) -> [0, bigram_buckets)."""
        prev_tok = F.pad(tokens[:, :-1], (1, 0), value=0)
        # Prime multiplicative hash (depends strictly on <= i)
        h = (prev_tok * 1315423911 + tokens * 2654435761) % self.bigram_buckets
        return h

    def _uniformity_loss(self, z_sphere: torch.Tensor) -> torch.Tensor:
        """Lightweight hypersphere uniformity regularizer (Wang & Isola, 2020) on 128 subsampled vectors."""
        flat = z_sphere.reshape(-1, z_sphere.shape[-1])
        n = min(128, flat.shape[0])
        # Deterministic stride subsample for low variance & tiny cost
        stride = max(1, flat.shape[0] // n)
        sub = F.normalize(flat[::stride][:n].float(), dim=-1)
        sq_dist = torch.cdist(sub, sub, p=2).pow(2)
        # Exclude diagonal self-pairs
        mask = ~torch.eye(sub.shape[0], dtype=torch.bool, device=sub.device)
        return torch.log(torch.exp(-2.0 * sq_dist[mask]).mean().clamp_min(1e-8))

    def _readout(self, x: torch.Tensor, z_mol: torch.Tensor) -> torch.Tensor:
        y = self.norm_y(self.readout_c(x) + self.readout_d(z_mol))
        return self.emb_out(y)

    def forward(
        self,
        tokens: torch.Tensor,
        steps: Optional[int] = None,
        return_tail_k: int = 1,
        zero_phi: bool = False,
        compute_unif: bool = False,
    ) -> Dict[str, object]:
        T = self.default_steps if steps is None else steps
        B, L_orig = tokens.shape
        C = self.chunk_size

        rem = L_orig % C
        if rem != 0:
            pad = C - rem
            tokens_pad = F.pad(tokens, (0, pad), value=0)
        else:
            pad = 0
            tokens_pad = tokens
        L = tokens_pad.shape[1]
        K = L // C

        # 1. Build Hypersphere-Normalized Molecular Background Invariant Z (ONCE per token!)
        z_raw = self.emb_in(tokens_pad)
        if self.bigram_emb is not None and self.bigram_proj is not None:
            bg_idx = self._compute_bigram_hash(tokens_pad)
            z_raw = z_raw + self.bigram_proj(self.bigram_emb(bg_idx))
        # Hypersphere normalization: unit-RMS, eliminates frequency-norm black holes
        z_sphere = F.normalize(z_raw, dim=-1) * math.sqrt(self.d_inv)
        z_mol = self.mol_composer(z_sphere)

        # Compact dynamical slice of invariant Z (projected ONCE before T-step loop)
        zn = self.norm_z_dyn(self.z_to_state(z_mol))
        z_drive = self.z_force(zn)
        x = self.init_x(zn)

        phi_init = self.phi_base.expand(B, -1, -1)
        phi_by_chunk = phi_init.unsqueeze(1).expand(B, K, self.n_modes, self.h_phi).contiguous()

        tail_logits: List[torch.Tensor] = []
        prev_x = x

        for t in range(T):
            s_emb = self.step_emb(t, x.device, x.dtype)
            mods = self.step_mlp(s_emb).view(5, 1, 1, self.h_state)
            gamma_mid, beta_mid, dg_pf, dg_pp, dg_z = mods.unbind(dim=0)
            g_pf = 1.0 + dg_pf
            g_pp = 1.0 + dg_pp
            g_z = 0.25 + dg_z

            xn = self.norm_x(x)
            xz = torch.cat([xn, zn], dim=-1)

            # Step 1: Parallel chunk writes -> strictly causal prefix field recurrence
            xz_chunks = xz.view(B * K, C, -1)
            phi_flat = phi_by_chunk.view(B * K, self.n_modes, self.h_phi)
            u_chunks = self.cross_write(phi_flat, xz_chunks).view(B, K, self.n_modes, self.h_phi)

            phi_list = [phi_init]
            cur_phi = phi_init
            for c in range(K - 1):
                pc = torch.cat([self.norm_phi_s(cur_phi), self.norm_u_phi(u_chunks[:, c])], dim=-1)
                alpha_phi = torch.sigmoid(self.gate_phi(pc))
                cand_phi = self.norm_phi_cand(self.mlp_phi(pc))
                cur_phi = (1.0 - alpha_phi) * cur_phi + alpha_phi * cand_phi
                phi_list.append(cur_phi)
            phi_by_chunk = torch.stack(phi_list, dim=1)

            # Step 2a: Particle-Field Read
            if zero_phi:
                f_pf = torch.zeros_like(x)
            else:
                f_pf_flat = self.cross_read(xz_chunks, phi_by_chunk.view(B * K, self.n_modes, self.h_phi))
                f_pf = f_pf_flat.view(B, L, self.h_state)

            # Step 2b: Local Causal Sliding-Window Force F_PP
            f_pp = self.pp_attn(xz, x)

            # Step 3: Force Superposition Predictor + Unclipped Damped SwiGLU Corrector
            x_mid = x + g_pf * f_pf + g_pp * f_pp + g_z * z_drive
            h_mod = self.norm_mid(x_mid) * (1.0 + gamma_mid) + beta_mid
            decay = torch.sigmoid(self.gate_decay(torch.cat([h_mod, zn], dim=-1)))
            prev_x = x
            x = (1.0 - decay) * x_mid + self.mlp_x(h_mod)

            if t >= T - return_tail_k:
                lg = self._readout(x, z_mol)
                if pad > 0:
                    lg = lg[:, :L_orig, :]
                tail_logits.append(lg)

        out: Dict[str, object] = {
            "logits": tail_logits[-1],
            "eq_loss": F.mse_loss(self.norm_x(x), self.norm_x(prev_x)),
        }
        if compute_unif:
            out["unif_loss"] = self._uniformity_loss(z_sphere[:, :L_orig])
        if return_tail_k > 1:
            out["tail_logits"] = tail_logits
        return out

    def count_parameters_breakdown(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        lookup = self.emb_in.weight.numel() + (self.bigram_emb.weight.numel() if self.bigram_emb is not None else 0)
        out_head = self.emb_out.weight.numel()
        static_front_back = (
            (self.bigram_proj.weight.numel() if self.bigram_proj is not None else 0)
            + sum(p.numel() for p in self.mol_composer.parameters())
            + self.z_to_state.weight.numel()
            + self.norm_z_dyn.weight.numel()
            + self.init_x.weight.numel()
            + self.z_force.weight.numel()
            + self.readout_c.weight.numel()
            + self.readout_d.weight.numel()
            + self.norm_y.weight.numel()
        )
        iterated_dyn = total - lookup - out_head - static_front_back
        return {
            "total": total,
            "lookup_o1": lookup,
            "out_head": out_head,
            "static_once": static_front_back,
            "iterated_dyn": iterated_dyn,
            "non_lookup": total - lookup,
        }

    def count_parameters(self) -> Tuple[int, int]:
        b = self.count_parameters_breakdown()
        return b["total"], b["non_lookup"]

    def active_ops_per_token(self, mean_t: float) -> int:
        """Exact non-lookup matrix parameter ops executed per token."""
        b = self.count_parameters_breakdown()
        return int(round(b["iterated_dyn"] * mean_t + b["static_once"]))

    def bytes_per_token(self, seq_len: int) -> int:
        """Theoretical FP16 bytes read per generated token during Decode (O(1) lookup reads 1 row!)."""
        del seq_len
        b = self.count_parameters_breakdown()
        # O(1) lookup reads ONLY 1 row from emb_in (+ 1 row from bigram_emb)
        lookup_row_elems = self.d_inv + (self.bigram_dim if self.bigram_emb is not None else 0)
        # Active dense weights read during Decode: iterated_dyn + static_once + out_head
        dense_weights = b["iterated_dyn"] + b["static_once"] + b["out_head"]
        state_elems = self.n_modes * self.h_phi + self.window * self.h_state
        return 2 * (dense_weights + lookup_row_elems + state_elems)


if __name__ == "__main__":
    configs = [
        (
            "v14_a_wideZ_conv",
            3.0,
            dict(
                d_inv=768, h_state=320, h_phi=128, n_heads=5, n_phi_heads=4,
                n_modes=32, chunk_size=32, window=64, mlp_x_dim=2176, mlp_phi_dim=256,
                default_steps=3, bigram_buckets=0, out_dim=384,
            ),
        ),
        (
            "v14_b_engramZ_eqflops",
            3.0,
            dict(
                d_inv=768, h_state=320, h_phi=128, n_heads=5, n_phi_heads=4,
                n_modes=32, chunk_size=32, window=64, mlp_x_dim=2176, mlp_phi_dim=256,
                default_steps=3, bigram_buckets=16384, bigram_dim=256, out_dim=384,
            ),
        ),
        (
            "v14_c_engramZ_T4",
            4.0,
            dict(
                d_inv=768, h_state=384, h_phi=160, n_heads=6, n_phi_heads=4,
                n_modes=32, chunk_size=32, window=64, mlp_x_dim=2560, mlp_phi_dim=320,
                default_steps=4, bigram_buckets=16384, bigram_dim=256, out_dim=384,
            ),
        ),
    ]
    for name, mt, kw in configs:
        m = CausalPFDLMv14(vocab_size=4096, **kw)
        leak = verify_strict_causality(m, seq_len=96, steps=int(mt))
        b = m.count_parameters_breakdown()
        act = m.active_ops_per_token(mt)
        print(
            f"{name:22s} | total={b['total']/1e6:5.2f}M | dyn={b['iterated_dyn']/1e6:4.2f}M | "
            f"lookup={b['lookup_o1']/1e6:4.2f}M | active={act/1e6:5.2f}M ({act/14162304:.2f}x TF) | "
            f"B/tok@4k={m.bytes_per_token(4096)/1e6:5.2f}MB | leak={leak:.1e}"
        )
