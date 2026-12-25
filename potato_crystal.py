"""Crystal-Potato v1.0: Pure-Potato Vacuum-Probe Crystallization + Boltzmann Potential-Well Readout.

100% Pure Particle-Field Encoding & Decoding — ZERO Separate Decoder / Classifier Heads:
  1. Unified Particle-Field Equations (Exact Weight Sharing):
       - Real particles (UTF-8 bytes 0..255) excite the coupled Dual-Field (Fast Stiefel W + Slow TDGL Psi).
       - To decode the next K-byte block (K = block_size = 16 bytes ~ 5-6 Chinese chars),
         we inject K Vacuum Probe Particles (VAC_ID = 256, bare vacuum invariant Z_vac) directly
         into the EXACT SAME Potato Dual-Field conditioned on clean history (W_{<b}, Psi_{<b}, X_{<b})!
  2. Bidirectional Intra-Block Probe Negotiation + Causal Inter-Block History:
       - Within the active probe block, all K probes interact bidirectionally via F_PP while reading
         strictly causally from past clean history (W_{<b}, Psi_{<b}, last_ctx_X).
       - All 3 UTF-8 bytes of a Chinese char & multi-char words coordinate simultaneously!
  3. Boltzmann Potential-Well Readout (Reading Particles Directly):
       - E(v | x) = (1 / 2 tau) || y_hat(x) - Z_hat_v ||_2^2  over the 256 real particle wells Z_0..Z_255!
       - P(v | x) = softmax(-E(v | x)).
  4. Physical Crystal Nucleation Inference (Non-NTP Parallel Generation!):
       - Start block b with 16 pure Vacuum Probes [VAC x 16].
       - In S_nuc steps (e.g. 8 steps, 2 bytes/step -> 2x-4x fewer forward passes than NTP!),
         lowest-energy (most confident) probes crystallize into real particles Z_v first, then
         nucleate their neighbors until the entire phrase crystallizes from the field!
       - History carries across blocks strictly in O(1) Potato state (W, Psi, last_ctx_X)!
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_tf import RMSNorm, RotaryEmbedding, apply_rotary_pos_emb
from causal_pfd_v13 import SinusoidalStepEmbed
from causal_pfd_v3_fast import ChunkParallelTDGLSlowField, ChunkParallelWYStiefelField
from pfd_net import SwiGLUKernel


VAC_ID = 256  # Vacuum Probe Particle ID (0..255 = real UTF-8 byte particles)


class BlockHybridDirectAttn(nn.Module):
    """Shared Local Direct Force F_PP supporting BOTH:
      - Causal clean-stream encoding (windowed causal RoPE self-attention), AND
      - Hybrid probe-block crystallization (causal read to clean prev ctx + BIDIRECTIONAL inside block!).
    """

    def __init__(self, qk_dim: int, v_dim: int, hidden_dim: int, n_heads: int = 6, window: int = 32) -> None:
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.window = window
        self.w_q = nn.Linear(qk_dim, hidden_dim, bias=False)
        self.w_k = nn.Linear(qk_dim, hidden_dim, bias=False)
        self.w_v = nn.Linear(v_dim, hidden_dim, bias=False)
        self.w_o = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.rope = RotaryEmbedding(self.head_dim)

    def forward_clean_causal(self, qk_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        """Strictly causal windowed attention on clean stream [B, L, D]."""
        B, L, _ = qk_in.shape
        H, Dh = self.n_heads, self.head_dim
        q = self.w_q(qk_in).view(B, L, H, Dh).transpose(1, 2)
        k = self.w_k(qk_in).view(B, L, H, Dh).transpose(1, 2)
        v = self.w_v(v_in).view(B, L, H, Dh).transpose(1, 2)
        cos, sin = self.rope.get_cos_sin(L, q.device, q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        pos = torch.arange(L, device=q.device)
        diff = pos[:, None] - pos[None, :]
        mask = (diff >= 0) & (diff < self.window)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.w_o(out.transpose(1, 2).contiguous().view(B, L, H * Dh))

    def forward_probe_blocks(
        self,
        probe_qk: torch.Tensor,      # [B_eff, K, qk_dim]
        probe_v: torch.Tensor,       # [B_eff, K, v_dim]
        ctx_qk: torch.Tensor,        # [B_eff, W_ctx, qk_dim] (clean history strictly BEFORE block!)
        ctx_v: torch.Tensor,         # [B_eff, W_ctx, v_dim]
        ctx_valid: torch.Tensor,     # [B_eff, W_ctx] bool mask (False for pre-start padding on block 0)
    ) -> torch.Tensor:
        """Probe particles attend causally to clean prev ctx AND bidirectionally to each other!"""
        Be, K, _ = probe_qk.shape
        Wc = ctx_qk.shape[1]
        H, Dh = self.n_heads, self.head_dim
        L_tot = Wc + K

        cat_qk = torch.cat([ctx_qk, probe_qk], dim=1)   # [Be, Wc+K, qk_dim]
        cat_v = torch.cat([ctx_v, probe_v], dim=1)      # [Be, Wc+K, v_dim]

        q = self.w_q(probe_qk).view(Be, K, H, Dh).transpose(1, 2)        # [Be, H, K, Dh]
        k = self.w_k(cat_qk).view(Be, L_tot, H, Dh).transpose(1, 2)      # [Be, H, Wc+K, Dh]
        v = self.w_v(cat_v).view(Be, L_tot, H, Dh).transpose(1, 2)       # [Be, H, Wc+K, Dh]

        cos, sin = self.rope.get_cos_sin(L_tot, q.device, q.dtype)
        # Apply RoPE at positions [Wc..Wc+K-1] for q and [0..Wc+K-1] for k
        q, _ = apply_rotary_pos_emb(q, q, cos[:, :, Wc:], sin[:, :, Wc:])
        k, _ = apply_rotary_pos_emb(k, k, cos, sin)

        # Mask: probe tokens see all VALID ctx tokens + ALL K probe tokens (100% bidirectional inside block!)
        probe_valid = torch.ones((Be, K), device=q.device, dtype=torch.bool)
        key_valid = torch.cat([ctx_valid, probe_valid], dim=1)           # [Be, Wc+K]
        attn_mask = key_valid[:, None, None, :].expand(Be, 1, K, L_tot)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.w_o(out.transpose(1, 2).contiguous().view(Be, K, H * Dh))


class CrystalPotatoLM(nn.Module):
    """Pure-Potato Vacuum-Probe Crystallization + Boltzmann Potential-Well Language Model."""

    def __init__(
        self,
        n_real_particles: int = 256,
        d_inv: int = 192,
        h_state: int = 384,
        d_psi: int = 64,
        n_psi_heads: int = 4,
        n_heads: int = 6,
        n_field_heads: int = 6,
        field_dim: int = 48,
        block_size: int = 16,
        ctx_window: int = 32,
        mlp_x_dim: int = 3072,
        step_dim: int = 64,
        default_steps: int = 4,
        stiefel_every: int = 2,
    ) -> None:
        super().__init__()
        self.n_real = n_real_particles
        self.vac_id = n_real_particles
        self.d_inv = d_inv
        self.h_state = h_state
        self.d_psi = d_psi
        self.n_psi_heads = n_psi_heads
        self.block_size = block_size
        self.ctx_window = ctx_window
        self.default_steps = default_steps
        self.barrier_scale = 1.0

        # Bare particle invariants: 0..255 = real UTF-8 particles, 256 = Vacuum Probe Particle Z_vac!
        self.emb = nn.Embedding(n_real_particles + 1, d_inv)
        self.norm_z = RMSNorm(d_inv)
        self.init_x = nn.Linear(d_inv, h_state, bias=False)
        self.z_force = nn.Linear(d_inv, h_state, bias=False)

        self.step_emb = SinusoidalStepEmbed(step_dim)
        self.step_mlp = nn.Sequential(
            nn.Linear(step_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 5 * h_state),
        )

        # Shared Dual-Field Physics: Slow TDGL Psi + Fast WY/Stiefel W (chunk_size == block_size!)
        self.slow_field = ChunkParallelTDGLSlowField(
            h_state + d_inv, d_psi=d_psi, n_psi_heads=n_psi_heads, chunk_size=block_size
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
            chunk_size=block_size,
            use_stiefel=True,
            stiefel_every=stiefel_every,
            use_householder=True,
            gauge_coupling=True,
            alpha_mode="none",
        )

        # Shared Local Force F_PP (causal on clean stream, hybrid causal+bidirectional on probe blocks!)
        self.pp_attn = BlockHybridDirectAttn(
            qk_dim=h_state + d_inv, v_dim=h_state, hidden_dim=h_state, n_heads=n_heads, window=ctx_window
        )

        self.norm_x = RMSNorm(h_state)
        self.norm_mid = RMSNorm(h_state)
        self.gate_decay = nn.Linear(h_state + d_inv, h_state)
        self.mlp_x = SwiGLUKernel(h_state, mlp_x_dim, h_state)

        # Boltzmann Potential-Well Readout: projects relaxed probe state x -> unit-sphere particle space!
        self.readout_c = nn.Linear(h_state, d_inv, bias=False)
        self.log_inv_temp = nn.Parameter(torch.tensor(math.log(16.0)))  # 1/tau ~ 16.0

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.step_mlp[-1].weight)
        nn.init.zeros_(self.step_mlp[-1].bias)
        nn.init.constant_(self.gate_decay.bias, -2.5)
        nn.init.constant_(self.slow_field.w_ret.bias, 2.5)
        nn.init.constant_(self.slow_field.w_mu.bias, -0.05)
        nn.init.zeros_(self.psi_gauge[-1].weight)
        nn.init.zeros_(self.psi_gauge[-1].bias)
        self.fast_field._init_gate_biases()
        if self.fast_field.psi_to_beta is not None:
            nn.init.zeros_(self.fast_field.psi_to_beta.weight)
            nn.init.zeros_(self.fast_field.psi_to_beta.bias)

    def boltzmann_readout(self, x: torch.Tensor) -> torch.Tensor:
        """Boltzmann Potential-Well Energy readout: logits_v = -(1 / 2 tau) || y_hat - Z_hat_v ||_2^2."""
        y_hat = F.normalize(self.readout_c(x).float(), dim=-1)
        z_wells = F.normalize(self.emb.weight[: self.n_real].float(), dim=-1)  # 256 real particle wells!
        inv_tau = self.log_inv_temp.float().clamp(-1.0, 4.2).exp()             # in [0.37, 66.7]
        # -||y_hat - z||^2 / 2 = y_hat . z - 1 (exact squared Euclidean potential well on unit sphere!)
        return inv_tau * (F.linear(y_hat, z_wells) - 1.0)

    def _clean_slow_with_block_starts(
        self, xz: torch.Tensor, psi_prev_step: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run ChunkParallelTDGLSlowField and ALSO return exact block-incoming s_prev [B, K, D_psi]!"""
        sf = self.slow_field
        B, L, _ = xz.shape
        C = sf.chunk_size
        K = L // C
        D, Hp, Gp = sf.d_psi, sf.n_psi_heads, sf.psi_head_dim

        h = sf.norm_in(xz)
        log_a = F.logsigmoid(sf.w_ret(h).float()).clamp(min=-6.0)
        a = torch.exp(log_a)
        u_eff = torch.tanh(sf.w_in(h).float()) + 0.25 * psi_prev_step.float()
        inp = (1.0 - a.unsqueeze(-1)) * u_eff.view(B, L, Hp, Gp)

        la_c = log_a.view(B, K, C, Hp).permute(0, 3, 1, 2)
        gamma = torch.cumsum(la_c, dim=-1)
        diff = (gamma.unsqueeze(-1) - gamma.unsqueeze(-2)).clamp(max=0.0)
        decay_m = torch.exp(diff) * sf.causal_mask
        in_c = inp.view(B, K, C, Hp, Gp).permute(0, 3, 1, 2, 4).to(xz.dtype)
        intra = torch.matmul(decay_m.to(xz.dtype), in_c)

        cd_k = torch.exp(gamma[..., -1]).permute(2, 0, 1).unsqueeze(-1).contiguous().unbind(0)
        ce_k = intra[:, :, :, -1, :].float().permute(2, 0, 1, 3).contiguous().unbind(0)
        s = torch.zeros((B, Hp, Gp), device=xz.device, dtype=torch.float32)
        s_list = []
        for c in range(K):
            s_list.append(s)
            s = cd_k[c] * s + ce_k[c]
        s_prev = torch.stack(s_list, dim=2)                                    # [B, Hp, K, Gp]
        exp_g = torch.exp(gamma.clamp(max=0.0)).to(xz.dtype).unsqueeze(-1)
        psi_star = (intra + exp_g * s_prev.to(xz.dtype).unsqueeze(-2)).permute(0, 2, 3, 1, 4).reshape(B, L, D).float()

        mu = 1.6 * torch.tanh(sf.w_mu(h).float())
        h_src = 0.5 * torch.tanh(sf.w_src(h).float())
        lam = F.softplus(sf.log_lam.float()) + 0.6
        eta = 0.22 * torch.sigmoid(sf.logit_eta.float())
        p_c = psi_star.clamp(-2.2, 2.2)
        psi_next = (psi_star + eta * (self.barrier_scale * (mu * p_c - lam * p_c**3) + h_src)).clamp(-2.5, 2.5).to(xz.dtype)

        # Exact clean incoming slow field BEFORE block c: [B, K, D_psi]
        psi_in_blocks = s_prev.permute(0, 2, 1, 3).contiguous().view(B, K, D).to(xz.dtype)
        return psi_next, psi_in_blocks

    def _clean_fast_with_block_starts(
        self, xz: torch.Tensor, psi_norm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run ChunkParallelWYStiefelField (alpha=1) and ALSO return exact block-incoming W_in [B, K, H, D, D]!"""
        ff = self.fast_field
        B, L, _ = xz.shape
        H, D, C = ff.n_heads, ff.head_dim, ff.chunk_size
        K = L // C

        h = ff.norm_in(xz)
        q = F.normalize(ff.w_q(h).view(B, K, C, H, D).permute(0, 3, 1, 2, 4).float(), dim=-1)
        k = F.normalize(ff.w_k(h).view(B, K, C, H, D).permute(0, 3, 1, 2, 4).float(), dim=-1)
        v = ff.w_v(h).view(B, K, C, H, D).permute(0, 3, 1, 2, 4).float()
        beta_lg = ff.w_beta(h).float()
        if ff.psi_to_beta is not None:
            beta_lg = beta_lg + ff.psi_to_beta(psi_norm).float()
        beta = (2.0 * torch.sigmoid(beta_lg)).view(B, K, C, H).permute(0, 3, 1, 2)

        kk = torch.matmul(k, k.transpose(-1, -2))
        A_sys = ff.eye_c + (beta.unsqueeze(-1) * ff.strict_lower) * kk
        rhs = torch.cat([beta.unsqueeze(-1) * v, beta.unsqueeze(-1) * k], dim=-1)
        sol = torch.linalg.solve_triangular(A_sys, rhs, upper=False, unitriangular=True)
        u_val, w_wy = sol.chunk(2, dim=-1)
        qk_decay = torch.matmul(q, k.transpose(-1, -2)).masked_fill(~ff.causal_mask, 0.0)
        k_end = k.transpose(-1, -2)

        u_list = u_val.permute(2, 0, 1, 3, 4).contiguous().unbind(0)
        w_list = w_wy.permute(2, 0, 1, 3, 4).contiguous().unbind(0)
        ke_list = k_end.permute(2, 0, 1, 3, 4).contiguous().unbind(0)

        W = (0.2 * ff.w_eye.to(dtype=torch.float32) + ff.w_init_delta.float()).expand(B, H, D, D).clone()
        eta_w = 0.18 * torch.sigmoid(ff.logit_eta_w.float())
        Ws, Us = [], []
        for c in range(K):
            Ws.append(W)
            U_c = u_list[c] - torch.matmul(w_list[c], W)
            Us.append(U_c)
            W = W + torch.matmul(ke_list[c], U_c)
            if (c + 1) % ff.stiefel_every == 0:
                W = ff._stiefel_condense(W, eta_w, self.barrier_scale)

        W_all = torch.stack(Ws, dim=2)                                         # [B, H, K, D, D]
        U_all = torch.stack(Us, dim=2)
        out = (torch.matmul(q, W_all) + torch.matmul(qk_decay, U_all)).to(xz.dtype)
        out = ff.head_norm(out).permute(0, 2, 3, 1, 4).contiguous().view(B, L, H * D)
        W_in_blocks = W_all.permute(0, 2, 1, 3, 4).contiguous()                # [B, K, H, D, D]
        return ff.w_o(out), W_in_blocks

    def _read_fast_field_from_W(self, xz_probe: torch.Tensor, W_in: torch.Tensor) -> torch.Tensor:
        """Probe particles read directly from clean incoming Stiefel operator W_in [Be, H, D, D] (ZERO extra weights!)."""
        ff = self.fast_field
        Be, C, _ = xz_probe.shape
        H, D = ff.n_heads, ff.head_dim
        h = ff.norm_in(xz_probe)
        q = F.normalize(ff.w_q(h).view(Be, C, H, D).permute(0, 2, 1, 3).float(), dim=-1)  # [Be, H, C, D]
        o = torch.matmul(q, W_in.float()).to(xz_probe.dtype)                             # [Be, H, C, D]
        o = ff.head_norm(o).permute(0, 2, 1, 3).contiguous().view(Be, C, H * D)
        return ff.w_o(o)

    def _apply_shared_dynamics(
        self,
        x: torch.Tensor,
        zn: torch.Tensor,
        z_drive: torch.Tensor,
        psi_norm: torch.Tensor,
        f_w: torch.Tensor,
        f_pp: torch.Tensor,
        t: int,
    ) -> torch.Tensor:
        """Exact shared Potato force superposition + TDGL gauge modulation + damped SwiGLU."""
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
        return (1.0 - decay) * x_mid + self.mlp_x(h_mod)

    def _gather_prev_block_ctx(
        self, clean_xz: torch.Tensor, clean_x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """For each block b in 0..N_blk-1, gather strictly preceding ctx_window clean bytes [B*N_blk, Wc, D]."""
        B, L, D_xz = clean_xz.shape
        D_x = clean_x.shape[-1]
        C = self.block_size
        Wc = self.ctx_window
        N_blk = L // C

        # Left-pad clean stream by Wc zeros; for block b (starts at b*C), prev ctx is [b*C : b*C + Wc] in padded!
        xz_pad = F.pad(clean_xz, (0, 0, Wc, 0))
        x_pad = F.pad(clean_x, (0, 0, Wc, 0))
        valid_1d = torch.cat([torch.zeros(Wc, device=clean_xz.device, dtype=torch.bool),
                              torch.ones(L, device=clean_xz.device, dtype=torch.bool)])

        # Unfold with step C -> [B, N_blk, D, Wc] -> [B*N_blk, Wc, D]
        ctx_xz = xz_pad[:, : L - C + Wc].unfold(1, Wc, C).permute(0, 1, 3, 2).contiguous().view(B * N_blk, Wc, D_xz)
        ctx_x = x_pad[:, : L - C + Wc].unfold(1, Wc, C).permute(0, 1, 3, 2).contiguous().view(B * N_blk, Wc, D_x)
        ctx_valid = valid_1d[: L - C + Wc].unfold(0, Wc, C).unsqueeze(0).expand(B, N_blk, Wc).reshape(B * N_blk, Wc)
        return ctx_xz, ctx_x, ctx_valid

    def forward_crystal(
        self,
        clean_tokens: torch.Tensor,       # [B, L] real bytes 0..255 (L divisible by block_size)
        probe_tokens: torch.Tensor,       # [B, L] block-corrupted with VAC_ID=256
        steps: Optional[int] = None,
        zero_w: bool = False,
        zero_psi: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Parallel block-causal clean encoding + block-bidirectional Vacuum-Probe Crystallization!"""
        T = self.default_steps if steps is None else steps
        B, L = clean_tokens.shape
        C = self.block_size
        assert L % C == 0
        N_blk = L // C
        Be = B * N_blk

        # 1. Clean stream initialization
        zn_c = self.norm_z(self.emb(clean_tokens))
        z_drive_c = self.z_force(zn_c)
        x_c = self.init_x(zn_c)
        psi_c = torch.zeros((B, L, self.d_psi), device=clean_tokens.device, dtype=x_c.dtype)

        # 2. Vacuum-Probe stream initialization (reshaped into Be = B * N_blk blocks of size C!)
        zn_p = self.norm_z(self.emb(probe_tokens)).view(Be, C, self.d_inv)
        z_drive_p = self.z_force(zn_p)
        x_p = self.init_x(zn_p)

        prev_xp = x_p
        for t in range(T):
            # --- Clean Causal Stream Step t (collect exact block-incoming W_in, psi_in, prev_ctx!) ---
            xn_c = self.norm_x(x_c)
            xz_c = torch.cat([xn_c, zn_c], dim=-1)
            psi_c_next, psi_in_b = self._clean_slow_with_block_starts(xz_c, psi_c)
            psi_c_norm = self.norm_psi(psi_c_next) if not zero_psi else torch.zeros_like(psi_c_next)
            f_w_c, W_in_b = self._clean_fast_with_block_starts(xz_c, psi_c_norm)
            if zero_w:
                f_w_c = torch.zeros_like(f_w_c)
                W_in_b = torch.zeros_like(W_in_b)
            f_pp_c = self.pp_attn.forward_clean_causal(xz_c, x_c)
            ctx_xz, ctx_x, ctx_valid = self._gather_prev_block_ctx(xz_c, x_c)

            # Update clean state for next step
            x_c = self._apply_shared_dynamics(x_c, zn_c, z_drive_c, psi_c_norm, f_w_c, f_pp_c, t)
            psi_c = psi_c_next

            # --- Vacuum-Probe Crystallization Step t (EXACT SAME WEIGHTS, 100% Parallel across all blocks!) ---
            prev_xp = x_p
            xn_p = self.norm_x(x_p)
            xz_p = torch.cat([xn_p, zn_p], dim=-1)

            # Incoming clean Slow Field Psi_{<b} + lightweight intra-block TDGL relaxation
            psi_p_in = psi_in_b.view(Be, 1, self.d_psi).expand(Be, C, self.d_psi)
            if zero_psi:
                psi_p_norm = torch.zeros_like(psi_p_in)
            else:
                sf = self.slow_field
                hp = sf.norm_in(xz_p)
                mu_p = 1.6 * torch.tanh(sf.w_mu(hp).float())
                hsrc_p = 0.5 * torch.tanh(sf.w_src(hp).float())
                lam_p = F.softplus(sf.log_lam.float()) + 0.6
                eta_p = 0.22 * torch.sigmoid(sf.logit_eta.float())
                pc = psi_p_in.float().clamp(-2.2, 2.2)
                psi_p_rel = (psi_p_in.float() + eta_p * (self.barrier_scale * (mu_p * pc - lam_p * pc**3) + hsrc_p)).clamp(-2.5, 2.5).to(xz_p.dtype)
                psi_p_norm = self.norm_psi(psi_p_rel)

            # Read clean incoming Fast Field W_{<b} directly!
            W_in_flat = W_in_b.view(Be, self.fast_field.n_heads, self.fast_field.head_dim, self.fast_field.head_dim)
            f_w_p = torch.zeros_like(x_p) if zero_w else self._read_fast_field_from_W(xz_p, W_in_flat)

            # Bidirectional intra-block F_PP + causal read to clean previous context!
            f_pp_p = self.pp_attn.forward_probe_blocks(xz_p, x_p, ctx_xz, ctx_x, ctx_valid)
            x_p = self._apply_shared_dynamics(x_p, zn_p, z_drive_p, psi_p_norm, f_w_p, f_pp_p, t)

        logits_probe = self.boltzmann_readout(x_p.view(B, L, self.h_state))
        eq_loss = F.mse_loss(x_p, prev_xp)
        return {"logits": logits_probe, "eq_loss": eq_loss}

    def forward(
        self,
        clean_tokens: torch.Tensor,
        probe_tokens: torch.Tensor,
        steps: Optional[int] = None,
        zero_w: bool = False,
        zero_psi: bool = False,
    ) -> Dict[str, torch.Tensor]:
        return self.forward_crystal(clean_tokens, probe_tokens, steps=steps, zero_w=zero_w, zero_psi=zero_psi)

    @torch.no_grad()
    def crystallize_generate(
        self,
        prompt_bytes: List[int],
        n_blocks: int = 8,
        nuc_steps_per_block: int = 8,
        temperature: float = 0.72,
        top_p: float = 0.90,
        seed: int = 42,
        record_trace: bool = False,
    ) -> Tuple[str, List[List[str]]]:
        """True Non-NTP Physical Crystal Nucleation Generation (block-by-block from Vacuum Probes!)."""
        self.eval()
        device = next(self.parameters()).device
        g = torch.Generator(device=device).manual_seed(seed)
        C = self.block_size

        # Pad prompt to exact multiple of C (keeping right-aligned clean blocks; pad prefix if needed or trim)
        # Even cleaner: prepend byte 0 (EOS) only if prompt < C, or run clean on full prompt + append C vacuum probes!
        # Since forward_crystal uses block-aligned clean chunks, align prompt to multiple of C by left-padding EOS=0
        rem = len(prompt_bytes) % C
        left_pad = (C - rem) if rem != 0 else 0
        ctx_ids = ([0] * left_pad) + list(prompt_bytes)
        traces: List[List[str]] = []

        for _ in range(n_blocks):
            cur_block = [self.vac_id] * C
            blk_trace: List[str] = []
            if record_trace:
                blk_trace.append("░" * C)

            k_per_step = max(1, math.ceil(C / nuc_steps_per_block))
            for s_idx in range(nuc_steps_per_block):
                vac_positions = [i for i, tok in enumerate(cur_block) if tok == self.vac_id]
                if not vac_positions:
                    break
                # Keep bounded context window up to 512 bytes (32 blocks) for fast streaming
                hist = ctx_ids[-512:]
                clean_in = torch.tensor([hist + [0] * C], dtype=torch.long, device=device)
                probe_in = torch.tensor([hist + cur_block], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    lg = self.forward_crystal(clean_in, probe_in)["logits"][0, -C:].float()  # [C, 256]

                # Sample candidate particle & confidence (inverse free energy!) for every vacuum probe
                cands = []
                for pos in vac_positions:
                    logits_i = lg[pos] / max(1e-4, temperature)
                    probs = F.softmax(logits_i, dim=-1)
                    sorted_p, sorted_idx = torch.sort(probs, descending=True)
                    cdf = torch.cumsum(sorted_p, dim=-1)
                    mask = (cdf - sorted_p) > top_p
                    sorted_p[mask] = 0.0
                    sorted_p /= sorted_p.sum().clamp(min=1e-9)
                    pick = int(torch.multinomial(sorted_p, num_samples=1, generator=g).item())
                    tok_v = int(sorted_idx[pick].item())
                    conf = float(probs[tok_v].item())
                    cands.append((conf, pos, tok_v))

                # Physical Crystal Nucleation: LOWEST-ENERGY (HIGHEST-CONFIDENCE) probes crystallize FIRST!
                cands.sort(key=lambda x: x[0], reverse=True)
                n_fix = len(cands) if (s_idx == nuc_steps_per_block - 1) else min(k_per_step, len(cands))
                for _, pos, tok_v in cands[:n_fix]:
                    cur_block[pos] = tok_v

                if record_trace:
                    # Render crystallized bytes vs remaining vacuum probes (░)
                    pieces = []
                    buf = bytearray()
                    for b in cur_block:
                        if b == self.vac_id:
                            if buf:
                                pieces.append(buf.decode("utf-8", errors="replace"))
                                buf.clear()
                            pieces.append("░")
                        else:
                            buf.append(b)
                    if buf:
                        pieces.append(buf.decode("utf-8", errors="replace"))
                    blk_trace.append("".join(pieces))

            if record_trace:
                traces.append(blk_trace)
            if 0 in cur_block:
                eos_p = cur_block.index(0)
                ctx_ids.extend(cur_block[:eos_p])
                break
            ctx_ids.extend(cur_block)

        out_bytes = ctx_ids[left_pad:]
        return bytes(out_bytes).decode("utf-8", errors="ignore"), traces

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.emb.weight.numel()
        return total, total - emb


def self_test_crystal_potato() -> None:
    """Verify strict inter-block causality (ZERO leak from block b clean bytes into block b probes!) & speed."""
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    m = CrystalPotatoLM().to(device).eval()
    tot, ne = m.count_parameters()

    # STRICT INTER-BLOCK CAUSALITY TEST:
    # Perturb clean_tokens in block b and blocks > b -> logits for probe_tokens in block b MUST BE IDENTICAL!
    B, L, C = 2, 128, 16
    clean1 = torch.randint(0, 256, (B, L), device=device)
    probe = clean1.clone()
    probe[:, 64:80] = VAC_ID  # block 4 (bytes 64..79) is pure vacuum probes!

    clean2 = clean1.clone()
    clean2[:, 64:] = torch.randint(0, 256, (B, L - 64), device=device)  # COMPLETELY randomize clean block 4 & future!

    with torch.no_grad():
        lg1 = m.forward_crystal(clean1, probe)["logits"][:, :80]  # blocks 0..4
        lg2 = m.forward_crystal(clean2, probe)["logits"][:, :80]
        # Notice: block 4 probes MUST NOT see clean block 4 (nor future blocks 5..7)!
        leak_block4 = float((lg1[:, 64:80] - lg2[:, 64:80]).abs().max().item())
        leak_prev = float((lg1[:, :64] - lg2[:, :64]).abs().max().item())
    print(f"[Crystal Self-Test 1] tot={tot:,} non_emb={ne:,} | leak_cur_block={leak_block4:.2e} | leak_prev_blocks={leak_prev:.2e}")
    assert leak_block4 < 1e-5 and leak_prev < 1e-5, f"BLOCK CAUSALITY LEAK! {leak_block4}, {leak_prev}"

    # RTX 4060 Speed & VRAM Benchmark (B=8, GA=4, L=512 bytes)
    torch.set_float32_matmul_precision("high")
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=8e-4)
    xb = torch.randint(0, 256, (8, 512), device=device)
    pb = xb.clone(); pb[:, ::2] = VAC_ID
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = m.forward_crystal(xb, pb)
            loss = F.cross_entropy(o["logits"].reshape(-1, 256), xb.reshape(-1))
        loss.backward(); opt.step()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        for _ in range(4):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = m.forward_crystal(xb, pb)
                loss = F.cross_entropy(o["logits"].reshape(-1, 256), xb.reshape(-1))
            (loss / 4).backward()
        opt.step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / 4
    bps = (8 * 4 * 512) / dt
    vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"[Crystal Self-Test 2] 6.0M Crystal-Potato: {bps:,.0f} B/s | peak_VRAM={vram:.2f} GB")


if __name__ == "__main__":
    self_test_crystal_potato()
