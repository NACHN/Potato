"""Particle-Field Dual-Track Network (PFD-Net v1.2) and Ablation Variants.

Refinements in v1.2 (fixing the 21x X/Z scale mismatch found in checkpoint inspection):
  1. Per-stream RMSNorm applied to [norm_x(X), norm_z(Z)] BEFORE Step 1 (CrossAttn_write),
     Step 2a (CrossAttn_read), Step 2b (ParticleDirectAttn), and init_x(norm_z(Z)),
     ensuring Z has 1:1 signal energy parity with X across both Phi and F_PP tracks.
  2. Optional untied readout (`untie_readout=True`) to decouple input driving
     invariant Z from output classification lattice E.
  3. Optional structured intrinsic invariant bank (`fixed_features` tensor [V, F]),
     testing the core hypothesis that structured intrinsic invariants Z accelerate
     shared dynamical learning (e.g., 5x5 permutation matrices for S_5).
  4. Optional multi-head classification readout (`num_readout_heads > 1`) for
     multi-variable state prediction tasks (Stage 1B Late Reversal).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_tf import RMSNorm, RotaryEmbedding, apply_rotary_pos_emb


class MultiHeadCrossAttn(nn.Module):
    """Multi-head cross-attention with separate Q, KV, and output dimensions."""

    def __init__(self, q_dim: int, kv_dim: int, out_dim: int, n_heads: int) -> None:
        super().__init__()
        assert out_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = out_dim // n_heads
        self.norm_q = RMSNorm(q_dim)
        self.norm_kv = RMSNorm(kv_dim)
        self.w_q = nn.Linear(q_dim, out_dim, bias=False)
        self.w_k = nn.Linear(kv_dim, out_dim, bias=False)
        self.w_v = nn.Linear(kv_dim, out_dim, bias=False)
        self.w_o = nn.Linear(out_dim, out_dim, bias=False)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        B, Lq, _ = q_in.shape
        Lkv = kv_in.shape[1]
        qn = self.norm_q(q_in)
        kvn = self.norm_kv(kv_in)
        q = self.w_q(qn).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(kvn).view(B, Lkv, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(kvn).view(B, Lkv, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(B, Lq, -1)
        return self.w_o(out)


class ParticleDirectAttn(nn.Module):
    """Particle-Particle interaction F_PP with shift-invariant RoPE."""

    def __init__(
        self,
        qk_dim: int,
        v_dim: int,
        hidden_dim: int,
        n_heads: int,
        window: Optional[int] = 5,
        is_causal: bool = True,
    ) -> None:
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.window = window
        self.is_causal = is_causal
        self.norm_qk = RMSNorm(qk_dim)
        self.norm_v = RMSNorm(v_dim)
        self.w_q = nn.Linear(qk_dim, hidden_dim, bias=False)
        self.w_k = nn.Linear(qk_dim, hidden_dim, bias=False)
        self.w_v = nn.Linear(v_dim, hidden_dim, bias=False)
        self.w_o = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.rope = RotaryEmbedding(self.head_dim)
        self._mask_cache: Dict[Tuple[int, torch.device], torch.Tensor] = {}

    def _get_local_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        key = (seq_len, device)
        mask = self._mask_cache.get(key)
        if mask is None:
            row = torch.arange(seq_len, device=device)[:, None]
            col = torch.arange(seq_len, device=device)[None, :]
            mask = (col <= row) & ((row - col) < self.window)
            self._mask_cache[key] = mask
        return mask

    def forward(self, qk_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        B, L, _ = qk_in.shape
        qkn = self.norm_qk(qk_in)
        vn = self.norm_v(v_in)
        q = self.w_q(qkn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(qkn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(vn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rope.get_cos_sin(L, q.device, q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if self.window is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)
        else:
            mask = self._get_local_mask(L, q.device)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        out = out.transpose(1, 2).contiguous().view(B, L, -1)
        return self.w_o(out)


class SwiGLUKernel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(in_dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(in_dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class PFDNet(nn.Module):
    """Particle-Field Dual-Track Network (v1.2)."""

    def __init__(
        self,
        vocab_size: int = 60,
        d_inv: int = 128,
        h_state: int = 128,
        h_phi: int = 64,
        n_heads: int = 4,
        n_phi_heads: int = 4,
        n_modes: int = 16,
        window: int = 5,
        mlp_x_dim: int = 820,
        mlp_phi_dim: int = 192,
        mode: str = "full",
        default_steps: int = 8,
        untie_readout: bool = False,
        fixed_features: Optional[torch.Tensor] = None,
        freeze_z_proj: bool = False,
        out_vocab_size: Optional[int] = None,
        pp_causal: bool = True,
    ) -> None:
        super().__init__()
        assert mode in ("full", "ablation_a", "ablation_b"), f"Unknown mode: {mode}"
        self.vocab_size = vocab_size
        self.out_vocab_size = vocab_size if out_vocab_size is None else out_vocab_size
        self.d_inv = d_inv
        self.h_state = h_state
        self.h_phi = h_phi
        self.n_heads = n_heads
        self.n_modes = n_modes
        self.window = window
        self.mode = mode
        self.default_steps = default_steps
        self.untie_readout = untie_readout or (fixed_features is not None) or (self.out_vocab_size != vocab_size)

        self.use_phi = mode in ("full", "ablation_b")
        self.use_pp = mode in ("full", "ablation_a")

        # Invariant representation Z: either learned embedding or structured intrinsic features
        if fixed_features is not None:
            assert fixed_features.shape[0] == vocab_size
            self.register_buffer("fixed_features", fixed_features.float())
            self.feat_proj = nn.Linear(fixed_features.shape[1], d_inv, bias=False)
            self.emb = None
        else:
            self.register_buffer("fixed_features", None)
            self.feat_proj = None
            self.emb = nn.Embedding(vocab_size, d_inv)

        self.init_x = nn.Linear(d_inv, h_state)

        # Per-stream RMSNorms (ensures 1:1 scale parity between X and Z everywhere!)
        self.norm_x = RMSNorm(h_state)
        self.norm_z = RMSNorm(d_inv)

        # Track 1: Low-dimensional dynamic modal potential field Phi
        if self.use_phi:
            self.phi_base = nn.Parameter(torch.randn(1, n_modes, h_phi) * 0.02)
            self.cross_write = MultiHeadCrossAttn(
                q_dim=h_phi,
                kv_dim=h_state + d_inv,
                out_dim=h_phi,
                n_heads=n_phi_heads,
            )
            self.norm_phi_s = RMSNorm(h_phi)
            self.norm_u_phi = RMSNorm(h_phi)
            self.gate_phi = nn.Linear(2 * h_phi, h_phi)
            self.mlp_phi = SwiGLUKernel(2 * h_phi, mlp_phi_dim, h_phi)
            self.cross_read = MultiHeadCrossAttn(
                q_dim=h_state + d_inv,
                kv_dim=h_phi,
                out_dim=h_state,
                n_heads=n_heads,
            )
            self.norm_pf = RMSNorm(h_state)

        # Track 2: Particle-Particle direct interaction F_PP
        if self.use_pp:
            pp_window = window if mode == "full" else None
            self.pp_attn = ParticleDirectAttn(
                qk_dim=h_state + d_inv,
                v_dim=h_state,
                hidden_dim=h_state,
                n_heads=n_heads,
                window=pp_window,
                is_causal=pp_causal,
            )
            self.norm_pp = RMSNorm(h_state)

        # Step 3: Shared damped state evolution operator for X
        h_in_dim = h_state + d_inv
        if self.use_phi:
            h_in_dim += h_state
        if self.use_pp:
            h_in_dim += h_state

        self.gate_x = nn.Linear(h_in_dim, h_state)
        self.mlp_x = SwiGLUKernel(h_in_dim, mlp_x_dim, h_state)

        # Step 5: V1 readout
        self.readout_c = nn.Linear(h_state, d_inv, bias=False)
        self.readout_d = nn.Linear(d_inv, d_inv, bias=False)
        self.norm_y = RMSNorm(d_inv)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        if self.untie_readout:
            self.out_emb = nn.Parameter(torch.randn(self.out_vocab_size, d_inv) * 0.02)
        else:
            self.out_emb = None

        self._init_weights()

        if self.feat_proj is not None:
            # Orthogonal projection preserves exact intrinsic geometry of fixed_features
            nn.init.orthogonal_(self.feat_proj.weight)
            if freeze_z_proj:
                self.feat_proj.weight.requires_grad_(False)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.gate_x.bias, -1.0)
        if self.use_phi:
            nn.init.constant_(self.gate_phi.bias, -1.0)

    def _encode_z(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.fixed_features is not None:
            feats = F.embedding(tokens, self.fixed_features)
            return self.feat_proj(feats)
        assert self.emb is not None
        return self.emb(tokens)

    def _readout(self, x: torch.Tensor, zn: torch.Tensor) -> torch.Tensor:
        y = self.norm_y(self.readout_c(x) + self.readout_d(zn))
        w = self.out_emb if self.out_emb is not None else self.emb.weight
        e_norm = F.normalize(w, dim=-1)
        return F.linear(y, e_norm) * self.logit_scale

    def forward(
        self,
        tokens: torch.Tensor,
        steps: Optional[int] = None,
        return_tail_k: int = 1,
        return_trajectory: bool = False,
        return_diagnostics: bool = False,
        zero_phi: bool = False,
    ) -> Dict[str, object]:
        T = self.default_steps if steps is None else steps
        B, _ = tokens.shape

        z = self._encode_z(tokens)
        zn = self.norm_z(z)  # Unit-RMS invariant Z used consistently across ALL tracks!
        x = torch.tanh(self.init_x(zn))
        phi = (
            torch.tanh(self.phi_base).expand(B, -1, -1).contiguous()
            if self.use_phi
            else None
        )

        tail_logits: List[torch.Tensor] = []
        traj_logits: List[torch.Tensor] = []
        x_residuals: List[float] = []
        phi_residuals: List[float] = []
        prev_x = x

        for t in range(T):
            xn = self.norm_x(x)
            xz = torch.cat([xn, zn], dim=-1)  # v1.2 fix: balanced 1:1 RMS parity!
            h_parts = [xn]

            # Step 1 & 2a: Dynamic modal potential field Phi update & read
            if self.use_phi:
                assert phi is not None
                u_phi = self.cross_write(phi, xz)
                phi_cat = torch.cat([self.norm_phi_s(phi), self.norm_u_phi(u_phi)], dim=-1)
                alpha_phi = torch.sigmoid(self.gate_phi(phi_cat))
                phi_next = (1.0 - alpha_phi) * phi + alpha_phi * torch.tanh(
                    self.mlp_phi(phi_cat)
                )
                if return_trajectory:
                    with torch.no_grad():
                        dphi = (phi_next - phi).norm() / (phi_next.norm() + 1e-6)
                        phi_residuals.append(float(dphi.item()))
                phi = phi_next

                if zero_phi:
                    f_pf = torch.zeros_like(x)
                else:
                    f_pf = self.norm_pf(self.cross_read(xz, phi))
                h_parts.append(f_pf)

            # Step 2b: Sparse local (or full for Ablation A) Particle-Particle force F_PP
            if self.use_pp:
                f_pp = self.norm_pp(self.pp_attn(xz, x))
                h_parts.append(f_pp)

            # Step 3: Continuous invariant Z injection + damped nonlinear state update
            h_parts.append(zn)
            h_in = torch.cat(h_parts, dim=-1)
            alpha_x = torch.sigmoid(self.gate_x(h_in))
            x_next = (1.0 - alpha_x) * x + alpha_x * torch.tanh(self.mlp_x(h_in))

            if return_trajectory:
                with torch.no_grad():
                    dx = (x_next - x).norm() / (x_next.norm() + 1e-6)
                    x_residuals.append(float(dx.item()))

            prev_x = x
            x = x_next

            if return_trajectory:
                traj_logits.append(self._readout(x, zn))
            elif t >= T - return_tail_k:
                tail_logits.append(self._readout(x, zn))

        final_logits = traj_logits[-1] if return_trajectory else tail_logits[-1]
        out: Dict[str, object] = {
            "logits": final_logits,
            "eq_loss": F.mse_loss(x, prev_x),
        }
        if not return_trajectory and return_tail_k > 1:
            out["tail_logits"] = tail_logits
        if return_trajectory:
            out["traj_logits"] = traj_logits
            out["x_residuals"] = x_residuals
            out["phi_residuals"] = phi_residuals
        if return_diagnostics:
            out["x_final"] = x
            out["z_in"] = zn
            out["z_raw"] = z
        return out

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb = 0
        if self.emb is not None:
            emb += self.emb.weight.numel()
        if self.out_emb is not None:
            emb += self.out_emb.numel()
        return total, total - emb

    def bytes_per_token(self, seq_len: int) -> int:
        total, _ = self.count_parameters()
        if self.mode == "ablation_a":
            state_elems = seq_len * self.h_state
        elif self.mode == "ablation_b":
            state_elems = self.n_modes * self.h_phi
        else:
            state_elems = self.n_modes * self.h_phi + self.window * self.h_state
        return 2 * (total + state_elems)
