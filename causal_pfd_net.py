"""Stage 3 Autoregressive Language Models:
  1. BaselineLM:    Standard Llama-style Causal Transformer (Pre-RMSNorm + RoPE + SwiGLU)
  2. CausalPFDLM:   Chunk-wise Causal Particle-Field Dual-Track LM (Zero Future Leakage)

Key causality invariant of CausalPFDLM:
  Sequence of length N is partitioned into K = N / C chunks of size C.
  At each evolution step t = 0..T-1:
    - Chunk c computes its local field perturbation U_c^(t) from [X_c^(t), Z_c]
    - Strictly causal chunk recurrence evolves Phi_0 -> Phi_1 -> ... -> Phi_{K-1}
      such that Phi_c^(t+1) depends STRICTLY on chunks 0..c-1 (zero future leakage)
    - Chunk c reads Phi_c^(t+1) (long-range global field) AND attends via causal
      local sliding window F_PP (window W >= C, covering current + prior chunk)
    - Shared gated-damped SwiGLU operator updates X^(t) -> X^(t+1) with constant Z

At Decode inference time, memory per token is O(W + M) — CONSTANT in context length N!
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_tf import RMSNorm, RotaryEmbedding, TransformerBlock, apply_rotary_pos_emb
from pfd_net import MultiHeadCrossAttn, ParticleDirectAttn, SwiGLUKernel


class BaselineLM(nn.Module):
    """Standard Llama-style Autoregressive Causal Transformer LM."""

    def __init__(
        self,
        vocab_size: int = 4096,
        d_model: int = 384,
        n_layers: int = 8,
        n_heads: int = 6,
        d_ff: int = 1024,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff

        self.emb = nn.Embedding(vocab_size, d_model)
        self.rope = RotaryEmbedding(d_model // n_heads)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, is_causal=True) for _ in range(n_layers)]
        )
        self.norm_out = RMSNorm(d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self,
        tokens: torch.Tensor,
        steps: Optional[int] = None,
        zero_phi: bool = False,
    ) -> Dict[str, torch.Tensor]:
        del steps, zero_phi
        _, L = tokens.shape
        x = self.emb(tokens)
        cos, sin = self.rope.get_cos_sin(L, x.device, x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        h = self.norm_out(x)
        logits = F.linear(h, self.emb.weight)
        return {"logits": logits}

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.emb.weight.numel()
        return total, total - emb

    def bytes_per_token(self, seq_len: int) -> int:
        total, _ = self.count_parameters()
        kv_elems = 2 * self.n_layers * seq_len * self.d_model
        return 2 * (total + kv_elems)


class CausalPFDLM(nn.Module):
    """Chunk-wise Causal Particle-Field Dual-Track Language Model (PFD-Net v1.2-LM)."""

    def __init__(
        self,
        vocab_size: int = 4096,
        d_inv: int = 384,
        h_state: int = 512,
        h_phi: int = 192,
        n_heads: int = 8,
        n_phi_heads: int = 6,
        n_modes: int = 32,
        chunk_size: int = 32,
        window: int = 64,
        mlp_x_dim: int = 2240,
        mlp_phi_dim: int = 512,
        default_steps: int = 6,
    ) -> None:
        super().__init__()
        assert window >= chunk_size, "Local window W must be >= chunk_size C for full intra-chunk coverage"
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
        self.use_phi = True

        # Constant invariant embedding Z
        self.emb = nn.Embedding(vocab_size, d_inv)
        self.norm_z = RMSNorm(d_inv)
        self.norm_x = RMSNorm(h_state)
        self.init_x = nn.Linear(d_inv, h_state)

        # Track 1: Chunk-wise Causal Dynamic Potential Field Phi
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

        # Track 2: Local Causal Sliding-Window Particle-Particle Force F_PP
        self.pp_attn = ParticleDirectAttn(
            qk_dim=h_state + d_inv,
            v_dim=h_state,
            hidden_dim=h_state,
            n_heads=n_heads,
            window=window,
            is_causal=True,
        )
        self.norm_pp = RMSNorm(h_state)

        # Step 3: Shared Gated-Damped SwiGLU State Evolution Operator
        h_in_dim = 3 * h_state + d_inv
        self.gate_x = nn.Linear(h_in_dim, h_state)
        self.mlp_x = SwiGLUKernel(h_in_dim, mlp_x_dim, h_state)

        # Step 5: Tied LM Readout
        self.readout_c = nn.Linear(h_state, d_inv, bias=False)
        self.readout_d = nn.Linear(d_inv, d_inv, bias=False)
        self.norm_y = RMSNorm(d_inv)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.gate_x.bias, -1.0)
        nn.init.constant_(self.gate_phi.bias, -1.0)

    def _readout(self, x: torch.Tensor, zn: torch.Tensor) -> torch.Tensor:
        y = self.norm_y(self.readout_c(x) + self.readout_d(zn))
        return F.linear(y, self.emb.weight)

    def forward(
        self,
        tokens: torch.Tensor,
        steps: Optional[int] = None,
        return_tail_k: int = 1,
        zero_phi: bool = False,
    ) -> Dict[str, object]:
        T = self.default_steps if steps is None else steps
        B, L_orig = tokens.shape
        C = self.chunk_size

        # Pad on the right to multiple of C (padded tokens never leak left!)
        rem = L_orig % C
        if rem != 0:
            pad = C - rem
            tokens_pad = F.pad(tokens, (0, pad), value=0)
        else:
            pad = 0
            tokens_pad = tokens
        L = tokens_pad.shape[1]
        K = L // C

        z = self.emb(tokens_pad)
        zn = self.norm_z(z)
        x = torch.tanh(self.init_x(zn))

        phi_init = torch.tanh(self.phi_base).expand(B, -1, -1)  # [B, M, h_phi]
        # Per-chunk causal field state Phi_c (strictly depends only on chunks < c)
        phi_by_chunk = phi_init.unsqueeze(1).expand(B, K, self.n_modes, self.h_phi).contiguous()

        tail_logits: List[torch.Tensor] = []
        prev_x = x

        for t in range(T):
            xn = self.norm_x(x)
            xz = torch.cat([xn, zn], dim=-1)  # [B, L, h_state + d_inv]

            # Step 1: Parallel chunk writes -> strictly causal prefix field recurrence
            xz_chunks = xz.view(B * K, C, -1)
            phi_flat = phi_by_chunk.view(B * K, self.n_modes, self.h_phi)
            u_chunks = self.cross_write(phi_flat, xz_chunks).view(B, K, self.n_modes, self.h_phi)

            phi_list = [phi_init]
            cur_phi = phi_init
            for c in range(K - 1):
                pc = torch.cat([self.norm_phi_s(cur_phi), self.norm_u_phi(u_chunks[:, c])], dim=-1)
                alpha_phi = torch.sigmoid(self.gate_phi(pc))
                cur_phi = (1.0 - alpha_phi) * cur_phi + alpha_phi * torch.tanh(self.mlp_phi(pc))
                phi_list.append(cur_phi)
            phi_by_chunk = torch.stack(phi_list, dim=1)  # [B, K, M, h_phi]

            # Step 2a: Particle-Field Read (chunk c reads Phi_c from chunks < c)
            if zero_phi:
                f_pf = torch.zeros_like(x)
            else:
                f_pf_flat = self.cross_read(xz_chunks, phi_by_chunk.view(B * K, self.n_modes, self.h_phi))
                f_pf = self.norm_pf(f_pf_flat.view(B, L, self.h_state))

            # Step 2b: Local Causal Sliding-Window Particle-Particle Force F_PP
            f_pp = self.norm_pp(self.pp_attn(xz, x))

            # Step 3: Shared Damped Nonlinear State Update with Constant Invariant Z
            h_in = torch.cat([xn, f_pf, f_pp, zn], dim=-1)
            alpha_x = torch.sigmoid(self.gate_x(h_in))
            prev_x = x
            x = (1.0 - alpha_x) * x + alpha_x * torch.tanh(self.mlp_x(h_in))

            if t >= T - return_tail_k:
                lg = self._readout(x, zn)
                if pad > 0:
                    lg = lg[:, :L_orig, :]
                tail_logits.append(lg)

        out: Dict[str, object] = {
            "logits": tail_logits[-1],
            "eq_loss": F.mse_loss(x, prev_x),
        }
        if return_tail_k > 1:
            out["tail_logits"] = tail_logits
        return out

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.emb.weight.numel()
        return total, total - emb

    def bytes_per_token(self, seq_len: int) -> int:
        del seq_len  # O(1) constant state memory regardless of context length!
        total, _ = self.count_parameters()
        state_elems = self.n_modes * self.h_phi + self.window * self.h_state
        return 2 * (total + state_elems)


@torch.no_grad()
def verify_strict_causality(model: nn.Module, seq_len: int = 96, steps: int = 6) -> float:
    """Strict unit test: perturbing token k MUST NOT change logits[:, :k] at all."""
    model.eval()
    device = next(model.parameters()).device
    torch.manual_seed(0)
    x1 = torch.randint(0, model.vocab_size, (2, seq_len), device=device)
    max_leak = 0.0
    for k in (1, 17, 32, 33, 63, 64, 95):
        if k >= seq_len:
            continue
        x2 = x1.clone()
        x2[:, k:] = (x2[:, k:] + 7) % model.vocab_size
        l1 = model(x1, steps=steps)["logits"]
        l2 = model(x2, steps=steps)["logits"]
        diff = float((l1[:, :k] - l2[:, :k]).abs().max().item())
        max_leak = max(max_leak, diff)
    assert max_leak == 0.0, f"CAUSALITY LEAKAGE DETECTED! max_diff={max_leak}"
    return max_leak


if __name__ == "__main__":
    base = BaselineLM(vocab_size=4096, d_model=384, n_layers=8, n_heads=6, d_ff=1024)
    pfd = CausalPFDLM(
        vocab_size=4096, d_inv=384, h_state=512, h_phi=192, n_heads=8, n_phi_heads=6,
        n_modes=32, chunk_size=32, window=64, mlp_x_dim=2176, mlp_phi_dim=512, default_steps=6,
    )
    pfd_small = CausalPFDLM(
        vocab_size=4096, d_inv=384, h_state=384, h_phi=128, n_heads=6, n_phi_heads=4,
        n_modes=32, chunk_size=32, window=64, mlp_x_dim=1024, mlp_phi_dim=256, default_steps=6,
    )
    for name, m in [("BaselineLM (8L)", base), ("CausalPFDLM (Equal)", pfd), ("CausalPFDLM (Compact)", pfd_small)]:
        tot, ne = m.count_parameters()
        leak = verify_strict_causality(m, seq_len=96, steps=6)
        print(
            f"{name:22s} | total={tot:,} | non_emb={ne:,} | leak={leak:.1e} | "
            f"B/tok@256={m.bytes_per_token(256)/1e6:.2f}MB | B/tok@4096={m.bytes_per_token(4096)/1e6:.2f}MB"
        )
