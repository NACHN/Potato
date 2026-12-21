"""Reviewer-Critical Strong Baselines (strictly causal, reusable across Stage 2 & Stage 3):

  1. SWATransformerLM: Llama-style Pre-RMSNorm + RoPE + SwiGLU Transformer with
     strictly causal Sliding-Window Attention (window=W, O(1) KV cache, NO Phi).
  2. GLALM: Pre-RMSNorm + Chunk-Parallel Gated Linear Attention / Mamba-2 SSD
     (data-dependent decay + causal short Conv1d + output SiLU gate + SwiGLU,
     exact O(1) recurrent matrix state S in R^{H x Dh x Dh}, zero overflow).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_tf import RMSNorm, RotaryEmbedding, SwiGLU, apply_rotary_pos_emb
from causal_pfd_net import verify_strict_causality


# ---------------------------------------------------------------------------
# 1. Sliding-Window Attention Transformer (SWA-TF, Mistral-style)
# ---------------------------------------------------------------------------

class SlidingWindowAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, window: int = 64) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.window = window
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self._mask_cache: Dict[Tuple[int, torch.device], torch.Tensor] = {}

    def _get_mask(self, L: int, device: torch.device) -> torch.Tensor:
        key = (L, device)
        mask = self._mask_cache.get(key)
        if mask is None:
            row = torch.arange(L, device=device)[:, None]
            col = torch.arange(L, device=device)[None, :]
            mask = (col <= row) & ((row - col) < self.window)
            self._mask_cache[key] = mask
        return mask

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        mask = self._get_mask(L, x.device)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.proj(out)


class SWABlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, d_ff: int, window: int = 64) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = SlidingWindowAttention(dim, n_heads, window=window)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, d_ff)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class SWATransformerLM(nn.Module):
    """Llama-style Sliding-Window Attention LM (O(W) constant KV cache, NO Phi)."""

    def __init__(
        self,
        vocab_size: int = 4096,
        d_model: int = 384,
        n_layers: int = 8,
        n_heads: int = 6,
        d_ff: int = 1024,
        window: int = 64,
        out_vocab_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.out_vocab_size = vocab_size if out_vocab_size is None else out_vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.window = window

        self.emb = nn.Embedding(vocab_size, d_model)
        self.rope = RotaryEmbedding(d_model // n_heads)
        self.blocks = nn.ModuleList(
            [SWABlock(d_model, n_heads, d_ff, window=window) for _ in range(n_layers)]
        )
        self.norm_out = RMSNorm(d_model)
        self.out_head = (
            nn.Linear(d_model, self.out_vocab_size, bias=False)
            if self.out_vocab_size != vocab_size
            else None
        )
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
        self, tokens: torch.Tensor, steps: Optional[int] = None, zero_phi: bool = False
    ) -> Dict[str, torch.Tensor]:
        del steps, zero_phi
        _, L = tokens.shape
        x = self.emb(tokens)
        cos, sin = self.rope.get_cos_sin(L, x.device, x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        h = self.norm_out(x)
        logits = self.out_head(h) if self.out_head is not None else F.linear(h, self.emb.weight)
        return {"logits": logits}

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.emb.weight.numel() + (self.out_head.weight.numel() if self.out_head is not None else 0)
        return total, total - emb

    def bytes_per_token(self, seq_len: int) -> int:
        del seq_len  # O(W) constant KV cache!
        total, _ = self.count_parameters()
        kv_elems = 2 * self.n_layers * self.window * self.d_model
        return 2 * (total + kv_elems)


# ---------------------------------------------------------------------------
# 2. Gated Linear Attention / Mamba-2 SSD LM (O(1) Recurrent Matrix State)
# ---------------------------------------------------------------------------

class GatedLinearAttention(nn.Module):
    """Exact chunk-parallel Gated Linear Attention (Simple-GLA / Mamba-2 SSD form).

    Recurrence per head h:
        S_t = alpha_{t,h} * S_{t-1} + k_{t,h} v_{t,h}^T   (S_t in R^{Dh x Dh})
        o_t = q_{t,h}^T S_t
    with causal short Conv1d (k=4) on Q/K/V, L2-normalized Q/K (stable state),
    and SiLU output gate. Strictly overflow-free in bfloat16 via non-positive
    intra-chunk log-decay differences (Gamma_i - Gamma_j <= 0).
    """

    def __init__(self, dim: int, n_heads: int, chunk_size: int = 32, conv_k: int = 4) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.chunk_size = chunk_size
        self.conv_k = conv_k

        self.w_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.w_gate = nn.Linear(dim, dim, bias=False)
        self.w_alpha = nn.Linear(dim, n_heads, bias=True)
        self.conv_qkv = nn.Conv1d(3 * dim, 3 * dim, kernel_size=conv_k, groups=3 * dim, bias=True)
        self.group_norm = RMSNorm(self.head_dim)
        self.w_o = nn.Linear(dim, dim, bias=False)

        # Initialize alpha bias positive (~sigmoid(2.5) = 0.924) for long memory retention
        nn.init.constant_(self.w_alpha.bias, 2.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L_orig, D = x.shape
        H, Dh, C = self.n_heads, self.head_dim, self.chunk_size

        # Strictly causal short Conv1d on QKV
        qkv = self.w_qkv(x).transpose(1, 2)  # [B, 3D, L]
        qkv = self.conv_qkv(F.pad(qkv, (self.conv_k - 1, 0))).transpose(1, 2)
        qkv = F.silu(qkv)
        q, k, v = qkv.chunk(3, dim=-1)
        out_gate = F.silu(self.w_gate(x))

        # Per-head data-dependent log-decay in (-5, 0)
        log_alpha = F.logsigmoid(self.w_alpha(x).float()).clamp(min=-5.0)  # [B, L, H]

        # Right-pad to multiple of chunk_size C (padding never leaks left)
        rem = L_orig % C
        pad = (C - rem) if rem != 0 else 0
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_alpha = F.pad(log_alpha, (0, 0, 0, pad))

        L = q.shape[1]
        K = L // C

        # Reshape into chunks: [B, H, K, C, Dh]
        q = F.normalize(q.view(B, K, C, H, Dh).permute(0, 3, 1, 2, 4).float(), dim=-1)
        k = F.normalize(k.view(B, K, C, H, Dh).permute(0, 3, 1, 2, 4).float(), dim=-1)
        v = v.view(B, K, C, H, Dh).permute(0, 3, 1, 2, 4).float()
        la = log_alpha.view(B, K, C, H).permute(0, 3, 1, 2)  # [B, H, K, C]

        # Cumulative log-decay inside each chunk: Gamma[i] <= 0
        gamma = torch.cumsum(la, dim=-1)  # [B, H, K, C]

        # 1. Exact parallel intra-chunk causal attention: A[i, j] = exp(gamma[i] - gamma[j]) for j <= i
        diff = gamma.unsqueeze(-1) - gamma.unsqueeze(-2)  # [B, H, K, C, C]
        causal = torch.tril(torch.ones((C, C), device=x.device, dtype=torch.bool))
        decay_mat = torch.exp(diff.clamp(max=0.0)) * causal  # strictly in [0, 1], zero overflow!
        qk = torch.matmul(q, k.transpose(-1, -2)) * decay_mat  # [B, H, K, C, C]
        o_intra = torch.matmul(qk, v)  # [B, H, K, C, Dh]

        # 2. Exact chunk-level state update KV_c = sum_j exp(gamma[C-1] - gamma[j]) k_j v_j^T
        end_decay = torch.exp((gamma[..., -1:] - gamma).clamp(max=0.0))  # [B, H, K, C]
        k_scaled = k * end_decay.unsqueeze(-1)
        kv_chunks = torch.matmul(k_scaled.transpose(-1, -2), v)  # [B, H, K, Dh, Dh]
        chunk_decay = torch.exp(gamma[..., -1]).unsqueeze(-1).unsqueeze(-1)  # [B, H, K, 1, 1]

        # Recurrent scan across K chunks (only K=8 steps for L=256!)
        S = torch.zeros((B, H, Dh, Dh), device=x.device, dtype=torch.float32)
        s_prev_list = []
        for c in range(K):
            s_prev_list.append(S)
            S = chunk_decay[:, :, c] * S + kv_chunks[:, :, c]
        s_prev = torch.stack(s_prev_list, dim=2)  # [B, H, K, Dh, Dh]

        # 3. Inter-chunk read: o_inter[c, i] = (q[c, i] * exp(gamma[c, i])) @ S_prev[c]
        q_scaled = q * torch.exp(gamma.clamp(max=0.0)).unsqueeze(-1)
        o_inter = torch.matmul(q_scaled, s_prev)  # [B, H, K, C, Dh]

        out = (o_intra + o_inter).to(x.dtype)
        out = self.group_norm(out)
        out = out.permute(0, 2, 3, 1, 4).contiguous().view(B, L, D)
        if pad > 0:
            out = out[:, :L_orig, :]
        return self.w_o(out * out_gate)


class GLABlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, d_ff: int, chunk_size: int = 32) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.gla = GatedLinearAttention(dim, n_heads, chunk_size=chunk_size)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.gla(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class GLALM(nn.Module):
    """8-Layer Gated Linear Attention LM (O(1) constant state memory, ICML 2024)."""

    def __init__(
        self,
        vocab_size: int = 4096,
        d_model: int = 384,
        n_layers: int = 8,
        n_heads: int = 6,
        d_ff: int = 896,
        chunk_size: int = 32,
        out_vocab_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.out_vocab_size = vocab_size if out_vocab_size is None else out_vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.head_dim = d_model // n_heads

        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [GLABlock(d_model, n_heads, d_ff, chunk_size=chunk_size) for _ in range(n_layers)]
        )
        self.norm_out = RMSNorm(d_model)
        self.out_head = (
            nn.Linear(d_model, self.out_vocab_size, bias=False)
            if self.out_vocab_size != vocab_size
            else None
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            nn.init.constant_(blk.gla.w_alpha.bias, 2.5)

    def forward(
        self, tokens: torch.Tensor, steps: Optional[int] = None, zero_phi: bool = False
    ) -> Dict[str, torch.Tensor]:
        del steps, zero_phi
        x = self.emb(tokens)
        for blk in self.blocks:
            x = blk(x)
        h = self.norm_out(x)
        logits = self.out_head(h) if self.out_head is not None else F.linear(h, self.emb.weight)
        return {"logits": logits}

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.emb.weight.numel() + (self.out_head.weight.numel() if self.out_head is not None else 0)
        return total, total - emb

    def bytes_per_token(self, seq_len: int) -> int:
        del seq_len  # O(1) constant matrix state per layer!
        total, _ = self.count_parameters()
        state_elems = self.n_layers * self.n_heads * self.head_dim * self.head_dim
        return 2 * (total + state_elems)


if __name__ == "__main__":
    swa = SWATransformerLM(vocab_size=4096, d_model=384, n_layers=8, n_heads=6, d_ff=1024, window=64)
    gla = GLALM(vocab_size=4096, d_model=384, n_layers=8, n_heads=6, d_ff=896, chunk_size=32)
    for name, m in [("SWA-TF 15M (W=64)", swa), ("GLA 15M (O(1) RNN)", gla)]:
        tot, ne = m.count_parameters()
        leak = verify_strict_causality(m, seq_len=96, steps=1)
        print(f"{name:22s} | total={tot:,} | non_emb={ne:,} | leak={leak:.1e} | B/tok@4k={m.bytes_per_token(4096)/1e6:.2f}MB")
