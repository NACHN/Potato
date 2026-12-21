"""Baseline Standard Transformer (Pre-RMSNorm + RoPE + SwiGLU).

Also exports reusable RMSNorm and RotaryEmbedding primitives shared with PFD-Net
so that architectural comparisons remain apples-to-apples.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(norm + self.eps) * self.weight


class RotaryEmbedding(nn.Module):
    """Dynamic RoPE supporting arbitrary sequence length extrapolation."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len = 0
        self._cos: Optional[torch.Tensor] = None
        self._sin: Optional[torch.Tensor] = None

    def get_cos_sin(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if (
            self._cos is None
            or seq_len > self._cached_len
            or self._cos.device != device
            or self._cos.dtype != dtype
        ):
            t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
            freqs = torch.outer(t, self.inv_freq.to(device))
            emb = torch.cat([freqs, freqs], dim=-1)  # [L, head_dim]
            self._cos = emb.cos().to(dtype)[None, None, :, :]  # [1, 1, L, head_dim]
            self._sin = emb.sin().to(dtype)[None, None, :, :]
            self._cached_len = seq_len
        return self._cos[:, :, :seq_len, :], self._sin[:, :, :seq_len, :]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat([-x[..., d:], x[..., :d]], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, L, D]; cos, sin: [1, 1, L, D]
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, is_causal: bool = True) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.is_causal = is_causal
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, d_ff: int, is_causal: bool = True) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads, is_causal=is_causal)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, d_ff)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class BaselineTransformer(nn.Module):
    """Standard Pre-RMSNorm + RoPE + SwiGLU Causal Transformer."""

    def __init__(
        self,
        vocab_size: int = 120,
        d_model: int = 128,
        n_layers: int = 6,
        n_heads: int = 4,
        d_ff: int = 384,
        fixed_features: Optional[torch.Tensor] = None,
        freeze_z_proj: bool = False,
        out_vocab_size: Optional[int] = None,
        is_causal: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.out_vocab_size = vocab_size if out_vocab_size is None else out_vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.is_causal = is_causal

        if fixed_features is not None:
            self.register_buffer("fixed_features", fixed_features.float())
            self.feat_proj = nn.Linear(fixed_features.shape[1], d_model, bias=False)
            self.emb = None
        else:
            self.register_buffer("fixed_features", None)
            self.feat_proj = None
            self.emb = nn.Embedding(vocab_size, d_model)

        self.rope = RotaryEmbedding(d_model // n_heads)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, is_causal=is_causal) for _ in range(n_layers)]
        )
        self.norm_out = RMSNorm(d_model)
        self.untie_readout = (fixed_features is not None) or (self.out_vocab_size != vocab_size)
        if self.untie_readout:
            self.out_emb = nn.Parameter(torch.randn(self.out_vocab_size, d_model) * 0.02)
        else:
            self.out_emb = None
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

        self._init_weights()
        if self.feat_proj is not None:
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

    def _encode_z(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.fixed_features is not None:
            return self.feat_proj(F.embedding(tokens, self.fixed_features))
        assert self.emb is not None
        return self.emb(tokens)

    def forward(
        self,
        tokens: torch.Tensor,
        steps: Optional[int] = None,
        return_diagnostics: bool = False,
    ) -> Dict[str, torch.Tensor]:
        del steps  # fixed-depth baseline ignores test-time step count
        B, L = tokens.shape
        z_in = self._encode_z(tokens)
        x = z_in
        cos, sin = self.rope.get_cos_sin(L, x.device, x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        h = self.norm_out(x)
        w = self.out_emb if self.out_emb is not None else self.emb.weight
        logits = F.linear(h, F.normalize(w, dim=-1)) * self.logit_scale
        out: Dict[str, torch.Tensor] = {"logits": logits}
        if return_diagnostics:
            out["x_final"] = h
            out["z_in"] = z_in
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
        """Theoretical minimum FP16 bytes read per generated token (Section 3.3)."""
        total, _ = self.count_parameters()
        kv_cache_elems = 2 * self.n_layers * seq_len * self.d_model
        return 2 * (total + kv_cache_elems)
