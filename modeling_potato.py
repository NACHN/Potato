"""Potato: Particle-Field Dual-Track Language Model (Standalone Single-File Implementation).

Paper: "On the Interaction of Tokens in a Dynamic Field"
License: MIT + NO CLAUDE License (MITNC-1.0) / LicenseRef-MITNC-1.0

This standalone module provides:
  1. `PotatoConfig`: configuration dataclass for PotatoLM (PFD-Net v2.0).
  2. `PotatoLM`: strictly causal (zero-leakage), O(1)-decode-memory language model combining
     - Constant Background Invariant Z (anchoring potential landscape),
     - Track 1: Chunk-parallel Gated Delta-Rule Live-Weight Operator Potential Field Phi_W,
     - Track 2: Translation-invariant local causal sliding-window direct force F_PP,
     - Shared damped SwiGLU dynamical integrator (supports both Step-AdaLN and autonomous modes).
  3. `IncrementalPotatoDecoder`: exact O(1)-memory single-token streaming decoder
     (max_abs_diff ~ 2.4e-7 vs. full-sequence forward).

100% state_dict compatible with checkpoints produced by `causal_pfd_v2.CausalPFDLMv2`!
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PotatoConfig:
    vocab_size: int = 16384
    d_inv: int = 512
    h_state: int = 640
    n_heads: int = 10
    n_field_heads: int = 8
    field_key_dim: int = 64
    field_val_dim: int = 64
    chunk_size: int = 32
    window: int = 64
    mlp_x_dim: int = 10240
    step_dim: int = 64
    default_steps: int = 4
    grad_checkpoint: bool = False
    autonomous: bool = False

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PotatoConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def get_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos()[None, None, :, :].to(dtype), emb.sin()[None, None, :, :].to(dtype)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class SwiGLUKernel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(in_dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(in_dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class SinusoidalStepEmbed(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        half = dim // 2
        freqs = torch.exp(-math.log(100.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1))
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        angles = float(t) * self.freqs.to(device)
        return torch.cat([angles.sin(), angles.cos()], dim=-1).to(dtype)


class ParticleDirectAttn(nn.Module):
    """Track 2: Translation-invariant local causal sliding-window direct force F_PP."""

    def __init__(self, qk_dim: int, v_dim: int, hidden_dim: int, n_heads: int, window: int) -> None:
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.window = window
        self.norm_qk = RMSNorm(qk_dim)
        self.norm_v = RMSNorm(v_dim)
        self.w_q = nn.Linear(qk_dim, hidden_dim, bias=False)
        self.w_k = nn.Linear(qk_dim, hidden_dim, bias=False)
        self.w_v = nn.Linear(v_dim, hidden_dim, bias=False)
        self.w_o = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.rope = RotaryEmbedding(self.head_dim)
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

    def forward(self, xz: torch.Tensor, x_val: torch.Tensor) -> torch.Tensor:
        B, L, _ = xz.shape
        qkn = self.norm_qk(xz)
        vn = self.norm_v(x_val)
        q = self.w_q(qkn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(qkn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(vn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rope.get_cos_sin(L, xz.device, xz.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=self._get_mask(L, xz.device))
        return self.w_o(out.transpose(1, 2).contiguous().view(B, L, -1))


class GatedDeltaOperatorField(nn.Module):
    """Track 1: Chunk-wise Causal Gated Delta-Rule Live-Weight Operator Potential Field Phi_W."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_heads: int = 8,
        key_dim: int = 64,
        val_dim: int = 64,
        chunk_size: int = 32,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.chunk_size = chunk_size

        self.norm_in = RMSNorm(in_dim)
        self.w_q = nn.Linear(in_dim, n_heads * key_dim, bias=False)
        self.w_k = nn.Linear(in_dim, n_heads * key_dim, bias=False)
        self.w_v = nn.Linear(in_dim, n_heads * val_dim, bias=False)
        self.w_beta = nn.Linear(in_dim, n_heads, bias=True)
        self.w_alpha = nn.Linear(in_dim, n_heads, bias=True)
        self.phi_base = nn.Parameter(torch.zeros(1, n_heads, key_dim, val_dim))
        self.head_norm = RMSNorm(val_dim)
        self.w_o = nn.Linear(n_heads * val_dim, out_dim, bias=False)

        nn.init.constant_(self.w_alpha.bias, 3.0)
        nn.init.constant_(self.w_beta.bias, -1.0)

    def forward(self, xz: torch.Tensor, zero_phi: bool = False) -> torch.Tensor:
        B, L, _ = xz.shape
        C = self.chunk_size
        assert L % C == 0, f"Sequence length {L} must be divisible by chunk_size {C}"
        K = L // C
        H, Dk, Dv = self.n_heads, self.key_dim, self.val_dim

        if zero_phi:
            return torch.zeros((B, L, self.w_o.out_features), device=xz.device, dtype=xz.dtype)

        h = self.norm_in(xz)
        q = F.normalize(self.w_q(h).view(B, K, C, H, Dk).permute(0, 3, 1, 2, 4).float(), dim=-1)
        k = F.normalize(self.w_k(h).view(B, K, C, H, Dk).permute(0, 3, 1, 2, 4).float(), dim=-1)
        v = self.w_v(h).view(B, K, C, H, Dv).permute(0, 3, 1, 2, 4).float()
        beta = torch.sigmoid(self.w_beta(h).float()).view(B, K, C, H).permute(0, 3, 1, 2).unsqueeze(-1)
        alpha = torch.sigmoid(self.w_alpha(h).float()).view(B, K, C, H).permute(0, 3, 1, 2).mean(dim=-1)
        beta_norm = beta / (1.0 + beta.sum(dim=-2, keepdim=True) / max(1.0, float(Dk) * 0.25))

        phi = self.phi_base.float().expand(B, -1, -1, -1)
        reads: List[torch.Tensor] = []
        for c in range(K):
            q_c = q[:, :, c]
            k_c = k[:, :, c]
            v_c = v[:, :, c]
            b_c = beta_norm[:, :, c]
            a_c = alpha[:, :, c].unsqueeze(-1).unsqueeze(-1)

            reads.append(torch.matmul(q_c, phi))
            phi_dec = a_c * phi
            pred_v = torch.matmul(k_c, phi_dec)
            phi = phi_dec + torch.matmul((b_c * k_c).transpose(-1, -2), v_c - pred_v)

        out = self.head_norm(torch.stack(reads, dim=2).to(xz.dtype))
        out = out.permute(0, 2, 3, 1, 4).contiguous().view(B, L, H * Dv)
        return self.w_o(out)


class PotatoLM(nn.Module):
    """Potato Language Model (Particle-Field Dual-Track Network v2.0)."""

    def __init__(self, config: PotatoConfig) -> None:
        super().__init__()
        assert config.window >= config.chunk_size
        self.config = config
        self.vocab_size = config.vocab_size
        self.d_inv = config.d_inv
        self.h_state = config.h_state
        self.n_heads = config.n_heads
        self.n_field_heads = config.n_field_heads
        self.field_key_dim = config.field_key_dim
        self.field_val_dim = config.field_val_dim
        self.chunk_size = config.chunk_size
        self.window = config.window
        self.default_steps = config.default_steps
        self.grad_checkpoint = config.grad_checkpoint
        self.autonomous = config.autonomous

        self.emb = nn.Embedding(config.vocab_size, config.d_inv)
        self.norm_z = RMSNorm(config.d_inv)
        self.init_x = nn.Linear(config.d_inv, config.h_state, bias=False)
        self.z_force = nn.Linear(config.d_inv, config.h_state, bias=False)

        if not config.autonomous:
            self.step_emb = SinusoidalStepEmbed(config.step_dim)
            self.step_mlp = nn.Sequential(
                nn.Linear(config.step_dim, 128),
                nn.SiLU(),
                nn.Linear(128, 5 * config.h_state),
            )
        else:
            self.step_emb = None
            self.step_mlp = None

        self.op_field = GatedDeltaOperatorField(
            in_dim=config.h_state + config.d_inv,
            out_dim=config.h_state,
            n_heads=config.n_field_heads,
            key_dim=config.field_key_dim,
            val_dim=config.field_val_dim,
            chunk_size=config.chunk_size,
        )
        self.pp_attn = ParticleDirectAttn(
            qk_dim=config.h_state + config.d_inv,
            v_dim=config.h_state,
            hidden_dim=config.h_state,
            n_heads=config.n_heads,
            window=config.window,
        )

        self.norm_x = RMSNorm(config.h_state)
        self.norm_mid = RMSNorm(config.h_state)
        self.gate_decay = nn.Linear(config.h_state + config.d_inv, config.h_state)
        self.mlp_x = SwiGLUKernel(config.h_state, config.mlp_x_dim, config.h_state)

        self.readout_c = nn.Linear(config.h_state, config.d_inv, bias=False)
        self.readout_d = nn.Linear(config.d_inv, config.d_inv, bias=False)
        self.norm_y = RMSNorm(config.d_inv)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if self.step_mlp is not None:
            nn.init.zeros_(self.step_mlp[-1].weight)
            nn.init.zeros_(self.step_mlp[-1].bias)
        nn.init.constant_(self.op_field.w_alpha.bias, 3.0)
        nn.init.constant_(self.op_field.w_beta.bias, -1.0)
        nn.init.constant_(self.gate_decay.bias, -2.5)

    def _readout(self, x: torch.Tensor, zn: torch.Tensor) -> torch.Tensor:
        y = self.norm_y(self.readout_c(x) + self.readout_d(zn))
        return F.linear(y, self.emb.weight)

    def _evo_step(
        self, x: torch.Tensor, zn: torch.Tensor, z_drive: torch.Tensor, t: int, zero_phi: bool
    ) -> torch.Tensor:
        xn = self.norm_x(x)
        xz = torch.cat([xn, zn], dim=-1)
        f_pf = self.op_field(xz, zero_phi=zero_phi)
        f_pp = self.pp_attn(xz, x)

        if self.autonomous:
            x_mid = x + f_pf + f_pp + 0.25 * z_drive
            h_mod = self.norm_mid(x_mid)
        else:
            assert self.step_emb is not None and self.step_mlp is not None
            mods = self.step_mlp(self.step_emb(t, x.device, x.dtype)).view(5, 1, 1, self.h_state)
            gamma_mid, beta_mid, dg_pf, dg_pp, dg_z = mods.unbind(dim=0)
            x_mid = x + (1.0 + dg_pf) * f_pf + (1.0 + dg_pp) * f_pp + (0.25 + dg_z) * z_drive
            h_mod = self.norm_mid(x_mid) * (1.0 + gamma_mid) + beta_mid

        decay = torch.sigmoid(self.gate_decay(torch.cat([h_mod, zn], dim=-1)))
        return (1.0 - decay) * x_mid + self.mlp_x(h_mod)

    def forward(
        self,
        tokens: torch.Tensor,
        steps: Optional[int] = None,
        return_tail_k: int = 1,
        zero_phi: bool = False,
    ) -> Dict[str, object]:
        T = self.default_steps if steps is None else steps
        _, L_orig = tokens.shape
        C = self.chunk_size
        pad = (C - (L_orig % C)) % C
        tokens_pad = F.pad(tokens, (0, pad), value=0) if pad > 0 else tokens

        zn = self.norm_z(self.emb(tokens_pad))
        z_drive = self.z_force(zn)
        x = self.init_x(zn)

        tail_logits: List[torch.Tensor] = []
        prev_x = x
        for t in range(T):
            prev_x = x
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(
                    self._evo_step, x, zn, z_drive, t, zero_phi, use_reentrant=False
                )
            else:
                x = self._evo_step(x, zn, z_drive, t, zero_phi)
            if t >= T - return_tail_k:
                tail_logits.append(self._readout(x[:, :L_orig, :], zn[:, :L_orig, :]))

        eq_loss = (x[:, :L_orig, :] - prev_x[:, :L_orig, :]).pow(2).mean()
        return {"logits": tail_logits[-1], "tail_logits": tail_logits, "eq_loss": eq_loss}

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        return total, total - self.emb.weight.numel()

    @classmethod
    def from_pretrained(
        cls, model_dir: str | Path, ckpt_name: str = "chat_final.pt", device: str = "cuda", dtype: torch.dtype = torch.bfloat16
    ) -> "PotatoLM":
        d = Path(model_dir)
        cfg = PotatoConfig.load(d / "config.json")
        model = cls(cfg).to(device=device, dtype=dtype).eval()
        sd = torch.load(d / ckpt_name, map_location=device, weights_only=True)
        model.load_state_dict(sd)
        return model


class IncrementalPotatoDecoder:
    """Exact O(1)-memory single-token incremental streaming decoder for PotatoLM."""

    def __init__(
        self,
        model: PotatoLM,
        steps: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        max_rope_len: int = 32768,
    ) -> None:
        self.model = model
        self.T = model.default_steps if steps is None else steps
        self.W = model.window
        self.C = model.chunk_size
        self.H = model.n_heads
        self.Dh = model.h_state // model.n_heads
        self.Hf = model.n_field_heads
        self.Dk = model.field_key_dim
        self.Dv = model.field_val_dim
        self.device = device if device is not None else next(model.parameters()).device
        self.dtype = dtype if dtype is not None else next(model.parameters()).dtype

        self.cos, self.sin = model.pp_attn.rope.get_cos_sin(max_rope_len, self.device, self.dtype)
        if not model.autonomous and model.step_emb is not None and model.step_mlp is not None:
            self.step_mods = torch.stack(
                [model.step_mlp(model.step_emb(t, self.device, self.dtype)).view(5, 1, 1, model.h_state) for t in range(self.T)],
                dim=0,
            )
        else:
            self.step_mods = None
        self.reset()

    def reset(self) -> None:
        self.pp_k_win = torch.zeros((self.T, 1, self.H, self.W, self.Dh), device=self.device, dtype=self.dtype)
        self.pp_v_win = torch.zeros((self.T, 1, self.H, self.W, self.Dh), device=self.device, dtype=self.dtype)
        base = self.model.op_field.phi_base.float().to(self.device)
        self.phi_w = torch.stack([base.clone() for _ in range(self.T)], dim=0)
        self.chunk_xz = torch.zeros((self.T, 1, self.C, self.model.h_state + self.model.d_inv), device=self.device, dtype=self.dtype)
        self.pos = 0

    @torch.no_grad()
    def step(self, token_id: int) -> torch.Tensor:
        m, p = self.model, self.pos
        in_chunk, win_slot, valid_w = p % self.C, p % self.W, min(p + 1, self.W)
        zn = m.norm_z(m.emb(torch.tensor([[token_id]], dtype=torch.long, device=self.device)))
        z_drive, x = m.z_force(zn), m.init_x(zn)
        cos_p, sin_p = self.cos[:, :, p : p + 1, :], self.sin[:, :, p : p + 1, :]
        op, pp = m.op_field, m.pp_attn

        for t in range(self.T):
            xn = m.norm_x(x)
            xz = torch.cat([xn, zn], dim=-1)
            self.chunk_xz[t, :, in_chunk : in_chunk + 1, :] = xz

            h_op = op.norm_in(xz)
            q_op = F.normalize(op.w_q(h_op).view(1, 1, self.Hf, self.Dk).permute(0, 2, 1, 3).float(), dim=-1)
            read_op = op.head_norm(torch.matmul(q_op, self.phi_w[t]).to(self.dtype))
            f_pf = op.w_o(read_op.permute(0, 2, 1, 3).contiguous().view(1, 1, self.Hf * self.Dv))

            qkn, vn = pp.norm_qk(xz), pp.norm_v(x)
            q_pp = pp.w_q(qkn).view(1, 1, self.H, self.Dh).transpose(1, 2)
            k_pp = pp.w_k(qkn).view(1, 1, self.H, self.Dh).transpose(1, 2)
            v_pp = pp.w_v(vn).view(1, 1, self.H, self.Dh).transpose(1, 2)
            q_pp, k_pp = apply_rotary_pos_emb(q_pp, k_pp, cos_p, sin_p)
            self.pp_k_win[t, :, :, win_slot : win_slot + 1, :] = k_pp
            self.pp_v_win[t, :, :, win_slot : win_slot + 1, :] = v_pp
            f_pp = F.scaled_dot_product_attention(q_pp, self.pp_k_win[t, :, :, :valid_w, :], self.pp_v_win[t, :, :, :valid_w, :], is_causal=False)
            f_pp = pp.w_o(f_pp.transpose(1, 2).contiguous().view(1, 1, -1))

            if self.step_mods is None:
                x_mid = x + f_pf + f_pp + 0.25 * z_drive
                h_mod = m.norm_mid(x_mid)
            else:
                gamma_mid, beta_mid, dg_pf, dg_pp, dg_z = self.step_mods[t].unbind(dim=0)
                x_mid = x + (1.0 + dg_pf) * f_pf + (1.0 + dg_pp) * f_pp + (0.25 + dg_z) * z_drive
                h_mod = m.norm_mid(x_mid) * (1.0 + gamma_mid) + beta_mid

            decay = torch.sigmoid(m.gate_decay(torch.cat([h_mod, zn], dim=-1)))
            x = (1.0 - decay) * x_mid + m.mlp_x(h_mod)

            if in_chunk == self.C - 1:
                h_c = op.norm_in(self.chunk_xz[t])
                k_c = F.normalize(op.w_k(h_c).view(1, self.C, self.Hf, self.Dk).permute(0, 2, 1, 3).float(), dim=-1)
                v_c = op.w_v(h_c).view(1, self.C, self.Hf, self.Dv).permute(0, 2, 1, 3).float()
                b_c = torch.sigmoid(op.w_beta(h_c).float()).view(1, self.C, self.Hf).permute(0, 2, 1).unsqueeze(-1)
                a_c = torch.sigmoid(op.w_alpha(h_c).float()).view(1, self.C, self.Hf).permute(0, 2, 1).mean(dim=-1, keepdim=True).unsqueeze(-1)
                b_norm = b_c / (1.0 + b_c.sum(dim=-2, keepdim=True) / max(1.0, float(self.Dk) * 0.25))
                phi_dec = a_c * self.phi_w[t]
                self.phi_w[t] = phi_dec + torch.matmul((b_norm * k_c).transpose(-1, -2), v_c - torch.matmul(k_c, phi_dec))

        self.pos += 1
        return m._readout(x, zn)[0, 0, :].float()
