"""Real GPU Incremental-Cache Decode Benchmark: KV-Cache Transformer vs. O(1)-State PFD-Net v1.3.

Implements exact incremental single-token decoding for:
  1. BaselineLM (8L Llama Transformer) with pre-allocated static KV-cache [O(N) memory/read]
  2. CausalPFDLMv13 (15.7M Equal & 5.2M Compact) with O(1) rolling local window W + chunked Phi cache

First verifies exact numerical equivalence between incremental single-token decoding
and full-sequence forward() (max error < 1e-3 in float32), then benchmarks real RTX 4060
TPOT (ms/token), throughput (tokens/sec), and peak VRAM across context lengths:
  N in {256, 1024, 2048, 4096, 8192, 16384}
for both single-stream (B=1) and batched serving (B=32).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_tf import apply_rotary_pos_emb, rotate_half
from causal_pfd_net import BaselineLM
from causal_pfd_v13 import CausalPFDLMv13


class IncrementalBaselineDecoder:
    """Exact static KV-cache incremental decoder for BaselineLM."""

    def __init__(self, model: BaselineLM, batch_size: int, max_len: int, device: torch.device, dtype: torch.dtype) -> None:
        self.model = model
        self.B = batch_size
        self.max_len = max_len
        self.device = device
        self.dtype = dtype
        self.n_layers = model.n_layers
        self.n_heads = model.n_heads
        self.head_dim = model.d_model // model.n_heads

        # Pre-allocate contiguous KV cache: [n_layers, B, H, max_len, Dh]
        self.k_cache = torch.zeros((self.n_layers, batch_size, self.n_heads, max_len, self.head_dim), device=device, dtype=dtype)
        self.v_cache = torch.zeros((self.n_layers, batch_size, self.n_heads, max_len, self.head_dim), device=device, dtype=dtype)
        self.cos, self.sin = model.rope.get_cos_sin(max_len, device, dtype)
        self.pos = 0

    @torch.no_grad()
    def step(self, token: torch.Tensor) -> torch.Tensor:
        """Decode one token [B, 1] at position self.pos, returning logits [B, 1, V]."""
        p = self.pos
        x = self.model.emb(token)  # [B, 1, D]
        cos_p = self.cos[:, :, p : p + 1, :]
        sin_p = self.sin[:, :, p : p + 1, :]

        for l_idx, blk in enumerate(self.model.blocks):
            h = blk.norm1(x)
            qkv = blk.attn.qkv(h).view(self.B, 1, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)  # [B, H, 1, Dh]
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos_p, sin_p)
            self.k_cache[l_idx, :, :, p : p + 1, :] = k
            self.v_cache[l_idx, :, :, p : p + 1, :] = v
            k_full = self.k_cache[l_idx, :, :, : p + 1, :]
            v_full = self.v_cache[l_idx, :, :, : p + 1, :]
            attn_out = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=False)
            attn_out = attn_out.transpose(1, 2).contiguous().view(self.B, 1, -1)
            x = x + blk.attn.proj(attn_out)
            x = x + blk.ffn(blk.norm2(x))

        self.pos += 1
        h_out = self.model.norm_out(x)
        return F.linear(h_out, self.model.emb.weight)


class IncrementalPFDv13Decoder:
    """Exact O(1)-memory incremental decoder for CausalPFDLMv13.

    Maintains ONLY fixed-size state buffers regardless of context length N:
      - Rolling local window buffer for F_PP: K/V of last W tokens per step t [T, B, H, W, Dh]
      - Chunk-wise potential field state Phi: [T, B, M, h_phi] (updated every C=32 tokens!)
      - Current chunk accumulation buffer: [T, B, C, h_state + d_inv] (size C=32, constant!)
    Total state memory is STRICTLY O(1) in sequence length N!
    """

    def __init__(
        self,
        model: CausalPFDLMv13,
        batch_size: int,
        steps: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.model = model
        self.B = batch_size
        self.T = steps
        self.W = model.window
        self.C = model.chunk_size
        self.M = model.n_modes
        self.H = model.n_heads
        self.Dh = model.h_state // model.n_heads
        self.device = device
        self.dtype = dtype

        # Constant-size rolling local window cache for F_PP (O(W), never grows with N!)
        self.pp_k_win = torch.zeros((steps, batch_size, self.H, self.W, self.Dh), device=device, dtype=dtype)
        self.pp_v_win = torch.zeros((steps, batch_size, self.H, self.W, self.Dh), device=device, dtype=dtype)

        # Constant-size modal field state Phi_c^(t) used while decoding current chunk c
        phi_init = model.phi_base.to(dtype=dtype).expand(batch_size, -1, -1).contiguous()
        self.phi_cur = torch.stack([phi_init.clone() for _ in range(steps)], dim=0)  # [T, B, M, h_phi]
        # Pre-projected K, V of phi_cur for fast CrossAttn_read inside the chunk!
        self.phi_read_k = torch.zeros((steps, batch_size, self.H, self.M, self.Dh), device=device, dtype=dtype)
        self.phi_read_v = torch.zeros((steps, batch_size, self.H, self.M, self.Dh), device=device, dtype=dtype)
        self._refresh_phi_read_kv()

        # Constant-size chunk accumulator for XZ (only C=32 slots!)
        self.chunk_xz = torch.zeros((steps, batch_size, self.C, model.h_state + model.d_inv), device=device, dtype=dtype)

        # Precompute step modulation vectors [T, 5, 1, 1, h_state]
        mods = []
        for t in range(steps):
            se = model.step_emb(t, device, dtype)
            mods.append(model.step_mlp(se).view(5, 1, 1, model.h_state))
        self.step_mods = torch.stack(mods, dim=0)

        self.cos, self.sin = model.pp_attn.rope.get_cos_sin(max_len, device, dtype)
        self.pos = 0

    def _refresh_phi_read_kv(self) -> None:
        cr = self.model.cross_read
        for t in range(self.T):
            kvn = cr.norm_kv(self.phi_cur[t])  # [B, M, h_phi]
            self.phi_read_k[t] = cr.w_k(kvn).view(self.B, self.M, self.H, self.Dh).transpose(1, 2)
            self.phi_read_v[t] = cr.w_v(kvn).view(self.B, self.M, self.H, self.Dh).transpose(1, 2)

    @torch.no_grad()
    def step(self, token: torch.Tensor) -> torch.Tensor:
        """Decode one token [B, 1] at position self.pos in O(W + M) constant time & memory."""
        m = self.model
        p = self.pos
        in_chunk = p % self.C
        win_slot = p % self.W
        valid_w = min(p + 1, self.W)

        z = m.emb(token)  # [B, 1, d_inv]
        zn = m.norm_z(z)
        z_drive = m.z_force(zn)
        x = m.init_x(zn)

        cos_p = self.cos[:, :, p : p + 1, :]
        sin_p = self.sin[:, :, p : p + 1, :]
        cr = m.cross_read
        pp = m.pp_attn

        for t in range(self.T):
            gamma_mid, beta_mid, dg_pf, dg_pp, dg_z = self.step_mods[t].unbind(dim=0)
            g_pf = 1.0 + dg_pf
            g_pp = 1.0 + dg_pp
            g_z = 0.25 + dg_z

            xn = m.norm_x(x)
            xz = torch.cat([xn, zn], dim=-1)  # [B, 1, h + d]
            self.chunk_xz[t, :, in_chunk : in_chunk + 1, :] = xz

            # Track 1: O(M) CrossAttn read from pre-projected chunk field Phi_c^(t)
            qn = cr.norm_q(xz)
            q_pf = cr.w_q(qn).view(self.B, 1, self.H, self.Dh).transpose(1, 2)
            f_pf = F.scaled_dot_product_attention(q_pf, self.phi_read_k[t], self.phi_read_v[t])
            f_pf = cr.w_o(f_pf.transpose(1, 2).contiguous().view(self.B, 1, -1))

            # Track 2: O(W) Local sliding-window attention F_PP with RoPE
            qkn = pp.norm_qk(xz)
            vn = pp.norm_v(x)
            q_pp = pp.w_q(qkn).view(self.B, 1, self.H, self.Dh).transpose(1, 2)
            k_pp = pp.w_k(qkn).view(self.B, 1, self.H, self.Dh).transpose(1, 2)
            v_pp = pp.w_v(vn).view(self.B, 1, self.H, self.Dh).transpose(1, 2)
            q_pp, k_pp = apply_rotary_pos_emb(q_pp, k_pp, cos_p, sin_p)
            self.pp_k_win[t, :, :, win_slot : win_slot + 1, :] = k_pp
            self.pp_v_win[t, :, :, win_slot : win_slot + 1, :] = v_pp
            k_win = self.pp_k_win[t, :, :, :valid_w, :]
            v_win = self.pp_v_win[t, :, :, :valid_w, :]
            f_pp = F.scaled_dot_product_attention(q_pp, k_win, v_win, is_causal=False)
            f_pp = pp.w_o(f_pp.transpose(1, 2).contiguous().view(self.B, 1, -1))

            # Step 3: Force superposition + Step-AdaLN + Damped SwiGLU
            x_mid = x + g_pf * f_pf + g_pp * f_pp + g_z * z_drive
            h_mod = m.norm_mid(x_mid) * (1.0 + gamma_mid) + beta_mid
            decay = torch.sigmoid(m.gate_decay(torch.cat([h_mod, zn], dim=-1)))
            x = (1.0 - decay) * x_mid + m.mlp_x(h_mod)

        # Amortized chunk boundary update: every C=32 tokens, update Phi_c -> Phi_{c+1}
        if in_chunk == self.C - 1:
            new_phi = torch.empty_like(self.phi_cur)
            for t in range(self.T):
                # In CausalPFDLMv13.forward(), step t writes chunk c using phi_by_chunk from step t-1
                # (for t=0, phi_init; for t>0, phi_{t-1} of chunk c = self.phi_cur[t-1]).
                q_phi = m.phi_base.to(self.dtype).expand(self.B, -1, -1) if t == 0 else self.phi_cur[t - 1]
                u_c = m.cross_write(q_phi, self.chunk_xz[t])
                pc = torch.cat([m.norm_phi_s(self.phi_cur[t]), m.norm_u_phi(u_c)], dim=-1)
                alpha_phi = torch.sigmoid(m.gate_phi(pc))
                cand_phi = m.norm_phi_cand(m.mlp_phi(pc))
                new_phi[t] = (1.0 - alpha_phi) * self.phi_cur[t] + alpha_phi * cand_phi
            self.phi_cur = new_phi
            self._refresh_phi_read_kv()

        self.pos += 1
        return m._readout(x, zn)


def verify_incremental_equivalence(device: torch.device) -> None:
    """Verify exact numerical match between full forward() and incremental step-by-step decode."""
    torch.manual_seed(0)
    L = 70  # crosses 2 chunk boundaries (32, 64) and local window wrap (64)
    tokens = torch.randint(0, 4096, (2, L), device=device)

    # 1. BaselineLM
    base = BaselineLM(vocab_size=4096, d_model=384, n_layers=8, n_heads=6, d_ff=1024).to(device).eval()
    with torch.no_grad():
        full_lg = base(tokens)["logits"]
        dec = IncrementalBaselineDecoder(base, batch_size=2, max_len=L, device=device, dtype=torch.float32)
        inc_lg = torch.cat([dec.step(tokens[:, i : i + 1]) for i in range(L)], dim=1)
    err_b = float((full_lg - inc_lg).abs().max().item())
    print(f"[Equivalence] BaselineLM full vs incremental max_abs_diff = {err_b:.2e}", flush=True)
    assert err_b < 1e-4, f"Baseline incremental mismatch: {err_b}"

    # 2. CausalPFDLMv13
    pfd = CausalPFDLMv13(
        vocab_size=4096, d_inv=384, h_state=256, h_phi=128, n_heads=4, n_phi_heads=4,
        n_modes=48, chunk_size=32, window=64, mlp_x_dim=2112, mlp_phi_dim=320, default_steps=4,
    ).to(device).eval()
    with torch.no_grad():
        full_lg = pfd(tokens, steps=4)["logits"]
        dec = IncrementalPFDv13Decoder(pfd, batch_size=2, steps=4, max_len=L, device=device, dtype=torch.float32)
        inc_lg = torch.cat([dec.step(tokens[:, i : i + 1]) for i in range(L)], dim=1)
    err_p = float((full_lg - inc_lg).abs().max().item())
    print(f"[Equivalence] CausalPFDLMv13 full vs incremental max_abs_diff = {err_p:.2e}", flush=True)
    assert err_p < 1e-4, f"PFD v1.3 incremental mismatch: {err_p}"


def benchmark_model_decode(
    kind: str,
    model: nn.Module,
    batch_size: int,
    ctx_lens: List[int],
    device: torch.device,
    steps: int = 4,
    n_measure: int = 64,
) -> Dict[str, dict]:
    """Measure real GPU TPOT (ms/token), throughput (tok/s), and peak VRAM at each context length."""
    dtype = torch.bfloat16
    model = model.to(device=device, dtype=dtype).eval()
    results: Dict[str, dict] = {}
    tok_dummy = torch.randint(0, 4096, (batch_size, 1), device=device)

    for N in ctx_lens:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            max_len = N + n_measure + 16
            if kind == "baseline":
                dec = IncrementalBaselineDecoder(model, batch_size=batch_size, max_len=max_len, device=device, dtype=dtype)
                # Fast-forward cache position to N (simulating already-prefilled N-token KV cache!)
                dec.pos = N
            else:
                dec = IncrementalPFDv13Decoder(model, batch_size=batch_size, steps=steps, max_len=max_len, device=device, dtype=dtype)
                dec.pos = N

            # Warmup 8 steps
            for _ in range(8):
                dec.step(tok_dummy)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(n_measure):
                dec.step(tok_dummy)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            tpot_ms = (elapsed / n_measure) * 1000.0
            tok_per_sec = (batch_size * n_measure) / elapsed
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            results[str(N)] = {
                "tpot_ms": tpot_ms,
                "tok_per_sec": tok_per_sec,
                "peak_vram_mb": peak_mb,
                "oom": False,
            }
            del dec
        except torch.OutOfMemoryError:
            results[str(N)] = {"tpot_ms": None, "tok_per_sec": 0.0, "peak_vram_mb": None, "oom": True}
            torch.cuda.empty_cache()

    del model
    torch.cuda.empty_cache()
    return results


def main() -> None:
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    verify_incremental_equivalence(device)

    ctx_lens = [256, 1024, 2048, 4096, 8192, 16384]
    configs = [
        ("baseline_15m", "baseline", 0, lambda: BaselineLM(vocab_size=4096, d_model=384, n_layers=8, n_heads=6, d_ff=1024)),
        ("pfd_v13_compact_T3", "pfd", 3, lambda: CausalPFDLMv13(vocab_size=4096, d_inv=384, h_state=256, h_phi=128, n_heads=4, n_phi_heads=4, n_modes=48, chunk_size=32, window=64, mlp_x_dim=2112, mlp_phi_dim=320, default_steps=3)),
        ("pfd_v13_equal_T4", "pfd", 4, lambda: CausalPFDLMv13(vocab_size=4096, d_inv=384, h_state=512, h_phi=256, n_heads=8, n_phi_heads=8, n_modes=48, chunk_size=32, window=64, mlp_x_dim=5504, mlp_phi_dim=768, default_steps=4)),
        ("pfd_v13_equal_T6", "pfd", 6, lambda: CausalPFDLMv13(vocab_size=4096, d_inv=384, h_state=512, h_phi=256, n_heads=8, n_phi_heads=8, n_modes=48, chunk_size=32, window=64, mlp_x_dim=5504, mlp_phi_dim=768, default_steps=6)),
    ]

    all_bench = {}
    for batch_size in (1, 32, 64):
        print(f"\n{'='*96}", flush=True)
        print(f"REAL GPU DECODE BENCHMARK (Batch Size = {batch_size}, bfloat16, RTX 4060)", flush=True)
        print(f"{'='*96}", flush=True)
        b_res = {}
        for name, kind, st, fn in configs:
            res = benchmark_model_decode(kind, fn(), batch_size, ctx_lens, device, steps=st)
            b_res[name] = res
            parts = []
            for N in (256, 2048, 8192, 16384):
                e = res[str(N)]
                if e["oom"]:
                    parts.append(f"N={N}: OOM")
                else:
                    parts.append(f"N={N}: {e['tpot_ms']:5.2f}ms ({e['peak_vram_mb']:5.0f}MB)")
            row_str = " | ".join(parts)
            print(f"  {name:20s} | {row_str}", flush=True)
        all_bench[f"B{batch_size}"] = b_res

    out_dir = Path("runs/bench_decode")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "decode_results.json", "w", encoding="utf-8") as f:
        json.dump(all_bench, f, indent=2)

    # Plot B=32 and B=64 Throughput (tok/s) and Peak VRAM (MB) vs Context Length N
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    colors = {
        "baseline_15m": "#374151",
        "pfd_v13_compact_T3": "#2563EB",
        "pfd_v13_equal_T4": "#059669",
        "pfd_v13_equal_T6": "#DC2626",
    }
    labels = {
        "baseline_15m": "Baseline 8L TF (15.7M, KV-Cache)",
        "pfd_v13_compact_T3": "PFD v1.3 Compact (5.2M, T=3, O(1) State)",
        "pfd_v13_equal_T4": "PFD v1.3 Equal (15.7M, T=4, O(1) State)",
        "pfd_v13_equal_T6": "PFD v1.3 Equal (15.7M, T=6, O(1) State)",
    }

    for row, bs in enumerate((32, 64)):
        b_res = all_bench[f"B{bs}"]
        ax_tps = axes[row, 0]
        ax_mem = axes[row, 1]
        for name in colors:
            xs, tps, mem = [], [], []
            for N in ctx_lens:
                e = b_res[name][str(N)]
                if not e["oom"]:
                    xs.append(N)
                    tps.append(e["tok_per_sec"])
                    mem.append(e["peak_vram_mb"])
            ls = "--" if name == "baseline_15m" else "-"
            ax_tps.plot(xs, tps, color=colors[name], ls=ls, lw=2.3, marker="o", ms=5, label=labels[name])
            ax_mem.plot(xs, mem, color=colors[name], ls=ls, lw=2.3, marker="o", ms=5, label=labels[name])
        ax_tps.set_xscale("log", base=2)
        ax_tps.set_xticks(ctx_lens)
        ax_tps.set_xticklabels([str(n) for n in ctx_lens])
        ax_tps.set_title(f"Real RTX 4060 Decode Throughput (Batch={bs}, bfloat16)")
        ax_tps.set_xlabel("Context Length N")
        ax_tps.set_ylabel("Throughput (tokens / sec, higher is better)")
        ax_tps.grid(True, alpha=0.3)
        ax_tps.legend(fontsize=8)

        ax_mem.set_xscale("log", base=2)
        ax_mem.set_xticks(ctx_lens)
        ax_mem.set_xticklabels([str(n) for n in ctx_lens])
        ax_mem.set_title(f"Real RTX 4060 Peak Decode VRAM (Batch={bs}, bfloat16)")
        ax_mem.set_xlabel("Context Length N")
        ax_mem.set_ylabel("Peak GPU VRAM (MB, lower is better)")
        ax_mem.grid(True, alpha=0.3)
        ax_mem.legend(fontsize=8)

    fig.tight_layout()
    p = out_dir / "decode_throughput_vram.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"\nSaved plot: {p}")


if __name__ == "__main__":
    main()
