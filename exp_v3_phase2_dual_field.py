"""Phase 2A + 2B (Potato v3.0 x CHAOS): 1D Strictly Causal Dual-Field Crucible.

Directly attacks the two mathematical ceilings of Potato v2.0 identified in Potato+CHAOS.md:
  2A. Long-Range Causal Parity (N_train=32 -> 64 -> 128 -> 256, 8x OOD!):
        - Tests negative-eigenvalue sign flipping (-1 eigenvalue) on O(d) Stiefel manifold.
        - Compares Llama-4L, GLA-4L, Potato v2.0 (beta in (0,1)), Potato v3.0 (Stiefel + Householder beta in (0,2)).
        - Plots the Higgs Singular-Value Condensation Spectrum of W (v3.0 condensing around 1.0!).
  2B. Multi-Regime Causal Switching & Negative-Eigenvalue Reversal (N_train=48 -> 96 -> 192 -> 384, 8x OOD!):
        - Sequence of mod-5 inputs with mid-sequence regime switches ([ADD], [SUB], [NEG_ADD], [DOUBLE_ADD])
          every 12-28 tokens (>> local window W=8!), with ZERO reminders between switches.
        - Compares 5 strictly causal (leak=0.0), equal-param (~450K) models:
            Llama-4L, GLA-4L, Potato v2.0, Potato v3.0 (Additive), Potato v3.0 (Full Gauge Coupling).
        - Runs Section 4 Go/No-Go Diagnostics: Psi=0 drop, W=0 drop, Linear CKA(Psi, X) & CKA(Psi, Z).
        - Plots the Slow Field Psi(i) Spatiotemporal Domain Wall Map + TDGL Temperature Gate mu(i)!
"""

from __future__ import annotations

import argparse
import json
import math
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

from causal_pfd_net import BaselineLM, verify_strict_causality
from causal_pfd_v2 import CausalPFDLMv2
from causal_pfd_v3 import CausalPFDLMv3
from diagnostics import linear_cka
from reviewer_baselines import GLALM


# ---------------------------------------------------------------------------
# 1. Task Generators (Strictly Causal, Zero Leakage)
# ---------------------------------------------------------------------------

def sample_parity_batch(
    batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Running causal binary parity: input bits in {0, 1}, target[i] = XOR_{j<=i} x[j] in {0, 1}."""
    bits = rng.integers(0, 2, size=(batch_size, seq_len), dtype=np.int64)
    parity = np.cumsum(bits, axis=1) % 2
    return torch.from_numpy(bits).to(device), torch.from_numpy(parity).to(device)


# Regime tokens for Benchmark 2B:
#   0..4: mod-5 digits
#   5: [ADD]        s_i = (s_{i-1} + x_i) % 5
#   6: [SUB]        s_i = (s_{i-1} - x_i) % 5
#   7: [NEG_ADD]    s_i = (-s_{i-1} + x_i) % 5   (negative-eigenvalue flip!)
#   8: [DOUBLE_ADD] s_i = (2*s_{i-1} + x_i) % 5
REGIME_NAMES = {5: "ADD (+x)", 6: "SUB (-x)", 7: "NEG (-s+x)", 8: "DBL (2s+x)"}


def sample_regime_batch(
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
    min_span: int = 12,
    max_span: int = 24,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Multi-regime causal state tracking with long regime spans (>> local window W=8).

    Returns:
      x_t:       [B, L] token ids in 0..8
      y_t:       [B, L] target running mod-5 state in 0..4 (on regime cmd tokens, state stays s_{i-1})
      regimes:   [B, L] active regime id in {5, 6, 7, 8} (for Domain Wall visualization!)
    """
    xs = np.zeros((batch_size, seq_len), dtype=np.int64)
    ys = np.zeros((batch_size, seq_len), dtype=np.int64)
    regs = np.zeros((batch_size, seq_len), dtype=np.int64)

    for b in range(batch_size):
        s = 0
        pos = 0
        cur_reg = int(rng.integers(5, 9))
        while pos < seq_len:
            # Emit regime switch token at start of each span
            xs[b, pos] = cur_reg
            ys[b, pos] = s
            regs[b, pos] = cur_reg
            pos += 1
            span = int(rng.integers(min_span, max_span + 1))
            end = min(seq_len, pos + span)
            for i in range(pos, end):
                d = int(rng.integers(0, 5))
                xs[b, i] = d
                if cur_reg == 5:
                    s = (s + d) % 5
                elif cur_reg == 6:
                    s = (s - d) % 5
                elif cur_reg == 7:
                    s = (-s + d) % 5
                else:
                    s = (2 * s + d) % 5
                ys[b, i] = s
                regs[b, i] = cur_reg
            pos = end
            # Switch to a DIFFERENT regime
            cands = [r for r in (5, 6, 7, 8) if r != cur_reg]
            cur_reg = cands[int(rng.integers(0, 3))]

    return torch.from_numpy(xs).to(device), torch.from_numpy(ys).to(device), regs


# ---------------------------------------------------------------------------
# 2. Equal-Parameter (~440K) Strictly Causal Model Factory
# ---------------------------------------------------------------------------

def build_1d_model(name: str, vocab_size: int) -> nn.Module:
    if name == "llama_4l":
        return BaselineLM(vocab_size=vocab_size, d_model=96, n_layers=4, n_heads=4, d_ff=256)
    if name == "gla_4l":
        return GLALM(vocab_size=vocab_size, d_model=96, n_layers=4, n_heads=4, d_ff=224, chunk_size=16)
    if name == "pfd_v2":
        return CausalPFDLMv2(
            vocab_size=vocab_size, d_inv=64, h_state=96, n_heads=4,
            n_field_heads=4, field_key_dim=24, field_val_dim=24,
            chunk_size=8, window=8, mlp_x_dim=1152, default_steps=3, autonomous=True,
        )
    if name == "pfd_v3_no_stiefel":
        return CausalPFDLMv3(
            vocab_size=vocab_size, d_inv=64, h_state=96, d_psi=32, n_heads=4,
            n_field_heads=4, field_dim=24, window=8, mlp_x_dim=1056, cond_every=4,
            default_steps=3, use_dual_field=True, gauge_coupling=True,
            use_stiefel=False, use_householder=False,
        )
    if name == "pfd_v3_add":
        return CausalPFDLMv3(
            vocab_size=vocab_size, d_inv=64, h_state=96, d_psi=32, n_heads=4,
            n_field_heads=4, field_dim=24, window=8, mlp_x_dim=1120, cond_every=4,
            default_steps=3, use_dual_field=True, gauge_coupling=False,
            use_stiefel=True, use_householder=True,
        )
    if name == "pfd_v3_gauge":
        return CausalPFDLMv3(
            vocab_size=vocab_size, d_inv=64, h_state=96, d_psi=32, n_heads=4,
            n_field_heads=4, field_dim=24, window=8, mlp_x_dim=1024, cond_every=4,
            default_steps=3, use_dual_field=True, gauge_coupling=True,
            use_stiefel=True, use_householder=True,
        )
    raise ValueError(f"Unknown model: {name}")


# ---------------------------------------------------------------------------
# 3. Benchmark 2A: Long-Range Parity (8x Extrapolation) & Stiefel Spectrum
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_parity(
    model: nn.Module, seq_len: int, device: torch.device, steps: int = 3, zero_phi: bool = False, zero_psi: bool = False
) -> float:
    model.eval()
    rng = np.random.default_rng(5000 + seq_len)
    xb, yb = sample_parity_batch(128, seq_len, rng, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        if isinstance(model, CausalPFDLMv3):
            lg = model(xb, steps=steps, zero_phi=zero_phi, zero_psi=zero_psi)["logits"]
        else:
            lg = model(xb, steps=steps, zero_phi=zero_phi)["logits"]
    pred = lg[:, :, :2].argmax(dim=-1)
    # Report accuracy on the second half (hardest long-range positions!)
    half = seq_len // 2
    return float((pred[:, half:] == yb[:, half:]).float().mean().item())


def run_benchmark_2a_parity(args: argparse.Namespace, device: torch.device, out_dir: Path) -> dict:
    models_2a = ["llama_4l", "gla_4l", "pfd_v2", "pfd_v3_no_stiefel", "pfd_v3_gauge"]
    vocab_size = 4  # {0, 1} + headroom
    results: Dict[str, dict] = {}
    sv_spectra: Dict[str, List[float]] = {}

    for name in models_2a:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        model = build_1d_model(name, vocab_size=vocab_size).to(device)
        tot, non_emb = model.count_parameters()
        leak = verify_strict_causality(model, seq_len=32, steps=3)
        is_pfd = name.startswith("pfd_")
        print(f"\n{'='*90}", flush=True)
        print(f"BENCHMARK 2A PARITY (N_train=32 -> 256): {name:18s} | params={tot:,} | leak={leak:.1e}", flush=True)
        print(f"{'='*90}", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps_2a, eta_min=args.lr * 0.05)
        rng = np.random.default_rng(args.seed + 11)
        t0 = time.perf_counter()

        for step in range(1, args.steps_2a + 1):
            model.train()
            if isinstance(model, CausalPFDLMv3):
                model.barrier_scale = min(1.0, 0.15 + 0.85 * (step / max(1, int(0.15 * args.steps_2a))))
            opt.zero_grad(set_to_none=True)
            xb, yb = sample_parity_batch(64, 32, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if is_pfd:
                    T = int(rng.integers(2, 5))  # T in {2, 3, 4}
                    out = model(xb, steps=T, return_tail_k=2)
                    l0 = F.cross_entropy(out["tail_logits"][0][:, :, :2].reshape(-1, 2), yb.reshape(-1))
                    l1 = F.cross_entropy(out["tail_logits"][1][:, :, :2].reshape(-1, 2), yb.reshape(-1))
                    loss = 0.25 * l0 + 0.75 * l1 + 0.002 * out["eq_loss"]
                else:
                    lg = model(xb)["logits"]
                    loss = F.cross_entropy(lg[:, :, :2].reshape(-1, 2), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 500 == 0 or step == args.steps_2a:
                a32 = eval_parity(model, 32, device, steps=3)
                a128 = eval_parity(model, 128, device, steps=3)
                print(
                    f"  [{name:18s}] step {step:4d}/{args.steps_2a} | loss={loss.item():.4f} | "
                    f"N=32(1x): {a32*100:5.1f}% | N=128(4x): {a128*100:5.1f}% | {time.perf_counter()-t0:5.1f}s",
                    flush=True,
                )

        extrap = {str(L): eval_parity(model, L, device, steps=3) for L in (32, 64, 128, 256)}
        print(
            f"  --> [{name:18s}] Parity 2nd-Half Acc: 32={extrap['32']*100:5.1f}% | "
            f"64(2x)={extrap['64']*100:5.1f}% | 128(4x)={extrap['128']*100:5.1f}% | 256(8x)={extrap['256']*100:5.1f}%",
            flush=True,
        )

        # Extract Fast Field W singular value spectrum at N=128 for Higgs Condensation plot!
        if isinstance(model, CausalPFDLMv3):
            model.eval()
            with torch.no_grad():
                erng = np.random.default_rng(999)
                xb_sv, _ = sample_parity_batch(16, 128, erng, device)
                d_out = model(xb_sv, steps=3, return_diagnostics=True)
                w_fin = d_out["w_final"].float()  # [B, H, D, D]
                svs = torch.linalg.svdvals(w_fin).cpu().numpy().reshape(-1)
                sv_spectra[name] = svs.tolist()
                print(
                    f"  --> [{name:18s}] W Singular Values @N=128: mean={svs.mean():.3f} | std={svs.std():.3f} | "
                    f"p10={np.percentile(svs,10):.3f} | p50={np.percentile(svs,50):.3f} | p90={np.percentile(svs,90):.3f}",
                    flush=True,
                )

        results[name] = {"params": tot, "train_seconds": time.perf_counter() - t0, "extrap": extrap}
        del model
        torch.cuda.empty_cache()

    # Plot Figure 1: Parity 8x Extrapolation + Stiefel Higgs Singular-Value Spectrum!
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    lengths = [32, 64, 128, 256]
    styles = {
        "llama_4l": ("Llama-TF 4L (Global RoPE)", "#2563EB", "s", "-"),
        "gla_4l": ("GLA 4L (O(1) Linear Attn)", "#D97706", "D", "-"),
        "pfd_v2": ("Potato v2.0 (beta in (0,1), No Stiefel)", "#6B7280", "^", "--"),
        "pfd_v3_no_stiefel": ("v3 Dual-Field w/o Stiefel/Householder", "#8B5CF6", "v", "-."),
        "pfd_v3_gauge": ("Potato v3.0 (Stiefel + Householder beta in (0,2))", "#DC2626", "o", "-"),
    }
    for k in models_2a:
        lbl, col, mk, ls = styles[k]
        ys = [results[k]["extrap"][str(L)] * 100.0 for L in lengths]
        axes[0].plot(lengths, ys, label=lbl, color=col, marker=mk, ls=ls, ms=6, lw=2.5 if k == "pfd_v3_gauge" else 1.9)
    axes[0].axvline(32, color="gray", ls="--", lw=1.0, label="Train Length (32)")
    axes[0].axhline(50.0, color="black", ls=":", lw=1.0, alpha=0.6, label="Random Chance (50%)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(lengths)
    axes[0].set_xticklabels(["32\n(1x)", "64\n(2x)", "128\n(4x)", "256\n(8x)"])
    axes[0].set_ylim(42, 104)
    axes[0].set_title("2A: Long-Range Causal Parity (Negative-Eigenvalue Crucible)")
    axes[0].set_xlabel("Sequence Length N (2nd-Half Exact Parity Acc)")
    axes[0].set_ylabel("Parity Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.8, loc="lower left")

    # Right panel: Higgs Singular-Value Condensation Spectrum of Fast Field W!
    bins = np.linspace(0.0, 2.0, 45)
    if "pfd_v3_no_stiefel" in sv_spectra:
        axes[1].hist(sv_spectra["pfd_v3_no_stiefel"], bins=bins, density=True, alpha=0.45, color="#8B5CF6",
                     label="Linear Delta-Rule W (No Stiefel, No Householder)")
    if "pfd_v3_gauge" in sv_spectra:
        axes[1].hist(sv_spectra["pfd_v3_gauge"], bins=bins, density=True, alpha=0.65, color="#DC2626",
                     label="Potato v3.0 Stiefel W (Higgs Condensation -> 1.0!)")
    axes[1].axvline(1.0, color="black", ls="--", lw=1.5, label="Orthogonal Manifold O(d): sigma = 1.0")
    axes[1].set_title("Fast Field W Singular-Value Spectrum @ N=128 (Higgs Mode)")
    axes[1].set_xlabel("Singular Value sigma(W)")
    axes[1].set_ylabel("Density")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_parity_and_stiefel_spectrum.png", dpi=150)
    plt.close(fig)
    return {"models": results, "sv_summary": {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "p50": float(np.median(v))} for k, v in sv_spectra.items()}}


# ---------------------------------------------------------------------------
# 4. Benchmark 2B: Multi-Regime Causal Switching (8x) & Slow Field Psi Domain Walls
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_regime(
    model: nn.Module, seq_len: int, device: torch.device, steps: int = 3, zero_phi: bool = False, zero_psi: bool = False
) -> float:
    model.eval()
    rng = np.random.default_rng(7000 + seq_len)
    xb, yb, _ = sample_regime_batch(128, seq_len, rng, device, min_span=14, max_span=26)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        if isinstance(model, CausalPFDLMv3):
            lg = model(xb, steps=steps, zero_phi=zero_phi, zero_psi=zero_psi)["logits"]
        else:
            lg = model(xb, steps=steps, zero_phi=zero_phi)["logits"]
    pred = lg[:, :, :5].argmax(dim=-1)
    # Evaluate on digit tokens (x < 5) in the second half (hardest OOD regime spans!)
    mask = (xb < 5)
    mask[:, : seq_len // 2] = False
    return float((pred[mask] == yb[mask]).float().mean().item())


def run_benchmark_2b_regime(args: argparse.Namespace, device: torch.device, out_dir: Path) -> dict:
    models_2b = ["llama_4l", "gla_4l", "pfd_v2", "pfd_v3_add", "pfd_v3_gauge"]
    vocab_size = 9  # 0..4 digits + 5..8 regime commands
    results: Dict[str, dict] = {}
    trained_gauge: CausalPFDLMv3 | None = None

    for name in models_2b:
        torch.manual_seed(args.seed + 7)
        np.random.seed(args.seed + 7)
        model = build_1d_model(name, vocab_size=vocab_size).to(device)
        tot, _ = model.count_parameters()
        leak = verify_strict_causality(model, seq_len=32, steps=3)
        is_pfd = name.startswith("pfd_")
        print(f"\n{'='*90}", flush=True)
        print(f"BENCHMARK 2B MULTI-REGIME SWITCH (N_train=48 -> 384): {name:14s} | params={tot:,} | leak={leak:.1e}", flush=True)
        print(f"{'='*90}", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps_2b, eta_min=args.lr * 0.05)
        rng = np.random.default_rng(args.seed + 22)
        t0 = time.perf_counter()

        for step in range(1, args.steps_2b + 1):
            model.train()
            if isinstance(model, CausalPFDLMv3):
                model.barrier_scale = min(1.0, 0.15 + 0.85 * (step / max(1, int(0.15 * args.steps_2b))))
            opt.zero_grad(set_to_none=True)
            xb, yb, _ = sample_regime_batch(64, 48, rng, device, min_span=12, max_span=22)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if is_pfd:
                    T = int(rng.integers(2, 5))
                    out = model(xb, steps=T, return_tail_k=2)
                    l0 = F.cross_entropy(out["tail_logits"][0][:, :, :5].reshape(-1, 5), yb.reshape(-1))
                    l1 = F.cross_entropy(out["tail_logits"][1][:, :, :5].reshape(-1, 5), yb.reshape(-1))
                    loss = 0.25 * l0 + 0.75 * l1 + 0.002 * out["eq_loss"]
                else:
                    lg = model(xb)["logits"]
                    loss = F.cross_entropy(lg[:, :, :5].reshape(-1, 5), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 600 == 0 or step == args.steps_2b:
                a48 = eval_regime(model, 48, device, steps=3)
                a192 = eval_regime(model, 192, device, steps=3)
                print(
                    f"  [{name:14s}] step {step:4d}/{args.steps_2b} | loss={loss.item():.4f} | "
                    f"N=48(1x): {a48*100:5.1f}% | N=192(4x): {a192*100:5.1f}% | {time.perf_counter()-t0:5.1f}s",
                    flush=True,
                )

        extrap = {str(L): eval_regime(model, L, device, steps=3) for L in (48, 96, 192, 384)}
        print(
            f"  --> [{name:14s}] Regime 2nd-Half Acc: 48={extrap['48']*100:5.1f}% | "
            f"96(2x)={extrap['96']*100:5.1f}% | 192(4x)={extrap['192']*100:5.1f}% | 384(8x)={extrap['384']*100:5.1f}%",
            flush=True,
        )

        diag = {}
        if isinstance(model, CausalPFDLMv3):
            z_psi = eval_regime(model, 192, device, steps=3, zero_psi=True)
            z_w = eval_regime(model, 192, device, steps=3, zero_phi=True)
            model.eval()
            with torch.no_grad():
                erng = np.random.default_rng(888)
                xb_d, _, _ = sample_regime_batch(32, 192, erng, device)
                d_out = model(xb_d, steps=3, return_diagnostics=True)
                pf = d_out["psi_final"].reshape(-1, model.d_psi).float().cpu()
                xf = d_out["x_final"].reshape(-1, model.h_state).float().cpu()
                zf = d_out["z_invar"].reshape(-1, model.d_inv).float().cpu()
                sub = torch.linspace(0, pf.shape[0] - 1, 2048).long()
                cka_px = float(linear_cka(pf[sub], xf[sub]))
                cka_pz = float(linear_cka(pf[sub], zf[sub]))
            diag = {"zero_psi_192": z_psi, "zero_w_192": z_w, "cka_psi_x": cka_px, "cka_psi_z": cka_pz}
            print(
                f"  --> [Section 4 Audit @N=192] Full={extrap['192']*100:5.1f}% | Psi=0: {z_psi*100:5.1f}% "
                f"(drop {(extrap['192']-z_psi)*100:+.1f}%) | W=0: {z_w*100:5.1f}% | CKA(Psi,X)={cka_px:.3f} | CKA(Psi,Z)={cka_pz:.3f}",
                flush=True,
            )

        results[name] = {"params": tot, "train_seconds": time.perf_counter() - t0, "extrap": extrap, "diagnostics": diag}
        if name == "pfd_v3_gauge":
            trained_gauge = model
        else:
            del model
            torch.cuda.empty_cache()

    # Plot Figure 2: 5-Group Extrapolation + Slow Field Psi Spatiotemporal Domain Walls!
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.8))
    lengths = [48, 96, 192, 384]
    styles = {
        "llama_4l": ("Llama-TF 4L (Global RoPE)", "#2563EB", "s", "-"),
        "gla_4l": ("GLA 4L (O(1) Linear Attn)", "#D97706", "D", "-"),
        "pfd_v2": ("Potato v2.0 (Single Field, Static Z)", "#6B7280", "^", "--"),
        "pfd_v3_add": ("Potato v3.0 (Dual-Field · Additive)", "#8B5CF6", "v", "-."),
        "pfd_v3_gauge": ("Potato v3.0 (Dual-Field · Gauge Coupling)", "#DC2626", "o", "-"),
    }
    for k in models_2b:
        lbl, col, mk, ls = styles[k]
        ys = [results[k]["extrap"][str(L)] * 100.0 for L in lengths]
        axes[0].plot(lengths, ys, label=lbl, color=col, marker=mk, ls=ls, ms=6, lw=2.6 if k == "pfd_v3_gauge" else 1.9)
    axes[0].axvline(48, color="gray", ls="--", lw=1.0, label="Train Length (48)")
    axes[0].axhline(20.0, color="black", ls=":", lw=1.0, alpha=0.6, label="Random Chance (20%)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(lengths)
    axes[0].set_xticklabels(["48\n(1x)", "96\n(2x)", "192\n(4x)", "384\n(8x)"])
    axes[0].set_ylim(12, 105)
    axes[0].set_title("2B: Multi-Regime Switching & Reversal (48 -> 384, 8x OOD)")
    axes[0].set_xlabel("Sequence Length N (2nd-Half Acc, W=8)")
    axes[0].set_ylabel("Exact Mod-5 State Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.6, loc="lower left")

    # Panels 2 & 3: Slow Field Psi Domain Wall Spatiotemporal Map on an unseen L=120 sequence!
    if trained_gauge is not None:
        trained_gauge.eval()
        with torch.no_grad():
            vrng = np.random.default_rng(1234)
            xb_v, _, regs_v = sample_regime_batch(1, 120, vrng, device, min_span=18, max_span=24)
            d_out = trained_gauge(xb_v, steps=3, return_diagnostics=True)
            psi_seq = d_out["psi_final"][0].float().cpu().numpy()   # [L, d_psi]
            mu_seq = d_out["mu_final"][0].float().cpu().numpy()     # [L, d_psi]
            ret_seq = d_out["ret_final"][0].float().cpu().numpy()   # [L, d_psi]
            toks_np = xb_v[0].cpu().numpy()
            reg_np = regs_v[0]

        # PCA top-2 components of Psi along sequence
        psi_c = psi_seq - psi_seq.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(psi_c, full_matrices=False)
        pc1 = psi_c @ vt[0]
        pc2 = psi_c @ vt[1]
        ts = np.arange(len(toks_np))
        switches = np.where(toks_np >= 5)[0]
        reg_colors = {5: "#DBEAFE", 6: "#FEF3C7", 7: "#FEE2E2", 8: "#D1FAE5"}

        for ax in (axes[1], axes[2]):
            # Shade true regime spans
            for idx_s, s_pos in enumerate(switches):
                e_pos = switches[idx_s + 1] if idx_s + 1 < len(switches) else len(toks_np)
                r_id = int(reg_np[s_pos])
                ax.axvspan(s_pos, e_pos, color=reg_colors[r_id], alpha=0.55, lw=0)
                if idx_s > 0:
                    ax.axvline(s_pos, color="#374151", ls="--", lw=0.9, alpha=0.7)

        axes[1].plot(ts, pc1, color="#DC2626", lw=2.2, label="Slow Field Psi (PC1)")
        axes[1].plot(ts, pc2, color="#2563EB", lw=1.8, label="Slow Field Psi (PC2)")
        axes[1].set_title("Emergent Slow Field Psi Domain Walls (Shading = True Regime)")
        axes[1].set_xlabel("Token Position i (Dashed = Regime Switch Command)")
        axes[1].set_ylabel("Order Parameter Psi Projection")
        axes[1].grid(True, alpha=0.25)
        axes[1].legend(fontsize=8.2, loc="upper right")

        # Panel 3: Vacuum Retention Gate a_psi(i) (drops to melt at switches!) & TDGL Temp Gate mu(i)
        ret_mean = ret_seq.mean(axis=-1)
        mu_mean = mu_seq.mean(axis=-1)
        axes[2].plot(ts, ret_mean, color="#059669", lw=2.2, label="Vacuum Retention Gate a_psi(i)")
        ax_mu = axes[2].twinx()
        ax_mu.plot(ts, mu_mean, color="#7C3AED", lw=1.8, ls="-.", label="TDGL Temp Gate mu(i)")
        axes[2].set_title("TDGL Vacuum Lock & Melt at Regime Boundaries")
        axes[2].set_xlabel("Token Position i (Dashed = Regime Switch Command)")
        axes[2].set_ylabel("Retention a_psi (Drop = Vacuum Melt!)", color="#059669")
        ax_mu.set_ylabel("Mean Temperature Gate mu(i)", color="#7C3AED")
        axes[2].set_ylim(-0.05, 1.05)
        axes[2].grid(True, alpha=0.25)
        l1, lb1 = axes[2].get_legend_handles_labels()
        l2, lb2 = ax_mu.get_legend_handles_labels()
        axes[2].legend(l1 + l2, lb1 + lb2, fontsize=7.8, loc="lower right")

        del trained_gauge
        torch.cuda.empty_cache()

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_regime_domain_walls.png", dpi=150)
    plt.close(fig)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps-2a", type=int, default=2000)
    parser.add_argument("--steps-2b", type=int, default=2400)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="runs/v3_phase2_dual_field")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    res_2a = run_benchmark_2a_parity(args, device, out_dir)
    res_2b = run_benchmark_2b_regime(args, device, out_dir)

    summary = {"benchmark_2a_parity": res_2a, "benchmark_2b_regime": res_2b, "total_seconds": time.perf_counter() - t_all}
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print("SUMMARY — BENCHMARK 2A: LONG-RANGE PARITY (Train N=32 -> 256, Random=50%)")
    print("=" * 96)
    for k, r in res_2a["models"].items():
        ex = r["extrap"]
        print(f"  {k:20s} ({r['params']:7,d}) | 32={ex['32']*100:5.1f}% | 64={ex['64']*100:5.1f}% | 128={ex['128']*100:5.1f}% | 256={ex['256']*100:5.1f}%")

    print("\n" + "=" * 96)
    print("SUMMARY — BENCHMARK 2B: MULTI-REGIME SWITCHING (Train N=48 -> 384, Random=20%)")
    print("=" * 96)
    for k, r in res_2b.items():
        ex = r["extrap"]
        print(f"  {k:20s} ({r['params']:7,d}) | 48={ex['48']*100:5.1f}% | 96={ex['96']*100:5.1f}% | 192={ex['192']*100:5.1f}% | 384={ex['384']*100:5.1f}%")
    print("=" * 96, flush=True)


if __name__ == "__main__":
    main()
