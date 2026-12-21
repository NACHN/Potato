"""Diagnostic metrics & plotting for PFD-Net Stage 1A (Research.md Section 3.3).

Includes:
  - Linear CKA between final particle state X^(T) and input invariant Z
  - Effective Rank (Roy & Vetterli, 2007) of X^(T) to detect low-rank collapse
  - Publication-quality plots:
      1. Training curves (Val Loss & Val Accuracy)
      2. Test-time step extrapolation (Accuracy vs. T across L = 1x..4x)
      3. Last-token accuracy vs. T & relative state residual convergence
      4. Position-vs-T wave-front heatmap on out-of-distribution length
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


@torch.no_grad()
def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Compute Linear CKA between representations x [N, d1] and y [N, d2]."""
    x = x.detach().float().reshape(-1, x.shape[-1])
    y = y.detach().float().reshape(-1, y.shape[-1])
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    xty = x.T @ y
    xtx = x.T @ x
    yty = y.T @ y
    hsic_xy = (xty * xty).sum()
    hsic_xx = (xtx * xtx).sum()
    hsic_yy = (yty * yty).sum()
    denom = torch.sqrt(hsic_xx * hsic_yy).clamp_min(1e-12)
    return float((hsic_xy / denom).item())


@torch.no_grad()
def effective_rank(x: torch.Tensor) -> float:
    """Compute effective rank exp(H(p)) of singular value distribution of x [N, d]."""
    mat = x.detach().float().reshape(-1, x.shape[-1])
    mat = mat - mat.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(mat)
    s = s[s > 1e-10]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    entropy = -(p * torch.log(p)).sum()
    return float(torch.exp(entropy).item())


def plot_stage1_results(results: Dict[str, dict], out_dir: Path) -> List[Path]:
    """Generate diagnostic plots for Stage 1A (Group Composition)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    ref = next(iter(results.values()))
    group_name = ref.get("group", "A5")
    train_len = ref.get("train_len", 12)
    t_min = ref.get("t_min", 6)
    t_max = ref.get("t_max", 12)

    colors = {
        "baseline": "#4B5563",
        "ablation_a": "#2563EB",
        "ablation_b": "#D97706",
        "full": "#DC2626",
    }
    labels = {
        "baseline": "Baseline (6L Transformer)",
        "ablation_a": "Ablation A (Z + FullAttn)",
        "ablation_b": "Ablation B (Z + Phi only)",
        "full": "Full PFD-Net (Z + Phi + Local W=5)",
    }

    # 1. Training curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for key, res in results.items():
        hist = res["history"]
        steps = hist["step"]
        axes[0].plot(steps, hist["val_loss"], label=labels[key], color=colors[key], lw=2)
        axes[1].plot(steps, [a * 100 for a in hist["val_acc"]], label=labels[key], color=colors[key], lw=2)
    axes[0].set_title(f"{group_name} (L={train_len}) Validation Loss")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_title(f"{group_name} (L={train_len}) Validation Accuracy (%)")
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("Token Accuracy (%)")
    axes[1].set_ylim(-2, 105)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p1 = out_dir / "stage1_training_curves.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Test-Time Step Extrapolation (Accuracy vs T) across Lengths L
    pfd_ref = results.get("full") or results.get("ablation_a")
    eval_lengths = pfd_ref["eval_lengths"]
    t_grid = pfd_ref["t_grid"]
    n_len = len(eval_lengths)
    fig, axes = plt.subplots(1, n_len, figsize=(4.2 * n_len, 4.3), sharey=True)
    if n_len == 1:
        axes = [axes]
    for idx, L in enumerate(eval_lengths):
        ax = axes[idx]
        for key, res in results.items():
            if key == "baseline":
                acc = res["extrap"][str(L)]["all_acc"] * 100
                ax.axhline(acc, ls="--", color=colors[key], lw=2, label=labels[key])
            else:
                accs = [res["extrap"][str(L)]["by_T"][str(t)]["all_acc"] * 100 for t in t_grid]
                ax.plot(t_grid, accs, marker="o", ms=4, color=colors[key], lw=2, label=labels[key])
        ax.axvspan(t_min, t_max, color="#10B981", alpha=0.12, label=f"Train T=[{t_min},{t_max}]" if idx == 0 else None)
        ax.set_title(f"L = {L} ({L / train_len:.1f}x train len)")
        ax.set_xlabel("Test Evolution Steps T")
        if idx == 0:
            ax.set_ylabel("Token Accuracy (%)")
        ax.set_ylim(-2, 105)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=7.5, loc="lower right")
    fig.suptitle(f"{group_name}: Test-Time Step Extrapolation (Accuracy vs. T across Sequence Lengths)", y=1.02)
    fig.tight_layout()
    p2 = out_dir / "stage1_extrapolation_acc_vs_T.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Last-Token Accuracy vs T & State Residual Convergence
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    show_lens = [eval_lengths[0], eval_lengths[1]] if len(eval_lengths) >= 2 else [eval_lengths[0]]
    for L_show, ls in zip(show_lens, ["-", "--"]):
        for key in ["ablation_a", "full"]:
            if key not in results:
                continue
            accs = [results[key]["extrap"][str(L_show)]["by_T"][str(t)]["last_acc"] * 100 for t in t_grid]
            axes[0].plot(
                t_grid, accs, marker="o", ms=4, ls=ls, color=colors[key], lw=2,
                label=f"{labels[key]} (L={L_show})"
            )
        if "baseline" in results:
            b_acc = results["baseline"]["extrap"][str(L_show)]["last_acc"] * 100
            axes[0].axhline(b_acc, ls=":" if ls == "--" else "-.", color=colors["baseline"], lw=1.8,
                            label=f"Baseline (L={L_show})")
    axes[0].axvspan(t_min, t_max, color="#10B981", alpha=0.12)
    axes[0].set_title("Last-Token Accuracy vs. Test Steps T")
    axes[0].set_xlabel("Test Evolution Steps T")
    axes[0].set_ylabel("Last-Token Accuracy (%)")
    axes[0].set_ylim(-2, 105)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.5)

    for key in ["ablation_a", "ablation_b", "full"]:
        if key not in results:
            continue
        x_res = results[key]["residuals_in_dist"]["x_residuals"]
        t_axis = list(range(1, len(x_res) + 1))
        axes[1].plot(t_axis, x_res, color=colors[key], lw=2, label=f"{labels[key]} (dX)")
        phi_res = results[key]["residuals_in_dist"].get("phi_residuals", [])
        if phi_res:
            axes[1].plot(t_axis, phi_res, color=colors[key], lw=1.5, ls="--", alpha=0.75,
                         label=f"{labels[key]} (dPhi)")
    axes[1].axvspan(t_min, t_max, color="#10B981", alpha=0.12, label=f"Train T=[{t_min},{t_max}]")
    axes[1].set_yscale("log")
    axes[1].set_title(f"Relative State Residual vs. Step t (L={train_len})")
    axes[1].set_xlabel("Evolution Step t")
    axes[1].set_ylabel("||S^(t) - S^(t-1)|| / ||S^(t)||")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.5)

    fig.tight_layout()
    p3 = out_dir / "stage1_last_token_and_residuals.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Position-vs-T Wave-Front Heatmap on 3x OOD length (if recorded)
    ood_L = eval_lengths[2] if len(eval_lengths) >= 3 else eval_lengths[-1]
    hm_models = [k for k in ["ablation_a", "full"] if k in results and "pos_acc" in results[k]["extrap"][str(ood_L)]["by_T"][str(t_grid[0])]]
    if hm_models:
        fig, axes = plt.subplots(1, len(hm_models), figsize=(6.2 * len(hm_models), 4.5), sharey=True)
        if len(hm_models) == 1:
            axes = [axes]
        for idx, key in enumerate(hm_models):
            mat = np.array([
                results[key]["extrap"][str(ood_L)]["by_T"][str(t)]["pos_acc"]
                for t in t_grid
            ]) * 100.0  # [len(t_grid), ood_L]
            im = axes[idx].imshow(mat, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=100)
            axes[idx].axvline(train_len - 0.5, color="white", ls="--", lw=1.5, label=f"Train L={train_len}")
            axes[idx].set_yticks(range(len(t_grid)))
            axes[idx].set_yticklabels([str(t) for t in t_grid])
            axes[idx].set_xlabel(f"Token Position i (0..{ood_L - 1})")
            if idx == 0:
                axes[idx].set_ylabel("Test Evolution Steps T")
            axes[idx].set_title(f"{labels[key]}\nPer-Position Accuracy (%) at L={ood_L}")
            axes[idx].legend(loc="upper right", fontsize=8)
            fig.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)
        fig.tight_layout()
        p4 = out_dir / "stage1_wavefront_heatmap.png"
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        saved.append(p4)

    return saved
