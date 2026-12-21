"""Experiment: How Background Invariant Z (Embedding) Shapes PFD-Net Dynamics.

Tests on the FULL 120-element non-solvable group S_5 (L_train=12, T in [6,12]):
  1. tf_random:      Baseline 6L TF + random tied nn.Embedding(120, 128)
  2. pfd_random_v12: Full PFD-Net v1.2 (fixed 1:1 xz norm) + random tied Embedding
  3. pfd_untied_v12: Full PFD-Net v1.2 + random untied input Z / readout E
  4. tf_struct_z:    Baseline 6L TF + FROZEN intrinsic 5x5 permutation matrix Z
  5. pfd_struct_z:   Full PFD-Net v1.2 + FROZEN intrinsic 5x5 permutation matrix Z

Evaluates convergence speed, 1x..4x length/step extrapolation (L=12, 24, 48),
and Red Line 2 (Phi-zeroing sensitivity) after fixing the 21x X/Z norm bug.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_tf import BaselineTransformer
from diagnostics import effective_rank, linear_cka
from pfd_net import PFDNet
from s5_group import PermutationGroupTask


def build_s5_perm_matrix_features(task: PermutationGroupTask) -> torch.Tensor:
    """Build exact intrinsic 5x5=25-dim permutation matrix features for each g in S_5."""
    feats = torch.zeros(task.vocab_size, 25, dtype=torch.float32)
    for i, perm in enumerate(task.perms):
        for row, col in enumerate(perm):
            feats[i, row * 5 + col] = 1.0
    # Center to zero-mean across group elements for clean geometry
    feats = feats - feats.mean(dim=0, keepdim=True)
    return feats


def run_variant(
    name: str,
    model: nn.Module,
    is_baseline: bool,
    task: PermutationGroupTask,
    eval_sets: Dict[int, tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    steps: int = 2500,
    batch_size: int = 256,
    train_len: int = 12,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    tot, non_emb = model.count_parameters()
    print(f"\n{'='*76}", flush=True)
    print(f"Running [{name}] on S_5 (V=120, L={train_len}) | total={tot:,} | non_emb={non_emb:,}", flush=True)
    print(f"{'='*76}", flush=True)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )

    def lr_lambda(s: int) -> float:
        warmup = 200
        if s < warmup:
            return (s + 1) / warmup
        prog = (s - warmup) / max(1, steps - warmup)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(seed + 500)
    use_bf16 = device.type == "cuda"
    hist = {"step": [], "val_loss": [], "val_acc": [], "val_last_acc": []}
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        xb, yb = task.generate_batch(batch_size, train_len, rng, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if is_baseline:
                logits = model(xb)["logits"]
                loss = F.cross_entropy(logits.reshape(-1, task.vocab_size), yb.reshape(-1))
            else:
                T = int(rng.integers(6, 13))
                out = model(xb, steps=T, return_tail_k=2)
                t0_l, t1_l = out["tail_logits"]
                loss = (
                    0.3 * F.cross_entropy(t0_l.reshape(-1, task.vocab_size), yb.reshape(-1))
                    + 0.7 * F.cross_entropy(t1_l.reshape(-1, task.vocab_size), yb.reshape(-1))
                    + 0.005 * out["eq_loss"]
                )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 500 == 0 or step == steps:
            model.eval()
            vx, vy = eval_sets[train_len]
            with torch.no_grad():
                xb_v, yb_v = vx.to(device), vy.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    lg = model(xb_v, steps=12)["logits"]
                    vloss = float(F.cross_entropy(lg.reshape(-1, task.vocab_size), yb_v.reshape(-1)).item())
                eq = (lg.argmax(-1) == yb_v)
                vacc = float(eq.float().mean().item())
                vlast = float(eq[:, -1].float().mean().item())
            hist["step"].append(step)
            hist["val_loss"].append(vloss)
            hist["val_acc"].append(vacc)
            hist["val_last_acc"].append(vlast)
            print(
                f"  step {step:4d}/{steps} | val_loss={vloss:.4f} | val_acc={vacc*100:6.2f}% | "
                f"last_acc={vlast*100:6.2f}% | {time.perf_counter()-t0:5.1f}s",
                flush=True,
            )

    # Extrapolation & diagnostics
    model.eval()
    extrap = {}
    with torch.no_grad():
        for L, (vx, vy) in eval_sets.items():
            xb_v, yb_v = vx.to(device), vy.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                lg = model(xb_v, steps=L)["logits"]
            eq = (lg.argmax(-1) == yb_v)
            entry = {
                "all_acc": float(eq.float().mean().item()),
                "last_acc": float(eq[:, -1].float().mean().item()),
            }
            if not is_baseline and getattr(model, "use_phi", False) and L in (12, 24):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    lg_z = model(xb_v, steps=L, zero_phi=True)["logits"]
                z_acc = float((lg_z.argmax(-1) == yb_v).float().mean().item())
                entry["zero_phi_acc"] = z_acc
                entry["phi_drop"] = entry["all_acc"] - z_acc
            extrap[str(L)] = entry

        xb12 = eval_sets[12][0][:256].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            d_out = model(xb12, steps=12, return_diagnostics=True)
        cka = linear_cka(d_out["x_final"], d_out["z_in"])
        erank = effective_rank(d_out["x_final"])

    return {
        "name": name,
        "non_emb_params": non_emb,
        "train_seconds": time.perf_counter() - t0,
        "history": hist,
        "extrap": extrap,
        "cka": cka,
        "erank": erank,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = PermutationGroupTask("S5")
    perm_feats = build_s5_perm_matrix_features(task)
    eval_sets = {L: task.make_fixed_dataset(512, L, seed=7000 + L) for L in (12, 24, 48)}

    torch.manual_seed(42)
    variants = [
        (
            "tf_random",
            BaselineTransformer(vocab_size=120, d_model=128, n_layers=6, n_heads=4, d_ff=408),
            True,
        ),
        (
            "pfd_random_v12",
            PFDNet(vocab_size=120, d_inv=128, h_state=128, h_phi=64, n_heads=4, n_phi_heads=4,
                   n_modes=16, window=5, mlp_x_dim=820, mlp_phi_dim=192, mode="full"),
            False,
        ),
        (
            "pfd_untied_v12",
            PFDNet(vocab_size=120, d_inv=128, h_state=128, h_phi=64, n_heads=4, n_phi_heads=4,
                   n_modes=16, window=5, mlp_x_dim=820, mlp_phi_dim=192, mode="full", untie_readout=True),
            False,
        ),
        (
            "tf_struct_z",
            BaselineTransformer(vocab_size=120, d_model=128, n_layers=6, n_heads=4, d_ff=408,
                                fixed_features=perm_feats, freeze_z_proj=True),
            True,
        ),
        (
            "pfd_struct_z",
            PFDNet(vocab_size=120, d_inv=128, h_state=128, h_phi=64, n_heads=4, n_phi_heads=4,
                   n_modes=16, window=5, mlp_x_dim=820, mlp_phi_dim=192, mode="full",
                   fixed_features=perm_feats, freeze_z_proj=True),
            False,
        ),
    ]

    results = {}
    for name, model, is_base in variants:
        results[name] = run_variant(name, model, is_base, task, eval_sets, device, steps=2500)

    out_dir = Path("runs/exp_embedding_z_s5")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 96)
    print("S_5 (120-ELEMENT) EMBEDDING / INTRINSIC INVARIANT Z EXPERIMENT SUMMARY")
    print("=" * 96)
    print(f"{'Variant':18s} | {'L=12(T=12)':>10s} | {'L=24(T=24)':>10s} | {'L=48(T=48)':>10s} | {'PhiDrop@24':>10s} | {'CKA':>6s} | {'eRank':>5s}")
    print("-" * 96)
    for k, r in results.items():
        a12 = r["extrap"]["12"]["all_acc"] * 100
        a24 = r["extrap"]["24"]["all_acc"] * 100
        a48 = r["extrap"]["48"]["all_acc"] * 100
        pd = r["extrap"]["24"].get("phi_drop", None)
        pd_s = f"{pd*100:+9.2f}%" if pd is not None else "       N/A"
        print(f"{k:18s} | {a12:9.2f}% | {a24:9.2f}% | {a48:9.2f}% | {pd_s} | {r['cka']:6.3f} | {r['erank']:5.1f}")

    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    palette = {
        "tf_random": ("#6B7280", "--"),
        "pfd_random_v12": ("#2563EB", "-"),
        "pfd_untied_v12": ("#7C3AED", "-."),
        "tf_struct_z": ("#D97706", "--"),
        "pfd_struct_z": ("#DC2626", "-"),
    }
    for k, r in results.items():
        c, ls = palette[k]
        axes[0].plot(r["history"]["step"], [a * 100 for a in r["history"]["val_acc"]],
                     label=k, color=c, ls=ls, lw=2.2, marker="o", ms=4)
    axes[0].set_title("S_5 (120-elem, L=12) Validation Accuracy vs. Step")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(-2, 105)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Bar chart of L=12, L=24, L=48 extrapolation
    keys = list(results.keys())
    x_pos = np.arange(len(keys))
    w = 0.25
    for idx, (L_str, col) in enumerate([("12", "#3B82F6"), ("24", "#10B981"), ("48", "#EF4444")]):
        vals = [results[k]["extrap"][L_str]["all_acc"] * 100 for k in keys]
        axes[1].bar(x_pos + (idx - 1) * w, vals, width=w, label=f"L={L_str} (T={L_str})", color=col)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(keys, rotation=18, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("S_5 Length & Step Extrapolation (1x -> 4x)")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "s5_embedding_z_comparison.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved plot: {out_dir / 's5_embedding_z_comparison.png'}")


if __name__ == "__main__":
    main()
