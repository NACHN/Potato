"""Stage 1B Benchmark: Multi-Variable State Tracking with 6 Late Global Reversals.

Supervises the entire revised state trajectory all_states[:, 0..L-1] under a
global reversal directive revealed ONLY at the final token (pos = L - 1):
  1. baseline:   6L Bidirectional Transformer (full O(N^2) attention, sees final directive directly)
  2. ablation_a: PFD-Net v1.2 (Z + full Bidirectional Attention, NO Phi)
  3. full:       Full PFD-Net v1.2 (Z + Dynamic Modal Field Phi + STRICTLY LOCAL CAUSAL W=5)

Directly tests Red Line 2: in Full PFD-Net, F_PP is strictly local & causal
(zero backward visibility), so ONLY dynamic field Phi can carry the late
reversal directive backward to re-relax the entire sequence in O(NM)!
"""

from __future__ import annotations

import argparse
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
from pfd_net import PFDNet
from var_reversal import (
    NUM_STATES,
    VOCAB_SIZE,
    generate_reversal_batch,
    make_fixed_reversal_dataset,
)


def build_stage1b_model(name: str, window: int = 5, n_modes: int = 16) -> nn.Module:
    if name == "baseline":
        return BaselineTransformer(
            vocab_size=VOCAB_SIZE,
            out_vocab_size=NUM_STATES,
            d_model=128,
            n_layers=6,
            n_heads=4,
            d_ff=408,
            is_causal=False,  # Strongest fair baseline: full bidirectional O(N^2) attention
        )
    if name == "ablation_a":
        return PFDNet(
            vocab_size=VOCAB_SIZE,
            out_vocab_size=NUM_STATES,
            d_inv=128,
            h_state=128,
            n_heads=4,
            mlp_x_dim=1268,
            mode="ablation_a",
            pp_causal=False,  # Full bidirectional attention without Phi
        )
    if name == "full":
        return PFDNet(
            vocab_size=VOCAB_SIZE,
            out_vocab_size=NUM_STATES,
            d_inv=128,
            h_state=128,
            h_phi=64,
            n_heads=4,
            n_phi_heads=4,
            n_modes=n_modes,
            window=window,
            mlp_x_dim=820,
            mlp_phi_dim=192,
            mode="full",
            pp_causal=True,  # Strictly local causal W=5; ONLY Phi broadcasts reversal backward!
        )
    raise ValueError(f"Unknown model: {name}")


@torch.no_grad()
def eval_trajectory(
    model: nn.Module,
    vx: torch.Tensor,
    vy_all: torch.Tensor,
    device: torch.device,
    steps: int = 16,
    zero_phi: bool = False,
    batch_size: int = 256,
) -> Dict[str, float]:
    model.eval()
    use_bf16 = device.type == "cuda"
    tot_loss, tot_ok, tot_tok, fin_ok, tot_seq = 0.0, 0, 0, 0, 0
    for i in range(0, vx.shape[0], batch_size):
        xb = vx[i : i + batch_size].to(device, non_blocking=True)
        yb = vy_all[i : i + batch_size].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            kw = {"steps": steps}
            if zero_phi and hasattr(model, "use_phi"):
                kw["zero_phi"] = True
            logits = model(xb, **kw)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, NUM_STATES), yb.reshape(-1))
        eq = (logits.argmax(-1) == yb)
        tot_loss += float(loss.item()) * xb.shape[0]
        tot_ok += int(eq.sum().item())
        tot_tok += int(yb.numel())
        fin_ok += int(eq[:, -1].sum().item())
        tot_seq += int(xb.shape[0])
    return {
        "loss": tot_loss / tot_seq,
        "all_acc": tot_ok / tot_tok,
        "final_acc": fin_ok / tot_seq,
    }


def train_model(
    name: str,
    args: argparse.Namespace,
    eval_sets: Dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = build_stage1b_model(name, window=args.window, n_modes=args.n_modes).to(device)
    tot, non_emb = model.count_parameters()
    print(f"\n{'='*78}", flush=True)
    print(f"Stage 1B [{name}] | n_ops={args.n_ops} (L={args.n_ops+1}) | non_emb={non_emb:,}", flush=True)
    print(f"{'='*78}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    def lr_lambda(s: int) -> float:
        if s < args.warmup:
            return (s + 1) / max(1, args.warmup)
        prog = (s - args.warmup) / max(1, args.steps - args.warmup)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(args.seed + 2000)
    use_bf16 = device.type == "cuda"
    hist = {"step": [], "val_loss": [], "val_all_acc": [], "val_final_acc": []}
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        model.train()
        xb, _, y_all = generate_reversal_batch(args.batch_size, args.n_ops, rng, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if name == "baseline":
                logits = model(xb)["logits"]
                loss = F.cross_entropy(logits.reshape(-1, NUM_STATES), y_all.reshape(-1))
            else:
                T = int(rng.integers(args.t_min, args.t_max + 1))
                out = model(xb, steps=T, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, NUM_STATES), y_all.reshape(-1))
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, NUM_STATES), y_all.reshape(-1))
                loss = 0.3 * l0 + 0.7 * l1 + 0.005 * out["eq_loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            vx, _, vy_all = eval_sets[args.n_ops]
            vr = eval_trajectory(model, vx, vy_all, device, steps=args.t_max)
            hist["step"].append(step)
            hist["val_loss"].append(vr["loss"])
            hist["val_all_acc"].append(vr["all_acc"])
            hist["val_final_acc"].append(vr["final_acc"])
            print(
                f"  step {step:4d}/{args.steps} | val_loss={vr['loss']:.4f} | "
                f"all_acc={vr['all_acc']*100:6.2f}% | final_acc={vr['final_acc']*100:6.2f}% | "
                f"{time.perf_counter()-t0:5.1f}s",
                flush=True,
            )

    extrap = {}
    for n_ops, (vx, _, vy_all) in eval_sets.items():
        eval_t = max(args.t_max, n_ops + 6)
        r_norm = eval_trajectory(model, vx, vy_all, device, steps=eval_t, zero_phi=False)
        entry = {
            "all_acc": r_norm["all_acc"],
            "final_acc": r_norm["final_acc"],
            "loss": r_norm["loss"],
            "eval_T": eval_t,
        }
        if name == "full":
            r_zero = eval_trajectory(model, vx, vy_all, device, steps=eval_t, zero_phi=True)
            entry["zero_phi_all_acc"] = r_zero["all_acc"]
            entry["zero_phi_final_acc"] = r_zero["final_acc"]
            entry["phi_drop_all"] = r_norm["all_acc"] - r_zero["all_acc"]
            entry["phi_drop_final"] = r_norm["final_acc"] - r_zero["final_acc"]
        extrap[str(n_ops)] = entry

    return {
        "name": name,
        "non_emb_params": non_emb,
        "train_seconds": time.perf_counter() - t0,
        "history": hist,
        "extrap": extrap,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["baseline", "ablation_a", "full"])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--n-ops", type=int, default=12)
    parser.add_argument("--t-min", type=int, default=8)
    parser.add_argument("--t-max", type=int, default=16)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--n-modes", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="runs/stage1b_reversal")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_ops = [args.n_ops, args.n_ops * 2, args.n_ops * 3]
    eval_sets = {n: make_fixed_reversal_dataset(1024, n, seed=8000 + n) for n in eval_ops}

    results = {}
    for name in args.models:
        results[name] = train_model(name, args, eval_sets, device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 104)
    print("STAGE 1B (VARIABLE TRACKING WITH 6 LATE GLOBAL REVERSALS — REVISED TRAJECTORY) SUMMARY")
    print("=" * 104)
    h = (
        f"{'Model':12s} | {'12ops all':>10s} | {'12ops fin':>10s} | "
        f"{'24ops all':>10s} | {'36ops all':>10s} | {'ZeroPhi@12':>11s} | {'PhiDrop@12':>11s}"
    )
    print(h)
    print("-" * len(h))
    for k, r in results.items():
        a12 = r["extrap"][str(eval_ops[0])]["all_acc"] * 100
        f12 = r["extrap"][str(eval_ops[0])]["final_acc"] * 100
        a24 = r["extrap"][str(eval_ops[1])]["all_acc"] * 100
        a36 = r["extrap"][str(eval_ops[2])]["all_acc"] * 100
        zp = r["extrap"][str(eval_ops[0])].get("zero_phi_all_acc")
        dp = r["extrap"][str(eval_ops[0])].get("phi_drop_all")
        zp_s = f"{zp*100:10.2f}%" if zp is not None else "        N/A"
        dp_s = f"{dp*100:+10.2f}%" if dp is not None else "        N/A"
        print(f"{k:12s} | {a12:9.2f}% | {f12:9.2f}% | {a24:9.2f}% | {a36:9.2f}% | {zp_s} | {dp_s}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    colors = {"baseline": "#4B5563", "ablation_a": "#2563EB", "full": "#DC2626"}
    labels = {
        "baseline": "Baseline (6L Bidir TF)",
        "ablation_a": "Ablation A (Z + Bidir FullAttn)",
        "full": "Full PFD-Net v1.2 (Z + Phi + Local Causal W=5)",
    }
    for k, r in results.items():
        axes[0].plot(r["history"]["step"], [a * 100 for a in r["history"]["val_all_acc"]],
                     color=colors[k], lw=2.2, label=labels[k])
    axes[0].set_title("Stage 1B (6 Late Global Reversals, 12 ops) Val Accuracy (%)")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Revised Trajectory Accuracy (%)")
    axes[0].set_ylim(-2, 105)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    x_pos = np.arange(len(eval_ops))
    w = 0.2
    for idx, k in enumerate(results.keys()):
        vals = [results[k]["extrap"][str(n)]["all_acc"] * 100 for n in eval_ops]
        axes[1].bar(x_pos + (idx - 1) * w, vals, width=w, color=colors[k], label=labels[k])
    if "full" in results:
        z_vals = [results["full"]["extrap"][str(n)]["zero_phi_all_acc"] * 100 for n in eval_ops]
        axes[1].bar(x_pos + 2 * w, z_vals, width=w, color="#F59E0B", hatch="//", label="Full PFD-Net (Phi=0)")
    axes[1].set_xticks(x_pos + 0.1)
    axes[1].set_xticklabels([f"{n} ops\n({n//eval_ops[0]}x len)" for n in eval_ops])
    axes[1].set_ylabel("Revised Trajectory Accuracy (%)")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Late Reversal Extrapolation & Red Line 2 (Phi=0)")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_dir / "stage1b_reversal_results.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved plot: {out_dir / 'stage1b_reversal_results.png'}")


if __name__ == "__main__":
    main()
