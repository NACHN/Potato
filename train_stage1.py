"""Milestone 1 / Stage 1A Runner: Non-Solvable Permutation Group Composition (A_5 / S_5).

Trains strictly parameter-matched (~1.33M non-emb) Baseline Transformer, Ablation A,
Ablation B, and Full PFD-Net v1.1 on prefix group composition, then evaluates:
  1. Test-time step extrapolation T in {2, 4, 6, 8, 12, 16, 24, 36, 48}
  2. Sequence length extrapolation L in {1x, 2x, 3x, 4x} * train_len
  3. Per-position wave-front propagation accuracy
  4. Relative state residual convergence ||X^(t) - X^(t-1)|| / ||X^(t)||
  5. Decoupling diagnostics: Linear CKA(X^(T), Z) and Effective Rank(X^(T))
  6. Red Line 2 check: Full PFD-Net with Phi zeroed out at inference
  7. Bytes/Token theoretical memory ledger
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_tf import BaselineTransformer
from diagnostics import effective_rank, linear_cka, plot_stage1_results
from pfd_net import PFDNet
from s5_group import PermutationGroupTask


def build_model(name: str, vocab_size: int, window: int = 5, n_modes: int = 16) -> nn.Module:
    """Instantiate strictly parameter-matched (~1.334M non-emb, within +-0.2%) models."""
    if name == "baseline":
        return BaselineTransformer(
            vocab_size=vocab_size, d_model=128, n_layers=6, n_heads=4, d_ff=408
        )
    if name == "ablation_a":
        return PFDNet(
            vocab_size=vocab_size,
            d_inv=128,
            h_state=128,
            n_heads=4,
            mlp_x_dim=1268,
            mode="ablation_a",
        )
    if name == "ablation_b":
        return PFDNet(
            vocab_size=vocab_size,
            d_inv=128,
            h_state=128,
            h_phi=64,
            n_heads=4,
            n_phi_heads=4,
            n_modes=n_modes,
            mlp_x_dim=1156,
            mlp_phi_dim=256,
            mode="ablation_b",
        )
    if name == "full":
        return PFDNet(
            vocab_size=vocab_size,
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
        )
    raise ValueError(f"Unknown model name: {name}")


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_basic(
    model: nn.Module,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    vocab_size: int,
    device: torch.device,
    eval_steps: int = 12,
    batch_size: int = 256,
    use_bf16: bool = True,
) -> Dict[str, object]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    last_correct = 0
    total_seqs = 0
    pos_correct = np.zeros(val_x.shape[1], dtype=np.int64)

    for i in range(0, val_x.shape[0], batch_size):
        xb = val_x[i : i + batch_size].to(device, non_blocking=True)
        yb = val_y[i : i + batch_size].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            out = model(xb, steps=eval_steps)
            logits = out["logits"]
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))
        eq = (logits.argmax(dim=-1) == yb)
        total_loss += float(loss.item()) * xb.shape[0]
        total_correct += int(eq.sum().item())
        total_tokens += int(yb.numel())
        last_correct += int(eq[:, -1].sum().item())
        pos_correct += eq.sum(dim=0).cpu().numpy()
        total_seqs += int(xb.shape[0])

    return {
        "loss": total_loss / total_seqs,
        "all_acc": total_correct / total_tokens,
        "last_acc": last_correct / total_seqs,
        "pos_acc": (pos_correct / total_seqs).tolist(),
    }


@torch.no_grad()
def evaluate_extrapolation_and_diagnostics(
    model: nn.Module,
    model_name: str,
    vocab_size: int,
    train_len: int,
    eval_sets: Dict[int, tuple[torch.Tensor, torch.Tensor]],
    t_grid: List[int],
    device: torch.device,
    batch_size: int = 256,
    use_bf16: bool = True,
) -> dict:
    model.eval()
    max_t = max(t_grid)
    extrap: Dict[str, dict] = {}
    residuals_in_dist: Dict[str, List[float]] = {}
    zero_phi_eval: Dict[str, dict] = {}

    for L, (vx, vy) in eval_sets.items():
        if model_name == "baseline":
            res = evaluate_basic(model, vx, vy, vocab_size, device, batch_size=batch_size, use_bf16=use_bf16)
            extrap[str(L)] = res
        else:
            correct_by_t = {t: 0 for t in t_grid}
            last_correct_by_t = {t: 0 for t in t_grid}
            pos_correct_by_t = {t: np.zeros(L, dtype=np.int64) for t in t_grid}
            total_tokens = 0
            total_seqs = 0
            x_res_acc = np.zeros(max_t, dtype=np.float64)
            phi_res_acc = np.zeros(max_t, dtype=np.float64)
            n_batches = 0

            for i in range(0, vx.shape[0], batch_size):
                xb = vx[i : i + batch_size].to(device, non_blocking=True)
                yb = vy[i : i + batch_size].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                    out = model(xb, steps=max_t, return_trajectory=True)
                traj = out["traj_logits"]
                for t in t_grid:
                    eq = (traj[t - 1].argmax(dim=-1) == yb)
                    correct_by_t[t] += int(eq.sum().item())
                    last_correct_by_t[t] += int(eq[:, -1].sum().item())
                    pos_correct_by_t[t] += eq.sum(dim=0).cpu().numpy()
                total_tokens += int(yb.numel())
                total_seqs += int(xb.shape[0])
                if L == train_len:
                    x_res_acc += np.array(out["x_residuals"], dtype=np.float64)
                    if out["phi_residuals"]:
                        phi_res_acc += np.array(out["phi_residuals"], dtype=np.float64)
                    n_batches += 1

            extrap[str(L)] = {
                "by_T": {
                    str(t): {
                        "all_acc": correct_by_t[t] / total_tokens,
                        "last_acc": last_correct_by_t[t] / total_seqs,
                        "pos_acc": (pos_correct_by_t[t] / total_seqs).tolist(),
                    }
                    for t in t_grid
                }
            }
            if L == train_len:
                residuals_in_dist = {
                    "x_residuals": (x_res_acc / max(1, n_batches)).tolist(),
                    "phi_residuals": (
                        (phi_res_acc / max(1, n_batches)).tolist()
                        if getattr(model, "use_phi", False)
                        else []
                    ),
                }

    # Decoupling diagnostics on train_len (T=train_len)
    vx0, _ = eval_sets[train_len]
    xb = vx0[:256].to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
        diag_out = model(xb, steps=train_len, return_diagnostics=True)
    cka_val = linear_cka(diag_out["x_final"], diag_out["z_in"])
    erank_val = effective_rank(diag_out["x_final"])

    # Red Line 2 check: zero out Phi at inference for models with Phi
    if getattr(model, "use_phi", False):
        check_lens = [train_len, 2 * train_len]
        for L in check_lens:
            if L not in eval_sets:
                continue
            vx, vy = eval_sets[L]
            c_norm, c_zero, tot = 0, 0, 0
            for i in range(0, vx.shape[0], batch_size):
                xb = vx[i : i + batch_size].to(device)
                yb = vy[i : i + batch_size].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                    p_norm = model(xb, steps=L, zero_phi=False)["logits"].argmax(dim=-1)
                    p_zero = model(xb, steps=L, zero_phi=True)["logits"].argmax(dim=-1)
                c_norm += int((p_norm == yb).sum().item())
                c_zero += int((p_zero == yb).sum().item())
                tot += int(yb.numel())
            zero_phi_eval[str(L)] = {
                "normal_acc": c_norm / tot,
                "zero_phi_acc": c_zero / tot,
                "acc_drop": (c_norm - c_zero) / tot,
            }

    return {
        "extrap": extrap,
        "residuals_in_dist": residuals_in_dist,
        "cka_x_z": cka_val,
        "effective_rank_x": erank_val,
        "zero_phi_sensitivity": zero_phi_eval,
    }


def train_single_model(
    model_name: str,
    task: PermutationGroupTask,
    args: argparse.Namespace,
    eval_sets: Dict[int, tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> dict:
    set_seed(args.seed)
    model = build_model(model_name, task.vocab_size, window=args.window, n_modes=args.n_modes).to(device)
    tot_params, non_emb_params = model.count_parameters()
    print(f"\n{'='*76}", flush=True)
    print(
        f"Training [{model_name}] on {task.group} (V={task.vocab_size}, L={args.train_len}) | "
        f"total={tot_params:,} | non_emb={non_emb_params:,} | B/tok@1024={model.bytes_per_token(1024):,}",
        flush=True,
    )
    print(f"{'='*76}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / max(1, args.warmup)
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    rng = np.random.default_rng(args.seed + 1000)

    history = {"step": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_last_acc": []}
    use_bf16 = device.type == "cuda"
    t0 = time.perf_counter()
    running_loss = 0.0
    running_count = 0

    for step in range(1, args.steps + 1):
        model.train()
        xb, yb = task.generate_batch(args.batch_size, args.train_len, rng, device=device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if model_name == "baseline":
                out = model(xb)
                loss = F.cross_entropy(out["logits"].reshape(-1, task.vocab_size), yb.reshape(-1))
            else:
                T = int(rng.integers(args.t_min, args.t_max + 1))
                out = model(xb, steps=T, return_tail_k=2)
                tail = out["tail_logits"]
                loss_prev = F.cross_entropy(tail[0].reshape(-1, task.vocab_size), yb.reshape(-1))
                loss_last = F.cross_entropy(tail[1].reshape(-1, task.vocab_size), yb.reshape(-1))
                loss = 0.3 * loss_prev + 0.7 * loss_last + args.eq_weight * out["eq_loss"]

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss encountered for {model_name} at step {step}!")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        running_loss += float(loss.item())
        running_count += 1

        if step % args.eval_every == 0 or step == args.steps:
            val_res = evaluate_basic(
                model,
                eval_sets[args.train_len][0],
                eval_sets[args.train_len][1],
                task.vocab_size,
                device,
                eval_steps=args.t_max,
                use_bf16=use_bf16,
            )
            avg_train = running_loss / max(1, running_count)
            running_loss = 0.0
            running_count = 0
            elapsed = time.perf_counter() - t0
            history["step"].append(step)
            history["train_loss"].append(avg_train)
            history["val_loss"].append(val_res["loss"])
            history["val_acc"].append(val_res["all_acc"])
            history["val_last_acc"].append(val_res["last_acc"])
            print(
                f"  step {step:5d}/{args.steps} | train_loss={avg_train:.4f} | "
                f"val_loss={val_res['loss']:.4f} | val_acc={val_res['all_acc']*100:6.2f}% | "
                f"last_acc={val_res['last_acc']*100:6.2f}% | {elapsed:5.1f}s",
                flush=True,
            )

    train_seconds = time.perf_counter() - t0

    ckpt_dir = Path(args.out_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"{model_name}.pt")

    t_grid = [2, 4, 6, 8, 12, 16, 24, 36, 48]
    eval_lengths = sorted(eval_sets.keys())
    diag = evaluate_extrapolation_and_diagnostics(
        model, model_name, task.vocab_size, args.train_len, eval_sets, t_grid, device, use_bf16=use_bf16
    )

    return {
        "model_name": model_name,
        "group": task.group,
        "train_len": args.train_len,
        "t_min": args.t_min,
        "t_max": args.t_max,
        "total_params": tot_params,
        "non_emb_params": non_emb_params,
        "train_seconds": train_seconds,
        "bytes_per_token": {str(n): model.bytes_per_token(n) for n in [12, 256, 1024, 4096]},
        "eval_lengths": eval_lengths,
        "t_grid": t_grid,
        "history": history,
        **diag,
    }


def print_summary(results: Dict[str, dict]) -> None:
    ref = next(iter(results.values()))
    L0 = ref["train_len"]
    L2, L3, L4 = 2 * L0, 3 * L0, 4 * L0
    print("\n" + "=" * 102)
    print(f"STAGE 1A ({ref['group']} GROUP COMPOSITION, train L={L0}, T=[{ref['t_min']},{ref['t_max']}]) SUMMARY")
    print("=" * 102)
    header = (
        f"{'Model':12s} | {'NonEmb':>9s} | {f'L={L0}(T={L0})':>10s} | {f'L={L2}(T={L0})':>10s} | "
        f"{f'L={L2}(T={L2})':>10s} | {f'L={L3}(T={L3})':>10s} | {f'L={L4}(T={L4})':>10s} | {'CKA':>5s} | {'eRank':>5s}"
    )
    print(header)
    print("-" * len(header))
    for name, r in results.items():
        if name == "baseline":
            a0 = r["extrap"][str(L0)]["all_acc"] * 100
            a2_0 = r["extrap"][str(L2)]["all_acc"] * 100
            a2_2 = a2_0
            a3_3 = r["extrap"][str(L3)]["all_acc"] * 100
            a4_4 = r["extrap"][str(L4)]["all_acc"] * 100
        else:
            a0 = r["extrap"][str(L0)]["by_T"][str(L0)]["all_acc"] * 100
            a2_0 = r["extrap"][str(L2)]["by_T"][str(L0)]["all_acc"] * 100
            a2_2 = r["extrap"][str(L2)]["by_T"][str(L2)]["all_acc"] * 100
            a3_3 = r["extrap"][str(L3)]["by_T"][str(L3)]["all_acc"] * 100
            a4_4 = r["extrap"][str(L4)]["by_T"][str(L4)]["all_acc"] * 100
        print(
            f"{name:12s} | {r['non_emb_params']:9,d} | {a0:9.2f}% | {a2_0:9.2f}% | "
            f"{a2_2:9.2f}% | {a3_3:9.2f}% | {a4_4:9.2f}% | {r['cka_x_z']:5.3f} | {r['effective_rank_x']:5.1f}"
        )

    if "full" in results and results["full"]["zero_phi_sensitivity"]:
        print("\nRed Line 2 Check (Full PFD-Net Phi-Zeroing Sensitivity):")
        for L_str, z in results["full"]["zero_phi_sensitivity"].items():
            print(
                f"  L={L_str}: normal={z['normal_acc']*100:.2f}% | "
                f"zero_phi={z['zero_phi_acc']*100:.2f}% | drop={z['acc_drop']*100:+.2f}%"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", type=str, default="A5", choices=["A5", "S5"])
    parser.add_argument("--models", nargs="+", default=["baseline", "ablation_a", "ablation_b", "full"])
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-len", type=int, default=12)
    parser.add_argument("--t-min", type=int, default=6)
    parser.add_argument("--t-max", type=int, default=12)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--n-modes", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup", type=int, default=250)
    parser.add_argument("--eq-weight", type=float, default=0.005)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-samples", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="runs/stage1_a5")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    task = PermutationGroupTask(args.group)
    eval_lengths = [args.train_len * k for k in (1, 2, 3, 4)]
    eval_sets = {
        L: task.make_fixed_dataset(args.eval_samples, L, seed=9000 + L) for L in eval_lengths
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, dict] = {}
    for model_name in args.models:
        results[model_name] = train_single_model(model_name, task, args, eval_sets, device)

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print_summary(results)

    if len(results) >= 2 and ("full" in results or "ablation_a" in results):
        plots = plot_stage1_results(results, out_dir)
        print("\nSaved diagnostic plots:")
        for p in plots:
            print(f"  - {p}")


if __name__ == "__main__":
    main()
