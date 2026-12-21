"""Stage 3 Deep-Dive: Equal-FLOPs, Short-T Extrapolation, and High-Dim Potential Field Phi.

Tests four targeted Causal PFD-Net v1.3 configurations on the exact same
TinyStories 13.11M-token stream as baseline_15m (14.16M active ops/tok):

  1. eqflops_T2_midphi:   non_emb=7.09M, fixed T=2       -> 1.00x FLOPs, Phi=48x256 (12.3K)
  2. eqflops_T3_lowphi:   non_emb=4.73M, T in [2,4] (3)  -> 1.00x FLOPs, Phi=16x96  ( 1.5K)
  3. eqflops_T3_highphi:  non_emb=4.72M, T in [2,4] (3)  -> 1.00x FLOPs, Phi=64x384 (24.6K, h_phi > h_state!)
  4. v13_T4_highphi_14m:  non_emb=14.16M, T in [3,5] (4) -> 4.00x FLOPs (-33% vs T=6), Phi=64x512 (32.8K)

Directly compares against saved baseline_15m (1.00x FLOPs, PPL@256=8.21, @1024=12.10)
and pfd_v13_equal (6.00x FLOPs, Phi=48x256, PPL@256=7.97, @1024=7.91).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from causal_pfd_net import verify_strict_causality
from causal_pfd_v13 import CausalPFDLMv13
from train_stage3_lm import evaluate_ppl, generate_text, sample_lm_batch


MODEL_SPECS = {
    "eqflops_T2_midphi": {
        "t_min": 2,
        "t_max": 2,
        "eval_t": 2,
        "micro_batch": 16,
        "grad_accum": 2,
        "kwargs": dict(
            d_inv=384, h_state=384, h_phi=256, n_heads=6, n_phi_heads=4,
            n_modes=48, chunk_size=32, window=64, mlp_x_dim=2688, mlp_phi_dim=512, default_steps=2,
        ),
    },
    "eqflops_T3_lowphi": {
        "t_min": 2,
        "t_max": 4,
        "eval_t": 3,
        "micro_batch": 16,
        "grad_accum": 2,
        "kwargs": dict(
            d_inv=384, h_state=320, h_phi=96, n_heads=5, n_phi_heads=3,
            n_modes=16, chunk_size=32, window=64, mlp_x_dim=2560, mlp_phi_dim=192, default_steps=3,
        ),
    },
    "eqflops_T3_highphi": {
        "t_min": 2,
        "t_max": 4,
        "eval_t": 3,
        "micro_batch": 16,
        "grad_accum": 2,
        "kwargs": dict(
            d_inv=384, h_state=256, h_phi=384, n_heads=4, n_phi_heads=6,
            n_modes=64, chunk_size=32, window=64, mlp_x_dim=1408, mlp_phi_dim=448, default_steps=3,
        ),
    },
    "v13_T4_highphi_14m": {
        "t_min": 3,
        "t_max": 5,
        "eval_t": 4,
        "micro_batch": 8,
        "grad_accum": 4,
        "kwargs": dict(
            d_inv=384, h_state=512, h_phi=512, n_heads=8, n_phi_heads=8,
            n_modes=64, chunk_size=32, window=64, mlp_x_dim=3456, mlp_phi_dim=1024, default_steps=4,
        ),
    },
}


def train_and_eval(
    name: str,
    spec: dict,
    train_data: np.memmap,
    val_data: np.memmap,
    tok: Tokenizer,
    device: torch.device,
    out_dir: Path,
    steps: int = 1600,
    seq_len: int = 256,
    lr: float = 8e-4,
    warmup: int = 150,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    vocab_size = tok.get_vocab_size()
    model = CausalPFDLMv13(vocab_size=vocab_size, **spec["kwargs"]).to(device)
    leak = verify_strict_causality(model, seq_len=96, steps=spec["eval_t"])

    tot, non_emb = model.count_parameters()
    t_min, t_max, eval_t = spec["t_min"], spec["t_max"], spec["eval_t"]
    mean_t = 0.5 * (t_min + t_max)
    active_ops = int(round(non_emb * mean_t))
    phi_floats = spec["kwargs"]["n_modes"] * spec["kwargs"]["h_phi"]
    mb, ga = spec["micro_batch"], spec["grad_accum"]
    tok_per_step = mb * ga * seq_len

    print(f"\n{'='*90}", flush=True)
    print(
        f"Training [{name}] | non_emb={non_emb:,} | T=[{t_min},{t_max}] (mean {mean_t:.1f}) | "
        f"active_ops={active_ops/1e6:.2f}M ({active_ops/14162304:.2f}x TF) | "
        f"Phi={spec['kwargs']['n_modes']}x{spec['kwargs']['h_phi']} ({phi_floats:,}f) | leak={leak:.1e}",
        flush=True,
    )
    print(f"{'='*90}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return (s + 1) / max(1, warmup)
        prog = (s - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(seed + 777)
    use_bf16 = device.type == "cuda"
    hist = {"step": [], "tokens_m": [], "train_loss": [], "val_loss": [], "val_ppl": []}
    t0 = time.perf_counter()
    running_loss, running_n = 0.0, 0

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(ga):
            xb, yb = sample_lm_batch(train_data, mb, seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                T = int(rng.integers(t_min, t_max + 1)) if t_max > t_min else t_min
                if T >= 2 and t_max > t_min:
                    out = model(xb, steps=T, return_tail_k=2)
                    l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, vocab_size), yb.reshape(-1))
                    l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, vocab_size), yb.reshape(-1))
                    loss = 0.3 * l0 + 0.7 * l1 + 0.002 * out["eq_loss"]
                else:
                    out = model(xb, steps=T, return_tail_k=1)
                    loss = F.cross_entropy(out["logits"].reshape(-1, vocab_size), yb.reshape(-1)) + 0.002 * out["eq_loss"]
            (loss / ga).backward()
            step_loss += float(loss.item()) / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running_loss += step_loss
        running_n += 1

        if step % 200 == 0 or step == steps:
            vr = evaluate_ppl(model, val_data, seq_len, device, steps=eval_t, n_batches=24, batch_size=16)
            tr_l = running_loss / max(1, running_n)
            running_loss, running_n = 0.0, 0
            tok_m = step * tok_per_step / 1e6
            hist["step"].append(step)
            hist["tokens_m"].append(tok_m)
            hist["train_loss"].append(tr_l)
            hist["val_loss"].append(vr["loss"])
            hist["val_ppl"].append(vr["ppl"])
            print(
                f"  step {step:4d}/{steps} ({tok_m:5.2f}M tok) | train_loss={tr_l:.4f} | "
                f"val_loss={vr['loss']:.4f} | val_ppl(T={eval_t})={vr['ppl']:6.2f} | {time.perf_counter()-t0:5.1f}s",
                flush=True,
            )

    train_seconds = time.perf_counter() - t0
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"{name}.pt")

    # Test-time T scaling at N=256
    t_grid = [2, 3, 4, 6, 8]
    t_scaling = {
        str(t): evaluate_ppl(model, val_data, 256, device, steps=t, n_batches=32, batch_size=16)
        for t in t_grid
    }

    # Length extrapolation at N in {256, 512, 1024} (evaluated at eval_t AND best T)
    len_extrap = {}
    for L, bs in [(256, 16), (512, 8), (1024, 4)]:
        len_extrap[str(L)] = evaluate_ppl(model, val_data, L, device, steps=eval_t, n_batches=24, batch_size=bs)

    # Red Line 2 on real language: Phi=0 at N=512 and N=1024
    phi_ablation = {}
    for L, bs in [(512, 8), (1024, 4)]:
        r_on = len_extrap[str(L)]
        r_off = evaluate_ppl(model, val_data, L, device, steps=eval_t, zero_phi=True, n_batches=24, batch_size=bs)
        phi_ablation[str(L)] = {
            "ppl_normal": r_on["ppl"],
            "ppl_zero_phi": r_off["ppl"],
            "ppl_delta": r_off["ppl"] - r_on["ppl"],
            "loss_delta": r_off["loss"] - r_on["loss"],
        }

    prompts = [
        "Once upon a time, there was a little girl named Lily who",
        "One sunny day, a big dog named Max found a",
    ]
    samples = [generate_text(model, tok, p, device, max_new_tokens=110, steps=eval_t, seed=42 + idx)
               for idx, p in enumerate(prompts)]

    bpt = {str(n): model.bytes_per_token(n) for n in (256, 1024, 4096)}
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "name": name,
        "total_params": tot,
        "non_emb_params": non_emb,
        "t_min": t_min,
        "t_max": t_max,
        "eval_t": eval_t,
        "mean_t": mean_t,
        "active_ops": active_ops,
        "flops_ratio_vs_tf": active_ops / 14162304.0,
        "phi_shape": f"{spec['kwargs']['n_modes']}x{spec['kwargs']['h_phi']}",
        "phi_floats": phi_floats,
        "train_seconds": train_seconds,
        "bytes_per_token": bpt,
        "history": hist,
        "t_scaling_256": t_scaling,
        "len_extrap": len_extrap,
        "phi_ablation": phi_ablation,
        "samples": samples,
    }


def plot_results(all_res: Dict[str, dict], out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2))

    colors = {
        "baseline_15m": "#374151",
        "pfd_v13_equal": "#991B1B",
        "eqflops_T2_midphi": "#059669",
        "eqflops_T3_lowphi": "#60A5FA",
        "eqflops_T3_highphi": "#1D4ED8",
        "v13_T4_highphi_14m": "#DC2626",
    }
    labels = {
        "baseline_15m": "Baseline 8L TF (1.0x FLOPs, 14.2M)",
        "eqflops_T2_midphi": "PFD T=2 MidPhi (1.0x FLOPs, 7.1M)",
        "eqflops_T3_lowphi": "PFD T=3 LowPhi 16x96 (1.0x FLOPs, 4.7M)",
        "eqflops_T3_highphi": "PFD T=3 HighPhi 64x384 (1.0x FLOPs, 4.7M)",
        "v13_T4_highphi_14m": "PFD T=4 HighPhi 64x512 (4.0x FLOPs, 14.2M)",
        "pfd_v13_equal": "PFD T=6 MidPhi 48x256 (6.0x FLOPs, 14.1M)",
    }

    # Panel 1: Val PPL vs Tokens
    ax = axes[0, 0]
    for k, r in all_res.items():
        ls = "--" if k in ("baseline_15m", "pfd_v13_equal") else "-"
        ax.plot(r["history"]["tokens_m"], r["history"]["val_ppl"],
                color=colors.get(k, "#000"), ls=ls, lw=2.2, marker="o", ms=3.5, label=labels.get(k, k))
    ax.set_title("TinyStories Val PPL vs. Training Tokens")
    ax.set_xlabel("Training Tokens (Millions)")
    ax.set_ylabel("Validation PPL (lower is better)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6)

    # Panel 2: Pareto Frontier — Active Compute (FLOPs ratio) vs PPL@256 and PPL@1024
    ax = axes[0, 1]
    for k, r in all_res.items():
        fx = r["flops_ratio_vs_tf"]
        p256 = r["len_extrap"]["256"]["ppl"]
        p1024 = r["len_extrap"]["1024"]["ppl"]
        c = colors.get(k, "#000")
        ax.scatter([fx], [p256], color=c, s=95, marker="o", zorder=5)
        ax.scatter([fx], [p1024], color=c, s=95, marker="^", zorder=5)
        ax.plot([fx, fx], [p256, p1024], color=c, lw=1.4, ls=":", alpha=0.7)
        ax.annotate(k.replace("eqflops_", "eq_"), (fx, p256), textcoords="offset points",
                    xytext=(6, -4), fontsize=7.5, color=c)
    ax.scatter([], [], color="#555", marker="o", s=70, label="N=256 (1x len)")
    ax.scatter([], [], color="#555", marker="^", s=70, label="N=1024 (4x len)")
    ax.set_title("Compute-Quality Pareto: Active FLOPs (vs 8L TF) vs. PPL")
    ax.set_xlabel("Active Non-Emb Param-Ops Ratio vs. 8L Transformer")
    ax.set_ylabel("Validation PPL (lower is better)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Length Extrapolation Bar Chart (N=256, 512, 1024)
    ax = axes[1, 0]
    keys = list(all_res.keys())
    lens = ["256", "512", "1024"]
    x_pos = np.arange(len(lens))
    w = 0.82 / len(keys)
    for idx, k in enumerate(keys):
        vals = [all_res[k]["len_extrap"][L]["ppl"] for L in lens]
        off = (idx - (len(keys) - 1) / 2.0) * w
        ax.bar(x_pos + off, vals, width=w, color=colors.get(k, "#000"), label=labels.get(k, k))
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["N=256 (1x)", "N=512 (2x)", "N=1024 (4x)"])
    ax.set_ylabel("Validation PPL")
    ax.set_title("Context Length Extrapolation (Equal-FLOPs & High-Dim Phi)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.0)

    # Panel 4: Short-T Test-Time Extrapolation (T in {2, 3, 4, 6, 8})
    ax = axes[1, 1]
    t_grid = [2, 3, 4, 6, 8]
    for k in ["eqflops_T2_midphi", "eqflops_T3_lowphi", "eqflops_T3_highphi", "v13_T4_highphi_14m"]:
        if k not in all_res:
            continue
        ppls = [all_res[k]["t_scaling_256"][str(t)]["ppl"] for t in t_grid]
        ax.plot(t_grid, ppls, color=colors[k], lw=2.2, marker="o", ms=5, label=labels[k])
    if "baseline_15m" in all_res:
        ax.axhline(all_res["baseline_15m"]["len_extrap"]["256"]["ppl"], color=colors["baseline_15m"],
                   ls="--", lw=2, label=labels["baseline_15m"])
    ax.set_title("Short-T Training -> Test-Time Step Extrapolation (N=256)")
    ax.set_xlabel("Test Evolution Steps T")
    ax.set_ylabel("Validation PPL")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    fig.tight_layout()
    p = out_dir / "pareto_flops_and_field.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path("data/tinystories")
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")

    out_dir = Path("runs/exp_flops_field")
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.json"

    results: Dict[str, dict] = {}
    for name, spec in MODEL_SPECS.items():
        results[name] = train_and_eval(name, spec, train_data, val_data, tok, device, out_dir)
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    # Load baseline_15m & pfd_v13_equal from Stage 3 for unified comparison
    all_res: Dict[str, dict] = {}
    s3_path = Path("runs/stage3_tinystories/results.json")
    if s3_path.exists():
        with open(s3_path, "r", encoding="utf-8") as f:
            s3 = json.load(f)
        if "baseline_15m" in s3:
            b = dict(s3["baseline_15m"])
            b["flops_ratio_vs_tf"] = 1.0
            b["phi_shape"] = "KV-Cache"
            b["mean_t"] = 8.0
            all_res["baseline_15m"] = b
    all_res.update(results)
    if s3_path.exists():
        with open(s3_path, "r", encoding="utf-8") as f:
            s3 = json.load(f)
        if "pfd_v13_equal" in s3:
            p6 = dict(s3["pfd_v13_equal"])
            p6["flops_ratio_vs_tf"] = (p6["non_emb_params"] * 6.0) / 14162304.0
            p6["phi_shape"] = "48x256"
            p6["mean_t"] = 6.0
            all_res["pfd_v13_equal"] = p6

    # Save samples
    with open(out_dir / "samples.txt", "w", encoding="utf-8") as f:
        for name, r in results.items():
            f.write(f"{'='*72}\nMODEL: {name} | FLOPs={r['flops_ratio_vs_tf']:.2f}x | Phi={r['phi_shape']} | PPL@256={r['len_extrap']['256']['ppl']:.2f}\n{'='*72}\n")
            for idx, s in enumerate(r["samples"]):
                f.write(f"\n[Sample {idx+1}]\n{s}\n")
            f.write("\n")

    # Summary table
    print("\n" + "=" * 124)
    print("EQUAL-FLOPS, SHORT-T & HIGH-DIM POTENTIAL FIELD SUMMARY (TinyStories 13.11M tokens)")
    print("=" * 124)
    h = (
        f"{'Model':20s} | {'NonEmb':>8s} | {'FLOPs':>6s} | {'PhiShape':>9s} | "
        f"{'PPL@256':>7s} | {'PPL@512':>7s} | {'PPL@1024':>8s} | {'PhiOff@1k':>9s} | {'MB@4k':>7s} | {'Time':>6s}"
    )
    print(h)
    print("-" * len(h))
    for k, r in all_res.items():
        ne_m = r["non_emb_params"] / 1e6
        fl = r["flops_ratio_vs_tf"]
        ps = r["phi_shape"]
        p256 = r["len_extrap"]["256"]["ppl"]
        p512 = r["len_extrap"]["512"]["ppl"]
        p1024 = r["len_extrap"]["1024"]["ppl"]
        poff = r.get("phi_ablation", {}).get("1024", {}).get("ppl_zero_phi")
        if poff is None:
            poff = r.get("phi_ablation", {}).get("512", {}).get("ppl_zero_phi")
        poff_s = f"{poff:9.2f}" if poff is not None else "      N/A"
        mb4k = r["bytes_per_token"]["4096"] / 1e6
        ts = r["train_seconds"]
        print(
            f"{k:20s} | {ne_m:7.2f}M | {fl:5.2f}x | {ps:>9s} | "
            f"{p256:7.2f} | {p512:7.2f} | {p1024:8.2f} | {poff_s} | {mb4k:6.1f}M | {ts:5.0f}s"
        )

    p = plot_results(all_res, out_dir)
    print(f"\nSaved Pareto plot: {p}")


if __name__ == "__main__":
    main()
