"""Stage 3 v1.4 Experiment: Invariant Landscape Upgrades (embeddingcheck.md).

Evaluates three Causal PFD-Net v1.4 models on the exact same TinyStories
13.11M-token stream as baseline_15m (15.74M total, 14.16M active ops = 1.00x TF):

  1. v14_a_wideZ_conv:       10.10M total, 0.93x FLOPs | d_inv=768, 1D-Conv composer, sphere+unif, untied E_in!=E_out
  2. v14_b_engramZ_eqflops:  14.49M total, 0.95x FLOPs | + O(1) causal Bigram molecular table (16k x 256), Decode 14.4MB/tok!
  3. v14_c_engramZ_T4:       15.70M total, 1.59x FLOPs | T in [3,5] (mean 4), h_state=384, Decode 17.4MB/tok!

Notice v14_b_engramZ_eqflops has STRICTLY FEWER total parameters (14.49M < 15.74M),
STRICTLY LESS active FLOPs (0.95x < 1.00x), and 5.7x LOWER Decode HBM bandwidth @ 4k
than baseline_15m!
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
import torch.nn.functional as F
from tokenizers import Tokenizer

from causal_pfd_net import verify_strict_causality
from causal_pfd_v14 import CausalPFDLMv14
from train_stage3_lm import evaluate_ppl, generate_text, sample_lm_batch


V14_SPECS = {
    "v14_a_wideZ_conv": {
        "t_min": 2,
        "t_max": 4,
        "eval_t": 3,
        "micro_batch": 16,
        "grad_accum": 2,
        "unif_weight": 0.01,
        "kwargs": dict(
            d_inv=768, h_state=320, h_phi=128, n_heads=5, n_phi_heads=4,
            n_modes=32, chunk_size=32, window=64, mlp_x_dim=2176, mlp_phi_dim=256,
            default_steps=3, conv_kernel=4, bigram_buckets=0, out_dim=384,
        ),
    },
    "v14_b_engramZ_eqflops": {
        "t_min": 2,
        "t_max": 4,
        "eval_t": 3,
        "micro_batch": 16,
        "grad_accum": 2,
        "unif_weight": 0.01,
        "kwargs": dict(
            d_inv=768, h_state=320, h_phi=128, n_heads=5, n_phi_heads=4,
            n_modes=32, chunk_size=32, window=64, mlp_x_dim=2176, mlp_phi_dim=256,
            default_steps=3, conv_kernel=4, bigram_buckets=16384, bigram_dim=256, out_dim=384,
        ),
    },
    "v14_c_engramZ_T4": {
        "t_min": 3,
        "t_max": 5,
        "eval_t": 4,
        "micro_batch": 16,
        "grad_accum": 2,
        "unif_weight": 0.01,
        "kwargs": dict(
            d_inv=768, h_state=384, h_phi=160, n_heads=6, n_phi_heads=4,
            n_modes=32, chunk_size=32, window=64, mlp_x_dim=2176, mlp_phi_dim=320,
            default_steps=4, conv_kernel=4, bigram_buckets=16384, bigram_dim=256, out_dim=384,
        ),
    },
}


def train_and_eval_v14(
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
    model = CausalPFDLMv14(vocab_size=vocab_size, **spec["kwargs"]).to(device)
    leak = verify_strict_causality(model, seq_len=96, steps=spec["eval_t"])

    b = model.count_parameters_breakdown()
    t_min, t_max, eval_t = spec["t_min"], spec["t_max"], spec["eval_t"]
    mean_t = 0.5 * (t_min + t_max)
    active_ops = model.active_ops_per_token(mean_t)
    mb, ga = spec["micro_batch"], spec["grad_accum"]
    tok_per_step = mb * ga * seq_len

    print(f"\n{'='*94}", flush=True)
    print(
        f"Training [{name}] | total={b['total']/1e6:.2f}M | dyn={b['iterated_dyn']/1e6:.2f}M | "
        f"lookup={b['lookup_o1']/1e6:.2f}M | T=[{t_min},{t_max}] | active={active_ops/1e6:.2f}M "
        f"({active_ops/14162304:.2f}x TF) | B/tok@4k={model.bytes_per_token(4096)/1e6:.2f}MB | leak={leak:.1e}",
        flush=True,
    )
    print(f"{'='*94}", flush=True)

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
        for g_idx in range(ga):
            xb, yb = sample_lm_batch(train_data, mb, seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                T = int(rng.integers(t_min, t_max + 1)) if t_max > t_min else t_min
                out = model(xb, steps=T, return_tail_k=2, compute_unif=(g_idx == 0))
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, vocab_size), yb.reshape(-1))
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, vocab_size), yb.reshape(-1))
                loss = 0.3 * l0 + 0.7 * l1 + 0.002 * out["eq_loss"]
                if "unif_loss" in out:
                    loss = loss + spec["unif_weight"] * out["unif_loss"]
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

    t_grid = [2, 3, 4, 6, 8]
    t_scaling = {
        str(t): evaluate_ppl(model, val_data, 256, device, steps=t, n_batches=32, batch_size=16)
        for t in t_grid
    }
    len_extrap = {}
    for L, bs in [(256, 16), (512, 8), (1024, 4)]:
        len_extrap[str(L)] = evaluate_ppl(model, val_data, L, device, steps=eval_t, n_batches=24, batch_size=bs)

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
        "total_params": b["total"],
        "iterated_dyn_params": b["iterated_dyn"],
        "lookup_params": b["lookup_o1"],
        "active_ops": active_ops,
        "flops_ratio_vs_tf": active_ops / 14162304.0,
        "t_min": t_min,
        "t_max": t_max,
        "eval_t": eval_t,
        "train_seconds": train_seconds,
        "bytes_per_token": bpt,
        "history": hist,
        "t_scaling_256": t_scaling,
        "len_extrap": len_extrap,
        "phi_ablation": phi_ablation,
        "samples": samples,
    }


def plot_v14(all_res: Dict[str, dict], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    colors = {
        "baseline_15m": "#374151",
        "eqflops_T3_lowphi": "#9CA3AF",
        "eqflops_T2_midphi": "#6B7280",
        "v14_a_wideZ_conv": "#2563EB",
        "v14_b_engramZ_eqflops": "#059669",
        "v14_c_engramZ_T4": "#DC2626",
        "pfd_v13_equal": "#991B1B",
    }
    labels = {
        "baseline_15m": "Baseline 8L TF (15.7M, 1.00x FLOPs)",
        "eqflops_T3_lowphi": "v1.3 T=3 LowPhi (6.3M, 1.00x FLOPs)",
        "eqflops_T2_midphi": "v1.3 T=2 MidPhi (8.7M, 1.00x FLOPs)",
        "v14_a_wideZ_conv": "v1.4a WideZ+Conv (10.1M, 0.93x FLOPs)",
        "v14_b_engramZ_eqflops": "v1.4b +EngramZ (14.5M, 0.95x FLOPs)",
        "v14_c_engramZ_T4": "v1.4c +EngramZ T=4 (15.7M, 1.59x FLOPs)",
        "pfd_v13_equal": "v1.3 Equal T=6 (15.7M, 6.00x FLOPs)",
    }

    # Panel 1: Val PPL vs Tokens
    for k, r in all_res.items():
        ls = "--" if k in ("baseline_15m", "pfd_v13_equal", "eqflops_T3_lowphi", "eqflops_T2_midphi") else "-"
        lw = 2.4 if k.startswith("v14_") else 1.8
        axes[0].plot(r["history"]["tokens_m"], r["history"]["val_ppl"],
                     color=colors.get(k, "#000"), ls=ls, lw=lw, marker="o", ms=3.5, label=labels.get(k, k))
    axes[0].set_title("TinyStories Val PPL vs. Training Tokens (v1.4 Breakthrough)")
    axes[0].set_xlabel("Training Tokens (Millions)")
    axes[0].set_ylabel("Validation PPL (lower is better)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.2)

    # Panel 2: Compute vs Quality Pareto (N=256 and N=1024)
    for k, r in all_res.items():
        fx = r["flops_ratio_vs_tf"]
        p256 = r["len_extrap"]["256"]["ppl"]
        p1024 = r["len_extrap"]["1024"]["ppl"]
        c = colors.get(k, "#000")
        axes[1].scatter([fx], [p256], color=c, s=90, marker="o", zorder=5)
        axes[1].scatter([fx], [p1024], color=c, s=90, marker="^", zorder=5)
        axes[1].plot([fx, fx], [p256, p1024], color=c, lw=1.3, ls=":", alpha=0.7)
        axes[1].annotate(k.replace("_engramZ", "").replace("eqflops_", "v13_"),
                         (fx, p256), textcoords="offset points", xytext=(5, -3), fontsize=7.2, color=c)
    axes[1].scatter([], [], color="#444", marker="o", s=65, label="N=256 (1x len)")
    axes[1].scatter([], [], color="#444", marker="^", s=65, label="N=1024 (4x len)")
    axes[1].set_title("Compute-Quality Pareto: Active FLOPs (vs 8L TF) vs PPL")
    axes[1].set_xlabel("Active Non-Lookup FLOPs Ratio vs 8L Transformer")
    axes[1].set_ylabel("Validation PPL")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    # Panel 3: Decode Bandwidth @4k vs PPL@1024 & PPL@256
    for k, r in all_res.items():
        mb = r["bytes_per_token"]["4096"] / 1e6
        p256 = r["len_extrap"]["256"]["ppl"]
        p1024 = r["len_extrap"]["1024"]["ppl"]
        c = colors.get(k, "#000")
        axes[2].scatter([mb], [p256], color=c, s=90, marker="o", zorder=5)
        axes[2].scatter([mb], [p1024], color=c, s=90, marker="^", zorder=5)
        axes[2].plot([mb, mb], [p256, p1024], color=c, lw=1.3, ls=":", alpha=0.7)
        axes[2].annotate(k.replace("_engramZ", "").replace("eqflops_", "v13_"),
                         (mb, p1024), textcoords="offset points", xytext=(4, 2), fontsize=7.2, color=c)
    axes[2].set_title("Memory-Wall Pareto: Decode MB/tok (@4k) vs PPL")
    axes[2].set_xlabel("FP16 Decode Read Bandwidth at N=4096 (MB/token)")
    axes[2].set_ylabel("Validation PPL (lower-left is better)")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    p = out_dir / "v14_pareto_breakthrough.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path("data/tinystories")
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")

    out_dir = Path("runs/exp_v14_landscape")
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.json"

    results: Dict[str, dict] = {}
    for name, spec in V14_SPECS.items():
        results[name] = train_and_eval_v14(name, spec, train_data, val_data, tok, device, out_dir)
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    # Merge reference models for comparison table & Pareto plots
    all_res: Dict[str, dict] = {}
    s3_path = Path("runs/stage3_tinystories/results.json")
    ff_path = Path("runs/exp_flops_field/results.json")
    if s3_path.exists():
        s3 = json.loads(s3_path.read_text(encoding="utf-8"))
        b = dict(s3["baseline_15m"])
        b["flops_ratio_vs_tf"] = 1.0
        all_res["baseline_15m"] = b
    if ff_path.exists():
        ff = json.loads(ff_path.read_text(encoding="utf-8"))
        for k in ("eqflops_T3_lowphi", "eqflops_T2_midphi"):
            if k in ff:
                all_res[k] = ff[k]
    all_res.update(results)
    if s3_path.exists():
        s3 = json.loads(s3_path.read_text(encoding="utf-8"))
        p6 = dict(s3["pfd_v13_equal"])
        p6["flops_ratio_vs_tf"] = (p6["non_emb_params"] * 6.0) / 14162304.0
        all_res["pfd_v13_equal"] = p6

    with open(out_dir / "samples.txt", "w", encoding="utf-8") as f:
        for name, r in results.items():
            f.write(f"{'='*72}\nMODEL: {name} | Total={r['total_params']/1e6:.2f}M | FLOPs={r['flops_ratio_vs_tf']:.2f}x | PPL@256={r['len_extrap']['256']['ppl']:.2f}\n{'='*72}\n")
            for idx, s in enumerate(r["samples"]):
                f.write(f"\n[Sample {idx+1}]\n{s}\n")
            f.write("\n")

    print("\n" + "=" * 124)
    print("CAUSAL PFD-NET v1.4 (INVARIANT LANDSCAPE UPGRADE) SUMMARY — TinyStories 13.11M tokens")
    print("=" * 124)
    h = (
        f"{'Model':23s} | {'Total':>7s} | {'FLOPs':>6s} | {'PPL@256':>7s} | {'PPL@512':>7s} | "
        f"{'PPL@1024':>8s} | {'PhiOff@1k':>9s} | {'MB@4k':>7s} | {'Time':>6s}"
    )
    print(h)
    print("-" * len(h))
    for k, r in all_res.items():
        tot_m = r["total_params"] / 1e6
        fl = r["flops_ratio_vs_tf"]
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
            f"{k:23s} | {tot_m:6.2f}M | {fl:5.2f}x | {p256:7.2f} | {p512:7.2f} | "
            f"{p1024:8.2f} | {poff_s} | {mb4k:6.1f}M | {ts:5.0f}s"
        )

    p = plot_v14(all_res, out_dir)
    print(f"\nSaved Pareto plot: {p}")


if __name__ == "__main__":
    main()
