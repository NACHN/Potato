"""Step 3B: Strict Same-Data 35M Small LLM Baseline Comparison (FineWeb-Edu 164M tokens).

Trains equal-parameter (~34.9M total / ~26.5M non-emb) reviewer baselines on the EXACT same
`data/small_llm/pretrain_train.bin` (163.84M tokens, 16k BPE, N_train=512, AdamW lr=6e-4)
and evaluates on the EXACT same `pretrain_val_fw.bin` batches at 1x/2x/4x/8x lengths
(N = 512, 1024, 2048, 4096) to compare head-to-head against our trained 35M PFD-Net v2.0.

Supported baselines:
  - llama_35m : 8L Llama-style Global RoPE Transformer (34.87M, B/tok@4k = 136.86 MB)
  - swa_35m   : 8L Sliding-Window Attention Transformer W=64 (34.87M, B/tok@4k = 70.80 MB)
  - gla_35m   : 8L Gated Linear Attention / Mamba-2 SSD (34.90M, B/tok@4k = 70.33 MB)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from causal_pfd_net import BaselineLM, verify_strict_causality
from causal_pfd_v2 import CausalPFDLMv2
from reviewer_baselines import GLALM, SWATransformerLM
from train_small_llm import sample_pretrain_batch


def build_baseline(name: str) -> nn.Module:
    if name == "llama_35m":
        return BaselineLM(vocab_size=16384, d_model=512, n_layers=8, n_heads=8, d_ff=1472)
    if name == "swa_35m":
        return SWATransformerLM(vocab_size=16384, d_model=512, n_layers=8, n_heads=8, d_ff=1472, window=64)
    if name == "gla_35m":
        return GLALM(vocab_size=16384, d_model=512, n_layers=8, n_heads=8, d_ff=1296, chunk_size=32)
    raise ValueError(f"Unknown baseline: {name}")


@torch.no_grad()
def eval_fw_ppl(
    model: nn.Module,
    val_data: np.memmap,
    seq_len: int,
    device: torch.device,
    steps: int = 4,
    zero_phi: bool = False,
    n_batches: int = 16,
    batch_size: int = 8,
) -> Dict[str, float]:
    """Exact same FineWeb-Edu validation batches (seed=2026) as train_small_llm.py."""
    model.eval()
    rng = np.random.default_rng(2026)
    tot_loss = 0.0
    for _ in range(n_batches):
        xb, yb = sample_pretrain_batch(val_data, batch_size, seq_len, rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lg = model(xb, steps=steps, zero_phi=zero_phi)["logits"]
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1))
        tot_loss += float(loss.item())
    avg = tot_loss / n_batches
    return {"loss": avg, "ppl": math.exp(min(20.0, avg))}


def eval_existing_pfd_v2(run_dir: Path, val_fw: np.memmap, device: torch.device) -> dict:
    """Load existing 35M PFD-Net v2.0 pretrain_final.pt and evaluate 512/1024/2048/4096 + Phi=0."""
    summary_p = run_dir / "summary.json"
    cfg_p = run_dir / "config.json"
    ckpt_p = run_dir / "checkpoints" / "pretrain_final.pt"
    orig_summary = json.loads(summary_p.read_text(encoding="utf-8"))
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))

    model = CausalPFDLMv2(**cfg).to(device)
    model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
    tot, non_emb = model.count_parameters()
    b4k = round(model.bytes_per_token(4096) / 1e6, 2)

    extrap = {}
    for L, bs in [(512, 8), (1024, 4), (2048, 2), (4096, 1)]:
        extrap[str(L)] = eval_fw_ppl(model, val_fw, L, device, steps=4, n_batches=16, batch_size=bs)
    phi_off_1k = eval_fw_ppl(model, val_fw, 1024, device, steps=4, zero_phi=True, n_batches=16, batch_size=4)
    phi_off_2k = eval_fw_ppl(model, val_fw, 2048, device, steps=4, zero_phi=True, n_batches=16, batch_size=2)

    print(
        f"[Existing PFD-Net v2.0 35M] tot={tot:,} non_emb={non_emb:,} | B/tok@4k={b4k:.2f}MB\n"
        f"  FineWeb-Edu PPL: N=512: {extrap['512']['ppl']:.2f} | N=1024: {extrap['1024']['ppl']:.2f} "
        f"(Phi=0: {phi_off_1k['ppl']:.2f}) | N=2048: {extrap['2048']['ppl']:.2f} "
        f"(Phi=0: {phi_off_2k['ppl']:.2f}) | N=4096: {extrap['4096']['ppl']:.2f}",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()

    return {
        "name": "pfd_v2_35m",
        "label": "PFD-Net v2.0 (T=4, Phi_W)",
        "total_params": tot,
        "non_emb_params": non_emb,
        "bytes_per_token_4k_mb": b4k,
        "train_seconds": orig_summary["pretrain"]["train_seconds"],
        "tokens_m": orig_summary["pretrain"]["tokens_m"],
        "history": orig_summary["pretrain"]["history"],
        "fineweb_extrap": extrap,
        "phi_off_1024": phi_off_1k,
        "phi_off_2048": phi_off_2k,
    }


def train_one_baseline(
    name: str,
    args: argparse.Namespace,
    train_data: np.memmap,
    val_fw: np.memmap,
    out_dir: Path,
    device: torch.device,
) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = build_baseline(name).to(device)
    tot, non_emb = model.count_parameters()
    leak = verify_strict_causality(model, seq_len=96)
    b4k = model.bytes_per_token(4096) / 1e6

    tok_per_step = args.micro_batch * args.grad_accum * args.seq_len
    total_tok_m = args.pretrain_steps * tok_per_step / 1e6
    print(f"\n{'='*94}", flush=True)
    print(
        f"PRETRAINING BASELINE: {name} | total={tot:,} | non_emb={non_emb:,} | leak={leak:.1e} | "
        f"B/tok@4k={b4k:.2f}MB | steps={args.pretrain_steps:,} ({total_tok_m:.2f}M tok)",
        flush=True,
    )
    print(f"{'='*94}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_lambda(s: int) -> float:
        w = args.warmup
        if s < w:
            return (s + 1) / max(1, w)
        prog = (s - w) / max(1, args.pretrain_steps - w)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(args.seed)
    hist = {"step": [], "tokens_m": [], "train_loss": [], "val_fw_loss": [], "val_fw_ppl": []}
    ckpt_dir = out_dir / "baselines"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    run_loss, run_n = 0.0, 0
    for step in range(1, args.pretrain_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            xb, yb = sample_pretrain_batch(train_data, args.micro_batch, args.seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lg = model(xb)["logits"]
                loss = F.cross_entropy(lg.reshape(-1, 16384), yb.reshape(-1))
            (loss / args.grad_accum).backward()
            step_loss += float(loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += step_loss
        run_n += 1

        if step % args.eval_every == 0 or step == args.pretrain_steps:
            vr = eval_fw_ppl(model, val_fw, args.seq_len, device, n_batches=20, batch_size=8)
            tr_l = run_loss / max(1, run_n)
            run_loss, run_n = 0.0, 0
            tok_m = step * tok_per_step / 1e6
            elapsed = time.perf_counter() - t0
            tok_s = (step * tok_per_step) / max(1e-3, elapsed)
            hist["step"].append(step)
            hist["tokens_m"].append(tok_m)
            hist["train_loss"].append(tr_l)
            hist["val_fw_loss"].append(vr["loss"])
            hist["val_fw_ppl"].append(vr["ppl"])
            print(
                f"  [{name}] step {step:5d}/{args.pretrain_steps} ({tok_m:6.2f}M tok) | "
                f"tr_loss={tr_l:.4f} | fw_val_ppl={vr['ppl']:6.2f} | {tok_s:,.0f} tok/s | {elapsed/60:5.1f}m",
                flush=True,
            )
            torch.save(model.state_dict(), ckpt_dir / f"{name}_latest.pt")

    train_seconds = time.perf_counter() - t0
    torch.save(model.state_dict(), ckpt_dir / f"{name}_final.pt")

    # FineWeb-Edu Zero-Shot Length Extrapolation (512 -> 1024 -> 2048 -> 4096)
    extrap = {}
    for L, bs in [(512, 8), (1024, 4), (2048, 2), (4096, 1)]:
        extrap[str(L)] = eval_fw_ppl(model, val_fw, L, device, n_batches=16, batch_size=bs)

    print(
        f"\n[{name} Done in {train_seconds/60:.1f}m] FineWeb-Edu PPL: "
        f"N=512: {extrap['512']['ppl']:.2f} | N=1024: {extrap['1024']['ppl']:.2f} | "
        f"N=2048: {extrap['2048']['ppl']:.2f} | N=4096: {extrap['4096']['ppl']:.2f}",
        flush=True,
    )

    label_map = {
        "llama_35m": "Llama-TF 8L (Global RoPE)",
        "swa_35m": "SWA-TF 8L (Window W=64)",
        "gla_35m": "GLA 8L (O(1) Linear Attn)",
    }
    del model
    torch.cuda.empty_cache()

    return {
        "name": name,
        "label": label_map[name],
        "total_params": tot,
        "non_emb_params": non_emb,
        "bytes_per_token_4k_mb": round(b4k, 2),
        "train_seconds": train_seconds,
        "tokens_m": total_tok_m,
        "history": hist,
        "fineweb_extrap": extrap,
    }


def plot_comparison(results: Dict[str, dict], out_path: Path) -> None:
    colors = {
        "pfd_v2_35m": "#DC2626",
        "llama_35m": "#2563EB",
        "swa_35m": "#059669",
        "gla_35m": "#D97706",
    }
    markers = {
        "pfd_v2_35m": "o",
        "llama_35m": "s",
        "swa_35m": "^",
        "gla_35m": "D",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Panel 1: FineWeb-Edu Val PPL Learning Curve (N=512)
    for k in ["pfd_v2_35m", "llama_35m", "swa_35m", "gla_35m"]:
        if k not in results:
            continue
        r = results[k]
        h = r["history"]
        lw = 2.6 if k == "pfd_v2_35m" else 2.0
        axes[0].plot(
            h["tokens_m"], h["val_fw_ppl"],
            label=f"{r['label']} ({h['val_fw_ppl'][-1]:.2f})",
            color=colors[k], marker=markers[k], ms=4.5, lw=lw,
        )
    axes[0].set_title("35M FineWeb-Edu Learning Curve (Same 163.84M Tokens, N=512)")
    axes[0].set_xlabel("Training Tokens (Millions)")
    axes[0].set_ylabel("FineWeb-Edu Val PPL (Lower is Better)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Panel 2: Zero-Shot Length Extrapolation (512 -> 1024 -> 2048 -> 4096)
    lengths = [512, 1024, 2048, 4096]
    for k in ["pfd_v2_35m", "llama_35m", "swa_35m", "gla_35m"]:
        if k not in results:
            continue
        r = results[k]
        ys = [min(300.0, r["fineweb_extrap"][str(L)]["ppl"]) for L in lengths]
        lw = 2.6 if k == "pfd_v2_35m" else 2.0
        axes[1].plot(
            lengths, ys,
            label=f"{r['label']} ({r['bytes_per_token_4k_mb']:.0f}MB/tok@4k)",
            color=colors[k], marker=markers[k], ms=5.5, lw=lw,
        )
        for x_l, y_v in zip(lengths, ys):
            raw = r["fineweb_extrap"][str(x_l)]["ppl"]
            txt = f"{raw:.1f}" if raw < 300 else f"{raw:.0f}!"
            axes[1].annotate(txt, (x_l, y_v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color=colors[k])

    if "pfd_v2_35m" in results and "phi_off_1024" in results["pfd_v2_35m"]:
        p1k = results["pfd_v2_35m"]["phi_off_1024"]["ppl"]
        p2k = results["pfd_v2_35m"]["phi_off_2048"]["ppl"]
        axes[1].scatter([1024, 2048], [p1k, p2k], color="#7C3AED", marker="x", s=70, linewidths=2.0,
                        label=f"PFD v2.0 w/ Phi_W=0 ({p1k:.1f} / {p2k:.1f})", zorder=5)

    axes[1].axvline(512, color="gray", ls="--", lw=1.0, alpha=0.7, label="Train Length (512)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(lengths)
    axes[1].set_xticklabels(["512\n(1x)", "1024\n(2x)", "2048\n(4x)", "4096\n(8x)"])
    axes[1].set_title("FineWeb-Edu Zero-Shot Length Extrapolation (Trained at N=512)")
    axes[1].set_xlabel("Evaluation Context Length N")
    axes[1].set_ylabel("FineWeb-Edu Val PPL (capped at 300)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.0, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["llama_35m", "swa_35m"], choices=["llama_35m", "swa_35m", "gla_35m"])
    parser.add_argument("--pretrain-steps", type=int, default=10000)  # exact 163.84M tokens
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)          # exact 16,384 tok/step
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--warmup", type=int, default=400)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-dir", type=str, default="runs/small_llm_35m")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path("data/small_llm")
    run_dir = Path(args.run_dir)
    cmp_path = run_dir / "baselines_comparison.json"

    train_data = np.memmap(data_dir / "pretrain_train.bin", dtype=np.uint16, mode="r")
    val_fw = np.memmap(data_dir / "pretrain_val_fw.bin", dtype=np.uint16, mode="r")

    results: Dict[str, dict] = {}
    if cmp_path.exists():
        results = json.loads(cmp_path.read_text(encoding="utf-8"))

    if "pfd_v2_35m" not in results:
        results["pfd_v2_35m"] = eval_existing_pfd_v2(run_dir, val_fw, device)
        cmp_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    for name in args.models:
        results[name] = train_one_baseline(name, args, train_data, val_fw, run_dir, device)
        cmp_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        plot_comparison(results, run_dir / "fineweb_35m_comparison.png")

    # Print final leaderboard table
    print("\n" + "=" * 104)
    print(f"{'Model (35M, 163.84M tok)':<30} | {'Params':>9} | {'@512':>7} | {'@1024':>7} | {'@2048':>7} | {'@4096':>7} | {'B/t@4k':>7} | {'Time':>6}")
    print("-" * 104)
    for k in ["pfd_v2_35m", "llama_35m", "swa_35m", "gla_35m"]:
        if k not in results:
            continue
        r = results[k]
        ex = r["fineweb_extrap"]
        print(
            f"{r['label']:<30} | {r['total_params']/1e6:7.2f}M | "
            f"{ex['512']['ppl']:7.2f} | {ex['1024']['ppl']:7.2f} | "
            f"{ex['2048']['ppl']:7.2f} | {ex['4096']['ppl']:7.2f} | "
            f"{r['bytes_per_token_4k_mb']:5.1f}MB | {r['train_seconds']/60:5.1f}m"
        )
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
