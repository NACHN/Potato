"""Step 1A: Reviewer-Critical 15.7M Baselines on TinyStories (SWA-TF & GLA).

Trains strictly parameter-matched (~14.16M non-emb) SWA-TF (W=64, no Phi) and
GLA (ICML 2024 O(1) Gated Linear Attention) on the exact same 13.11M TinyStories
token stream as baseline_15m and pfd_v13_equal, then builds the 4-family
comparison table and figure:
  1. Llama-TF 8L (Global RoPE Attention)
  2. SWA-TF 8L (Local Sliding Window W=64, O(1) KV cache, NO Phi)
  3. GLA 8L (Gated Linear Attention, O(1) recurrent matrix state)
  4. PFD-Net v1.3 Equal (15.7M, T=4 & T=6) & v1.4c (15.8M, 1.58x FLOPs)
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
from tokenizers import Tokenizer

from causal_pfd_net import verify_strict_causality
from reviewer_baselines import GLALM, SWATransformerLM
from train_stage3_lm import evaluate_ppl, generate_text, sample_lm_batch


def train_baseline(
    name: str,
    model: nn.Module,
    train_data: np.memmap,
    val_data: np.memmap,
    tok: Tokenizer,
    device: torch.device,
    out_dir: Path,
    steps: int = 1600,
    micro_batch: int = 16,
    grad_accum: int = 2,
    seq_len: int = 256,
    lr: float = 8e-4,
    warmup: int = 150,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    leak = verify_strict_causality(model, seq_len=96, steps=1)
    tot, non_emb = model.count_parameters()
    tok_per_step = micro_batch * grad_accum * seq_len

    print(f"\n{'='*86}", flush=True)
    print(
        f"Training [{name}] | total={tot:,} | non_emb={non_emb:,} | leak={leak:.1e} | "
        f"B/tok@4k={model.bytes_per_token(4096)/1e6:.2f}MB",
        flush=True,
    )
    print(f"{'='*86}", flush=True)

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
        for _ in range(grad_accum):
            xb, yb = sample_lm_batch(train_data, micro_batch, seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(xb)["logits"]
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
            (loss / grad_accum).backward()
            step_loss += float(loss.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running_loss += step_loss
        running_n += 1

        if step % 200 == 0 or step == steps:
            vr = evaluate_ppl(model, val_data, seq_len, device, n_batches=24, batch_size=16)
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
                f"val_loss={vr['loss']:.4f} | val_ppl={vr['ppl']:6.2f} | {time.perf_counter()-t0:5.1f}s",
                flush=True,
            )

    train_seconds = time.perf_counter() - t0
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"{name}.pt")

    len_extrap = {}
    for L, bs in [(256, 16), (512, 8), (1024, 4)]:
        len_extrap[str(L)] = evaluate_ppl(model, val_data, L, device, n_batches=24, batch_size=bs)

    prompts = [
        "Once upon a time, there was a little girl named Lily who",
        "One sunny day, a big dog named Max found a",
    ]
    samples = [generate_text(model, tok, p, device, max_new_tokens=110, seed=42 + idx)
               for idx, p in enumerate(prompts)]

    bpt = {str(n): model.bytes_per_token(n) for n in (256, 1024, 4096)}
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "name": name,
        "total_params": tot,
        "non_emb_params": non_emb,
        "train_seconds": train_seconds,
        "bytes_per_token": bpt,
        "history": hist,
        "len_extrap": len_extrap,
        "samples": samples,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path("data/tinystories")
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")

    out_dir = Path("runs/step1_baselines")
    out_dir.mkdir(parents=True, exist_ok=True)

    models = [
        ("swa_tf_15m", SWATransformerLM(vocab_size=4096, d_model=384, n_layers=8, n_heads=6, d_ff=1024, window=64)),
        ("gla_15m", GLALM(vocab_size=4096, d_model=384, n_layers=8, n_heads=6, d_ff=888, chunk_size=32)),
    ]

    results: Dict[str, dict] = {}
    for name, m in models:
        results[name] = train_baseline(name, m, train_data, val_data, tok, device, out_dir)
        with open(out_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    # Combine with saved Llama-TF, PFD v1.3 Equal, and PFD v1.4c for unified 4-family comparison
    all_res: Dict[str, dict] = {}
    s3_path = Path("runs/stage3_tinystories/results.json")
    v14_path = Path("runs/exp_v14_landscape/results.json")
    if s3_path.exists():
        s3 = json.loads(s3_path.read_text(encoding="utf-8"))
        all_res["llama_tf_15m"] = s3["baseline_15m"]
    all_res["swa_tf_15m"] = results["swa_tf_15m"]
    all_res["gla_15m"] = results["gla_15m"]
    if v14_path.exists():
        v14 = json.loads(v14_path.read_text(encoding="utf-8"))
        all_res["pfd_v14c_15m"] = v14["v14_c_engramZ_T4"]
    if s3_path.exists():
        s3 = json.loads(s3_path.read_text(encoding="utf-8"))
        all_res["pfd_v13_equal_15m"] = s3["pfd_v13_equal"]

    print("\n" + "=" * 108)
    print("STEP 1A: 4-FAMILY 15.7M LANGUAGE MODELING COMPARISON (TinyStories 13.11M tokens, leak=0.0)")
    print("=" * 108)
    h = f"{'Model Family':20s} | {'Total':>8s} | {'PPL@256':>8s} | {'PPL@512':>8s} | {'PPL@1024':>9s} | {'MB/tok@4k':>10s} | {'Time':>6s}"
    print(h)
    print("-" * len(h))
    for k, r in all_res.items():
        tot_m = r["total_params"] / 1e6
        p256 = r["len_extrap"]["256"]["ppl"]
        p512 = r["len_extrap"]["512"]["ppl"]
        p1024 = r["len_extrap"]["1024"]["ppl"]
        mb4k = r["bytes_per_token"]["4096"] / 1e6
        ts = r["train_seconds"]
        print(f"{k:20s} | {tot_m:7.2f}M | {p256:8.2f} | {p512:8.2f} | {p1024:9.2f} | {mb4k:9.2f}M | {ts:5.0f}s")

    # Plot 4-family comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    colors = {
        "llama_tf_15m": "#374151",
        "swa_tf_15m": "#D97706",
        "gla_15m": "#7C3AED",
        "pfd_v14c_15m": "#059669",
        "pfd_v13_equal_15m": "#DC2626",
    }
    labels = {
        "llama_tf_15m": "Llama-TF 8L (Global Attn, 81.8MB@4k)",
        "swa_tf_15m": "SWA-TF 8L (Local W=64 only, 32.3MB@4k)",
        "gla_15m": "GLA 8L (Linear RNN/SSM, 32.0MB@4k)",
        "pfd_v14c_15m": "PFD-Net v1.4c (1.58x FLOPs, 17.1MB@4k)",
        "pfd_v13_equal_15m": "PFD-Net v1.3 Equal (T=6, 31.5MB@4k)",
    }

    for k, r in all_res.items():
        ls = "-" if k.startswith("pfd_") else "--"
        axes[0].plot(r["history"]["tokens_m"], r["history"]["val_ppl"],
                     color=colors[k], ls=ls, lw=2.3, marker="o", ms=3.5, label=labels[k])
    axes[0].set_title("4-Family 15.7M TinyStories Val PPL vs. Tokens")
    axes[0].set_xlabel("Training Tokens (Millions)")
    axes[0].set_ylabel("Validation PPL (lower is better)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.8)

    keys = list(all_res.keys())
    lens = ["256", "512", "1024"]
    x_pos = np.arange(len(lens))
    w = 0.78 / len(keys)
    for idx, k in enumerate(keys):
        vals = [all_res[k]["len_extrap"][L]["ppl"] for L in lens]
        off = (idx - (len(keys) - 1) / 2.0) * w
        axes[1].bar(x_pos + off, vals, width=w, color=colors[k], label=labels[k])
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(["N=256 (1x)", "N=512 (2x)", "N=1024 (4x)"])
    axes[1].set_ylabel("Validation PPL")
    axes[1].set_title("4-Family Length Extrapolation (All ~15.7M Params)")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=7.3)

    fig.tight_layout()
    p = out_dir / "four_family_15m_comparison.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"\nSaved 4-family plot: {p}")


if __name__ == "__main__":
    main()
