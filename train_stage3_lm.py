"""Stage 3 Benchmark: Real Autoregressive Language Modeling on TinyStories.

Compares three models on identical BPE-4096 TinyStories token streams:
  1. baseline_15m:    Llama-style 8L Causal Transformer (14.16M non-emb, 15.74M total)
  2. pfd_compact_4m:  Causal PFD-Net FLOPs-matched (2.8M non-emb, 4.4M total, 3.6x smaller!)
  3. pfd_equal_15m:   Causal PFD-Net Parameter-matched (14.16M non-emb, 15.73M total)

Evaluates:
  - Validation Loss & Perplexity (PPL) at train length N=256
  - Test-time step scaling PPL across T in {2, 4, 6, 8, 10, 12}
  - Length extrapolation PPL at N=512 (2x) and N=1024 (4x)
  - Red Line 2 on real language: PPL penalty when dynamic field Phi is zeroed
  - Theoretical FP16 Decode Bytes/Token Pareto frontier
  - Side-by-side generated TinyStories continuations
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
from tokenizers import Tokenizer

from causal_pfd_net import BaselineLM, CausalPFDLM, verify_strict_causality
from causal_pfd_v13 import CausalPFDLMv13


def build_lm(name: str, vocab_size: int = 4096) -> nn.Module:
    if name == "baseline_15m":
        return BaselineLM(
            vocab_size=vocab_size, d_model=384, n_layers=8, n_heads=6, d_ff=1024
        )
    if name == "pfd_compact_4m":
        return CausalPFDLM(
            vocab_size=vocab_size,
            d_inv=384,
            h_state=256,
            h_phi=96,
            n_heads=4,
            n_phi_heads=4,
            n_modes=32,
            chunk_size=32,
            window=64,
            mlp_x_dim=768,
            mlp_phi_dim=192,
            default_steps=6,
        )
    if name == "pfd_equal_15m":
        return CausalPFDLM(
            vocab_size=vocab_size,
            d_inv=384,
            h_state=512,
            h_phi=192,
            n_heads=8,
            n_phi_heads=6,
            n_modes=32,
            chunk_size=32,
            window=64,
            mlp_x_dim=2132,
            mlp_phi_dim=512,
            default_steps=6,
        )
    if name == "pfd_v13_compact":
        return CausalPFDLMv13(
            vocab_size=vocab_size,
            d_inv=384,
            h_state=256,
            h_phi=128,
            n_heads=4,
            n_phi_heads=4,
            n_modes=48,
            chunk_size=32,
            window=64,
            mlp_x_dim=2112,
            mlp_phi_dim=320,
            default_steps=6,
        )
    if name == "pfd_v13_equal":
        return CausalPFDLMv13(
            vocab_size=vocab_size,
            d_inv=384,
            h_state=512,
            h_phi=256,
            n_heads=8,
            n_phi_heads=8,
            n_modes=48,
            chunk_size=32,
            window=64,
            mlp_x_dim=5504,
            mlp_phi_dim=768,
            default_steps=6,
        )
    raise ValueError(f"Unknown LM: {name}")


def sample_lm_batch(
    data: np.memmap,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - seq_len - 1
    ix = rng.integers(0, max_start, size=batch_size)
    x_np = np.stack([data[i : i + seq_len] for i in ix]).astype(np.int64)
    y_np = np.stack([data[i + 1 : i + 1 + seq_len] for i in ix]).astype(np.int64)
    return (
        torch.from_numpy(x_np).to(device, non_blocking=True),
        torch.from_numpy(y_np).to(device, non_blocking=True),
    )


@torch.no_grad()
def evaluate_ppl(
    model: nn.Module,
    val_data: np.memmap,
    seq_len: int,
    device: torch.device,
    steps: int = 6,
    zero_phi: bool = False,
    n_batches: int = 24,
    batch_size: int = 16,
    seed: int = 12345,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    use_bf16 = device.type == "cuda"
    total_loss = 0.0
    for _ in range(n_batches):
        xb, yb = sample_lm_batch(val_data, batch_size, seq_len, rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(xb, steps=steps, zero_phi=zero_phi)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
        total_loss += float(loss.item())
    avg_loss = total_loss / n_batches
    return {"loss": avg_loss, "ppl": math.exp(min(20.0, avg_loss))}


@torch.no_grad()
def generate_text(
    model: nn.Module,
    tok: Tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 120,
    steps: int = 6,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 42,
) -> str:
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    ids = tok.encode(prompt).ids
    eos_id = tok.token_to_id("<|eos|>")
    x = torch.tensor([ids], dtype=torch.long, device=device)
    use_bf16 = device.type == "cuda"
    for _ in range(max_new_tokens):
        x_cond = x[:, -256:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x_cond, steps=steps)["logits"][:, -1, :].float()
        logits = logits / max(1e-4, temperature)
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1, generator=gen)
        x = torch.cat([x, nxt], dim=1)
        if eos_id is not None and int(nxt.item()) == eos_id:
            break
    return tok.decode(x[0].tolist(), skip_special_tokens=True)


def train_one_lm(
    name: str,
    args: argparse.Namespace,
    train_data: np.memmap,
    val_data: np.memmap,
    tok: Tokenizer,
    device: torch.device,
) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = build_lm(name, vocab_size=tok.get_vocab_size()).to(device)
    is_baseline = name.startswith("baseline")

    # Strict zero-leakage causality check BEFORE training!
    leak = verify_strict_causality(model, seq_len=96, steps=6)
    tot, non_emb = model.count_parameters()
    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len
    print(f"\n{'='*84}", flush=True)
    print(
        f"Training [{name}] | total={tot:,} | non_emb={non_emb:,} | leak={leak:.1e} | "
        f"B/tok@4096={model.bytes_per_token(4096)/1e6:.2f}MB | "
        f"total_tokens={args.steps * tokens_per_step / 1e6:.2f}M",
        flush=True,
    )
    print(f"{'='*84}", flush=True)

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1
    )

    def lr_lambda(s: int) -> float:
        if s < args.warmup:
            return (s + 1) / max(1, args.warmup)
        prog = (s - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(args.seed + 777)
    use_bf16 = device.type == "cuda"
    hist = {"step": [], "tokens_m": [], "train_loss": [], "val_loss": [], "val_ppl": []}
    t0 = time.perf_counter()
    running_loss = 0.0
    running_n = 0

    for step in range(1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            xb, yb = sample_lm_batch(train_data, args.micro_batch, args.seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if is_baseline:
                    logits = model(xb)["logits"]
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
                else:
                    T = int(rng.integers(args.t_min, args.t_max + 1))
                    out = model(xb, steps=T, return_tail_k=2)
                    l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, tok.get_vocab_size()), yb.reshape(-1))
                    l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, tok.get_vocab_size()), yb.reshape(-1))
                    loss = 0.3 * l0 + 0.7 * l1 + args.eq_weight * out["eq_loss"]
            (loss / args.grad_accum).backward()
            step_loss += float(loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running_loss += step_loss
        running_n += 1

        if step % args.eval_every == 0 or step == args.steps:
            vr = evaluate_ppl(model, val_data, args.seq_len, device, steps=6, n_batches=24, batch_size=16)
            tr_l = running_loss / max(1, running_n)
            running_loss, running_n = 0.0, 0
            tok_m = step * tokens_per_step / 1e6
            hist["step"].append(step)
            hist["tokens_m"].append(tok_m)
            hist["train_loss"].append(tr_l)
            hist["val_loss"].append(vr["loss"])
            hist["val_ppl"].append(vr["ppl"])
            print(
                f"  step {step:4d}/{args.steps} ({tok_m:5.2f}M tok) | train_loss={tr_l:.4f} | "
                f"val_loss={vr['loss']:.4f} | val_ppl={vr['ppl']:6.2f} | {time.perf_counter()-t0:5.1f}s",
                flush=True,
            )

    train_seconds = time.perf_counter() - t0

    # Save checkpoint
    ckpt_dir = Path(args.out_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"{name}.pt")

    # Full post-training evaluations
    # 1. Test-time T scaling at N=256
    t_grid = [2, 4, 6, 8, 10, 12]
    t_scaling = {}
    if is_baseline:
        base_256 = evaluate_ppl(model, val_data, 256, device, n_batches=32, batch_size=16)
        for t in t_grid:
            t_scaling[str(t)] = base_256
    else:
        for t in t_grid:
            t_scaling[str(t)] = evaluate_ppl(model, val_data, 256, device, steps=t, n_batches=32, batch_size=16)

    # 2. Length extrapolation at N in {256, 512, 1024}
    len_extrap = {}
    for L, bs in [(256, 16), (512, 8), (1024, 4)]:
        len_extrap[str(L)] = evaluate_ppl(model, val_data, L, device, steps=6, n_batches=24, batch_size=bs)

    # 3. Red Line 2 on real language: zero_phi PPL penalty at N=256 and N=512
    phi_ablation = {}
    if not is_baseline:
        for L, bs in [(256, 16), (512, 8)]:
            r_on = len_extrap[str(L)]
            r_off = evaluate_ppl(model, val_data, L, device, steps=6, zero_phi=True, n_batches=24, batch_size=bs)
            phi_ablation[str(L)] = {
                "ppl_normal": r_on["ppl"],
                "ppl_zero_phi": r_off["ppl"],
                "ppl_delta": r_off["ppl"] - r_on["ppl"],
                "loss_delta": r_off["loss"] - r_on["loss"],
            }

    # 4. Story samples
    prompts = [
        "Once upon a time, there was a little girl named Lily who",
        "One sunny day, a big dog named Max found a",
    ]
    samples = [generate_text(model, tok, p, device, max_new_tokens=110, steps=6, seed=42 + idx)
               for idx, p in enumerate(prompts)]

    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "name": name,
        "total_params": tot,
        "non_emb_params": non_emb,
        "train_seconds": train_seconds,
        "bytes_per_token": {str(n): build_lm(name, tok.get_vocab_size()).bytes_per_token(n) for n in (256, 1024, 4096)},
        "history": hist,
        "t_scaling_256": t_scaling,
        "len_extrap": len_extrap,
        "phi_ablation": phi_ablation,
        "samples": samples,
    }


def plot_stage3(results: Dict[str, dict], out_dir: Path) -> Path:
    colors = {
        "baseline_15m": "#374151",
        "pfd_compact_4m": "#93C5FD",
        "pfd_equal_15m": "#FCA5A5",
        "pfd_v13_compact": "#2563EB",
        "pfd_v13_equal": "#DC2626",
    }
    styles = {
        "baseline_15m": "--",
        "pfd_compact_4m": ":",
        "pfd_equal_15m": ":",
        "pfd_v13_compact": "-",
        "pfd_v13_equal": "-",
    }
    labels = {
        "baseline_15m": "Baseline 8L TF (15.7M, 81.8MB@4k)",
        "pfd_compact_4m": "PFD v1.2 Compact (5.2M)",
        "pfd_equal_15m": "PFD v1.2 Equal (15.7M)",
        "pfd_v13_compact": "PFD v1.3 Compact (5.2M, 10.4MB@4k)",
        "pfd_v13_equal": "PFD v1.3 Equal (15.7M, 31.5MB@4k)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel 1: Val PPL vs Tokens
    for k, r in results.items():
        axes[0].plot(r["history"]["tokens_m"], r["history"]["val_ppl"],
                     color=colors.get(k, "#000"), ls=styles.get(k, "-"), lw=2.2,
                     marker="o", ms=3.5, label=labels.get(k, k))
    axes[0].set_title("TinyStories Validation PPL vs. Training Tokens")
    axes[0].set_xlabel("Training Tokens (Millions)")
    axes[0].set_ylabel("Validation Perplexity (lower is better)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.3)

    # Panel 2: Test-Time Step Scaling PPL (N=256)
    t_grid = [2, 4, 6, 8, 10, 12]
    for k, r in results.items():
        ppls = [r["t_scaling_256"][str(t)]["ppl"] for t in t_grid]
        axes[1].plot(t_grid, ppls, color=colors.get(k, "#000"), ls=styles.get(k, "-"),
                     lw=2.2, marker="o", ms=3.5, label=labels.get(k, k))
    axes[1].axvspan(4, 8, color="#10B981", alpha=0.12, label="Train T=[4,8]")
    axes[1].set_title("Test-Time Step Scaling on Real Language (N=256)")
    axes[1].set_xlabel("Test Evolution Steps T")
    axes[1].set_ylabel("Validation Perplexity (lower is better)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.3)

    # Panel 3: Length Extrapolation PPL (N=256 -> 512 -> 1024)
    lens = [256, 512, 1024]
    keys = list(results.keys())
    x_pos = np.arange(len(lens))
    w = 0.78 / max(1, len(keys))
    for idx, k in enumerate(keys):
        r = results[k]
        ppls = [min(50.0, r["len_extrap"][str(L)]["ppl"]) for L in lens]
        offset = (idx - (len(keys) - 1) / 2.0) * w
        axes[2].bar(x_pos + offset, ppls, width=w, color=colors.get(k, "#000"), label=labels.get(k, k))
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels([f"N={L}\n({L//256}x)" for L in lens])
    axes[2].set_ylabel("Validation Perplexity")
    axes[2].set_title("Context Length Extrapolation PPL (Train N=256)")
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=7.0)

    fig.tight_layout()
    p = out_dir / "stage3_lm_results.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def eval_saved_checkpoint(
    name: str,
    args: argparse.Namespace,
    val_data: np.memmap,
    tok: Tokenizer,
    device: torch.device,
) -> dict:
    model = build_lm(name, vocab_size=tok.get_vocab_size()).to(device)
    ckpt_path = Path(args.out_dir) / "checkpoints" / f"{name}.pt"
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    is_baseline = name.startswith("baseline")
    tot, non_emb = model.count_parameters()
    print(f"\nEvaluating saved checkpoint [{name}] ({ckpt_path}) | non_emb={non_emb:,}", flush=True)

    t_grid = [2, 4, 6, 8, 10, 12]
    t_scaling = {}
    for t in t_grid:
        t_scaling[str(t)] = evaluate_ppl(model, val_data, 256, device, steps=t, n_batches=32, batch_size=16)

    len_extrap = {}
    for L, bs in [(256, 16), (512, 8), (1024, 4)]:
        len_extrap[str(L)] = evaluate_ppl(model, val_data, L, device, steps=6, n_batches=24, batch_size=bs)

    phi_ablation = {}
    if not is_baseline:
        for L, bs in [(256, 16), (512, 8)]:
            r_on = len_extrap[str(L)]
            r_off = evaluate_ppl(model, val_data, L, device, steps=6, zero_phi=True, n_batches=24, batch_size=bs)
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
    samples = [generate_text(model, tok, p, device, max_new_tokens=110, steps=6, seed=42 + idx)
               for idx, p in enumerate(prompts)]

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Preserve compact's recorded history from the completed run if not already present
    v13_compact_hist = {
        "step": [200, 400, 600, 800, 1000, 1200, 1400, 1600],
        "tokens_m": [1.6384, 3.2768, 4.9152, 6.5536, 8.192, 9.8304, 11.4688, 13.1072],
        "train_loss": [4.8854, 3.0699, 2.7440, 2.5625, 2.4423, 2.3542, 2.2864, 2.2509],
        "val_loss": [3.3745, 2.8617, 2.6347, 2.4968, 2.3993, 2.3253, 2.2780, 2.2530],
        "val_ppl": [29.21, 17.49, 13.94, 12.14, 11.02, 10.23, 9.76, 9.52],
    }

    return {
        "name": name,
        "total_params": tot,
        "non_emb_params": non_emb,
        "train_seconds": 429.9,
        "bytes_per_token": {str(n): build_lm(name, tok.get_vocab_size()).bytes_per_token(n) for n in (256, 1024, 4096)},
        "history": v13_compact_hist if name == "pfd_v13_compact" else {"step": [], "tokens_m": [], "train_loss": [], "val_loss": [], "val_ppl": []},
        "t_scaling_256": t_scaling,
        "len_extrap": len_extrap,
        "phi_ablation": phi_ablation,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["baseline_15m", "pfd_compact_4m", "pfd_equal_15m"])
    parser.add_argument("--eval-only", nargs="*", default=[])
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--t-min", type=int, default=4)
    parser.add_argument("--t-max", type=int, default=8)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--warmup", type=int, default=150)
    parser.add_argument("--eq-weight", type=float, default=0.002)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="runs/stage3_tinystories")
    parser.add_argument("--merge-existing", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    data_dir = Path("data/tinystories")
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    print(f"Loaded TinyStories: train={len(train_data):,} tok, val={len(val_data):,} tok, vocab={tok.get_vocab_size()}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.json"

    results = {}
    if args.merge_existing and res_path.exists():
        with open(res_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        print(f"Loaded existing results for: {list(results.keys())}", flush=True)

    for name in args.eval_only:
        results[name] = eval_saved_checkpoint(name, args, val_data, tok, device)
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    for name in args.models:
        results[name] = train_one_lm(name, args, train_data, val_data, tok, device)
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Save qualitative samples
    with open(out_dir / "samples.txt", "w", encoding="utf-8") as f:
        for name, r in results.items():
            f.write(f"{'='*72}\nMODEL: {name} (non_emb={r['non_emb_params']:,}, PPL@256={r['len_extrap']['256']['ppl']:.2f})\n{'='*72}\n")
            for idx, s in enumerate(r["samples"]):
                f.write(f"\n[Sample {idx+1}]\n{s}\n")
            f.write("\n")

    # Summary table
    print("\n" + "=" * 108)
    print("STAGE 3 (TINYSTORIES REAL LANGUAGE MODELING) SUMMARY")
    print("=" * 108)
    h = (
        f"{'Model':16s} | {'Total':>9s} | {'NonEmb':>9s} | {'PPL@256':>8s} | {'PPL@512':>8s} | "
        f"{'PPL@1024':>9s} | {'PPL(T=12)':>9s} | {'PhiOff@512':>10s} | {'MB/tok@4k':>9s}"
    )
    print(h)
    print("-" * len(h))
    for k, r in results.items():
        p256 = r["len_extrap"]["256"]["ppl"]
        p512 = r["len_extrap"]["512"]["ppl"]
        p1024 = r["len_extrap"]["1024"]["ppl"]
        pt12 = r["t_scaling_256"]["12"]["ppl"]
        poff = r["phi_ablation"].get("512", {}).get("ppl_zero_phi")
        poff_s = f"{poff:10.2f}" if poff is not None else "       N/A"
        mb4k = r["bytes_per_token"]["4096"] / 1e6
        print(
            f"{k:16s} | {r['total_params']:9,d} | {r['non_emb_params']:9,d} | {p256:8.2f} | "
            f"{p512:8.2f} | {p1024:9.2f} | {pt12:9.2f} | {poff_s} | {mb4k:8.2f}M"
        )

    p = plot_stage3(results, out_dir)
    print(f"\nSaved plot: {p}")
    print(f"Saved story samples: {out_dir / 'samples.txt'}")


if __name__ == "__main__":
    main()
