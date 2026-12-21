"""Stage 2 Benchmark: Multi-Query Associative Recall (Zoology MQAR) Capacity Curve.

Exact setup (N=120, V=128: 32 keys, 32 values, 63 noise fillers, 1 <Q> marker):
  - K in {4, 8, 12, 16} distinct (key, val) pairs written at positions 0 .. 2K-1 (<= 31)
  - Random filler tokens at positions 2K .. 87 (minimum gap >= 57 tokens!)
  - All K keys queried in random order at positions 120-2K .. 119 (>= 88)

Receptive-field guarantee:
  - 4-layer SWA-TF (W=12) max multi-hop RF = 4 * 11 = 44 < 57 (100% blind!)
  - Causal PFD-Net (W=12, C=12, T=4) max F_PP RF = 4 * 11 = 44 < 57!
  - Therefore 100% of PFD-Net's retrieval MUST pass through dynamic modal field Phi!

Compares strictly parameter-matched (~900K non-emb) architectures:
  1. global_tf:   4L Global Causal Transformer (O(N) KV cache upper bound)
  2. swa_tf_W12:  4L Sliding-Window TF (W=12, physically blind lower bound)
  3. gla_O1:      4L Gated Linear Attention (O(1) matrix-state RNN/SSM baseline)
  4. pfd_M16:     Causal PFD-Net v1.3 (W=12, C=12, M=16 field modes)
  5. pfd_M32:     Causal PFD-Net v1.3 (W=12, C=12, M=32 field modes)
  6. pfd_M64:     Causal PFD-Net v1.3 (W=12, C=12, M=64 field modes)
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
import torch.nn as nn
import torch.nn.functional as F

from causal_pfd_net import BaselineLM, verify_strict_causality
from causal_pfd_v13 import CausalPFDLMv13
from reviewer_baselines import GLALM, SWATransformerLM

VOCAB_SIZE = 128
NUM_KEYS = 32
VAL_OFFSET = 32
NOISE_START = 64
NOISE_END = 127
Q_TOKEN = 127
IGNORE_INDEX = -100
SEQ_LEN = 120  # 10 chunks of C=12


def generate_mqar_batch(
    batch_size: int,
    num_pairs: int,
    rng: np.random.Generator,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate MQAR batch [B, 120] where retrieval gap is strictly >= 57 > 44."""
    assert num_pairs <= 16
    tokens = rng.integers(NOISE_START, NOISE_END, size=(batch_size, SEQ_LEN), dtype=np.int64)
    targets = np.full((batch_size, SEQ_LEN), IGNORE_INDEX, dtype=np.int64)

    q_start = SEQ_LEN - 2 * num_pairs  # >= 88
    for b in range(batch_size):
        keys = rng.choice(NUM_KEYS, size=num_pairs, replace=False)
        vals = rng.integers(VAL_OFFSET, VAL_OFFSET + NUM_KEYS, size=num_pairs)
        tokens[b, 0 : 2 * num_pairs : 2] = keys
        tokens[b, 1 : 2 * num_pairs : 2] = vals
        perm = rng.permutation(num_pairs)
        tokens[b, q_start : SEQ_LEN : 2] = Q_TOKEN
        tokens[b, q_start + 1 : SEQ_LEN : 2] = keys[perm]
        targets[b, q_start + 1 : SEQ_LEN : 2] = vals[perm]

    return (
        torch.from_numpy(tokens).to(device, non_blocking=True),
        torch.from_numpy(targets).to(device, non_blocking=True),
    )


def make_fixed_mqar(num_samples: int, num_pairs: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    return generate_mqar_batch(num_samples, num_pairs, rng, device="cpu")


def build_mqar_model(name: str) -> nn.Module:
    """Strictly parameter-matched (~900K non-emb) MQAR models."""
    if name == "global_tf":
        return BaselineLM(vocab_size=VOCAB_SIZE, d_model=128, n_layers=4, n_heads=4, d_ff=416)
    if name == "swa_tf_W12":
        return SWATransformerLM(vocab_size=VOCAB_SIZE, d_model=128, n_layers=4, n_heads=4, d_ff=416, window=12)
    if name == "gla_O1":
        return GLALM(vocab_size=VOCAB_SIZE, d_model=128, n_layers=4, n_heads=4, d_ff=352, chunk_size=12)
    if name.startswith("pfd_M"):
        M = int(name.split("pfd_M")[1])
        return CausalPFDLMv13(
            vocab_size=VOCAB_SIZE,
            d_inv=128,
            h_state=160,
            h_phi=128,
            n_heads=4,
            n_phi_heads=4,
            n_modes=M,
            chunk_size=12,
            window=12,
            mlp_x_dim=640,
            mlp_phi_dim=256,
            default_steps=4,
        )
    raise ValueError(f"Unknown model: {name}")


@torch.no_grad()
def eval_mqar(
    model: nn.Module,
    vx: torch.Tensor,
    vy: torch.Tensor,
    device: torch.device,
    steps: int = 4,
    zero_phi: bool = False,
    batch_size: int = 128,
) -> float:
    model.eval()
    use_bf16 = device.type == "cuda"
    ok, tot = 0, 0
    for i in range(0, vx.shape[0], batch_size):
        xb = vx[i : i + batch_size].to(device, non_blocking=True)
        yb = vy[i : i + batch_size].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            lg = model(xb, steps=steps, zero_phi=zero_phi)["logits"]
        mask = yb != IGNORE_INDEX
        preds = lg.argmax(dim=-1)
        ok += int((preds[mask] == yb[mask]).sum().item())
        tot += int(mask.sum().item())
    return ok / max(1, tot)


def train_mqar_model(
    name: str,
    eval_sets: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    steps: int = 2500,
    batch_size: int = 128,
    lr: float = 2e-3,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_mqar_model(name).to(device)
    is_pfd = name.startswith("pfd_")
    leak = verify_strict_causality(model, seq_len=48, steps=4 if is_pfd else 1)
    _, non_emb = model.count_parameters()

    print(f"\n{'='*82}", flush=True)
    print(f"Stage 2 MQAR [{name}] | non_emb={non_emb:,} | leak={leak:.1e} | N={SEQ_LEN}", flush=True)
    print(f"{'='*82}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

    def lr_lambda(s: int) -> float:
        w = 200
        if s < w:
            return (s + 1) / w
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, steps - w)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(seed + 400)
    use_bf16 = device.type == "cuda"
    k_choices = [4, 8, 12, 16]
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        k_now = int(k_choices[int(rng.integers(0, len(k_choices)))])
        xb, yb = generate_mqar_batch(batch_size, k_now, rng, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if is_pfd:
                T = int(rng.integers(3, 5))  # T in {3, 4}
                out = model(xb, steps=T, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=IGNORE_INDEX)
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=IGNORE_INDEX)
                loss = 0.3 * l0 + 0.7 * l1 + 0.002 * out["eq_loss"]
            else:
                lg = model(xb)["logits"]
                loss = F.cross_entropy(lg.reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=IGNORE_INDEX)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 500 == 0 or step == steps:
            a4 = eval_mqar(model, *eval_sets[4], device, steps=4)
            a8 = eval_mqar(model, *eval_sets[8], device, steps=4)
            a16 = eval_mqar(model, *eval_sets[16], device, steps=4)
            print(
                f"  step {step:4d}/{steps} | K=4: {a4*100:5.1f}% | K=8: {a8*100:5.1f}% | "
                f"K=16: {a16*100:5.1f}% | {time.perf_counter()-t0:5.1f}s",
                flush=True,
            )

    acc_by_k = {str(k): eval_mqar(model, vx, vy, device, steps=4) for k, (vx, vy) in eval_sets.items()}
    zero_phi_k4 = eval_mqar(model, *eval_sets[4], device, steps=4, zero_phi=True) if is_pfd else None
    return {
        "name": name,
        "non_emb_params": non_emb,
        "train_seconds": time.perf_counter() - t0,
        "acc_by_K": acc_by_k,
        "zero_phi_K4": zero_phi_k4,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    k_list = [4, 8, 12, 16]
    eval_sets = {k: make_fixed_mqar(512, k, seed=6000 + k) for k in k_list}

    out_dir = Path("runs/stage2_mqar")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_names = ["global_tf", "swa_tf_W12", "gla_O1", "pfd_M16", "pfd_M32", "pfd_M64"]

    results = {}
    for name in model_names:
        results[name] = train_mqar_model(name, eval_sets, device, steps=2500)
        with open(out_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print("\n" + "=" * 96)
    print("STAGE 2 MQAR (N=120, Gap >= 57 > Max Local RF=44) EXACT ASSOCIATIVE RECALL SUMMARY")
    print("=" * 96)
    h = f"{'Model':14s} | {'NonEmb':>9s} | {'K=4':>7s} | {'K=8':>7s} | {'K=12':>7s} | {'K=16':>7s} | {'Phi=0@K4':>9s} | {'Time':>6s}"
    print(h)
    print("-" * len(h))
    for name, r in results.items():
        a = r["acc_by_K"]
        zp = f"{r['zero_phi_K4']*100:8.2f}%" if r["zero_phi_K4"] is not None else "      N/A"
        print(
            f"{name:14s} | {r['non_emb_params']:9,d} | {a['4']*100:6.2f}% | {a['8']*100:6.2f}% | "
            f"{a['12']*100:6.2f}% | {a['16']*100:6.2f}% | {zp} | {r['train_seconds']:5.0f}s"
        )

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    styles = {
        "global_tf": ("#374151", "--", "Global TF 4L (O(N) KV Cache)"),
        "swa_tf_W12": ("#9CA3AF", ":", "SWA-TF 4L (W=12, max RF=44 < 57)"),
        "gla_O1": ("#7C3AED", "-.", "GLA 4L (O(1) Matrix-State RNN)"),
        "pfd_M16": ("#60A5FA", "-", "Causal PFD-Net v1.3 (W=12, M=16)"),
        "pfd_M32": ("#2563EB", "-", "Causal PFD-Net v1.3 (W=12, M=32)"),
        "pfd_M64": ("#DC2626", "-", "Causal PFD-Net v1.3 (W=12, M=64)"),
    }
    for name in model_names:
        c, ls, lbl = styles[name]
        vals = [results[name]["acc_by_K"][str(k)] * 100 for k in k_list]
        ax.plot(k_list, vals, color=c, ls=ls, lw=2.3, marker="o", ms=5.5, label=lbl)
    ax.set_title("Stage 2 MQAR Capacity Curve (N=120, Retrieval Gap >= 57 > Local RF=44)")
    ax.set_xlabel("Number of Key-Value Pairs K")
    ax.set_ylabel("Exact Associative Recall Accuracy (%)")
    ax.set_xticks(k_list)
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    p = out_dir / "stage2_mqar_capacity_curve.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"\nSaved plot: {p}")


if __name__ == "__main__":
    main()
