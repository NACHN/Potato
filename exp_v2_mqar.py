"""Test Causal PFD-Net v2.0 (Gated Delta-Rule Operator Field Phi_W) on Stage 2 MQAR.

Merges directly with saved runs/stage2_mqar/results.json (Global TF, SWA-TF,
GLA, and PFD v1.3 M=16/32/64) and replots the complete MQAR capacity curve!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from causal_pfd_net import verify_strict_causality
from causal_pfd_v2 import CausalPFDLMv2
from exp_stage2_mqar import (
    IGNORE_INDEX,
    SEQ_LEN,
    VOCAB_SIZE,
    eval_mqar,
    generate_mqar_batch,
    make_fixed_mqar,
)


def train_v2_mqar(name: str, key_dim: int, val_dim: int, mlp_x_dim: int, eval_sets: dict, device: torch.device, steps: int = 2500) -> dict:
    torch.manual_seed(42)
    np.random.seed(42)
    model = CausalPFDLMv2(
        vocab_size=VOCAB_SIZE,
        d_inv=128,
        h_state=160,
        n_heads=4,
        n_field_heads=4,
        field_key_dim=key_dim,
        field_val_dim=val_dim,
        chunk_size=12,
        window=12,
        mlp_x_dim=mlp_x_dim,
        default_steps=4,
    ).to(device)
    leak = verify_strict_causality(model, seq_len=48, steps=4)
    _, non_emb = model.count_parameters()
    print(f"\n{'='*84}", flush=True)
    print(f"Stage 2 MQAR [{name}] | non_emb={non_emb:,} | Phi_W=4x{key_dim}x{val_dim} | leak={leak:.1e}", flush=True)
    print(f"{'='*84}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.95), weight_decay=0.01)

    def lr_lambda(s: int) -> float:
        w = 200
        if s < w:
            return (s + 1) / w
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, steps - w)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(442)
    use_bf16 = device.type == "cuda"
    k_choices = [4, 8, 12, 16]
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        k_now = int(k_choices[int(rng.integers(0, len(k_choices)))])
        xb, yb = generate_mqar_batch(128, k_now, rng, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            T = int(rng.integers(3, 5))
            out = model(xb, steps=T, return_tail_k=2)
            l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=IGNORE_INDEX)
            l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=IGNORE_INDEX)
            loss = 0.3 * l0 + 0.7 * l1 + 0.002 * out["eq_loss"]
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
    zero_phi_k4 = eval_mqar(model, *eval_sets[4], device, steps=4, zero_phi=True)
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
    res_path = out_dir / "results.json"
    results = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}

    results["pfd_v2_op48"] = train_v2_mqar("pfd_v2_op48", 48, 48, 640, eval_sets, device, steps=2500)
    results["pfd_v2_op64"] = train_v2_mqar("pfd_v2_op64", 64, 64, 512, eval_sets, device, steps=2500)

    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 98)
    print("STAGE 2 MQAR FULL COMPARISON (Including PFD-Net v2.0 Live-Weight Operator Field Phi_W)")
    print("=" * 98)
    h = f"{'Model':14s} | {'NonEmb':>9s} | {'K=4':>7s} | {'K=8':>7s} | {'K=12':>7s} | {'K=16':>7s} | {'Phi=0@K4':>9s} | {'Time':>6s}"
    print(h)
    print("-" * len(h))
    order = ["global_tf", "swa_tf_W12", "gla_O1", "pfd_M16", "pfd_M64", "pfd_v2_op48", "pfd_v2_op64"]
    for name in order:
        if name not in results:
            continue
        r = results[name]
        a = r["acc_by_K"]
        zp = f"{r['zero_phi_K4']*100:8.2f}%" if r.get("zero_phi_K4") is not None else "      N/A"
        print(
            f"{name:14s} | {r['non_emb_params']:9,d} | {a['4']*100:6.2f}% | {a['8']*100:6.2f}% | "
            f"{a['12']*100:6.2f}% | {a['16']*100:6.2f}% | {zp} | {r['train_seconds']:5.0f}s"
        )

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    styles = {
        "global_tf": ("#374151", "--", "Global TF 4L (O(N) KV Cache)"),
        "swa_tf_W12": ("#9CA3AF", ":", "SWA-TF 4L (W=12, blind >44)"),
        "gla_O1": ("#7C3AED", "-.", "GLA 4L (O(1) Linear RNN)"),
        "pfd_M16": ("#93C5FD", "-", "PFD v1.3 Vector Field (M=16)"),
        "pfd_M64": ("#60A5FA", "-", "PFD v1.3 Vector Field (M=64)"),
        "pfd_v2_op48": ("#059669", "-", "PFD v2.0 Delta Operator Field (4x48x48)"),
        "pfd_v2_op64": ("#DC2626", "-", "PFD v2.0 Delta Operator Field (4x64x64)"),
    }
    for name in order:
        if name not in results:
            continue
        c, ls, lbl = styles[name]
        lw = 2.8 if "v2" in name else 2.0
        vals = [results[name]["acc_by_K"][str(k)] * 100 for k in k_list]
        ax.plot(k_list, vals, color=c, ls=ls, lw=lw, marker="o", ms=5.5, label=lbl)
    ax.set_title("Stage 2 MQAR: Vector-Slot Phi (v1.3) vs. Live-Weight Delta Operator Field Phi_W (v2.0)")
    ax.set_xlabel("Number of Key-Value Pairs K (Retrieval Gap >= 57 > Local RF=44)")
    ax.set_ylabel("Exact Associative Recall Accuracy (%)")
    ax.set_xticks(k_list)
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.2, loc="center right")
    fig.tight_layout()
    p = out_dir / "stage2_mqar_v2_operator_field.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"\nSaved plot: {p}")


if __name__ == "__main__":
    main()
