"""Test Causal PFD-Net v2.0 (Live-Weight Delta Operator Field Phi_W) on TinyStories 15.7M.

Directly compares strictly parameter-matched (~15.7M total, 14.15M non-emb)
Causal PFD-Net v2.0 against ALL four competing families on the exact same
13.11M TinyStories token stream:
  - Llama-TF 8L (15.74M):   8.21 / 8.81 / 12.10
  - SWA-TF 8L (15.74M):     8.06 / 7.79 /  7.98
  - GLA 8L (15.73M):        8.48 / 8.20 /  8.32
  - PFD v1.3 Equal (15.71M):7.97 / 7.71 /  7.91
  - PFD v2.0 Equal (15.71M): [testing T in [3,5] (4.0x FLOPs) AND T in [4,8] (6.0x FLOPs)!]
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
from tokenizers import Tokenizer

from causal_pfd_net import verify_strict_causality
from causal_pfd_v2 import CausalPFDLMv2
from train_stage3_lm import evaluate_ppl, generate_text, sample_lm_batch


def run_v2_lm(
    name: str,
    t_min: int,
    t_max: int,
    eval_t: int,
    train_data: np.memmap,
    val_data: np.memmap,
    tok: Tokenizer,
    device: torch.device,
    out_dir: Path,
    steps: int = 1600,
    micro_batch: int = 8,
    grad_accum: int = 4,
    seq_len: int = 256,
    lr: float = 8e-4,
    warmup: int = 150,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    vocab_size = tok.get_vocab_size()
    # Strictly matched to ~14.15M non-emb (15.72M total)
    model = CausalPFDLMv2(
        vocab_size=vocab_size,
        d_inv=384,
        h_state=512,
        n_heads=8,
        n_field_heads=8,
        field_key_dim=64,
        field_val_dim=64,
        chunk_size=32,
        window=64,
        mlp_x_dim=6160,
        default_steps=eval_t,
    ).to(device)
    leak = verify_strict_causality(model, seq_len=96, steps=eval_t)
    tot, non_emb = model.count_parameters()
    tok_per_step = micro_batch * grad_accum * seq_len

    print(f"\n{'='*90}", flush=True)
    print(
        f"Training [{name}] | total={tot:,} | non_emb={non_emb:,} | T=[{t_min},{t_max}] | "
        f"Phi_W=8x64x64 (32.8Kf) | B/tok@4k={model.bytes_per_token(4096)/1e6:.2f}MB | leak={leak:.1e}",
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
        for _ in range(grad_accum):
            xb, yb = sample_lm_batch(train_data, micro_batch, seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                T = int(rng.integers(t_min, t_max + 1))
                out = model(xb, steps=T, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, vocab_size), yb.reshape(-1))
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, vocab_size), yb.reshape(-1))
                loss = 0.3 * l0 + 0.7 * l1 + 0.002 * out["eq_loss"]
            (loss / grad_accum).backward()
            step_loss += float(loss.item()) / grad_accum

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

    t_scaling = {
        str(t): evaluate_ppl(model, val_data, 256, device, steps=t, n_batches=32, batch_size=16)
        for t in (2, 3, 4, 6, 8, 10)
    }
    len_extrap = {
        str(L): evaluate_ppl(model, val_data, L, device, steps=eval_t, n_batches=24, batch_size=bs)
        for L, bs in [(256, 16), (512, 8), (1024, 4)]
    }
    phi_ablation = {}
    for L, bs in [(512, 8), (1024, 4)]:
        r_on = len_extrap[str(L)]
        r_off = evaluate_ppl(model, val_data, L, device, steps=eval_t, zero_phi=True, n_batches=24, batch_size=bs)
        phi_ablation[str(L)] = {
            "ppl_normal": r_on["ppl"],
            "ppl_zero_phi": r_off["ppl"],
            "ppl_delta": r_off["ppl"] - r_on["ppl"],
        }

    prompts = [
        "Once upon a time, there was a little girl named Lily who",
        "One sunny day, a big dog named Max found a",
    ]
    samples = [generate_text(model, tok, p, device, max_new_tokens=110, steps=eval_t, seed=42 + idx)
               for idx, p in enumerate(prompts)]

    bpt = {str(n): model.bytes_per_token(n) for n in (256, 1024, 4096)}
    del model, opt
    torch.cuda.empty_cache()

    return {
        "name": name,
        "total_params": tot,
        "non_emb_params": non_emb,
        "train_seconds": train_seconds,
        "bytes_per_token": bpt,
        "history": hist,
        "t_scaling_256": t_scaling,
        "len_extrap": len_extrap,
        "phi_ablation": phi_ablation,
        "samples": samples,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path("data/tinystories")
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")

    out_dir = Path("runs/exp_v2_tinystories")
    out_dir.mkdir(parents=True, exist_ok=True)

    res_t4 = run_v2_lm("pfd_v2_equal_T4", 3, 5, 4, train_data, val_data, tok, device, out_dir)
    results = {"pfd_v2_equal_T4": res_t4}
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Compare with all 4 families
    s3 = json.loads(Path("runs/stage3_tinystories/results.json").read_text(encoding="utf-8"))
    s1 = json.loads(Path("runs/step1_baselines/results.json").read_text(encoding="utf-8"))
    table = [
        ("llama_tf_15m", s3["baseline_15m"]),
        ("swa_tf_15m", s1["swa_tf_15m"]),
        ("gla_15m", s1["gla_15m"]),
        ("pfd_v13_equal (T=6)", s3["pfd_v13_equal"]),
        ("pfd_v2_equal (T=4)", res_t4),
    ]
    print("\n" + "=" * 108)
    print("PFD-NET v2.0 (LIVE-WEIGHT OPERATOR FIELD Phi_W) vs. ALL 4 FAMILIES (TinyStories 13.11M tok)")
    print("=" * 108)
    h = f"{'Model':22s} | {'Total':>7s} | {'PPL@256':>7s} | {'PPL@512':>7s} | {'PPL@1024':>8s} | {'Phi=0@1k':>9s} | {'MB@4k':>7s} | {'Time':>6s}"
    print(h)
    print("-" * len(h))
    for label, r in table:
        poff = r.get("phi_ablation", {}).get("1024", {}).get("ppl_zero_phi")
        if poff is None:
            poff = r.get("phi_ablation", {}).get("512", {}).get("ppl_zero_phi")
        poff_s = f"{poff:9.2f}" if poff is not None else "      N/A"
        print(
            f"{label:22s} | {r['total_params']/1e6:6.2f}M | {r['len_extrap']['256']['ppl']:7.2f} | "
            f"{r['len_extrap']['512']['ppl']:7.2f} | {r['len_extrap']['1024']['ppl']:8.2f} | "
            f"{poff_s} | {r['bytes_per_token']['4096']/1e6:6.1f}M | {r['train_seconds']:5.0f}s"
        )

    with open(out_dir / "samples.txt", "w", encoding="utf-8") as f:
        for idx, s in enumerate(res_t4["samples"]):
            f.write(f"[Sample {idx+1}]\n{s}\n\n")


if __name__ == "__main__":
    main()
