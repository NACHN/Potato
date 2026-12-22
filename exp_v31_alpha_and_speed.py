"""Controlled 3-Route Alpha Ablation & Speed Verification for Potato v3.1 (RTX 4060).

Compares all three physically principled alpha formulations side-by-side with IDENTICAL
seeds, data, and v3.1 high-speed GPU kernels (TF32 + multi-head TDGL + C=64 WY):
  1. alpha_mode = "none"       : alpha == 1.0 (pure lossless Householder + Stiefel, ZERO magic number!)
  2. alpha_mode = "multiscale" : geometric head timescales tau_h in [16, 2048] (ZERO magic number!)
  3. alpha_mode = "fixed_5.8"  : uniform per-token bias = 5.8 (physical unit match to v2.0 chunk-32 bias=3.0)

Benchmarks:
  Part A (~5m):  Zoology MQAR (K=4,8,12,16) + Full-Rank Stiefel Higgs Singular-Value Spectrum
  Part B (~27m): 15.7M TinyStories (13.11M tokens, 1,600 steps, head-to-head vs v2.0 & v3.0)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from causal_pfd_net import verify_strict_causality
from causal_pfd_v3_fast import CausalPFDLMv3Fast
from exp_stage2_mqar import VOCAB_SIZE as MQAR_VOCAB, eval_mqar, generate_mqar_batch, make_fixed_mqar
from train_small_llm import sample_pretrain_batch
from train_v3_llm_overnight import compute_dual_field_cka, eval_lm_ppl_v3, plot_doc_boundary_domain_walls


MODES = ["none", "multiscale", "fixed_5.8"]
MODE_META = {
    "none":       {"label": "v3.1 No-Alpha (alpha=1)",    "color": "#DC2626", "marker": "o"},
    "multiscale": {"label": "v3.1 Multi-Scale tau[16..2k]", "color": "#2563EB", "marker": "s"},
    "fixed_5.8":  {"label": "v3.1 Fixed Bias=5.8",         "color": "#059669", "marker": "^"},
}


def run_mqar_ablation(out_dir: Path, device: torch.device) -> Tuple[Dict[str, dict], Dict[str, np.ndarray]]:
    print(f"\n{'#'*96}", flush=True)
    print("PART A: ZOOLOGY MQAR (K=4,8,12,16) + STIEFEL HIGGS SPECTRUM — 3 ALPHA ROUTES", flush=True)
    print(f"{'#'*96}", flush=True)

    eval_sets = {k: make_fixed_mqar(512, k, seed=9000 + k) for k in (4, 8, 12, 16)}
    mqar_res: Dict[str, dict] = {}
    sv_map: Dict[str, np.ndarray] = {}

    for mode in MODES:
        torch.manual_seed(42)
        np.random.seed(42)
        model = CausalPFDLMv3Fast(
            vocab_size=MQAR_VOCAB, d_inv=128, h_state=160, d_psi=32, n_psi_heads=4,
            n_heads=4, n_field_heads=4, field_dim=48, chunk_size=12, window=12,
            mlp_x_dim=640, default_steps=4, stiefel_every=2, alpha_mode=mode, autonomous=False,
        ).to(device)
        tot, ne = model.count_parameters()
        leak = verify_strict_causality(model, seq_len=48, steps=4)
        print(f"\n  [MQAR | {mode:10s}] params={tot:,} (non_emb={ne:,}) | leak={leak:.1e}", flush=True)

        steps = 3000
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=7.5e-5)
        rng = np.random.default_rng(42)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            model.barrier_scale = min(1.0, 0.15 + 0.85 * (step / max(1, int(0.15 * steps))))
            opt.zero_grad(set_to_none=True)
            k_cur = int(rng.choice([4, 8, 12, 16]))
            xb, yb = generate_mqar_batch(64, k_cur, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(xb, steps=4, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, MQAR_VOCAB), yb.reshape(-1), ignore_index=-100)
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, MQAR_VOCAB), yb.reshape(-1), ignore_index=-100)
                loss = 0.25 * l0 + 0.75 * l1 + 0.002 * out["eq_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 1000 == 0 or step == steps:
                a8 = eval_mqar(model, eval_sets[8][0], eval_sets[8][1], device, steps=4)
                a16 = eval_mqar(model, eval_sets[16][0], eval_sets[16][1], device, steps=4)
                print(f"    step {step:4d}/{steps} | loss={loss.item():.4f} | K=8:{a8*100:5.1f}% | K=16:{a16*100:5.1f}% | {time.perf_counter()-t0:5.1f}s", flush=True)

        acc_by_k = {str(k): eval_mqar(model, eval_sets[k][0], eval_sets[k][1], device, steps=4) for k in (4, 8, 12, 16)}
        z_w = eval_mqar(model, eval_sets[16][0], eval_sets[16][1], device, steps=4, zero_phi=True)
        model.eval()
        with torch.no_grad():
            erng = np.random.default_rng(777)
            xb16, _ = generate_mqar_batch(32, 16, erng, device)
            d = model(xb16, steps=4, return_diagnostics=True)
            svs = torch.linalg.svdvals(d["w_final"].float()).cpu().numpy().reshape(-1)
        sv_map[mode] = svs
        dt = time.perf_counter() - t0
        print(
            f"  --> [{mode:10s} DONE {dt:5.1f}s] K=4:{acc_by_k['4']*100:5.1f}% | K=8:{acc_by_k['8']*100:5.1f}% | "
            f"K=12:{acc_by_k['12']*100:5.1f}% | K=16:{acc_by_k['16']*100:5.1f}% (W=0:{z_w*100:4.1f}%) | "
            f"W SVs: mean={svs.mean():.3f} p50={np.median(svs):.3f} p90={np.percentile(svs,90):.3f}",
            flush=True,
        )
        mqar_res[mode] = {
            "params": tot, "non_emb": ne, "train_seconds": dt, "acc_by_k": acc_by_k, "zero_w_k16": z_w,
            "w_sv_mean": float(svs.mean()), "w_sv_std": float(svs.std()),
            "w_sv_p50": float(np.median(svs)), "w_sv_p90": float(np.percentile(svs, 90)),
        }
        del model, opt
        torch.cuda.empty_cache()

    return mqar_res, sv_map


def run_tinystories_ablation(out_dir: Path, device: torch.device) -> Dict[str, dict]:
    print(f"\n{'#'*96}", flush=True)
    print("PART B: 15.7M TINYSTORIES (13.11M TOKENS, 1,600 STEPS) — 3 ALPHA ROUTES HEAD-TO-HEAD", flush=True)
    print(f"{'#'*96}", flush=True)

    ts_dir = Path("data/tinystories")
    tr_data = np.memmap(ts_dir / "train.bin", dtype=np.uint16, mode="r")
    va_data = np.memmap(ts_dir / "val.bin", dtype=np.uint16, mode="r")
    tok_ts = Tokenizer.from_file(str(ts_dir / "tokenizer.json"))
    eos_id = tok_ts.token_to_id("<|eos|>") or 0

    ts_res: Dict[str, dict] = {}
    best_mode = None
    best_ppl_1k = 1e9
    best_state_path = out_dir / "best_15m_tmp.pt"

    for mode in MODES:
        cfg_15m = dict(
            vocab_size=4096, d_inv=384, h_state=512, d_psi=64, n_psi_heads=4,
            n_heads=8, n_field_heads=6, field_dim=48, chunk_size=64, window=64,
            mlp_x_dim=6336, default_steps=4, grad_checkpoint=False,
            stiefel_every=1, alpha_mode=mode,
        )
        torch.manual_seed(42)
        np.random.seed(42)
        model = CausalPFDLMv3Fast(**cfg_15m).to(device)
        tot, ne = model.count_parameters()
        leak = verify_strict_causality(model, seq_len=128, steps=4)
        print(f"\n  [15.7M TS | {mode:10s}] tot={tot:,} non_emb={ne:,} | leak={leak:.1e}", flush=True)

        steps = 1600
        mb, ga, seq_len = 8, 4, 256  # exact 13.11M tokens!
        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)

        def lr_lambda(s: int) -> float:
            w = 120
            if s < w:
                return (s + 1) / w
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, steps - w)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        rng = np.random.default_rng(42)
        hist = {"step": [], "val_ppl_256": []}
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            model.barrier_scale = min(1.0, 0.15 + 0.85 * (step / max(1, int(0.15 * steps))))
            opt.zero_grad(set_to_none=True)
            s_loss = 0.0
            for _ in range(ga):
                xb, yb = sample_pretrain_batch(tr_data, mb, seq_len, rng, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    T = int(rng.integers(3, 6))
                    out = model(xb, steps=T, return_tail_k=2)
                    l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, 4096), yb.reshape(-1))
                    l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, 4096), yb.reshape(-1))
                    loss = 0.25 * l0 + 0.75 * l1 + 0.001 * out["eq_loss"]
                (loss / ga).backward()
                s_loss += float(loss.item()) / ga
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 400 == 0 or step == steps:
                vr = eval_lm_ppl_v3(model, va_data, 256, device, steps=4, n_batches=20, batch_size=8, seed=101)
                hist["step"].append(step); hist["val_ppl_256"].append(vr["ppl"])
                tok_s = (step * mb * ga * seq_len) / max(1e-3, time.perf_counter() - t0)
                print(f"    step {step:4d}/{steps} | tr_loss={s_loss:.4f} | val_ppl@256={vr['ppl']:5.2f} | {tok_s:,.0f} tok/s | {time.perf_counter()-t0:5.1f}s", flush=True)

        train_sec = time.perf_counter() - t0
        tok_s_avg = (steps * mb * ga * seq_len) / max(1e-3, train_sec)
        extrap = {
            "256": eval_lm_ppl_v3(model, va_data, 256, device, steps=4, n_batches=24, batch_size=8, seed=999),
            "512": eval_lm_ppl_v3(model, va_data, 512, device, steps=4, n_batches=16, batch_size=4, seed=999),
            "1024": eval_lm_ppl_v3(model, va_data, 1024, device, steps=4, n_batches=12, batch_size=2, seed=999),
        }
        w_off_1k = eval_lm_ppl_v3(model, va_data, 1024, device, steps=4, zero_phi=True, n_batches=12, batch_size=2, seed=999)
        psi_off_1k = eval_lm_ppl_v3(model, va_data, 1024, device, steps=4, zero_psi=True, n_batches=12, batch_size=2, seed=999)
        cka = compute_dual_field_cka(model, va_data, 256, device)

        print(
            f"  --> [15.7M {mode:10s} DONE {train_sec:.0f}s | {tok_s_avg:,.0f} tok/s] "
            f"@256={extrap['256']['ppl']:.2f} | @512={extrap['512']['ppl']:.2f} | @1024={extrap['1024']['ppl']:.2f} "
            f"(W=0:{w_off_1k['ppl']:.2f} | Psi=0:{psi_off_1k['ppl']:.2f}) | "
            f"CKA(Psi,X)={cka['cka_psi_x']:.3f} | W_SV_p50={cka['w_sv_p50']:.3f}",
            flush=True,
        )

        if extrap["1024"]["ppl"] < best_ppl_1k:
            best_ppl_1k = extrap["1024"]["ppl"]
            best_mode = mode
            plot_doc_boundary_domain_walls(
                model, va_data, eos_id, f"15.7M TinyStories v3.1 ({mode})",
                out_dir / "best_15m_domain_walls.png", device, seq_len=384,
            )
            torch.save(model.state_dict(), best_state_path)

        ts_res[mode] = {
            "total_params": tot, "non_emb_params": ne,
            "train_seconds": train_sec, "tok_per_sec": tok_s_avg,
            "history": hist, "extrap": extrap,
            "w_off_1024": w_off_1k, "psi_off_1024": psi_off_1k, "diagnostics": cka,
        }
        del model, opt
        torch.cuda.empty_cache()

    if best_state_path.exists():
        best_state_path.rename(out_dir / f"v31_15m_best_{best_mode}.pt")
    return ts_res


def plot_summary(mqar_res: Dict[str, dict], sv_map: Dict[str, np.ndarray], ts_res: Dict[str, dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.9))

    # Panel 1: Zoology MQAR Recall (K=4,8,12,16)
    ks = [4, 8, 12, 16]
    axes[0].plot(ks, [97.5, 96.8, 95.2, 93.7], "--", color="#111827", marker="D", lw=1.6, alpha=0.8, label="PFD v2.0 (chunk-32, ref)")
    axes[0].plot(ks, [76.0, 58.5, 48.2, 43.6], ":", color="#9CA3AF", marker="x", lw=1.6, label="v3.0 Legacy (bias=3.2)")
    for mode in MODES:
        ys = [mqar_res[mode]["acc_by_k"][str(k)] * 100.0 for k in ks]
        meta = MODE_META[mode]
        axes[0].plot(ks, ys, "-", color=meta["color"], marker=meta["marker"], lw=2.2, label=meta["label"])
    axes[0].set_title("A. Zoology MQAR Associative Recall (K=4..16)")
    axes[0].set_xlabel("Number of Key-Value Pairs K")
    axes[0].set_ylabel("Exact Value Recall Accuracy (%)")
    axes[0].set_xticks(ks)
    axes[0].set_ylim(0, 105)
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=7.8, loc="lower left")

    # Panel 2: Stiefel Fast-Field W Higgs Singular-Value Spectrum at MQAR K=16
    bins = np.linspace(0.0, 2.0, 42)
    for mode in MODES:
        svs = sv_map[mode]
        meta = MODE_META[mode]
        axes[1].hist(
            svs, bins=bins, density=True, alpha=0.45, color=meta["color"], edgecolor=meta["color"], lw=0.8,
            label=f"{mode} (mean={svs.mean():.2f}, p50={np.median(svs):.2f})",
        )
    axes[1].axvline(1.0, color="black", ls="--", lw=1.6, label="O(d) Manifold: sigma = 1.0")
    axes[1].set_title("B. Stiefel Fast-Field W Singular-Value Spectrum (MQAR K=16)")
    axes[1].set_xlabel("Singular Value sigma(W)")
    axes[1].set_ylabel("Density")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=7.8, loc="upper right")

    # Panel 3: 15.7M TinyStories Length Extrapolation (256 -> 512 -> 1024)
    lens = [256, 512, 1024]
    axes[2].plot(lens, [7.90, 7.59, 7.75], "--", color="#111827", marker="D", lw=1.6, alpha=0.8, label="PFD v2.0 (ref)")
    axes[2].plot(lens, [8.37, 8.24, 7.72], ":", color="#9CA3AF", marker="x", lw=1.6, label="v3.0 Legacy (bias=3.2)")
    for mode in MODES:
        ys = [ts_res[mode]["extrap"][str(L)]["ppl"] for L in lens]
        meta = MODE_META[mode]
        axes[2].plot(lens, ys, "-", color=meta["color"], marker=meta["marker"], lw=2.2, label=meta["label"])
    axes[2].set_title("C. 15.7M TinyStories Extrapolation (Train N=256)")
    axes[2].set_xlabel("Evaluation Sequence Length N")
    axes[2].set_ylabel("Validation Perplexity (Lower is Better)")
    axes[2].set_xticks(lens)
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(fontsize=7.8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("runs/v31_alpha_speed")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print(f"Potato v3.1 Alpha & Speed Controlled Benchmark | device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'})", flush=True)

    mqar_res, sv_map = run_mqar_ablation(out_dir, device)
    (out_dir / "mqar_results.json").write_text(json.dumps(mqar_res, indent=2), encoding="utf-8")

    ts_res = run_tinystories_ablation(out_dir, device)
    summary = {
        "total_minutes": (time.perf_counter() - t_all) / 60.0,
        "mqar": mqar_res,
        "tinystories_15m": ts_res,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_summary(mqar_res, sv_map, ts_res, out_dir / "v31_alpha_comparison.png")

    print(f"\n{'='*96}", flush=True)
    print(f"ALL 3 ROUTES COMPLETE in {summary['total_minutes']:.1f} min! Saved to {out_dir}", flush=True)
    print(f"{'='*96}", flush=True)


if __name__ == "__main__":
    main()
