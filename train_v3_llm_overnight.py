"""Overnight Potato v3.0 x CHAOS Real LLM Suite (MQAR + 15.7M TinyStories + 35M FineWeb-Edu + SFT).

Uses `CausalPFDLMv3Fast` (exact WY chunk-parallel Householder beta in (0,2) + Stiefel condensation
+ chunk-parallel TDGL slow field Psi + non-additive gauge coupling, verified max_abs_diff = 5.4e-7,
strictly causal leak = 0.0e+00, O(1) Decode memory!).

Runs cleanly end-to-end (~7.0 hours on RTX 4060 8GB):
  Stage A (~4m):    Zoology MQAR (K=4,8,12,16, ~895K matched to v2.0) + Full-Rank Stiefel Higgs Spectrum!
  Stage B (~13m):   15.7M TinyStories (EXACT same 13.11M tok, 1600 steps, head-to-head vs Llama/SWA/GLA/v2.0)
                    + Cross-Story Boundary Domain-Wall Plot + Psi=0 / W=0 / CKA(Psi, X)!
  Stage C (~5.5h):  35M FineWeb-Edu (EXACT same 163.84M tok, 10,000 steps, head-to-head vs Llama/SWA/v2.0!)
                    + 512/1024/2048/4096 (8x) Extrapolation + Psi=0 / W=0 / CKA + 4-Family Comparison Plot
                    + Real FineWeb-Edu Document-Boundary Domain Wall Plot!
  Stage D (~1.1h):  35M Aligned Chat SFT (3,000 steps = 96k aligned chats, saved separately to
                    runs/v3_llm_overnight/35m_fineweb/checkpoints/chat_v3_arch_final.pt).
"""

from __future__ import annotations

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
import torch.nn.functional as F
from tokenizers import Tokenizer

from causal_pfd_net import verify_strict_causality
from causal_pfd_v3_fast import CausalPFDLMv3Fast
from diagnostics import linear_cka
from exp_stage2_mqar import VOCAB_SIZE as MQAR_VOCAB, eval_mqar, generate_mqar_batch, make_fixed_mqar
from train_overnight_10h import AlignedSFTDataset, eval_aligned_sft
from train_small_llm import eval_pretrain_ppl, generate_reply, sample_pretrain_batch


# ---------------------------------------------------------------------------
# Helper: Eval PPL for TinyStories / FineWeb-Edu with optional zero_phi / zero_psi
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_lm_ppl_v3(
    model: CausalPFDLMv3Fast,
    val_data: np.memmap,
    seq_len: int,
    device: torch.device,
    steps: int = 4,
    zero_phi: bool = False,
    zero_psi: bool = False,
    n_batches: int = 16,
    batch_size: int = 8,
    seed: int = 2026,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    tot_loss = 0.0
    for _ in range(n_batches):
        xb, yb = sample_pretrain_batch(val_data, batch_size, seq_len, rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lg = model(xb, steps=steps, zero_phi=zero_phi, zero_psi=zero_psi)["logits"]
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1))
        tot_loss += float(loss.item())
    avg = tot_loss / n_batches
    return {"loss": avg, "ppl": math.exp(min(20.0, avg))}


@torch.no_grad()
def compute_dual_field_cka(model: CausalPFDLMv3Fast, val_data: np.memmap, seq_len: int, device: torch.device) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(4242)
    xb, _ = sample_pretrain_batch(val_data, 8, seq_len, rng, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        d = model(xb, steps=4, return_diagnostics=True)
    pf = d["psi_final"].reshape(-1, model.d_psi).float().cpu()
    xf = d["x_final"].reshape(-1, model.h_state).float().cpu()
    zf = d["z_invar"].reshape(-1, model.d_inv).float().cpu()
    sub = torch.linspace(0, pf.shape[0] - 1, min(2048, pf.shape[0])).long()
    svs = torch.linalg.svdvals(d["w_final"].float()).cpu().numpy().reshape(-1)
    return {
        "cka_psi_x": float(linear_cka(pf[sub], xf[sub])),
        "cka_psi_z": float(linear_cka(pf[sub], zf[sub])),
        "psi_rms": float(pf.pow(2).mean().sqrt().item()),
        "w_sv_mean": float(svs.mean()),
        "w_sv_std": float(svs.std()),
        "w_sv_p50": float(np.median(svs)),
        "w_sv_p90": float(np.percentile(svs, 90)),
    }


@torch.no_grad()
def plot_doc_boundary_domain_walls(
    model: CausalPFDLMv3Fast,
    val_data: np.memmap,
    eos_id: int,
    title_prefix: str,
    out_path: Path,
    device: torch.device,
    seq_len: int = 384,
) -> None:
    """Find a validation slice containing real `<|eos|>` document boundaries and plot Psi Domain Walls!"""
    model.eval()
    # Search for a clean 384-token window with 2-4 real <|eos|> document boundaries
    chosen_start = 0
    best_cnt = 0
    for s in range(0, min(len(val_data) - seq_len - 1, 200000), 192):
        seg = val_data[s : s + seq_len]
        cnt = int((seg == eos_id).sum())
        if 2 <= cnt <= 4:
            chosen_start = s
            best_cnt = cnt
            break
        if cnt > best_cnt:
            chosen_start = s
            best_cnt = cnt

    toks = val_data[chosen_start : chosen_start + seq_len].astype(np.int64)
    xb = torch.from_numpy(toks[None, :]).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        d = model(xb, steps=4, return_diagnostics=True)
    psi = d["psi_final"][0].float().cpu().numpy()   # [L, d_psi]
    mu = d["mu_final"][0].float().cpu().numpy()     # [L, d_psi]
    ret = d["ret_final"][0].float().cpu().numpy()   # [L, d_psi]
    w_svs = torch.linalg.svdvals(d["w_final"].float()).cpu().numpy().reshape(-1)

    psi_c = psi - psi.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(psi_c, full_matrices=False)
    pc1 = psi_c @ vt[0]
    pc2 = psi_c @ vt[1]
    eos_pos = np.where(toks == eos_id)[0]
    xs = np.arange(seq_len)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.5))
    for p in eos_pos:
        axes[0].axvline(p, color="#111827", ls="--", lw=1.2, alpha=0.8)
        axes[1].axvline(p, color="#111827", ls="--", lw=1.2, alpha=0.8)

    axes[0].plot(xs, pc1, color="#DC2626", lw=1.8, label="Slow Field Psi (PC1)")
    axes[0].plot(xs, pc2, color="#2563EB", lw=1.4, alpha=0.85, label="Slow Field Psi (PC2)")
    axes[0].set_title(f"{title_prefix}: Slow Field Psi Across Real Doc Boundaries")
    axes[0].set_xlabel("Token Position i (Dashed = Real <|eos|> Story/Doc Boundary)")
    axes[0].set_ylabel("Psi Order Parameter Projection")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8.2)

    axes[1].plot(xs, ret.mean(axis=-1), color="#059669", lw=1.8, label="Vacuum Retention a_psi(i)")
    ax2 = axes[1].twinx()
    ax2.plot(xs, mu.mean(axis=-1), color="#7C3AED", lw=1.4, ls="-.", alpha=0.85, label="TDGL Temp Gate mu(i)")
    axes[1].set_title("TDGL Vacuum Lock & Melt at Real Document Switches")
    axes[1].set_xlabel("Token Position i (Dashed = <|eos|>)")
    axes[1].set_ylabel("Mean Retention a_psi", color="#059669")
    ax2.set_ylabel("Mean Temp Gate mu", color="#7C3AED")
    axes[1].grid(True, alpha=0.25)
    l1, lb1 = axes[1].get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    axes[1].legend(l1 + l2, lb1 + lb2, fontsize=8.0, loc="lower right")

    axes[2].hist(w_svs, bins=np.linspace(0.0, 2.0, 40), density=True, color="#DC2626", alpha=0.7,
                 label=f"Stiefel W SVs (mean={w_svs.mean():.2f}, p50={np.median(w_svs):.2f})")
    axes[2].axvline(1.0, color="black", ls="--", lw=1.5, label="O(d) Manifold: sigma = 1.0")
    axes[2].set_title(f"{title_prefix}: Fast Field W Higgs Singular-Value Spectrum")
    axes[2].set_xlabel("Singular Value sigma(W)")
    axes[2].set_ylabel("Density")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Stage A: Zoology MQAR (K=4,8,12,16) + Full-Rank Stiefel Higgs Spectrum
# ---------------------------------------------------------------------------

def run_stage_a_mqar(out_dir: Path, device: torch.device) -> dict:
    print(f"\n{'#'*94}", flush=True)
    print("STAGE A: ZOOLOGY MQAR (K=4,8,12,16) + FULL-RANK STIEFEL HIGGS SPECTRUM (~895K)", flush=True)
    print(f"{'#'*94}", flush=True)

    torch.manual_seed(42)
    np.random.seed(42)
    model = CausalPFDLMv3Fast(
        vocab_size=MQAR_VOCAB, d_inv=128, h_state=160, d_psi=32, n_heads=4,
        n_field_heads=4, field_dim=48, chunk_size=12, window=12, mlp_x_dim=640,
        default_steps=4, autonomous=False,
    ).to(device)
    tot, ne = model.count_parameters()
    leak = verify_strict_causality(model, seq_len=48, steps=4)
    print(f"  [v3_mqar] params={tot:,} (non_emb={ne:,}) | leak={leak:.1e}", flush=True)

    eval_sets = {k: make_fixed_mqar(512, k, seed=9000 + k) for k in (4, 8, 12, 16)}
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
        if step % 600 == 0 or step == steps:
            a8 = eval_mqar(model, eval_sets[8][0], eval_sets[8][1], device, steps=4)
            a16 = eval_mqar(model, eval_sets[16][0], eval_sets[16][1], device, steps=4)
            print(f"  [v3_mqar] step {step:4d}/{steps} | loss={loss.item():.4f} | K=8: {a8*100:5.1f}% | K=16: {a16*100:5.1f}% | {time.perf_counter()-t0:5.1f}s", flush=True)

    acc_by_k = {str(k): eval_mqar(model, eval_sets[k][0], eval_sets[k][1], device, steps=4) for k in (4, 8, 12, 16)}
    z_w = eval_mqar(model, eval_sets[16][0], eval_sets[16][1], device, steps=4, zero_phi=True)
    # Extract full-rank W singular values at K=16
    model.eval()
    with torch.no_grad():
        erng = np.random.default_rng(777)
        xb16, _ = generate_mqar_batch(32, 16, erng, device)
        d = model(xb16, steps=4, return_diagnostics=True)
        svs = torch.linalg.svdvals(d["w_final"].float()).cpu().numpy().reshape(-1)
    print(
        f"  --> [v3_mqar Done] K=4:{acc_by_k['4']*100:5.1f}% | K=8:{acc_by_k['8']*100:5.1f}% | "
        f"K=12:{acc_by_k['12']*100:5.1f}% | K=16:{acc_by_k['16']*100:5.1f}% (W=0: {z_w*100:4.1f}%) | "
        f"W SVs: mean={svs.mean():.3f} p50={np.median(svs):.3f} p90={np.percentile(svs,90):.3f}",
        flush=True,
    )

    # Save MQAR Higgs Spectrum plot
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.hist(svs, bins=np.linspace(0.0, 2.0, 45), density=True, color="#DC2626", alpha=0.72,
            label=f"Potato v3.0 Stiefel W @ MQAR K=16 (mean={svs.mean():.2f}, p50={np.median(svs):.2f})")
    ax.axvline(1.0, color="black", ls="--", lw=1.6, label="Orthogonal Manifold O(d): sigma = 1.0")
    ax.set_title("Stage A: Full-Rank Fast Field W Singular-Value Spectrum (Zoology MQAR K=16)")
    ax.set_xlabel("Singular Value sigma(W)")
    ax.set_ylabel("Density")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "stage_a_mqar_stiefel_spectrum.png", dpi=150)
    plt.close(fig)

    del model
    torch.cuda.empty_cache()
    return {
        "params": tot, "non_emb": ne, "train_seconds": time.perf_counter() - t0,
        "acc_by_k": acc_by_k, "zero_w_k16": z_w,
        "w_sv_mean": float(svs.mean()), "w_sv_std": float(svs.std()), "w_sv_p50": float(np.median(svs)),
    }


# ---------------------------------------------------------------------------
# Stage B: 15.7M TinyStories Head-to-Head vs Llama / SWA / GLA / PFD v2.0
# ---------------------------------------------------------------------------

def run_stage_b_tinystories_15m(out_dir: Path, device: torch.device) -> dict:
    print(f"\n{'#'*94}", flush=True)
    print("STAGE B: 15.7M TINYSTORIES HEAD-TO-HEAD (EXACT SAME 13.11M TOKENS AS LLAMA/SWA/GLA/V2.0)", flush=True)
    print(f"{'#'*94}", flush=True)

    ts_dir = Path("data/tinystories")
    tr_data = np.memmap(ts_dir / "train.bin", dtype=np.uint16, mode="r")
    va_data = np.memmap(ts_dir / "val.bin", dtype=np.uint16, mode="r")
    tok_ts = Tokenizer.from_file(str(ts_dir / "tokenizer.json"))
    eos_id = tok_ts.token_to_id("<|eos|>") or 0

    cfg_15m = dict(
        vocab_size=4096, d_inv=384, h_state=512, d_psi=64, n_heads=8,
        n_field_heads=6, field_dim=48, chunk_size=32, window=64,
        mlp_x_dim=6336, default_steps=4, grad_checkpoint=False,
    )
    torch.manual_seed(42)
    np.random.seed(42)
    model = CausalPFDLMv3Fast(**cfg_15m).to(device)
    tot, ne = model.count_parameters()
    leak = verify_strict_causality(model, seq_len=96, steps=4)
    b4k = model.bytes_per_token(4096) / 1e6
    print(f"  [v3_15.7M] tot={tot:,} non_emb={ne:,} | leak={leak:.1e} | B/tok@4k={b4k:.2f}MB", flush=True)

    steps = 1600
    mb, ga, seq_len = 8, 4, 256  # exact 8,192 tok/step x 1,600 = 13.11M tokens!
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
            print(f"  [v3_15.7M] step {step:4d}/{steps} | tr_loss={s_loss:.4f} | val_ppl@256={vr['ppl']:5.2f} | {tok_s:,.0f} tok/s | {time.perf_counter()-t0:5.1f}s", flush=True)

    train_sec = time.perf_counter() - t0
    sub_dir = out_dir / "15m_tinystories"
    sub_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), sub_dir / "v3_15m_final.pt")
    (sub_dir / "config.json").write_text(json.dumps(cfg_15m, indent=2), encoding="utf-8")

    # Exact 256 / 512 / 1024 extrapolation + W=0 & Psi=0 ablations + CKA + Story-Boundary Domain Wall Plot!
    extrap = {
        "256": eval_lm_ppl_v3(model, va_data, 256, device, steps=4, n_batches=24, batch_size=8, seed=999),
        "512": eval_lm_ppl_v3(model, va_data, 512, device, steps=4, n_batches=16, batch_size=4, seed=999),
        "1024": eval_lm_ppl_v3(model, va_data, 1024, device, steps=4, n_batches=12, batch_size=2, seed=999),
    }
    w_off_1k = eval_lm_ppl_v3(model, va_data, 1024, device, steps=4, zero_phi=True, n_batches=12, batch_size=2, seed=999)
    psi_off_1k = eval_lm_ppl_v3(model, va_data, 1024, device, steps=4, zero_psi=True, n_batches=12, batch_size=2, seed=999)
    cka = compute_dual_field_cka(model, va_data, 256, device)
    plot_doc_boundary_domain_walls(model, va_data, eos_id, "15.7M TinyStories v3.0", sub_dir / "tinystories_15m_domain_walls.png", device, seq_len=384)

    print(
        f"\n  --> [v3_15.7M Done in {train_sec:.0f}s] TinyStories PPL: "
        f"@256={extrap['256']['ppl']:.2f} | @512={extrap['512']['ppl']:.2f} | @1024={extrap['1024']['ppl']:.2f} "
        f"(W=0: {w_off_1k['ppl']:.2f} | Psi=0: {psi_off_1k['ppl']:.2f}) | CKA(Psi,X)={cka['cka_psi_x']:.3f}",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()
    return {
        "config": cfg_15m, "total_params": tot, "non_emb_params": ne, "bytes_per_token_4k_mb": round(b4k, 2),
        "train_seconds": train_sec, "history": hist, "extrap": extrap,
        "w_off_1024": w_off_1k, "psi_off_1024": psi_off_1k, "diagnostics": cka,
    }


# ---------------------------------------------------------------------------
# Stage C & D: 35M FineWeb-Edu (163.84M tok, Head-to-Head vs Llama/SWA/v2.0) + Aligned SFT
# ---------------------------------------------------------------------------

def run_stage_cd_35m_fineweb(out_dir: Path, device: torch.device) -> dict:
    print(f"\n{'#'*94}", flush=True)
    print("STAGE C: 35M FINEWEB-EDU HEAD-TO-HEAD (EXACT SAME 163.84M TOKENS AS LLAMA/SWA/V2.0!)", flush=True)
    print(f"{'#'*94}", flush=True)

    data_dir = Path("data/small_llm")
    tr_data = np.memmap(data_dir / "pretrain_train.bin", dtype=np.uint16, mode="r")
    val_fw = np.memmap(data_dir / "pretrain_val_fw.bin", dtype=np.uint16, mode="r")
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    eos_id = tok.token_to_id("<|eos|>")

    cfg_35m = dict(
        vocab_size=16384, d_inv=512, h_state=640, d_psi=96, n_heads=10,
        n_field_heads=8, field_dim=64, chunk_size=32, window=64,
        mlp_x_dim=9856, default_steps=4, grad_checkpoint=False,
    )
    torch.manual_seed(42)
    np.random.seed(42)
    model = CausalPFDLMv3Fast(**cfg_35m).to(device)
    tot, ne = model.count_parameters()
    leak = verify_strict_causality(model, seq_len=96, steps=4)
    b4k = model.bytes_per_token(4096) / 1e6

    sub_dir = out_dir / "35m_fineweb"
    ckpt_dir = sub_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (sub_dir / "config.json").write_text(json.dumps(cfg_35m, indent=2), encoding="utf-8")

    pretrain_steps = 10000  # EXACT 163.84M tokens matching Llama-TF / SWA-TF / PFD v2.0!
    mb, ga, seq_len = 8, 4, 512
    tok_per_step = mb * ga * seq_len
    print(f"  [v3_35M] tot={tot:,} non_emb={ne:,} | leak={leak:.1e} | B/tok@4k={b4k:.2f}MB | steps={pretrain_steps:,} (163.84M tok)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_lambda(s: int) -> float:
        w = 400
        if s < w:
            return (s + 1) / w
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, pretrain_steps - w)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(42)
    hist = {"step": [], "tokens_m": [], "train_loss": [], "val_fw_loss": [], "val_fw_ppl": []}
    t0 = time.perf_counter()
    run_loss, run_n = 0.0, 0

    for step in range(1, pretrain_steps + 1):
        model.train()
        model.barrier_scale = min(1.0, 0.15 + 0.85 * (step / max(1, int(0.15 * pretrain_steps))))
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(ga):
            xb, yb = sample_pretrain_batch(tr_data, mb, seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                T = int(rng.integers(3, 6))
                out = model(xb, steps=T, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, 16384), yb.reshape(-1))
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, 16384), yb.reshape(-1))
                loss = 0.25 * l0 + 0.75 * l1 + 0.001 * out["eq_loss"]
            (loss / ga).backward()
            step_loss += float(loss.item()) / ga
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += step_loss
        run_n += 1

        if step % 1000 == 0 or step == pretrain_steps:
            vr = eval_lm_ppl_v3(model, val_fw, 512, device, steps=4, n_batches=20, batch_size=8, seed=2026)
            tr_l = run_loss / max(1, run_n); run_loss, run_n = 0.0, 0
            tok_m = step * tok_per_step / 1e6
            elapsed = time.perf_counter() - t0
            tok_s = (step * tok_per_step) / max(1e-3, elapsed)
            hist["step"].append(step); hist["tokens_m"].append(tok_m)
            hist["train_loss"].append(tr_l); hist["val_fw_loss"].append(vr["loss"]); hist["val_fw_ppl"].append(vr["ppl"])
            print(
                f"  [v3_35M] step {step:5d}/{pretrain_steps} ({tok_m:6.2f}M tok) | "
                f"tr_loss={tr_l:.4f} | fw_val_ppl={vr['ppl']:6.2f} | {tok_s:,.0f} tok/s | {elapsed/3600:4.2f}h",
                flush=True,
            )
            torch.save(model.state_dict(), ckpt_dir / "pretrain_v3_arch_latest.pt")

    pretrain_sec = time.perf_counter() - t0
    torch.save(model.state_dict(), ckpt_dir / "pretrain_v3_arch_final.pt")

    # EXACT same seed=2026 FineWeb-Edu 1x/2x/4x/8x extrapolation + W=0 & Psi=0 ablations + CKA!
    extrap = {}
    for L, bs in [(512, 8), (1024, 4), (2048, 2), (4096, 1)]:
        extrap[str(L)] = eval_lm_ppl_v3(model, val_fw, L, device, steps=4, n_batches=16, batch_size=bs, seed=2026)
    w_off_1k = eval_lm_ppl_v3(model, val_fw, 1024, device, steps=4, zero_phi=True, n_batches=16, batch_size=4, seed=2026)
    w_off_2k = eval_lm_ppl_v3(model, val_fw, 2048, device, steps=4, zero_phi=True, n_batches=16, batch_size=2, seed=2026)
    psi_off_1k = eval_lm_ppl_v3(model, val_fw, 1024, device, steps=4, zero_psi=True, n_batches=16, batch_size=4, seed=2026)
    psi_off_2k = eval_lm_ppl_v3(model, val_fw, 2048, device, steps=4, zero_psi=True, n_batches=16, batch_size=2, seed=2026)
    cka = compute_dual_field_cka(model, val_fw, 512, device)
    plot_doc_boundary_domain_walls(model, val_fw, eos_id, "35M FineWeb-Edu v3.0", sub_dir / "fineweb_35m_domain_walls.png", device, seq_len=512)

    print(
        f"\n  --> [v3_35M Pretrain Done in {pretrain_sec/3600:.2f}h] FineWeb-Edu PPL (163.84M tok):\n"
        f"      N=512:  {extrap['512']['ppl']:.2f}\n"
        f"      N=1024: {extrap['1024']['ppl']:.2f} (W=0: {w_off_1k['ppl']:.2f} | Psi=0: {psi_off_1k['ppl']:.2f})\n"
        f"      N=2048: {extrap['2048']['ppl']:.2f} (W=0: {w_off_2k['ppl']:.2f} | Psi=0: {psi_off_2k['ppl']:.2f})\n"
        f"      N=4096: {extrap['4096']['ppl']:.2f} | CKA(Psi,X)={cka['cka_psi_x']:.3f} | W_SV_p50={cka['w_sv_p50']:.3f}",
        flush=True,
    )

    # Plot 4-Family 35M FineWeb-Edu Comparison (Llama-TF vs SWA-TF vs Potato v2.0 vs Potato v3.0!)
    cmp_path = Path("runs/small_llm_35m/baselines_comparison.json")
    if cmp_path.exists():
        cmp_data = json.loads(cmp_path.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))
        styles = [
            ("llama_35m", "Llama-TF 8L (Global RoPE)", "#2563EB", "s", "-"),
            ("swa_35m", "SWA-TF 8L (Window W=64)", "#059669", "^", "-"),
            ("pfd_v2_35m", "Potato v2.0 (Single Delta Field)", "#F59E0B", "D", "--"),
        ]
        for k, lbl, col, mk, ls in styles:
            if k in cmp_data:
                h = cmp_data[k]["history"]
                axes[0].plot(h["tokens_m"], h["val_fw_ppl"], label=f"{lbl} ({h['val_fw_ppl'][-1]:.2f})", color=col, marker=mk, ls=ls, ms=4.5, lw=2.0)
        axes[0].plot(hist["tokens_m"], hist["val_fw_ppl"], label=f"Potato v3.0 Dual-Field ({hist['val_fw_ppl'][-1]:.2f})", color="#DC2626", marker="o", ms=5, lw=2.6)
        axes[0].set_title("35M FineWeb-Edu Learning Curve (Same 163.84M Tokens, N=512)")
        axes[0].set_xlabel("Training Tokens (Millions)")
        axes[0].set_ylabel("FineWeb-Edu Val PPL")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=8.2)

        lengths = [512, 1024, 2048, 4096]
        for k, lbl, col, mk, ls in styles:
            if k in cmp_data:
                ys = [min(250.0, cmp_data[k]["fineweb_extrap"][str(L)]["ppl"]) for L in lengths]
                axes[1].plot(lengths, ys, label=lbl, color=col, marker=mk, ls=ls, ms=5.5, lw=2.0)
        ys_v3 = [extrap[str(L)]["ppl"] for L in lengths]
        axes[1].plot(lengths, ys_v3, label=f"Potato v3.0 Dual-Field ({b4k:.0f}MB/tok@4k)", color="#DC2626", marker="o", ms=6, lw=2.8)
        for xl, yv in zip(lengths, ys_v3):
            axes[1].annotate(f"{yv:.2f}", (xl, yv), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.2, color="#991B1B")
        axes[1].set_xscale("log", base=2)
        axes[1].set_xticks(lengths)
        axes[1].set_xticklabels(["512\n(1x)", "1024\n(2x)", "2048\n(4x)", "4096\n(8x)"])
        axes[1].set_title("35M FineWeb-Edu Zero-Shot 1x -> 8x Extrapolation (v3.0 vs v2.0 vs TF)")
        axes[1].set_xlabel("Context Length N")
        axes[1].set_ylabel("FineWeb-Edu Val PPL")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=8.0, loc="upper left")
        fig.tight_layout()
        fig.savefig(sub_dir / "fineweb_35m_v3_vs_all.png", dpi=150)
        plt.close(fig)

    # Stage D: Aligned Chat SFT (3,000 steps on existing data/small_llm_v2/sft_aligned_train!)
    print(f"\n{'#'*94}", flush=True)
    print("STAGE D: 35M POTATO v3.0 ALIGNED CHAT SFT (3,000 steps = 96k aligned chats)", flush=True)
    print(f"{'#'*94}", flush=True)

    sft_dir = Path("data/small_llm_v2")
    ds_tr = AlignedSFTDataset(sft_dir, "sft_aligned_train")
    ds_va = AlignedSFTDataset(sft_dir, "sft_aligned_val")
    sft_steps = 3000
    opt_sft = torch.optim.AdamW(model.parameters(), lr=2.5e-4, betas=(0.9, 0.95), weight_decay=0.05)

    def lr_sft(s: int) -> float:
        w = 120
        if s < w:
            return (s + 1) / w
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, sft_steps - w)))

    sched_sft = torch.optim.lr_scheduler.LambdaLR(opt_sft, lr_sft)
    srng = np.random.default_rng(777)
    sft_hist = {"step": [], "val_sft_ppl": []}
    t_sft = time.perf_counter()
    model.barrier_scale = 1.0

    for step in range(1, sft_steps + 1):
        model.train()
        opt_sft.zero_grad(set_to_none=True)
        sloss = 0.0
        for _ in range(ga):
            xb, yb = ds_tr.sample_batch(mb, srng, device, max_len=512)
            if (yb != -100).sum().item() == 0:
                continue
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                T = int(srng.integers(3, 6))
                out = model(xb, steps=T, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, 16384), yb.reshape(-1), ignore_index=-100)
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, 16384), yb.reshape(-1), ignore_index=-100)
                loss = 0.25 * l0 + 0.75 * l1 + 0.001 * out["eq_loss"]
            (loss / ga).backward()
            sloss += float(loss.item()) / ga
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_sft.step()
        sched_sft.step()
        if step % 600 == 0 or step == sft_steps:
            vr = eval_aligned_sft(model, ds_va, device, steps=4, n_batches=24, batch_size=8)
            sft_hist["step"].append(step); sft_hist["val_sft_ppl"].append(vr["ppl"])
            print(f"  [v3_35M SFT] step {step:4d}/{sft_steps} | tr_loss={sloss:.4f} | val_sft_ppl={vr['ppl']:6.2f} | {(time.perf_counter()-t_sft)/60:5.1f}m", flush=True)
            torch.save(model.state_dict(), ckpt_dir / "chat_v3_arch_latest.pt")

    sft_sec = time.perf_counter() - t_sft
    torch.save(model.state_dict(), ckpt_dir / "chat_v3_arch_final.pt")

    # Quick 5-prompt chat sample check via standard generate_reply
    id_user = tok.token_to_id("<|user|>")
    id_asst = tok.token_to_id("<|assistant|>")
    id_end = tok.token_to_id("<|end|>")
    id_eos = tok.token_to_id("<|eos|>")
    prompts = [
        "Who are you and what can you help me with?",
        "I'm feeling a bit tired after working all day. Any relaxing ideas?",
        "Explain why the sky is blue in simple terms.",
        "Give me three practical tips for staying healthy and sleeping well.",
        "Write a short story about a brave little robot who learns to paint.",
    ]
    samples = []
    with open(sub_dir / "chat_v3_arch_samples.txt", "w", encoding="utf-8") as f:
        for idx, q in enumerate(prompts):
            p_ids = [id_user] + tok.encode(q).ids + [id_end, id_asst]
            ans = generate_reply(model, tok, p_ids, device, max_new_tokens=160, steps=4, temperature=0.72, stop_ids=(id_eos, id_end), seed=42 + idx)
            samples.append({"user": q, "assistant": ans})
            f.write(f"User: {q}\nAssistant: {ans}\n\n{'-'*72}\n\n")
            print(f"\n[v3_35M Chat {idx+1}]\n  User: {q}\n  Asst: {ans}", flush=True)

    del model
    torch.cuda.empty_cache()
    return {
        "config": cfg_35m, "total_params": tot, "non_emb_params": ne, "bytes_per_token_4k_mb": round(b4k, 2),
        "pretrain_seconds": pretrain_sec, "pretrain_history": hist, "fineweb_extrap": extrap,
        "w_off_1024": w_off_1k, "w_off_2048": w_off_2k, "psi_off_1024": psi_off_1k, "psi_off_2048": psi_off_2k,
        "diagnostics": cka, "sft_seconds": sft_sec, "sft_history": sft_hist, "samples": samples,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("runs/v3_llm_overnight")
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "summary.json"
    t_all = time.perf_counter()

    summary: Dict[str, object] = {}
    if res_path.exists():
        summary = json.loads(res_path.read_text(encoding="utf-8"))

    if "stage_a_mqar" not in summary:
        summary["stage_a_mqar"] = run_stage_a_mqar(out_dir, device)
        res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if "stage_b_15m_tinystories" not in summary:
        summary["stage_b_15m_tinystories"] = run_stage_b_tinystories_15m(out_dir, device)
        res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if "stage_cd_35m_fineweb" not in summary:
        summary["stage_cd_35m_fineweb"] = run_stage_cd_35m_fineweb(out_dir, device)
        res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary["total_wall_hours"] = round((time.perf_counter() - t_all) / 3600.0, 2)
    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL POTATO v3.0 OVERNIGHT LLM EXPERIMENTS COMPLETE in {summary['total_wall_hours']:.2f} hours!", flush=True)


if __name__ == "__main__":
    main()
