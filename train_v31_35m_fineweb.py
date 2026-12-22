"""35M Potato v3.1 (No-Alpha, alpha=1, Fast C=64 Kernel) FineWeb-Edu Head-to-Head + SFT.

Exact apples-to-apples 35M comparison on the IDENTICAL 163.84M FineWeb-Edu tokens
(10,000 steps, B=8, GA=4, N_train=512, seed=42) against:
  - Llama-TF 8L   (34.7M, 42.78 / 73.34 / 134.17 / 197.05)
  - SWA-TF 8L     (34.7M, 47.39 / 44.18 / 43.88  / 45.18)
  - Potato v2.0   (34.9M, 45.12 / 41.59 / 40.32  / 41.87)
  - Potato v3.0   (34.9M, 46.33 / 42.90 / 41.84  / 43.43, legacy bias=3.2, 5.7k tok/s)
  - Potato v3.1   (34.8M, alpha_mode="none", ZERO magic number, ~16k tok/s!)

Outputs saved strictly under runs/v31_35m_fineweb/ (never touches 1.08B v2.0 chat_final.pt).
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
from causal_pfd_v3_fast import CausalPFDLMv3Fast
from train_overnight_10h import AlignedSFTDataset, eval_aligned_sft
from train_small_llm import generate_reply, sample_pretrain_batch
from train_v3_llm_overnight import compute_dual_field_cka, eval_lm_ppl_v3, plot_doc_boundary_domain_walls


def main() -> None:
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("runs/v31_35m_fineweb")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path("data/small_llm")
    tr_data = np.memmap(data_dir / "pretrain_train.bin", dtype=np.uint16, mode="r")
    val_fw = np.memmap(data_dir / "pretrain_val_fw.bin", dtype=np.uint16, mode="r")
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    eos_id = tok.token_to_id("<|eos|>")

    cfg_35m = dict(
        vocab_size=16384, d_inv=512, h_state=640, d_psi=96, n_psi_heads=4,
        n_heads=10, n_field_heads=8, field_dim=64, chunk_size=64, window=64,
        mlp_x_dim=9856, default_steps=4, grad_checkpoint=False,
        stiefel_every=1, alpha_mode="none",
    )
    torch.manual_seed(42)
    np.random.seed(42)
    model = CausalPFDLMv3Fast(**cfg_35m).to(device)
    tot, ne = model.count_parameters()
    leak = verify_strict_causality(model, seq_len=128, steps=4)
    b4k = model.bytes_per_token(4096) / 1e6
    (out_dir / "config.json").write_text(json.dumps(cfg_35m, indent=2), encoding="utf-8")

    pretrain_steps = 10000  # EXACT 163.84M tokens!
    mb, ga, seq_len = 8, 4, 512
    tok_per_step = mb * ga * seq_len

    print(f"{'#'*96}", flush=True)
    print(f"35M POTATO v3.1 (NO-ALPHA, alpha=1, C=64) FINEWEB-EDU HEAD-TO-HEAD (163.84M TOKENS)", flush=True)
    print(f"  device={device} | tot={tot:,} non_emb={ne:,} | leak={leak:.1e} | B/tok@4k={b4k:.2f}MB", flush=True)
    print(f"{'#'*96}", flush=True)
    assert leak == 0.0, f"Causality leak detected: {leak}"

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
                f"  [v31_35M] step {step:5d}/{pretrain_steps} ({tok_m:6.2f}M tok) | "
                f"tr_loss={tr_l:.4f} | fw_val_ppl={vr['ppl']:6.2f} | {tok_s:,.0f} tok/s | {elapsed/3600:4.2f}h",
                flush=True,
            )
            torch.save(model.state_dict(), ckpt_dir / "pretrain_v31_latest.pt")

    pretrain_sec = time.perf_counter() - t0
    tok_s_final = (pretrain_steps * tok_per_step) / max(1e-3, pretrain_sec)
    torch.save(model.state_dict(), ckpt_dir / "pretrain_v31_final.pt")

    # EXACT same seed=2026 FineWeb-Edu 1x/2x/4x/8x extrapolation + W=0 & Psi=0 ablations + CKA + Stiefel SVs!
    extrap = {}
    for L, bs in [(512, 8), (1024, 4), (2048, 2), (4096, 1)]:
        extrap[str(L)] = eval_lm_ppl_v3(model, val_fw, L, device, steps=4, n_batches=16, batch_size=bs, seed=2026)
    w_off_1k = eval_lm_ppl_v3(model, val_fw, 1024, device, steps=4, zero_phi=True, n_batches=16, batch_size=4, seed=2026)
    w_off_2k = eval_lm_ppl_v3(model, val_fw, 2048, device, steps=4, zero_phi=True, n_batches=16, batch_size=2, seed=2026)
    psi_off_1k = eval_lm_ppl_v3(model, val_fw, 1024, device, steps=4, zero_psi=True, n_batches=16, batch_size=4, seed=2026)
    psi_off_2k = eval_lm_ppl_v3(model, val_fw, 2048, device, steps=4, zero_psi=True, n_batches=16, batch_size=2, seed=2026)
    cka = compute_dual_field_cka(model, val_fw, 512, device)
    plot_doc_boundary_domain_walls(
        model, val_fw, eos_id, "35M FineWeb-Edu v3.1 (No-Alpha)",
        out_dir / "fineweb_35m_v31_domain_walls.png", device, seq_len=512,
    )

    print(
        f"\n  --> [v31_35M Pretrain Done in {pretrain_sec/3600:.2f}h | {tok_s_final:,.0f} tok/s] FineWeb-Edu PPL:\n"
        f"      N=512:  {extrap['512']['ppl']:.2f}\n"
        f"      N=1024: {extrap['1024']['ppl']:.2f} (W=0: {w_off_1k['ppl']:.2f} | Psi=0: {psi_off_1k['ppl']:.2f})\n"
        f"      N=2048: {extrap['2048']['ppl']:.2f} (W=0: {w_off_2k['ppl']:.2f} | Psi=0: {psi_off_2k['ppl']:.2f})\n"
        f"      N=4096: {extrap['4096']['ppl']:.2f}\n"
        f"      CKA(Psi,X)={cka['cka_psi_x']:.3f} | W_SV: mean={cka['w_sv_mean']:.3f} p50={cka['w_sv_p50']:.3f} p90={cka['w_sv_p90']:.3f}",
        flush=True,
    )

    # Plot 5-Model 35M FineWeb-Edu Comparison (Llama-TF vs SWA-TF vs v2.0 vs v3.0 vs v3.1 No-Alpha!)
    cmp_path = Path("runs/small_llm_35m/baselines_comparison.json")
    v30_path = Path("runs/v3_llm_overnight/summary.json")
    if cmp_path.exists():
        cmp_data = json.loads(cmp_path.read_text(encoding="utf-8"))
        v30_data = json.loads(v30_path.read_text(encoding="utf-8")).get("stage_cd_35m_fineweb") if v30_path.exists() else None
        fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2))
        styles = [
            ("llama_35m", "Llama-TF 8L (Global RoPE)", "#2563EB", "s", "-"),
            ("swa_35m", "SWA-TF 8L (Window W=64)", "#059669", "^", "-"),
            ("pfd_v2_35m", "Potato v2.0 (Single Delta)", "#F59E0B", "D", "--"),
        ]
        for k, lbl, col, mk, ls in styles:
            if k in cmp_data:
                h = cmp_data[k]["history"]
                axes[0].plot(h["tokens_m"], h["val_fw_ppl"], label=f"{lbl} ({h['val_fw_ppl'][-1]:.2f})", color=col, marker=mk, ls=ls, ms=4.5, lw=1.9)
        if v30_data is not None:
            h30 = v30_data["pretrain_history"]
            axes[0].plot(h30["tokens_m"], h30["val_fw_ppl"], label=f"Potato v3.0 Legacy ({h30['val_fw_ppl'][-1]:.2f})", color="#9CA3AF", marker="x", ls=":", ms=4.5, lw=1.7)
        axes[0].plot(hist["tokens_m"], hist["val_fw_ppl"], label=f"Potato v3.1 No-Alpha ({hist['val_fw_ppl'][-1]:.2f})", color="#DC2626", marker="o", ms=5.2, lw=2.8)
        axes[0].set_title("35M FineWeb-Edu Learning Curve (Exact 163.84M Tokens, N=512)")
        axes[0].set_xlabel("Training Tokens (Millions)")
        axes[0].set_ylabel("FineWeb-Edu Val PPL (Lower is Better)")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=8.0)

        lengths = [512, 1024, 2048, 4096]
        for k, lbl, col, mk, ls in styles:
            if k in cmp_data:
                ys = [min(250.0, cmp_data[k]["fineweb_extrap"][str(L)]["ppl"]) for L in lengths]
                axes[1].plot(lengths, ys, label=lbl, color=col, marker=mk, ls=ls, ms=5.2, lw=1.9)
        if v30_data is not None:
            ys30 = [v30_data["fineweb_extrap"][str(L)]["ppl"] for L in lengths]
            axes[1].plot(lengths, ys30, label="Potato v3.0 Legacy (bias=3.2)", color="#9CA3AF", marker="x", ls=":", ms=5.2, lw=1.7)
        ys_v31 = [extrap[str(L)]["ppl"] for L in lengths]
        axes[1].plot(lengths, ys_v31, label=f"Potato v3.1 No-Alpha ({b4k:.0f}MB/tok@4k)", color="#DC2626", marker="o", ms=6.2, lw=2.8)
        for xl, yv in zip(lengths, ys_v31):
            axes[1].annotate(f"{yv:.2f}", (xl, yv), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.4, fontweight="bold", color="#991B1B")
        axes[1].set_xscale("log", base=2)
        axes[1].set_xticks(lengths)
        axes[1].set_xticklabels(["512\n(1x)", "1024\n(2x)", "2048\n(4x)", "4096\n(8x)"])
        axes[1].set_title("35M FineWeb-Edu Zero-Shot 1x -> 8x Extrapolation (5-Model Showdown)")
        axes[1].set_xlabel("Context Length N")
        axes[1].set_ylabel("FineWeb-Edu Val PPL")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=7.8, loc="upper left")
        fig.tight_layout()
        fig.savefig(out_dir / "fineweb_35m_v31_vs_all.png", dpi=150)
        plt.close(fig)

    summary = {
        "config": cfg_35m, "total_params": tot, "non_emb_params": ne, "bytes_per_token_4k_mb": round(b4k, 2),
        "pretrain_seconds": pretrain_sec, "pretrain_tok_per_sec": tok_s_final,
        "pretrain_history": hist, "fineweb_extrap": extrap,
        "w_off_1024": w_off_1k, "w_off_2048": w_off_2k, "psi_off_1024": psi_off_1k, "psi_off_2048": psi_off_2k,
        "diagnostics": cka,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Stage D: Aligned Chat SFT (3,000 steps = 96k aligned chats, ~35m at 16k tok/s!)
    print(f"\n{'#'*96}", flush=True)
    print("STAGE D: 35M POTATO v3.1 ALIGNED CHAT SFT (3,000 steps = 96k aligned chats)", flush=True)
    print(f"{'#'*96}", flush=True)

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
            print(f"  [v31_35M SFT] step {step:4d}/{sft_steps} | tr_loss={sloss:.4f} | val_sft_ppl={vr['ppl']:6.2f} | {(time.perf_counter()-t_sft)/60:5.1f}m", flush=True)
            torch.save(model.state_dict(), ckpt_dir / "chat_v31_latest.pt")

    sft_sec = time.perf_counter() - t_sft
    torch.save(model.state_dict(), ckpt_dir / "chat_v31_final.pt")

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
    with open(out_dir / "chat_v31_samples.txt", "w", encoding="utf-8") as f:
        for idx, q in enumerate(prompts):
            p_ids = [id_user] + tok.encode(q).ids + [id_end, id_asst]
            ans = generate_reply(model, tok, p_ids, device, max_new_tokens=160, steps=4, temperature=0.72, stop_ids=(id_eos, id_end), seed=42 + idx)
            samples.append({"user": q, "assistant": ans})
            f.write(f"User: {q}\nAssistant: {ans}\n\n{'-'*72}\n\n")
            print(f"\n[v31_35M Chat {idx+1}]\n  User: {q}\n  Asst: {ans}", flush=True)

    summary["sft_seconds"] = sft_sec
    summary["sft_history"] = sft_hist
    summary["samples"] = samples
    summary["total_wall_hours"] = round((time.perf_counter() - t0) / 3600.0, 2)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n35M POTATO v3.1 COMPLETE in {summary['total_wall_hours']:.2f}h! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
