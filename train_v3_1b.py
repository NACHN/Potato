"""v3 1-Billion-Token Milestone Run for 35M PFD-Net v2.0 (+0.5B Pretrain -> 1.08B + 1024-len Aligned SFT).

Pipeline (~10.0 hours total on RTX 4060 8GB):
  Step 0 (~20-25m): Prepare ~560M BRAND-NEW tokens (Simple + English Wikipedia + fresh FineWeb-Edu
                    + FineMath-4+ + Orca-Math + Python-18k) & 1024-length aligned Chat SFT.
  Step 1 (~8h30m):  Resume 35M PFD-Net v2.0 from `pretrain_v2_final.pt` (573.44M -> 1,081.34M cum tok,
                    +507.90M fresh tokens, 31,000 steps) + FineWeb-Edu 512/1024/2048/4096 eval & Phi_W=0.
  Step 2 (~70m):    Run 1024-length ALIGNED Chat SFT (4,000 steps = 128,000 aligned chats up to 1024 tok,
                    micro_batch=4 x grad_accum=8 -> safe 8GB VRAM!).
  Step 3 (~3m):     Backup chat_final.pt -> chat_v2_backup.pt, promote chat_v3_final.pt -> chat_final.pt,
                    evaluate 10 diverse prompts (max_new_tokens=360!) via O(1) IncrementalPFDv2Decoder,
                    and save full 3-stage Scaling Law plot (`0.16B -> 0.57B -> 1.08B`).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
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

import prepare_v3_1b_data
from causal_pfd_v2 import CausalPFDLMv2
from train_overnight_10h import AlignedSFTDataset, eval_aligned_sft, generate_chat_o1
from train_small_llm import eval_pretrain_ppl, sample_pretrain_batch


def run_v3_pretraining(
    model: CausalPFDLMv2,
    args: argparse.Namespace,
    data_v3: Path,
    val_fw: np.memmap,
    run_dir: Path,
    device: torch.device,
) -> dict:
    train_v3 = np.memmap(data_v3 / "pretrain_v3.bin", dtype=np.uint16, mode="r")
    ckpt_dir = run_dir / "checkpoints"
    tok_per_step = args.micro_batch * args.grad_accum * args.seq_len
    added_tok_m = args.pretrain_steps * tok_per_step / 1e6
    prev_tok_m = 573.44

    print(f"\n{'='*98}", flush=True)
    print(
        f"PHASE 1 v3 PRETRAINING (1B MILESTONE): 35M PFD-Net v2.0 | corpus={train_v3.size/1e6:.1f}M fresh tok | "
        f"steps={args.pretrain_steps:,} (+{added_tok_m:.1f}M -> {prev_tok_m + added_tok_m:.1f}M cum tok) | peak_lr={args.lr}",
        flush=True,
    )
    print(f"{'='*98}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_lambda(s: int) -> float:
        w = args.warmup
        if s < w:
            return (s + 1) / max(1, w)
        prog = (s - w) / max(1, args.pretrain_steps - w)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(args.seed)
    hist = {"step": [], "cum_tokens_m": [], "train_loss": [], "val_fw_loss": [], "val_fw_ppl": []}

    vr0 = eval_pretrain_ppl(model, val_fw, args.seq_len, device, steps=4, n_batches=20, batch_size=8)
    hist["step"].append(0)
    hist["cum_tokens_m"].append(prev_tok_m)
    hist["train_loss"].append(vr0["loss"])
    hist["val_fw_loss"].append(vr0["loss"])
    hist["val_fw_ppl"].append(vr0["ppl"])
    print(f"  [v3 Pretrain] step     0 ({prev_tok_m:7.2f}M cum tok) | start fw_val_ppl={vr0['ppl']:6.2f}", flush=True)

    t0 = time.perf_counter()
    run_loss, run_n = 0.0, 0
    vocab_size = model.vocab_size

    for step in range(1, args.pretrain_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            xb, yb = sample_pretrain_batch(train_v3, args.micro_batch, args.seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                T = int(rng.integers(3, 6))
                out = model(xb, steps=T, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, vocab_size), yb.reshape(-1))
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, vocab_size), yb.reshape(-1))
                loss = 0.25 * l0 + 0.75 * l1 + 0.001 * out["eq_loss"]
            (loss / args.grad_accum).backward()
            step_loss += float(loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += step_loss
        run_n += 1

        if step % args.eval_every == 0 or step == args.pretrain_steps:
            vr = eval_pretrain_ppl(model, val_fw, args.seq_len, device, steps=4, n_batches=20, batch_size=8)
            tr_l = run_loss / max(1, run_n)
            run_loss, run_n = 0.0, 0
            cum_m = prev_tok_m + step * tok_per_step / 1e6
            elapsed = time.perf_counter() - t0
            tok_s = (step * tok_per_step) / max(1e-3, elapsed)
            hist["step"].append(step)
            hist["cum_tokens_m"].append(cum_m)
            hist["train_loss"].append(tr_l)
            hist["val_fw_loss"].append(vr["loss"])
            hist["val_fw_ppl"].append(vr["ppl"])
            print(
                f"  [v3 Pretrain] step {step:5d}/{args.pretrain_steps} ({cum_m:7.2f}M cum tok) | "
                f"tr_loss={tr_l:.4f} | fw_val_ppl={vr['ppl']:6.2f} | {tok_s:,.0f} tok/s | {elapsed/3600:4.2f}h",
                flush=True,
            )
            torch.save(model.state_dict(), ckpt_dir / "pretrain_v3_latest.pt")

    train_sec = time.perf_counter() - t0
    torch.save(model.state_dict(), ckpt_dir / "pretrain_v3_final.pt")

    extrap = {}
    for L, bs in [(512, 8), (1024, 4), (2048, 2), (4096, 1)]:
        extrap[str(L)] = eval_pretrain_ppl(model, val_fw, L, device, steps=4, n_batches=16, batch_size=bs)
    phi_off_1k = eval_pretrain_ppl(model, val_fw, 1024, device, steps=4, zero_phi=True, n_batches=16, batch_size=4)
    phi_off_2k = eval_pretrain_ppl(model, val_fw, 2048, device, steps=4, zero_phi=True, n_batches=16, batch_size=2)
    print(
        f"\n[v3 Pretrain Done in {train_sec/3600:.2f}h] FineWeb-Edu PPL ({prev_tok_m + added_tok_m:.1f}M cum tok):\n"
        f"  N=512: {extrap['512']['ppl']:.2f} | N=1024: {extrap['1024']['ppl']:.2f} (Phi=0: {phi_off_1k['ppl']:.2f}) | "
        f"N=2048: {extrap['2048']['ppl']:.2f} (Phi=0: {phi_off_2k['ppl']:.2f}) | N=4096: {extrap['4096']['ppl']:.2f}",
        flush=True,
    )
    return {
        "train_seconds": train_sec,
        "added_tokens_m": added_tok_m,
        "cumulative_tokens_m": prev_tok_m + added_tok_m,
        "history": hist,
        "fineweb_extrap": extrap,
        "phi_off_1024": phi_off_1k,
        "phi_off_2048": phi_off_2k,
    }


def run_1024_aligned_sft(
    model: CausalPFDLMv2,
    args: argparse.Namespace,
    tok: Tokenizer,
    data_v3: Path,
    run_dir: Path,
    device: torch.device,
) -> dict:
    ds_tr = AlignedSFTDataset(data_v3, "sft_1024_train")
    ds_va = AlignedSFTDataset(data_v3, "sft_1024_val")
    ckpt_dir = run_dir / "checkpoints"
    # Safe 8GB VRAM for max_len=1024: micro_batch=4 x grad_accum=8 = 32 aligned chats/step
    mb = 4
    ga = 8
    total_chats = args.sft_steps * (mb * ga)

    print(f"\n{'='*98}", flush=True)
    print(
        f"PHASE 2 1024-LENGTH ALIGNED CHAT SFT: {ds_tr.n:,} aligned chats (max_len=1024) | "
        f"steps={args.sft_steps:,} ({total_chats:,} chats) | lr={args.sft_lr}",
        flush=True,
    )
    print(f"{'='*98}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, betas=(0.9, 0.95), weight_decay=0.05)

    def lr_lambda(s: int) -> float:
        w = min(150, args.sft_steps // 10)
        if s < w:
            return (s + 1) / max(1, w)
        prog = (s - w) / max(1, args.sft_steps - w)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(args.seed + 777)
    hist = {"step": [], "chats_k": [], "train_loss": [], "val_sft_loss": [], "val_sft_ppl": []}
    t0 = time.perf_counter()
    run_loss, run_n = 0.0, 0
    vocab_size = model.vocab_size

    for step in range(1, args.sft_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(ga):
            xb, yb = ds_tr.sample_batch(mb, rng, device, max_len=1024)
            if (yb != -100).sum().item() == 0:
                continue
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                T = int(rng.integers(3, 6))
                out = model(xb, steps=T, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, vocab_size), yb.reshape(-1), ignore_index=-100)
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, vocab_size), yb.reshape(-1), ignore_index=-100)
                loss = 0.25 * l0 + 0.75 * l1 + 0.001 * out["eq_loss"]
            (loss / ga).backward()
            step_loss += float(loss.item()) / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += step_loss
        run_n += 1

        if step % 500 == 0 or step == args.sft_steps:
            # Evaluate on max_len=1024 validation aligned chats
            model.eval()
            vrng = np.random.default_rng(2029)
            vl_sum, vn = 0.0, 0
            with torch.no_grad():
                for _ in range(32):
                    vxb, vyb = ds_va.sample_batch(4, vrng, device, max_len=1024)
                    if (vyb != -100).sum().item() == 0:
                        continue
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        vlg = model(vxb, steps=4)["logits"]
                        vl = F.cross_entropy(vlg.reshape(-1, vocab_size), vyb.reshape(-1), ignore_index=-100)
                    vl_sum += float(vl.item()); vn += 1
            v_loss = vl_sum / max(1, vn)
            v_ppl = math.exp(min(20.0, v_loss))
            tr_l = run_loss / max(1, run_n)
            run_loss, run_n = 0.0, 0
            chats_k = step * (mb * ga) / 1000.0
            elapsed = time.perf_counter() - t0
            hist["step"].append(step)
            hist["chats_k"].append(chats_k)
            hist["train_loss"].append(tr_l)
            hist["val_sft_loss"].append(v_loss)
            hist["val_sft_ppl"].append(v_ppl)
            print(
                f"  [1024 SFT] step {step:4d}/{args.sft_steps} ({chats_k:5.1f}k chats) | "
                f"tr_loss={tr_l:.4f} | val_sft_ppl={v_ppl:6.2f} | {elapsed/60:5.1f}m",
                flush=True,
            )
            torch.save(model.state_dict(), ckpt_dir / "chat_v3_latest.pt")

    train_sec = time.perf_counter() - t0
    torch.save(model.state_dict(), ckpt_dir / "chat_v3_final.pt")

    old_chat = ckpt_dir / "chat_final.pt"
    v2_bak = ckpt_dir / "chat_v2_backup.pt"
    if old_chat.exists() and not v2_bak.exists():
        shutil.copy2(old_chat, v2_bak)
    shutil.copy2(ckpt_dir / "chat_v3_final.pt", old_chat)
    print(f"Promoted v3 1B checkpoint -> {old_chat} (v2 backed up at {v2_bak})", flush=True)

    # Evaluate 10 diverse prompts with generous max_new_tokens=360 via exact O(1) decoder!
    test_convos = [
        ["Hi! How are you doing today?"],
        ["Who are you and what can you help me with?"],
        ["I'm feeling a bit tired after working all day. Any relaxing ideas?"],
        ["Explain why the sky is blue in simple terms."],
        ["What is the difference between a planet and a star?"],
        ["What is photosynthesis and why is it important for life on Earth?"],
        ["Give me three practical tips for staying healthy and sleeping well."],
        ["Write a short story about a brave little robot who learns to paint."],
        ["Write a Python function that checks whether a given word is a palindrome, and show an example."],
        ["Hi, I want to start learning Python programming.", "What should I practice in my very first week?"],
    ]
    qa_samples = []
    with open(run_dir / "chat_v3_eval_samples.txt", "w", encoding="utf-8") as f:
        for idx, turns_u in enumerate(test_convos):
            tr = generate_chat_o1(model, tok, turns_u, device, steps=4, temperature=0.68, max_new_tokens=360, seed=200 + idx)
            qa_samples.append([{"user": u, "assistant": a} for u, a in tr])
            f.write(f"=== Conversation {idx+1} ===\n")
            print(f"\n[Chat v3 (1.08B) Test {idx+1}]", flush=True)
            for u, a in tr:
                f.write(f"User: {u}\nAssistant: {a}\n")
                print(f"  User: {u}\n  Asst: {a}", flush=True)
            f.write("\n")

    return {
        "train_seconds": train_sec,
        "total_chats": total_chats,
        "history": hist,
        "samples": qa_samples,
    }


def plot_1b_scaling(s1: dict, s2: dict, s3: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))

    # Left: Full 3-Stage Scaling Law Curve (16M -> 1,081M tokens!)
    h1 = s1["pretrain"]["history"]
    h2 = s2["pretrain"]["history"]
    h3 = s3["pretrain"]["history"]
    xs = h1["tokens_m"] + h2["cum_tokens_m"][1:] + h3["cum_tokens_m"][1:]
    ys = h1["val_fw_ppl"] + h2["val_fw_ppl"][1:] + h3["val_fw_ppl"][1:]
    axes[0].plot(xs, ys, color="#DC2626", lw=2.5, marker="o", ms=4.0, label="35M PFD-Net v2.0 (N=512)")
    axes[0].axvline(163.84, color="gray", ls="--", lw=1.0, alpha=0.8, label="v1 -> v2 (Cosmopedia + FW)")
    axes[0].axvline(573.44, color="#7C3AED", ls="--", lw=1.0, alpha=0.8, label="v2 -> v3 (+Wiki + Math + Python)")
    axes[0].axhline(42.78, color="#2563EB", ls=":", lw=1.4, label="Llama-TF 8L @ 164M (42.78)")
    axes[0].set_title("35M PFD-Net v2.0 Scaling Law (0.016B -> 1.08B Tokens)")
    axes[0].set_xlabel("Cumulative Pretraining Tokens (Millions)")
    axes[0].set_ylabel("FineWeb-Edu Val PPL (N=512)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.0)

    # Right: v1 (164M) vs v2 (573M) vs v3 (1.08B) 1x->8x Extrapolation + Phi_W=0
    lengths = [512, 1024, 2048, 4096]
    v1_y = [45.12, 41.59, 40.32, 41.87]
    v2_y = [s2["pretrain"]["fineweb_extrap"][str(L)]["ppl"] for L in lengths]
    v3_y = [s3["pretrain"]["fineweb_extrap"][str(L)]["ppl"] for L in lengths]
    axes[1].plot(lengths, v1_y, color="#FCA5A5", lw=1.8, ls="--", marker="s", ms=5, label="v1 @ 164M tok")
    axes[1].plot(lengths, v2_y, color="#EF4444", lw=2.1, ls="-.", marker="^", ms=5, label="v2 @ 573M tok")
    axes[1].plot(lengths, v3_y, color="#991B1B", lw=2.8, marker="o", ms=6, label="v3 @ 1.08B tok")
    for xl, yv in zip(lengths, v3_y):
        axes[1].annotate(f"{yv:.2f}", (xl, yv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#7F1D1D")
    p1k = s3["pretrain"]["phi_off_1024"]["ppl"]
    p2k = s3["pretrain"]["phi_off_2048"]["ppl"]
    axes[1].scatter([1024, 2048], [p1k, p2k], color="#7C3AED", marker="x", s=80, linewidths=2.3,
                    label=f"v3 Phi_W=0 ({p1k:.1f} / {p2k:.1f})", zorder=5)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(lengths)
    axes[1].set_xticklabels(["512\n(1x)", "1024\n(2x)", "2048\n(4x)", "4096\n(8x)"])
    axes[1].set_title("FineWeb-Edu 1x -> 8x Extrapolation Across 1B Scaling")
    axes[1].set_xlabel("Context Length N")
    axes[1].set_ylabel("FineWeb-Edu Val PPL")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain-steps", type=int, default=31000)  # +507.9M -> 1.081B cum tokens (~8h35m)
    parser.add_argument("--sft-steps", type=int, default=4000)        # 128k aligned 1024-len chats (~70m)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)          # 16,384 tok/step
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--sft-lr", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=3030)
    parser.add_argument("--run-dir", type=str, default="runs/small_llm_35m")
    args = parser.parse_args()

    t_all = time.perf_counter()
    data_v3 = Path("data/small_llm_v3")
    if not (data_v3 / "pretrain_v3.bin").exists() or not (data_v3 / "sft_1024_train_offsets.npy").exists():
        prepare_v3_1b_data.main()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.run_dir)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    s1 = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((run_dir / "overnight_v2_summary.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file("data/small_llm/tokenizer.json")
    val_fw = np.memmap("data/small_llm/pretrain_val_fw.bin", dtype=np.uint16, mode="r")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = CausalPFDLMv2(**cfg).to(device)
    start_ckpt = run_dir / "checkpoints" / "pretrain_v2_final.pt"
    model.load_state_dict(torch.load(start_ckpt, map_location=device, weights_only=True))
    print(f"Loaded starting pretrained checkpoint: {start_ckpt}", flush=True)

    s3: Dict[str, object] = {"config": cfg, "resumed_from": str(start_ckpt)}
    s3["pretrain"] = run_v3_pretraining(model, args, data_v3, val_fw, run_dir, device)
    s3["sft"] = run_1024_aligned_sft(model, args, tok, data_v3, run_dir, device)
    s3["total_wall_seconds"] = time.perf_counter() - t_all

    (run_dir / "v3_1b_summary.json").write_text(json.dumps(s3, indent=2), encoding="utf-8")
    plot_1b_scaling(s1, s2, s3, run_dir / "scaling_1b_curves.png")
    print(
        f"\nALL 1.08B MILESTONE UPGRADE COMPLETE in {(time.perf_counter()-t_all)/3600:.2f} hours!\n"
        f"Run `python chat_pfd.py` to chat with your 1.08B-token 1024-Aligned 35M PFD-Net v2.0!",
        flush=True,
    )


if __name__ == "__main__":
    main()
