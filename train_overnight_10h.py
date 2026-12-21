"""10-Hour Overnight Upgrade for 35M PFD-Net v2.0 Small LLM (Continued Pretrain + Aligned Chat SFT).

Pipeline (~9.2 hours total on RTX 4060 8GB):
  Step 0 (~15-20m): Prepare ~440M fresh high-IQ tokens (Cosmopedia-100k + fresh FineWeb-Edu
                    + GSM8K + Alpaca + Everyday dialogue) & 100% aligned non-truncated Chat SFT.
  Step 1 (~7h50m):  Resume 35M PFD-Net v2.0 from `pretrain_final.pt` (163.84M tok -> 573.44M tok,
                    +409.6M fresh tokens, 25,000 steps) + FineWeb-Edu 512/1024/2048/4096 eval & Phi=0.
  Step 2 (~50m):    Run 100% ALIGNED (every sample starts at `<|user|>`, zero mid-turn slicing!)
                    Chat SFT (4,000 steps = 128,000 aligned chats) with Everyday-Conversations 10x
                    + crisp SmolTalk + Alpaca + GSM8K.
  Step 3 (~3m):     Backup old chat_final.pt -> chat_v1_backup.pt, promote upgraded checkpoint to
                    chat_final.pt (so `python chat_pfd.py` automatically loads it!), test 10 diverse
                    chat prompts via the exact O(1) IncrementalPFDv2Decoder, and save plots/summary.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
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

import prepare_overnight_hq_data
from causal_pfd_v2 import CausalPFDLMv2
from chat_pfd import IncrementalPFDv2Decoder, sample_next
from train_small_llm import eval_pretrain_ppl, sample_pretrain_batch


class AlignedSFTDataset:
    """Memory-mapped variable-length aligned chat dataset (every sample starts cleanly at `<|user|>`)."""

    def __init__(self, data_dir: Path, prefix: str) -> None:
        self.ids = np.memmap(data_dir / f"{prefix}_ids.bin", dtype=np.uint16, mode="r")
        self.mask = np.memmap(data_dir / f"{prefix}_mask.bin", dtype=np.uint8, mode="r")
        self.offsets = np.load(data_dir / f"{prefix}_offsets.npy")
        self.n = len(self.offsets) - 1

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
        pad_id: int = 0,
        chunk_size: int = 32,
        max_len: int = 512,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        idxs = rng.integers(0, self.n, size=batch_size)
        seqs = []
        msks = []
        raw_max = 0
        for idx in idxs:
            s, e = int(self.offsets[idx]), int(self.offsets[idx + 1])
            seq = self.ids[s:e]
            msk = self.mask[s:e]
            seqs.append(seq)
            msks.append(msk)
            if len(seq) > raw_max:
                raw_max = len(seq)
        # Dynamic length rounded up to chunk_size multiple (max max_len) -> ~2x faster than fixed 512!
        L = min(max_len, max(chunk_size, ((raw_max - 1 + chunk_size - 1) // chunk_size) * chunk_size))
        x = np.full((batch_size, L), pad_id, dtype=np.int64)
        y = np.full((batch_size, L), -100, dtype=np.int64)
        for b, (seq, msk) in enumerate(zip(seqs, msks)):
            sl = min(len(seq) - 1, L)
            if sl <= 0:
                continue
            x[b, :sl] = seq[:sl]
            tgt = seq[1 : sl + 1].astype(np.int64)
            m = msk[1 : sl + 1]
            tgt[m == 0] = -100
            y[b, :sl] = tgt
        return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


@torch.no_grad()
def eval_aligned_sft(
    model: CausalPFDLMv2,
    ds_val: AlignedSFTDataset,
    device: torch.device,
    steps: int = 4,
    n_batches: int = 32,
    batch_size: int = 8,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(2028)
    tot_loss, valid_n = 0.0, 0
    for _ in range(n_batches):
        xb, yb = ds_val.sample_batch(batch_size, rng, device)
        if (yb != -100).sum().item() == 0:
            continue
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lg = model(xb, steps=steps)["logits"]
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1), ignore_index=-100)
        tot_loss += float(loss.item())
        valid_n += 1
    avg = tot_loss / max(1, valid_n)
    return {"loss": avg, "ppl": math.exp(min(20.0, avg))}


@torch.no_grad()
def generate_chat_o1(
    model: CausalPFDLMv2,
    tok: Tokenizer,
    turns_user: List[str],
    device: torch.device,
    steps: int = 4,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_new_tokens: int = 160,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """Run single-turn or multi-turn chat via the EXACT O(1) IncrementalPFDv2Decoder used by chat_pfd.py."""
    torch.manual_seed(seed)
    model.eval()
    dtype = next(model.parameters()).dtype
    dec = IncrementalPFDv2Decoder(model, steps=steps, device=device, dtype=dtype)
    id_eos = tok.token_to_id("<|eos|>")
    id_user = tok.token_to_id("<|user|>")
    id_asst = tok.token_to_id("<|assistant|>")
    id_end = tok.token_to_id("<|end|>")

    transcript: List[Tuple[str, str]] = []
    for u_txt in turns_user:
        turn_ids = [id_user] + tok.encode(u_txt).ids + [id_end, id_asst]
        logits = None
        for tid in turn_ids:
            logits = dec.step(tid)
        gen_ids: List[int] = []
        for _ in range(max_new_tokens):
            assert logits is not None
            nxt = sample_next(logits, gen_ids, temperature=temperature, top_p=top_p, rep_penalty=1.12)
            if nxt in (id_eos, id_end):
                dec.step(id_end)
                break
            gen_ids.append(nxt)
            logits = dec.step(nxt)
        ans = tok.decode(gen_ids, skip_special_tokens=True).strip()
        transcript.append((u_txt, ans))
    return transcript


def run_continued_pretraining(
    model: CausalPFDLMv2,
    args: argparse.Namespace,
    data_v2: Path,
    val_fw: np.memmap,
    run_dir: Path,
    device: torch.device,
) -> dict:
    train_hq = np.memmap(data_v2 / "pretrain_hq.bin", dtype=np.uint16, mode="r")
    ckpt_dir = run_dir / "checkpoints"
    tok_per_step = args.micro_batch * args.grad_accum * args.seq_len
    added_tok_m = args.pretrain_steps * tok_per_step / 1e6
    prev_tok_m = 163.84

    print(f"\n{'='*96}", flush=True)
    print(
        f"PHASE 1 CONTINUED HIGH-IQ PRETRAINING: 35M PFD-Net v2.0 | corpus={train_hq.size/1e6:.1f}M fresh tok | "
        f"steps={args.pretrain_steps:,} (+{added_tok_m:.1f}M -> {prev_tok_m + added_tok_m:.1f}M cum tok) | peak_lr={args.lr}",
        flush=True,
    )
    print(f"{'='*96}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_lambda(s: int) -> float:
        w = args.warmup
        if s < w:
            return (s + 1) / max(1, w)
        prog = (s - w) / max(1, args.pretrain_steps - w)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(args.seed)
    hist = {"step": [], "cum_tokens_m": [], "train_loss": [], "val_fw_loss": [], "val_fw_ppl": []}

    # Initial baseline eval right at step 0 (from pretrain_final.pt)
    vr0 = eval_pretrain_ppl(model, val_fw, args.seq_len, device, steps=4, n_batches=20, batch_size=8)
    hist["step"].append(0)
    hist["cum_tokens_m"].append(prev_tok_m)
    hist["train_loss"].append(vr0["loss"])
    hist["val_fw_loss"].append(vr0["loss"])
    hist["val_fw_ppl"].append(vr0["ppl"])
    print(f"  [ContPretrain] step     0 ({prev_tok_m:6.2f}M cum tok) | start fw_val_ppl={vr0['ppl']:6.2f}", flush=True)

    t0 = time.perf_counter()
    run_loss, run_n = 0.0, 0
    vocab_size = model.vocab_size

    for step in range(1, args.pretrain_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            xb, yb = sample_pretrain_batch(train_hq, args.micro_batch, args.seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                T = int(rng.integers(3, 6))  # T in {3, 4, 5}, mean 4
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
                f"  [ContPretrain] step {step:5d}/{args.pretrain_steps} ({cum_m:6.2f}M cum tok) | "
                f"tr_loss={tr_l:.4f} | fw_val_ppl={vr['ppl']:6.2f} | {tok_s:,.0f} tok/s | {elapsed/3600:4.2f}h",
                flush=True,
            )
            torch.save(model.state_dict(), ckpt_dir / "pretrain_v2_latest.pt")

    train_sec = time.perf_counter() - t0
    torch.save(model.state_dict(), ckpt_dir / "pretrain_v2_final.pt")

    # Full FineWeb-Edu 1x/2x/4x/8x extrapolation + Phi_W=0 ablation (exact same seed=2026 batches!)
    extrap = {}
    for L, bs in [(512, 8), (1024, 4), (2048, 2), (4096, 1)]:
        extrap[str(L)] = eval_pretrain_ppl(model, val_fw, L, device, steps=4, n_batches=16, batch_size=bs)
    phi_off_1k = eval_pretrain_ppl(model, val_fw, 1024, device, steps=4, zero_phi=True, n_batches=16, batch_size=4)
    phi_off_2k = eval_pretrain_ppl(model, val_fw, 2048, device, steps=4, zero_phi=True, n_batches=16, batch_size=2)
    print(
        f"\n[ContPretrain Done in {train_sec/3600:.2f}h] FineWeb-Edu PPL ({prev_tok_m + added_tok_m:.1f}M cum tok):\n"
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


def run_aligned_sft(
    model: CausalPFDLMv2,
    args: argparse.Namespace,
    tok: Tokenizer,
    data_v2: Path,
    run_dir: Path,
    device: torch.device,
) -> dict:
    ds_tr = AlignedSFTDataset(data_v2, "sft_aligned_train")
    ds_va = AlignedSFTDataset(data_v2, "sft_aligned_val")
    ckpt_dir = run_dir / "checkpoints"
    eff_chats = args.micro_batch * args.grad_accum
    total_chats = args.sft_steps * eff_chats

    print(f"\n{'='*96}", flush=True)
    print(
        f"PHASE 2 ALIGNED CHAT SFT (Zero Mid-Turn Slicing!): {ds_tr.n:,} aligned chats | "
        f"steps={args.sft_steps:,} ({total_chats:,} chats) | lr={args.sft_lr}",
        flush=True,
    )
    print(f"{'='*96}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, betas=(0.9, 0.95), weight_decay=0.05)

    def lr_lambda(s: int) -> float:
        w = min(150, args.sft_steps // 10)
        if s < w:
            return (s + 1) / max(1, w)
        prog = (s - w) / max(1, args.sft_steps - w)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(args.seed + 555)
    hist = {"step": [], "chats_k": [], "train_loss": [], "val_sft_loss": [], "val_sft_ppl": []}
    t0 = time.perf_counter()
    run_loss, run_n = 0.0, 0
    vocab_size = model.vocab_size

    for step in range(1, args.sft_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            xb, yb = ds_tr.sample_batch(args.micro_batch, rng, device)
            if (yb != -100).sum().item() == 0:
                continue
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                T = int(rng.integers(3, 6))
                out = model(xb, steps=T, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, vocab_size), yb.reshape(-1), ignore_index=-100)
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, vocab_size), yb.reshape(-1), ignore_index=-100)
                loss = 0.25 * l0 + 0.75 * l1 + 0.001 * out["eq_loss"]
            (loss / args.grad_accum).backward()
            step_loss += float(loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += step_loss
        run_n += 1

        if step % 500 == 0 or step == args.sft_steps:
            vr = eval_aligned_sft(model, ds_va, device, steps=4, n_batches=32, batch_size=8)
            tr_l = run_loss / max(1, run_n)
            run_loss, run_n = 0.0, 0
            chats_k = step * eff_chats / 1000.0
            elapsed = time.perf_counter() - t0
            hist["step"].append(step)
            hist["chats_k"].append(chats_k)
            hist["train_loss"].append(tr_l)
            hist["val_sft_loss"].append(vr["loss"])
            hist["val_sft_ppl"].append(vr["ppl"])
            print(
                f"  [Aligned SFT] step {step:4d}/{args.sft_steps} ({chats_k:5.1f}k chats) | "
                f"tr_loss={tr_l:.4f} | val_sft_ppl={vr['ppl']:6.2f} | {elapsed/60:5.1f}m",
                flush=True,
            )
            torch.save(model.state_dict(), ckpt_dir / "chat_v2_latest.pt")

    train_sec = time.perf_counter() - t0
    torch.save(model.state_dict(), ckpt_dir / "chat_v2_final.pt")

    # Backup v1 chat checkpoint and promote v2 to chat_final.pt so `python chat_pfd.py` loads it directly!
    old_chat = ckpt_dir / "chat_final.pt"
    v1_bak = ckpt_dir / "chat_v1_backup.pt"
    if old_chat.exists() and not v1_bak.exists():
        shutil.copy2(old_chat, v1_bak)
    shutil.copy2(ckpt_dir / "chat_v2_final.pt", old_chat)
    print(f"Promoted upgraded checkpoint -> {old_chat} (old v1 backed up at {v1_bak})", flush=True)

    # Evaluate 8 diverse single-turn & multi-turn chat prompts using exact O(1) incremental decoder!
    test_convos = [
        ["Hi! How are you doing today?"],
        ["Who are you and what can you help me with?"],
        ["I'm feeling a bit tired after working all day. Any relaxing ideas?"],
        ["Explain why the sky is blue in simple terms."],
        ["What is the difference between a planet and a star?"],
        ["Give me three practical tips for staying healthy and sleeping well."],
        ["Write a short story about a brave little robot who learns to paint."],
        ["Hi, I want to start learning Python programming.", "What should I practice in my very first week?"],
    ]
    qa_samples = []
    with open(run_dir / "chat_v2_eval_samples.txt", "w", encoding="utf-8") as f:
        for idx, turns_u in enumerate(test_convos):
            tr = generate_chat_o1(model, tok, turns_u, device, steps=4, temperature=0.7, seed=100 + idx)
            qa_samples.append([{"user": u, "assistant": a} for u, a in tr])
            f.write(f"=== Conversation {idx+1} ===\n")
            print(f"\n[Chat v2 Test {idx+1}]", flush=True)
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


def plot_overnight(orig_summary: dict, v2_summary: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left: Full Cumulative FineWeb-Edu Scaling Curve (16M -> 573M tokens!)
    h1 = orig_summary["pretrain"]["history"]
    h2 = v2_summary["pretrain"]["history"]
    xs = h1["tokens_m"] + h2["cum_tokens_m"][1:]
    ys = h1["val_fw_ppl"] + h2["val_fw_ppl"][1:]
    axes[0].plot(xs, ys, color="#DC2626", lw=2.4, marker="o", ms=4.5, label="35M PFD-Net v2.0 (N=512)")
    axes[0].axvline(163.84, color="gray", ls="--", lw=1.1, label="v1 -> v2 High-IQ Corpus Switch (164M)")
    axes[0].axhline(42.78, color="#2563EB", ls=":", lw=1.4, label="Llama-TF 8L @ 164M (42.78)")
    axes[0].set_title("35M PFD-Net v2.0 Overnight Scaling Curve (FineWeb-Edu Val PPL)")
    axes[0].set_xlabel("Cumulative Pretraining Tokens (Millions)")
    axes[0].set_ylabel("FineWeb-Edu Val PPL (N=512)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Right: v1 (164M) vs v2 (573M) Zero-Shot Length Extrapolation (512 -> 4096)
    lengths = [512, 1024, 2048, 4096]
    v1_y = [45.12, 41.59, 40.32, 41.87]
    v2_ex = v2_summary["pretrain"]["fineweb_extrap"]
    v2_y = [v2_ex[str(L)]["ppl"] for L in lengths]
    axes[1].plot(lengths, v1_y, color="#F87171", lw=2.0, ls="--", marker="s", ms=5, label="v1 @ 164M tokens")
    axes[1].plot(lengths, v2_y, color="#DC2626", lw=2.6, marker="o", ms=6, label=f"v2 @ {v2_summary['pretrain']['cumulative_tokens_m']:.0f}M tokens")
    for xl, yv in zip(lengths, v2_y):
        axes[1].annotate(f"{yv:.2f}", (xl, yv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#B91C1C")
    p1k = v2_summary["pretrain"]["phi_off_1024"]["ppl"]
    p2k = v2_summary["pretrain"]["phi_off_2048"]["ppl"]
    axes[1].scatter([1024, 2048], [p1k, p2k], color="#7C3AED", marker="x", s=75, linewidths=2.2,
                    label=f"v2 Phi_W=0 ({p1k:.1f} / {p2k:.1f})", zorder=5)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(lengths)
    axes[1].set_xticklabels(["512\n(1x)", "1024\n(2x)", "2048\n(4x)", "4096\n(8x)"])
    axes[1].set_title("FineWeb-Edu 1x -> 8x Zero-Shot Extrapolation (v1 vs v2)")
    axes[1].set_xlabel("Context Length N")
    axes[1].set_ylabel("FineWeb-Edu Val PPL")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain-steps", type=int, default=25000)  # +409.6M fresh tokens (~7h50m)
    parser.add_argument("--sft-steps", type=int, default=4000)        # 128k aligned chats (~45-55m)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)          # 16,384 tok/step
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--sft-lr", type=float, default=2.5e-4)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--run-dir", type=str, default="runs/small_llm_35m")
    args = parser.parse_args()

    t_all = time.perf_counter()
    # Step 0: Prepare fresh high-IQ pretraining & aligned SFT data if needed
    data_v2 = Path("data/small_llm_v2")
    if not (data_v2 / "pretrain_hq.bin").exists() or not (data_v2 / "sft_aligned_train_offsets.npy").exists():
        prepare_overnight_hq_data.main()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.run_dir)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    orig_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file("data/small_llm/tokenizer.json")
    val_fw = np.memmap("data/small_llm/pretrain_val_fw.bin", dtype=np.uint16, mode="r")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = CausalPFDLMv2(**cfg).to(device)
    start_ckpt = run_dir / "checkpoints" / "pretrain_final.pt"
    model.load_state_dict(torch.load(start_ckpt, map_location=device, weights_only=True))
    print(f"Loaded starting pretrained checkpoint: {start_ckpt}", flush=True)

    v2_summary: Dict[str, object] = {"config": cfg, "resumed_from": str(start_ckpt)}
    v2_summary["pretrain"] = run_continued_pretraining(model, args, data_v2, val_fw, run_dir, device)
    v2_summary["sft"] = run_aligned_sft(model, args, tok, data_v2, run_dir, device)
    v2_summary["total_wall_seconds"] = time.perf_counter() - t_all

    (run_dir / "overnight_v2_summary.json").write_text(json.dumps(v2_summary, indent=2), encoding="utf-8")
    plot_overnight(orig_summary, v2_summary, run_dir / "overnight_v2_curves.png")
    print(
        f"\nALL OVERNIGHT UPGRADE COMPLETE in {(time.perf_counter()-t_all)/3600:.2f} hours!\n"
        f"Run `python chat_pfd.py` to chat with your upgraded ~0.57B-token Aligned 35M PFD-Net v2.0!",
        flush=True,
    )


if __name__ == "__main__":
    main()
