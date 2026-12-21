"""Step 3: 35M Causal PFD-Net v2.0 Small LLM Pipeline (Pretraining + Chat SFT).

Trains a real ~34.9M parameter Causal PFD-Net v2.0 Small LLM on RTX 4060 (8GB):
  Phase 1 (Pretraining): ~164M tokens (FineWeb-Edu + TinyStories + Q&A prose),
                         seq_len=512, T in [3, 5], FineWeb-Edu Val PPL @ 512/1024/2048.
  Phase 2 (Chat SFT):    ~33M tokens (SmolTalk + Alpaca-Cleaned) with exact
                         assistant-only loss masking, producing a ready-to-chat
                         checkpoint at runs/small_llm_35m/checkpoints/chat_final.pt.

After training, run `python chat_pfd.py` to chat interactively in real time!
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
import torch.nn.functional as F
from tokenizers import Tokenizer

from causal_pfd_net import verify_strict_causality
from causal_pfd_v2 import CausalPFDLMv2


MODEL_CONFIG = dict(
    vocab_size=16384,
    d_inv=512,
    h_state=640,
    n_heads=10,
    n_field_heads=8,
    field_key_dim=64,
    field_val_dim=64,
    chunk_size=32,
    window=64,
    mlp_x_dim=10240,
    default_steps=4,
    grad_checkpoint=False,
)


def sample_pretrain_batch(
    data: np.memmap, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    max_s = len(data) - seq_len - 1
    ix = rng.integers(0, max_s, size=batch_size)
    x = np.stack([data[i : i + seq_len] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1 : i + 1 + seq_len] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


def sample_sft_batch(
    ids: np.memmap, mask: np.memmap, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    max_s = len(ids) - seq_len - 1
    ix = rng.integers(0, max_s, size=batch_size)
    x = np.stack([ids[i : i + seq_len] for i in ix]).astype(np.int64)
    y = np.stack([ids[i + 1 : i + 1 + seq_len] for i in ix]).astype(np.int64)
    m = np.stack([mask[i + 1 : i + 1 + seq_len] for i in ix])
    y[m == 0] = -100
    return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


@torch.no_grad()
def eval_pretrain_ppl(
    model: CausalPFDLMv2,
    val_data: np.memmap,
    seq_len: int,
    device: torch.device,
    steps: int = 4,
    zero_phi: bool = False,
    n_batches: int = 24,
    batch_size: int = 8,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(2026)
    tot_loss = 0.0
    for _ in range(n_batches):
        xb, yb = sample_pretrain_batch(val_data, batch_size, seq_len, rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lg = model(xb, steps=steps, zero_phi=zero_phi)["logits"]
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1))
        tot_loss += float(loss.item())
    avg = tot_loss / n_batches
    return {"loss": avg, "ppl": math.exp(min(20.0, avg))}


@torch.no_grad()
def eval_sft_loss(
    model: CausalPFDLMv2,
    val_ids: np.memmap,
    val_mask: np.memmap,
    seq_len: int,
    device: torch.device,
    steps: int = 4,
    n_batches: int = 24,
    batch_size: int = 8,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(2027)
    tot_loss, valid_n = 0.0, 0
    for _ in range(n_batches):
        xb, yb = sample_sft_batch(val_ids, val_mask, batch_size, seq_len, rng, device)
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
def generate_reply(
    model: CausalPFDLMv2,
    tok: Tokenizer,
    prompt_ids: List[int],
    device: torch.device,
    max_new_tokens: int = 160,
    steps: int = 4,
    temperature: float = 0.75,
    top_p: float = 0.9,
    rep_penalty: float = 1.12,
    stop_ids: tuple[int, ...] = (0, 3),
    seed: int = 42,
) -> str:
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated: List[int] = []
    for _ in range(max_new_tokens):
        x_cond = x[:, -512:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x_cond, steps=steps)["logits"][:, -1, :].float()
        if rep_penalty > 1.0 and generated:
            for tid in set(generated[-48:]):
                if logits[0, tid] > 0:
                    logits[0, tid] /= rep_penalty
                else:
                    logits[0, tid] *= rep_penalty
        logits = logits / max(1e-4, temperature)
        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        remove = cdf > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_probs[remove] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        nxt_sorted = torch.multinomial(sorted_probs, num_samples=1, generator=gen)
        nxt = sorted_idx.gather(-1, nxt_sorted)
        tid = int(nxt.item())
        if tid in stop_ids:
            break
        generated.append(tid)
        x = torch.cat([x, nxt], dim=1)
    return tok.decode(generated, skip_special_tokens=True).strip()


def run_pretraining(
    model: CausalPFDLMv2,
    args: argparse.Namespace,
    tok: Tokenizer,
    data_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> dict:
    train_data = np.memmap(data_dir / "pretrain_train.bin", dtype=np.uint16, mode="r")
    val_fw = np.memmap(data_dir / "pretrain_val_fw.bin", dtype=np.uint16, mode="r")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tok_per_step = args.micro_batch * args.grad_accum * args.seq_len
    total_tok_m = args.pretrain_steps * tok_per_step / 1e6
    tot, non_emb = model.count_parameters()
    print(f"\n{'='*92}", flush=True)
    print(
        f"PHASE 1 PRETRAINING: PFD-Net v2.0 35M | total={tot:,} | non_emb={non_emb:,} | "
        f"steps={args.pretrain_steps:,} ({total_tok_m:.1f}M tok) | B/tok@4k={model.bytes_per_token(4096)/1e6:.2f}MB",
        flush=True,
    )
    print(f"{'='*92}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_lambda(s: int) -> float:
        w = args.warmup
        if s < w:
            return (s + 1) / max(1, w)
        prog = (s - w) / max(1, args.pretrain_steps - w)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(args.seed)
    hist = {"step": [], "tokens_m": [], "train_loss": [], "val_fw_loss": [], "val_fw_ppl": []}
    t0 = time.perf_counter()
    run_loss, run_n = 0.0, 0

    for step in range(1, args.pretrain_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            xb, yb = sample_pretrain_batch(train_data, args.micro_batch, args.seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                T = int(rng.integers(3, 6))  # T in {3, 4, 5}, mean 4
                out = model(xb, steps=T, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, MODEL_CONFIG["vocab_size"]), yb.reshape(-1))
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, MODEL_CONFIG["vocab_size"]), yb.reshape(-1))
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
            tok_m = step * tok_per_step / 1e6
            elapsed = time.perf_counter() - t0
            tok_s = (step * tok_per_step) / max(1e-3, elapsed)
            hist["step"].append(step)
            hist["tokens_m"].append(tok_m)
            hist["train_loss"].append(tr_l)
            hist["val_fw_loss"].append(vr["loss"])
            hist["val_fw_ppl"].append(vr["ppl"])
            print(
                f"  [Pretrain] step {step:5d}/{args.pretrain_steps} ({tok_m:6.2f}M tok) | "
                f"tr_loss={tr_l:.4f} | fw_val_ppl={vr['ppl']:6.2f} | {tok_s:,.0f} tok/s | {elapsed/60:5.1f}m",
                flush=True,
            )
            torch.save(model.state_dict(), ckpt_dir / "pretrain_latest.pt")

    torch.save(model.state_dict(), ckpt_dir / "pretrain_final.pt")

    # FineWeb-Edu Length Extrapolation + Phi=0 check!
    extrap = {}
    for L, bs in [(512, 8), (1024, 4), (2048, 2)]:
        extrap[str(L)] = eval_pretrain_ppl(model, val_fw, L, device, steps=4, n_batches=16, batch_size=bs)
    phi_off_1k = eval_pretrain_ppl(model, val_fw, 1024, device, steps=4, zero_phi=True, n_batches=16, batch_size=4)
    print(
        f"\n[Pretrain Done] FineWeb-Edu PPL: N=512: {extrap['512']['ppl']:.2f} | "
        f"N=1024: {extrap['1024']['ppl']:.2f} (Phi=0: {phi_off_1k['ppl']:.2f}) | "
        f"N=2048: {extrap['2048']['ppl']:.2f}",
        flush=True,
    )
    return {
        "train_seconds": time.perf_counter() - t0,
        "tokens_m": total_tok_m,
        "history": hist,
        "fineweb_extrap": extrap,
        "phi_off_1024": phi_off_1k,
    }


def run_chat_sft(
    model: CausalPFDLMv2,
    args: argparse.Namespace,
    tok: Tokenizer,
    data_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> dict:
    tr_ids = np.memmap(data_dir / "sft_train_ids.bin", dtype=np.uint16, mode="r")
    tr_msk = np.memmap(data_dir / "sft_train_mask.bin", dtype=np.uint8, mode="r")
    va_ids = np.memmap(data_dir / "sft_val_ids.bin", dtype=np.uint16, mode="r")
    va_msk = np.memmap(data_dir / "sft_val_mask.bin", dtype=np.uint8, mode="r")
    ckpt_dir = out_dir / "checkpoints"

    tok_per_step = args.micro_batch * args.grad_accum * args.seq_len
    total_tok_m = args.sft_steps * tok_per_step / 1e6
    print(f"\n{'='*92}", flush=True)
    print(
        f"PHASE 2 CHAT SFT: SmolTalk + Alpaca-Cleaned | steps={args.sft_steps:,} ({total_tok_m:.1f}M tok) | lr={args.sft_lr}",
        flush=True,
    )
    print(f"{'='*92}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, betas=(0.9, 0.95), weight_decay=0.05)

    def lr_lambda(s: int) -> float:
        w = min(100, args.sft_steps // 10)
        if s < w:
            return (s + 1) / max(1, w)
        prog = (s - w) / max(1, args.sft_steps - w)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(args.seed + 999)
    hist = {"step": [], "tokens_m": [], "train_loss": [], "val_sft_loss": [], "val_sft_ppl": []}
    t0 = time.perf_counter()
    run_loss, run_n = 0.0, 0

    for step in range(1, args.sft_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            xb, yb = sample_sft_batch(tr_ids, tr_msk, args.micro_batch, args.seq_len, rng, device)
            if (yb != -100).sum().item() == 0:
                continue
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                T = int(rng.integers(3, 6))
                out = model(xb, steps=T, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, MODEL_CONFIG["vocab_size"]), yb.reshape(-1), ignore_index=-100)
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, MODEL_CONFIG["vocab_size"]), yb.reshape(-1), ignore_index=-100)
                loss = 0.25 * l0 + 0.75 * l1 + 0.001 * out["eq_loss"]
            (loss / args.grad_accum).backward()
            step_loss += float(loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += step_loss
        run_n += 1

        if step % 400 == 0 or step == args.sft_steps:
            vr = eval_sft_loss(model, va_ids, va_msk, args.seq_len, device, steps=4, n_batches=20, batch_size=8)
            tr_l = run_loss / max(1, run_n)
            run_loss, run_n = 0.0, 0
            tok_m = step * tok_per_step / 1e6
            elapsed = time.perf_counter() - t0
            hist["step"].append(step)
            hist["tokens_m"].append(tok_m)
            hist["train_loss"].append(tr_l)
            hist["val_sft_loss"].append(vr["loss"])
            hist["val_sft_ppl"].append(vr["ppl"])
            print(
                f"  [Chat SFT] step {step:4d}/{args.sft_steps} ({tok_m:5.2f}M tok) | "
                f"tr_loss={tr_l:.4f} | val_sft_ppl={vr['ppl']:6.2f} | {elapsed/60:5.1f}m",
                flush=True,
            )
            torch.save(model.state_dict(), ckpt_dir / "chat_latest.pt")

    torch.save(model.state_dict(), ckpt_dir / "chat_final.pt")

    # Test chat responses on 5 prompts!
    id_user = tok.token_to_id("<|user|>")
    id_asst = tok.token_to_id("<|assistant|>")
    id_end = tok.token_to_id("<|end|>")
    id_eos = tok.token_to_id("<|eos|>")

    test_prompts = [
        "Hello! Who are you and what can you help me with?",
        "Explain why the sky is blue in simple terms.",
        "Write a short story about a brave little robot who learns to paint.",
        "Give me three practical tips for staying healthy and sleeping well.",
        "What is the difference between a planet and a star?",
    ]
    qa_samples = []
    with open(out_dir / "chat_eval_samples.txt", "w", encoding="utf-8") as f:
        for idx, q in enumerate(test_prompts):
            p_ids = [id_user] + tok.encode(q).ids + [id_end, id_asst]
            ans = generate_reply(model, tok, p_ids, device, max_new_tokens=150, steps=4, stop_ids=(id_eos, id_end), seed=42 + idx)
            qa_samples.append({"user": q, "assistant": ans})
            f.write(f"User: {q}\nAssistant: {ans}\n\n{'-'*72}\n\n")
            print(f"\n[Chat Test {idx+1}]\n  User: {q}\n  Asst: {ans}", flush=True)

    return {
        "train_seconds": time.perf_counter() - t0,
        "tokens_m": total_tok_m,
        "history": hist,
        "samples": qa_samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain-steps", type=int, default=8000)   # 131M tokens (~2.2h)
    parser.add_argument("--sft-steps", type=int, default=2000)        # 33M chat tokens (~33m)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)          # 16,384 tok/step
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--sft-lr", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=400)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="runs/small_llm_35m")
    parser.add_argument("--skip-pretrain", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path("data/small_llm")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    assert tok.get_vocab_size() == MODEL_CONFIG["vocab_size"]
    (out_dir / "config.json").write_text(json.dumps(MODEL_CONFIG, indent=2), encoding="utf-8")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = CausalPFDLMv2(**MODEL_CONFIG).to(device)
    leak = verify_strict_causality(model, seq_len=96, steps=4)
    print(f"Verified strict zero-leakage causality: leak={leak:.1e}", flush=True)

    summary = {"config": MODEL_CONFIG}
    if not args.skip_pretrain:
        summary["pretrain"] = run_pretraining(model, args, tok, data_dir, out_dir, device)
    else:
        ckpt = out_dir / "checkpoints" / "pretrain_final.pt"
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        print(f"Loaded pretrained checkpoint from {ckpt}", flush=True)

    summary["sft"] = run_chat_sft(model, args, tok, data_dir, out_dir, device)

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Plot pretraining & SFT curves
    if "pretrain" in summary:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
        ph = summary["pretrain"]["history"]
        axes[0].plot(ph["tokens_m"], ph["val_fw_ppl"], color="#DC2626", lw=2.2, marker="o", ms=4)
        axes[0].set_title("35M PFD-Net v2.0 Pretraining (FineWeb-Edu Val PPL)")
        axes[0].set_xlabel("Training Tokens (Millions)")
        axes[0].set_ylabel("Validation Perplexity")
        axes[0].grid(True, alpha=0.3)

        sh = summary["sft"]["history"]
        axes[1].plot(sh["tokens_m"], sh["val_sft_ppl"], color="#2563EB", lw=2.2, marker="o", ms=4)
        axes[1].set_title("Phase 2 Chat SFT (SmolTalk Val PPL)")
        axes[1].set_xlabel("Chat SFT Tokens (Millions)")
        axes[1].set_ylabel("Assistant-Token PPL")
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_dir / "small_llm_35m_curves.png", dpi=150)
        plt.close(fig)

    print(f"\nALL DONE! Run `python chat_pfd.py` to chat with your 35M PFD-Net v2.0 LLM!")


if __name__ == "__main__":
    main()
