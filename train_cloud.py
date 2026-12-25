"""Cloud-Ready Single- & Multi-GPU (DDP) Trainer for Potato v3.1 / v3.2 (Field-JEPA) / Crystal-Potato.

Designed for effortless scaling on cloud GPUs (1x-8x RTX 4090 / A100 / H100) with:
  - Four architectures out of the box:
      * v31_byte : Zero-Tokenizer Pure-Byte Potato v3.1 (vocab=256, alpha=1, 8 slow-field modes)
      * v32_jepa : Zero-Tokenizer Field-JEPA + Multi-Byte Decoder Potato v3.2 (vocab=256)
      * crystal  : Crystal-Potato v1.1 (Vacuum-Probe Crystallization + Boltzmann Readout, 0 extra decoder!)
      * v31_bpe  : Classic BPE Potato v3.1 (custom --vocab-size + --train-bin/--val-bin uint16)
  - Clean parameter presets: 11m, 25m, 65m, 125m, 350m, 700m
  - Auto-downloading clean datasets on Rank 0 (`fineweb_edu_zh`, `fineweb_edu_en`, `tinystories`, or `local`)
  - Full spot-instance checkpoint resume (`--resume`: restores model, optimizer, scheduler, step)
  - Optional `--grad-checkpoint` and automatic `torchrun` DDP support!

Examples:
  # 1x A100/4090: Scale Zero-Tokenizer Chinese Byte-Potato v3.1 to 125M on 1 GB Fineweb-Edu-ZH
  python train_cloud.py --arch v31_byte --size 125m --dataset fineweb_edu_zh --shards 80 --seq-len 1024 --steps 20000

  # 4x A100/H100 (DDP): Scale Crystal-Potato (Language Crystallization!) to 125M on English FineWeb-Edu
  torchrun --nproc_per_node=4 train_cloud.py --arch crystal --size 125m --block-size 32 --dataset fineweb_edu_en --target-mb 2000 --seq-len 1024 --steps 30000

  # 8x H100 (DDP): Scale Field-JEPA + Multi-Byte Potato v3.2 to 350M on Chinese Fineweb-Edu
  torchrun --nproc_per_node=8 train_cloud.py --arch v32_jepa --size 350m --dataset fineweb_edu_zh --shards 200 --seq-len 1024 --grad-checkpoint --steps 40000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from causal_pfd_v3_fast import CausalPFDLMv3Fast
from exp_v32_field_jepa import FieldJEPADecoderWrapper
from exp_v33_crystal_potato import sample_block_vacuum_probes
from potato_crystal import CrystalPotatoLM, VAC_ID
from showcase_language_crystallization import crystallize_with_physics_trace
from train_zh_byte_24m_overnight import BYTE_EOS, clean_edu_zh_text, generate_zh_byte_text


LN2 = math.log(2.0)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# Verified parameter presets (for vocab=256 byte models; BPE adds vocab*d_inv emb params)
MODEL_PRESETS: Dict[str, dict] = {
    "11m":  dict(d_inv=256, h_state=512,  d_psi=64,  n_psi_heads=4,  n_heads=8,  n_field_heads=6,  field_dim=48, mlp_x_dim=4608,  window=64),
    "25m":  dict(d_inv=384, h_state=640,  d_psi=96,  n_psi_heads=8,  n_heads=10, n_field_heads=8,  field_dim=64, mlp_x_dim=8960,  window=64),
    "65m":  dict(d_inv=512, h_state=1024, d_psi=128, n_psi_heads=8,  n_heads=16, n_field_heads=12, field_dim=64, mlp_x_dim=14336, window=64),
    "125m": dict(d_inv=640, h_state=1280, d_psi=160, n_psi_heads=8,  n_heads=20, n_field_heads=16, field_dim=64, mlp_x_dim=22528, window=64),
    "350m": dict(d_inv=768, h_state=2048, d_psi=256, n_psi_heads=16, n_heads=32, n_field_heads=24, field_dim=64, mlp_x_dim=40960, window=64),
    "700m": dict(d_inv=1024, h_state=2560, d_psi=256, n_psi_heads=16, n_heads=32, n_field_heads=32, field_dim=64, mlp_x_dim=65536, window=64),
}


def setup_distributed() -> Tuple[int, int, int, torch.device]:
    """Initialize DDP automatically if launched with torchrun; otherwise single-GPU/CPU."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if (torch.cuda.is_available() and os.name != "nt") else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        return rank, world_size, local_rank, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def prepare_cloud_dataset(args: argparse.Namespace, rank: int) -> Tuple[Path, Path, str]:
    """Ensure train & val raw-byte (or BPE) memmaps exist; downloads strictly on rank 0."""
    if args.dataset == "local":
        assert args.train_bin and args.val_bin, "--dataset local requires --train-bin and --val-bin"
        return Path(args.train_bin), Path(args.val_bin), args.dtype

    data_dir = Path(args.data_dir) / args.dataset
    tr_bin = data_dir / "train.bin"
    va_bin = data_dir / "val.bin"

    if rank == 0 and not (tr_bin.exists() and va_bin.exists()):
        data_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        if args.dataset == "fineweb_edu_zh":
            import pyarrow.parquet as pq
            from huggingface_hub import hf_hub_download

            print(f"[Data] Downloading {args.shards} shards of opencsg/Fineweb-Edu-Chinese-V2.1 (4_5)...", flush=True)
            tr_chunks: List[bytes] = []
            tot_b = 0
            for idx in range(args.shards):
                p = hf_hub_download("opencsg/Fineweb-Edu-Chinese-V2.1", f"4_5/{idx:06d}.parquet", repo_type="dataset")
                pf = pq.ParquetFile(p)
                for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
                    for raw_t in batch.column("text").to_pylist():
                        if not raw_t or len(raw_t) < 200:
                            continue
                        txt = clean_edu_zh_text(raw_t)
                        if len(CJK_RE.findall(txt)) < 120:
                            continue
                        enc = txt.encode("utf-8") + b"\x00"
                        tr_chunks.append(enc); tot_b += len(enc)
                if (idx + 1) % 10 == 0 or idx == args.shards - 1:
                    print(f"  shard {idx+1}/{args.shards} | {tot_b/1e6:.1f} MB | {time.perf_counter()-t0:.1f}s", flush=True)
            np.frombuffer(b"".join(tr_chunks), dtype=np.uint8).tofile(tr_bin)

            p_va = hf_hub_download("opencsg/Fineweb-Edu-Chinese-V2.1", f"4_5/{args.shards:06d}.parquet", repo_type="dataset")
            pf_va = pq.ParquetFile(p_va)
            va_chunks: List[bytes] = []
            va_b = 0
            for batch in pf_va.iter_batches(batch_size=2048, columns=["text"]):
                for raw_t in batch.column("text").to_pylist():
                    if not raw_t or len(raw_t) < 200:
                        continue
                    enc = clean_edu_zh_text(raw_t).encode("utf-8") + b"\x00"
                    va_chunks.append(enc); va_b += len(enc)
                    if va_b >= 10_000_000:
                        break
                if va_b >= 10_000_000:
                    break
            np.frombuffer(b"".join(va_chunks), dtype=np.uint8).tofile(va_bin)
            print(f"[Data Ready] train={tot_b/1e6:.1f} MB | val={va_b/1e6:.1f} MB ({time.perf_counter()-t0:.1f}s)", flush=True)

        elif args.dataset in ("fineweb_edu_en", "tinystories"):
            from datasets import load_dataset

            if args.dataset == "fineweb_edu_en":
                print(f"[Data] Streaming {args.target_mb} MB from HuggingFaceFW/fineweb-edu (sample-10BT)...", flush=True)
                ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            else:
                print(f"[Data] Streaming {args.target_mb} MB from roneneldan/TinyStories...", flush=True)
                ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

            val_target = 10_000_000
            tr_target = int(args.target_mb * 1_000_000)
            va_chunks, tr_chunks = [], []
            va_b, tr_b = 0, 0
            for ex in ds:
                txt = str(ex.get("text", "")).strip()
                if len(txt) < 120:
                    continue
                enc = txt.encode("utf-8") + b"\x00"
                if va_b < val_target:
                    va_chunks.append(enc); va_b += len(enc)
                elif tr_b < tr_target:
                    tr_chunks.append(enc); tr_b += len(enc)
                else:
                    break
            np.frombuffer(b"".join(va_chunks), dtype=np.uint8).tofile(va_bin)
            np.frombuffer(b"".join(tr_chunks), dtype=np.uint8).tofile(tr_bin)
            print(f"[Data Ready] train={tr_b/1e6:.1f} MB | val={va_b/1e6:.1f} MB ({time.perf_counter()-t0:.1f}s)", flush=True)

    if dist.is_initialized():
        dist.barrier()
    return tr_bin, va_bin, "uint8"


def sample_batch(arr: np.memmap, bs: int, seq_len: int, rng: np.random.Generator, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    idx = rng.integers(0, len(arr) - seq_len - 1, size=bs)
    x = np.stack([arr[i : i + seq_len] for i in idx]).astype(np.int64)
    y = np.stack([arr[i + 1 : i + seq_len + 1] for i in idx]).astype(np.int64)
    return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


def build_model(args: argparse.Namespace) -> Tuple[nn.Module, dict]:
    p = MODEL_PRESETS[args.size].copy()
    vocab = 256 if args.arch != "v31_bpe" else args.vocab_size
    if args.arch == "crystal":
        cfg = dict(
            n_real_particles=vocab, d_inv=p["d_inv"], h_state=p["h_state"], d_psi=p["d_psi"],
            n_psi_heads=p["n_psi_heads"], n_heads=p["n_heads"], n_field_heads=p["n_field_heads"],
            field_dim=p["field_dim"], block_size=args.block_size, ctx_window=p["window"],
            mlp_x_dim=p["mlp_x_dim"], default_steps=args.steps_T, stiefel_every=1,
        )
        return CrystalPotatoLM(**cfg), cfg

    cfg = dict(
        vocab_size=vocab, d_inv=p["d_inv"], h_state=p["h_state"], d_psi=p["d_psi"],
        n_psi_heads=p["n_psi_heads"], n_heads=p["n_heads"], n_field_heads=p["n_field_heads"],
        field_dim=p["field_dim"], chunk_size=64, window=p["window"], mlp_x_dim=p["mlp_x_dim"],
        default_steps=args.steps_T, grad_checkpoint=args.grad_checkpoint,
        stiefel_every=2, alpha_mode="none",
    )
    backbone = CausalPFDLMv3Fast(**cfg)
    if args.arch == "v32_jepa":
        return FieldJEPADecoderWrapper(backbone, use_mtp=True, use_jepa=True), cfg
    return backbone, cfg


@torch.no_grad()
def evaluate(raw_model: nn.Module, arch: str, val_arr: np.memmap, seq_len: int, vocab: int, device: torch.device, batch_size: int = 4, n_batches: int = 16) -> Dict[str, float]:
    raw_model.eval()
    rng = np.random.default_rng(2026)
    torch.manual_seed(2026)
    tot, cnt, acc_s = 0.0, 0, 0.0
    for _ in range(n_batches):
        xb, yb = sample_batch(val_arr, batch_size, seq_len, rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if arch == "crystal":
                pb, mask, _ = sample_block_vacuum_probes(xb, block_size=raw_model.block_size, fixed_p=0.50)
                lg = raw_model.forward_crystal(xb, pb, steps=raw_model.default_steps)["logits"]
                lg_m, tg_m = lg[mask].float(), xb[mask]
                tot += float(F.cross_entropy(lg_m, tg_m, reduction="sum").item())
                acc_s += float((lg_m.argmax(dim=-1) == tg_m).float().sum().item())
                cnt += int(tg_m.numel())
            else:
                bb = raw_model.backbone if arch == "v32_jepa" else raw_model
                lg = bb(xb, steps=bb.default_steps)["logits"]
                tot += float(F.cross_entropy(lg.reshape(-1, vocab), yb.reshape(-1), reduction="sum").item())
                cnt += int(yb.numel())
    nats = tot / max(1, cnt)
    out = {"nats": nats, "bpb": nats / LN2, "ppl": math.exp(min(20.0, nats))}
    if arch == "crystal":
        out["acc50"] = acc_s / max(1, cnt)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Cloud Multi-GPU DDP Trainer for Potato v3.1 / v3.2 JEPA / Crystal-Potato")
    parser.add_argument("--arch", choices=["v31_byte", "v32_jepa", "crystal", "v31_bpe"], default="v31_byte")
    parser.add_argument("--size", choices=list(MODEL_PRESETS.keys()), default="25m")
    parser.add_argument("--dataset", choices=["fineweb_edu_zh", "fineweb_edu_en", "tinystories", "local"], default="fineweb_edu_zh")
    parser.add_argument("--data-dir", type=str, default="data/cloud")
    parser.add_argument("--train-bin", type=str, default="")
    parser.add_argument("--val-bin", type=str, default="")
    parser.add_argument("--dtype", choices=["uint8", "uint16"], default="uint8")
    parser.add_argument("--vocab-size", type=int, default=16384, help="Used only for --arch v31_bpe")
    parser.add_argument("--shards", type=int, default=64, help="Number of 8.8MB Fineweb-Edu-ZH shards (~14MB text each)")
    parser.add_argument("--target-mb", type=int, default=500, help="MB to stream for fineweb_edu_en / tinystories")
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=32, help="Crystal block size in bytes (32 for EN, 24 for ZH)")
    parser.add_argument("--steps-T", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4, help="Per-GPU micro-batch size")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps per GPU")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint (.pt) to resume full training state")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    rank, world_size, local_rank, device = setup_distributed()
    is_main = (rank == 0)

    # Align seq_len cleanly to block/chunk size
    align = args.block_size if args.arch == "crystal" else 64
    args.seq_len = max(align, (args.seq_len // align) * align)

    out_dir = Path(args.out_dir) if args.out_dir else Path(f"runs/cloud_{args.arch}_{args.size}_{args.dataset}")
    ckpt_dir = out_dir / "checkpoints"
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    tr_bin, va_bin, dt_name = prepare_cloud_dataset(args, rank)
    np_dt = np.uint8 if dt_name == "uint8" else np.uint16
    tr_arr = np.memmap(tr_bin, dtype=np_dt, mode="r")
    va_arr = np.memmap(va_bin, dtype=np_dt, mode="r")

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    raw_model, cfg = build_model(args)
    raw_model = raw_model.to(device)
    vocab = 256 if args.arch != "v31_bpe" else args.vocab_size
    tot_p = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)

    if is_main:
        (out_dir / "config.json").write_text(json.dumps({"args": vars(args), "model_cfg": cfg, "trainable_params": tot_p}, indent=2), encoding="utf-8")
        print(f"{'#'*96}", flush=True)
        print(f"POTATO CLOUD TRAINER | arch={args.arch} | size={args.size} ({tot_p/1e6:.2f}M trainable) | world_size={world_size}", flush=True)
        print(f"  data={tr_bin} ({len(tr_arr)/1e6:.1f}M units) | seq_len={args.seq_len} | global_batch={world_size*args.batch_size*args.grad_accum*args.seq_len:,} units/step", flush=True)
        print(f"{'#'*96}", flush=True)

    if args.compile and hasattr(torch, "compile"):
        raw_model = torch.compile(raw_model)

    model: nn.Module = DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None) if world_size > 1 else raw_model
    train_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(train_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_fn(s: int) -> float:
        if s < args.warmup:
            return (s + 1) / max(1, args.warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - args.warmup) / max(1, args.steps - args.warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    start_step = 0

    if args.resume and Path(args.resume).exists():
        st = torch.load(args.resume, map_location=device, weights_only=False)
        unwrapped = model.module if isinstance(model, DDP) else model
        if "model" in st:
            unwrapped.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            start_step = int(st.get("step", 0))
        else:
            unwrapped.load_state_dict(st)
        if is_main:
            print(f"  [Resumed] {args.resume} at step {start_step}", flush=True)

    rng = np.random.default_rng(args.seed + 1000 * rank + start_step)
    t0 = time.perf_counter()
    run_loss, run_n = 0.0, 0
    log_path = out_dir / "metrics.jsonl"

    for step in range(start_step + 1, args.steps + 1):
        model.train()
        unwrapped = model.module if isinstance(model, DDP) else model
        b_scale = min(1.0, 0.15 + 0.85 * (step / max(1, int(0.15 * args.steps))))
        if args.arch == "v32_jepa":
            unwrapped.backbone.barrier_scale = b_scale
        else:
            unwrapped.barrier_scale = b_scale

        opt.zero_grad(set_to_none=True)
        sloss = 0.0
        for g_i in range(args.grad_accum):
            xb, yb = sample_batch(tr_arr, args.batch_size, args.seq_len, rng, device)
            sync_ctx = model.no_sync() if (isinstance(model, DDP) and g_i < args.grad_accum - 1) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    T = int(rng.integers(max(2, args.steps_T - 1), args.steps_T + 2))
                    if args.arch == "crystal":
                        pb, mask, w_mat = sample_block_vacuum_probes(xb, block_size=args.block_size)
                        out = model(xb, pb, steps=T)
                        ce_tok = F.cross_entropy(out["logits"].reshape(-1, vocab), xb.reshape(-1), reduction="none").view_as(xb)
                        m_f = mask.float()
                        loss = (ce_tok * w_mat * m_f).sum() / (w_mat * m_f).sum().clamp(min=1.0) + 0.001 * out["eq_loss"]
                    elif args.arch == "v32_jepa":
                        out = unwrapped.forward_train(xb, yb, steps=T)
                        loss = out["loss"]
                    else:
                        out = model(xb, steps=T, return_tail_k=2)
                        l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, vocab), yb.reshape(-1))
                        l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, vocab), yb.reshape(-1))
                        loss = 0.25 * l0 + 0.75 * l1 + 0.001 * out["eq_loss"]
                (loss / args.grad_accum).backward()
            sloss += float(loss.item()) / args.grad_accum

        # Manual gradient all-reduce ONLY for v32_jepa under DDP (crystal & v31 use native DDP.forward!)
        if world_size > 1 and args.arch == "v32_jepa":
            for p_t in train_params:
                if p_t.grad is not None:
                    dist.all_reduce(p_t.grad, op=dist.ReduceOp.AVG)

        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()
        if args.arch == "v32_jepa":
            unwrapped.update_ema()

        run_loss += sloss; run_n += 1

        if is_main and (step % args.eval_every == 0 or step == args.steps):
            vr = evaluate(unwrapped, args.arch, va_arr, args.seq_len, vocab, device, batch_size=max(1, args.batch_size), n_batches=16)
            tr_l = run_loss / max(1, run_n); run_loss, run_n = 0.0, 0
            dt = max(1e-3, time.perf_counter() - t0)
            units_done = (step - start_step) * world_size * args.batch_size * args.grad_accum * args.seq_len
            ups = units_done / dt
            metric_str = (
                f"val50_bpb={vr['bpb']:.3f} acc50={vr['acc50']*100:.1f}%"
                if args.arch == "crystal"
                else (f"val_bpb={vr['bpb']:.3f}" if args.arch != "v31_bpe" else f"val_ppl={vr['ppl']:.2f}")
            )
            print(f"  [step {step:6d}/{args.steps}] tr_loss={tr_l:.4f} | {metric_str} | {ups:,.0f} u/s | {dt/3600:.2f}h", flush=True)
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({"step": step, "tr_loss": tr_l, **vr, "units_per_sec": ups, "hours": dt / 3600.0}) + "\n")

            # Live sample preview on byte models!
            if args.arch in ("v31_byte", "v32_jepa", "crystal") and (step % (args.eval_every * 2) == 0 or step == args.steps):
                is_zh = "zh" in args.dataset
                pr = "人工智能是一门研究" if is_zh else "Once upon a time, there was a little girl named Lily. "
                if args.arch == "crystal":
                    txt, _ = crystallize_with_physics_trace(unwrapped, pr, n_blocks=2, nuc_steps_per_block=10, utf8_coherent=is_zh, seed=42)
                    print(f"    [Crystal Sample] {txt[:160]}", flush=True)
                else:
                    bb = unwrapped.backbone if args.arch == "v32_jepa" else unwrapped
                    gen = generate_zh_byte_text(bb, list(pr.encode("utf-8")), device, max_new_bytes=180, stop_bytes=(BYTE_EOS,), seed=42)
                    print(f"    [Byte Sample] {(pr + gen)[:160]}", flush=True)

        if is_main and (step % args.save_every == 0 or step == args.steps):
            torch.save({"step": step, "model": unwrapped.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()}, ckpt_dir / "latest.pt")
            if step == args.steps:
                weights = unwrapped.backbone.state_dict() if args.arch == "v32_jepa" else unwrapped.state_dict()
                torch.save(weights, ckpt_dir / f"{args.arch}_{args.size}_final.pt")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
