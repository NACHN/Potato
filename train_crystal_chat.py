"""Crystal-Potato v2.0 (65M Bilingual 60% ZH / 40% EN) — Complete Excitation-Field-Crystallization Chat LLM Trainer.

Supports:
  --stage bench     : Benchmark exact L4/GPU VRAM & throughput (B/s) across batch sizes at seq_len=768
  --stage prep      : Download & clean 60% ZH / 40% EN pretrain bytes + bilingual multi-turn Chat SFT JSONLs
  --stage pretrain  : Zero-extra-forward Field-JEPA + Vacuum-Probe Boltzmann Crystallization pretraining
  --stage sft       : Phase-shifted bilingual Chat SFT (clean user turn, vacuum-probe assistant turn + BYTE_END)
  --stage all       : Automatically runs prep (if missing) -> pretrain -> sft with atomic Drive checkpointing
  --stage chat      : Interactive / scripted bilingual crystallization chat test
  --smoke-test      : Fast 2-step synthetic local verification (1 pretrain + 1 SFT + 1 chat reply)

Pure Particle-Field Architecture (ZERO tokenizer, ZERO extra decoder weights at inference!):
  - 65M CrystalPotatoLM (n_real=256, d_inv=512, h_state=1024, d_psi=128, n_psi_heads=8,
    n_heads=16, n_field_heads=12, field_dim=64, block_size=24, ctx_window=64, mlp_x_dim=14336,
    default_steps=4, stiefel_every=2, grad_checkpoint=True)
  - Control bytes inside 0..255: BYTE_EOS=0, BYTE_USR=1, BYTE_AST=2, BYTE_END=3, VAC_ID=256.
  - CrystalJEPAHead: lightweight training-only EMA target projector on clean slow field Psi_c
    predicting future vacua at block horizons Delta in (block_size, 2*block_size, 3*block_size).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_tf import RMSNorm
from potato_crystal import BYTE_AST, BYTE_END, BYTE_EOS, BYTE_USR, CrystalPotatoLM, VAC_ID
from train_zh_byte_24m_overnight import clean_edu_zh_text


LN2 = math.log(2.0)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

CRYSTAL_65M_CFG = dict(
    n_real_particles=256,
    d_inv=512,
    h_state=1024,
    d_psi=128,
    n_psi_heads=8,
    n_heads=16,
    n_field_heads=12,
    field_dim=64,
    block_size=24,
    ctx_window=64,
    mlp_x_dim=14336,
    default_steps=4,
    stiefel_every=2,
    grad_checkpoint=True,
)


def atomic_torch_save(obj: dict, path: Path) -> None:
    """Atomic write-to-.tmp then os.replace so Google Drive checkpoints never corrupt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class CrystalJEPAHead(nn.Module):
    """Training-only zero-extra-forward Field-JEPA head operating on clean (x_c, psi_c).

    Completely discarded at inference: predicts EMA-projected future clean slow-field vacua
    at block horizons Delta in (B, 2B, 3B) bytes via normalized cosine divergence.
    """

    def __init__(
        self,
        h_state: int,
        d_psi: int,
        horizons: Tuple[int, ...],
        ema_decay: float = 0.996,
    ) -> None:
        super().__init__()
        self.horizons = horizons
        self.ema_decay = ema_decay

        self.target_proj = nn.Sequential(
            nn.Linear(d_psi, d_psi, bias=False),
            RMSNorm(d_psi),
        )
        self.ema_target_proj = copy.deepcopy(self.target_proj)
        for p in self.ema_target_proj.parameters():
            p.requires_grad_(False)

        self.predictors = nn.ModuleList([
            nn.Sequential(
                RMSNorm(h_state + d_psi),
                nn.Linear(h_state + d_psi, d_psi * 2, bias=False),
                nn.SiLU(),
                nn.Linear(d_psi * 2, d_psi, bias=False),
                RMSNorm(d_psi),
            )
            for _ in horizons
        ])

    @torch.no_grad()
    def update_ema(self) -> None:
        d = self.ema_decay
        for p_ema, p_cur in zip(self.ema_target_proj.parameters(), self.target_proj.parameters()):
            p_ema.data.mul_(d).add_(p_cur.data, alpha=1.0 - d)

    def forward(self, x_c: torch.Tensor, psi_c: torch.Tensor) -> torch.Tensor:
        """Compute multi-horizon normalized cosine Field-JEPA loss on clean [B, L, *] states."""
        L = psi_c.shape[1]
        joint = torch.cat([x_c, psi_c], dim=-1)
        # Keep target_proj gradients flowing slightly only through online anchor? No:
        # EMA target is stop-grad; online predictor maps joint -> target space.
        with torch.no_grad():
            tgt_all = F.normalize(self.ema_target_proj(psi_c).float(), dim=-1)
        # Lightly anchor online target_proj to current psi_c so EMA evolves smoothly
        anchor = F.normalize(self.target_proj(psi_c).float(), dim=-1)
        tgt_ref = F.normalize(psi_c.detach().float(), dim=-1)
        loss_anchor = (1.0 - (anchor * tgt_ref).sum(dim=-1)).mean()

        losses = []
        for delta, pred in zip(self.horizons, self.predictors):
            if L <= delta:
                continue
            p_vec = F.normalize(pred(joint[:, :-delta]).float(), dim=-1)
            t_vec = tgt_all[:, delta:]
            losses.append((1.0 - (p_vec * t_vec).sum(dim=-1)).mean())
        if not losses:
            return loss_anchor * 0.0
        return sum(losses) / len(losses) + 0.05 * loss_anchor


def sample_pretrain_probes(
    clean_tokens: torch.Tensor,
    block_size: int = 24,
    full_vac_prob: float = 0.20,
    fixed_p: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Corrupt each block independently with VAC_ID=256 (20% full-vacuum for crisp step-0 nucleation)."""
    B, L = clean_tokens.shape
    C = block_size
    N_blk = L // C
    dev = clean_tokens.device

    if fixed_p is not None:
        p_blk = torch.full((B, N_blk, 1), float(fixed_p), device=dev)
    else:
        p_blk = torch.empty((B, N_blk, 1), device=dev).uniform_(0.08, 1.0)
        full_vac = torch.rand((B, N_blk, 1), device=dev) < full_vac_prob
        p_blk = torch.where(full_vac, torch.ones_like(p_blk), p_blk)

    u = torch.rand((B, N_blk, C), device=dev)
    mask = u < p_blk
    none_masked = ~mask.any(dim=-1, keepdim=True)
    if none_masked.any():
        rand_pos = torch.randint(0, C, (B, N_blk, 1), device=dev)
        one_hot = torch.zeros_like(mask).scatter_(-1, rand_pos, True)
        mask = mask | (none_masked & one_hot)

    mask_flat = mask.view(B, L)
    probe_tokens = torch.where(mask_flat, torch.full_like(clean_tokens, VAC_ID), clean_tokens)
    w_blk = (1.0 / p_blk.clamp(min=0.25)).expand(B, N_blk, C).reshape(B, L)
    return probe_tokens, mask_flat, w_blk


def sample_sft_probes(
    clean_tokens: torch.Tensor,
    asst_mask: torch.Tensor,
    block_size: int = 24,
    full_vac_prob: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inject VAC_ID=256 STRICTLY on assistant reply bytes (user turns remain 100% clean!)."""
    B, L = clean_tokens.shape
    C = block_size
    N_blk = L // C
    dev = clean_tokens.device

    p_blk = torch.empty((B, N_blk, 1), device=dev).uniform_(0.10, 1.0)
    full_vac = torch.rand((B, N_blk, 1), device=dev) < full_vac_prob
    p_blk = torch.where(full_vac, torch.ones_like(p_blk), p_blk)
    p_flat = p_blk.expand(B, N_blk, C).reshape(B, L)

    u = torch.rand((B, L), device=dev)
    mask = (u < p_flat) & asst_mask

    # Ensure every row with assistant bytes has at least 1 masked assistant byte
    for b in range(B):
        if asst_mask[b].any() and not mask[b].any():
            idxs = torch.nonzero(asst_mask[b], as_tuple=False).squeeze(-1)
            pick = idxs[torch.randint(0, len(idxs), (1,), device=dev)]
            mask[b, pick] = True

    probe_tokens = torch.where(mask, torch.full_like(clean_tokens, VAC_ID), clean_tokens)
    w_flat = 1.0 / p_flat.clamp(min=0.25)
    return probe_tokens, mask, w_flat


def sample_bilingual_batch(
    zh_arr: np.memmap,
    en_arr: np.memmap,
    bs: int,
    seq_len: int,
    zh_ratio: float,
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    n_zh = int(round(bs * zh_ratio))
    n_zh = max(0, min(bs, n_zh))
    n_en = bs - n_zh
    rows = []
    if n_zh > 0:
        iz = rng.integers(0, len(zh_arr) - seq_len - 1, size=n_zh)
        for i in iz:
            rows.append(zh_arr[i : i + seq_len].astype(np.int64))
    if n_en > 0:
        ie = rng.integers(0, len(en_arr) - seq_len - 1, size=n_en)
        for i in ie:
            rows.append(en_arr[i : i + seq_len].astype(np.int64))
    arr = np.stack(rows, axis=0)
    return torch.from_numpy(arr).to(device, non_blocking=True)


def encode_conversation_with_mask(
    turns: List[Tuple[str, str]],
    seq_len: int,
    block_size: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack pure-byte chat turns with random phase shift 0..block_size-1 for block-offset invariance."""
    phase = int(rng.integers(0, block_size))
    toks: List[int] = [BYTE_EOS] * phase
    mask: List[bool] = [False] * phase

    for u_txt, a_txt in turns:
        u_b = list(u_txt.strip().encode("utf-8"))
        a_b = list(a_txt.strip().encode("utf-8"))
        if not u_b or not a_b:
            continue
        seg_toks = [BYTE_USR] + u_b + [BYTE_AST] + a_b + [BYTE_END]
        seg_mask = [False] * (1 + len(u_b) + 1) + [True] * (len(a_b) + 1)
        if len(toks) + len(seg_toks) > seq_len:
            if len(toks) == phase:
                # Truncate single long turn cleanly while preserving assistant end
                keep = max(1, seq_len - phase)
                toks.extend(seg_toks[:keep])
                mask.extend(seg_mask[:keep])
            break
        toks.extend(seg_toks)
        mask.extend(seg_mask)

    if len(toks) < seq_len:
        pad_n = seq_len - len(toks)
        toks.extend([BYTE_EOS] * pad_n)
        mask.extend([False] * pad_n)
    else:
        toks = toks[:seq_len]
        mask = mask[:seq_len]

    return np.array(toks, dtype=np.int64), np.array(mask, dtype=np.bool_)


def sample_sft_batch(
    zh_chats: List[List[Tuple[str, str]]],
    en_chats: List[List[Tuple[str, str]]],
    bs: int,
    seq_len: int,
    block_size: int,
    zh_ratio: float,
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n_zh = int(round(bs * zh_ratio))
    n_zh = max(0, min(bs, n_zh))
    n_en = bs - n_zh
    tok_rows, mask_rows = [], []

    for pool, cnt in ((zh_chats, n_zh), (en_chats, n_en)):
        for _ in range(cnt):
            # Pack multiple short chats into one seq_len window to maximize compute density!
            turns: List[Tuple[str, str]] = []
            approx_len = 0
            for _try in range(4):
                ex = pool[int(rng.integers(0, len(pool)))]
                est = sum(len(u.encode("utf-8")) + len(a.encode("utf-8")) + 3 for u, a in ex)
                if turns and approx_len + est > seq_len - block_size:
                    break
                turns.extend(ex)
                approx_len += est
                if approx_len >= seq_len * 0.72:
                    break
            t_arr, m_arr = encode_conversation_with_mask(turns, seq_len, block_size, rng)
            tok_rows.append(t_arr)
            mask_rows.append(m_arr)

    clean_t = torch.from_numpy(np.stack(tok_rows, axis=0)).to(device, non_blocking=True)
    asst_m = torch.from_numpy(np.stack(mask_rows, axis=0)).to(device, non_blocking=True)
    return clean_t, asst_m


def prepare_bilingual_data(data_dir: Path, zh_shards: int = 45, en_mb: int = 400) -> Dict[str, object]:
    """Download & build ~600MB ZH + ~400MB EN clean bytes and ~100k ZH + ~65k EN Chat SFT JSONLs."""
    data_dir.mkdir(parents=True, exist_ok=True)
    meta_path = data_dir / "meta.json"
    tr_zh = data_dir / "train_zh.bin"
    va_zh = data_dir / "val_zh.bin"
    tr_en = data_dir / "train_en.bin"
    va_en = data_dir / "val_en.bin"
    sft_zh_tr = data_dir / "sft_zh_train.jsonl"
    sft_zh_va = data_dir / "sft_zh_val.jsonl"
    sft_en_tr = data_dir / "sft_en_train.jsonl"
    sft_en_va = data_dir / "sft_en_val.jsonl"

    if all(p.exists() for p in (meta_path, tr_zh, va_zh, tr_en, va_en, sft_zh_tr, sft_zh_va, sft_en_tr, sft_en_va)):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(
            f"[Data Cached] ZH={meta['zh_train_bytes']/1e6:.1f}MB | EN={meta['en_train_bytes']/1e6:.1f}MB "
            f"| SFT_ZH={meta['sft_zh_train']:,} | SFT_EN={meta['sft_en_train']:,}",
            flush=True,
        )
        return meta

    import pyarrow.parquet as pq
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    print(f"\n{'#'*92}", flush=True)
    print(f"PREPARING BILINGUAL 60% ZH / 40% EN CORPUS -> {data_dir}", flush=True)
    print(f"{'#'*92}", flush=True)

    # 1. Chinese Pretrain: Fineweb-Edu-Chinese-V2.1 (4_5)
    if not (tr_zh.exists() and va_zh.exists()):
        zh_chunks: List[bytes] = []
        zh_b = 0
        for idx in range(zh_shards):
            p = hf_hub_download("opencsg/Fineweb-Edu-Chinese-V2.1", f"4_5/{idx:06d}.parquet", repo_type="dataset")
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
                for raw_t in batch.column("text").to_pylist():
                    if not raw_t or len(raw_t) < 200:
                        continue
                    txt = clean_edu_zh_text(raw_t)
                    cjk_n = len(CJK_RE.findall(txt))
                    if cjk_n < 120 or (cjk_n / max(1, len(txt))) < 0.55:
                        continue
                    enc = txt.encode("utf-8") + b"\x00"
                    zh_chunks.append(enc)
                    zh_b += len(enc)
            if (idx + 1) % 10 == 0 or idx == zh_shards - 1:
                print(f"  [ZH Pretrain] shard {idx+1:2d}/{zh_shards} | {zh_b/1e6:.1f} MB | {time.perf_counter()-t0:.1f}s", flush=True)
        np.frombuffer(b"".join(zh_chunks), dtype=np.uint8).tofile(tr_zh)
        del zh_chunks

        p_va = hf_hub_download("opencsg/Fineweb-Edu-Chinese-V2.1", f"4_5/{zh_shards:06d}.parquet", repo_type="dataset")
        pf_va = pq.ParquetFile(p_va)
        va_chunks: List[bytes] = []
        va_b = 0
        for batch in pf_va.iter_batches(batch_size=2048, columns=["text"]):
            for raw_t in batch.column("text").to_pylist():
                if not raw_t or len(raw_t) < 200:
                    continue
                txt = clean_edu_zh_text(raw_t)
                cjk_n = len(CJK_RE.findall(txt))
                if cjk_n < 120 or (cjk_n / max(1, len(txt))) < 0.55:
                    continue
                enc = txt.encode("utf-8") + b"\x00"
                va_chunks.append(enc)
                va_b += len(enc)
                if va_b >= 10_000_000:
                    break
            if va_b >= 10_000_000:
                break
        np.frombuffer(b"".join(va_chunks), dtype=np.uint8).tofile(va_zh)
        print(f"  [ZH Ready] train={tr_zh.stat().st_size/1e6:.1f} MB | val={va_zh.stat().st_size/1e6:.1f} MB", flush=True)

    # 2. English Pretrain: FineWeb-Edu (sample-10BT)
    if not (tr_en.exists() and va_en.exists()):
        print(f"  [EN Pretrain] Streaming {en_mb} MB + 10 MB val from HuggingFaceFW/fineweb-edu...", flush=True)
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        va_target, tr_target = 10_000_000, int(en_mb * 1_000_000)
        va_chunks, tr_chunks = [], []
        va_b, tr_b = 0, 0
        next_log = 50_000_000
        for ex in ds:
            txt = str(ex.get("text", "")).strip()
            if len(txt) < 150:
                continue
            enc = txt.encode("utf-8") + b"\x00"
            if va_b < va_target:
                va_chunks.append(enc)
                va_b += len(enc)
            elif tr_b < tr_target:
                tr_chunks.append(enc)
                tr_b += len(enc)
                if tr_b >= next_log:
                    print(f"    EN streamed {tr_b/1e6:.1f}/{en_mb} MB | {time.perf_counter()-t0:.1f}s", flush=True)
                    next_log += 50_000_000
            else:
                break
        np.frombuffer(b"".join(va_chunks), dtype=np.uint8).tofile(va_en)
        np.frombuffer(b"".join(tr_chunks), dtype=np.uint8).tofile(tr_en)
        del va_chunks, tr_chunks
        print(f"  [EN Ready] train={tr_en.stat().st_size/1e6:.1f} MB | val={va_en.stat().st_size/1e6:.1f} MB", flush=True)

    # 3. Chinese Chat SFT: BelleGroup/train_0.5M_CN
    if not (sft_zh_tr.exists() and sft_zh_va.exists()):
        print("  [ZH SFT] Downloading BelleGroup/train_0.5M_CN...", flush=True)
        belle_p = hf_hub_download("BelleGroup/train_0.5M_CN", "Belle_open_source_0.5M.json", repo_type="dataset")
        zh_items: List[List[Tuple[str, str]]] = []
        with open(belle_p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                inst = str(obj.get("instruction", "")).strip()
                inp = str(obj.get("input", "")).strip()
                out = str(obj.get("output", "")).strip()
                user = (inst + ("\n" + inp if inp else "")).strip()
                tot_b = len(user.encode("utf-8")) + len(out.encode("utf-8"))
                if 12 <= tot_b <= 720 and len(out.encode("utf-8")) >= 6 and len(CJK_RE.findall(out)) >= 2:
                    zh_items.append([(user, out)])
                if len(zh_items) >= 102_000:
                    break
        rng = np.random.default_rng(42)
        order = rng.permutation(len(zh_items))
        zh_va = [zh_items[i] for i in order[:2000]]
        zh_tr = [zh_items[i] for i in order[2000:]]
        with open(sft_zh_tr, "w", encoding="utf-8") as f:
            for item in zh_tr:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        with open(sft_zh_va, "w", encoding="utf-8") as f:
            for item in zh_va:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"  [ZH SFT Ready] train={len(zh_tr):,} | val={len(zh_va):,}", flush=True)

    # 4. English Chat SFT: yahma/alpaca-cleaned + optional HuggingFaceH4/ultrachat_200k multi-turn stream
    if not (sft_en_tr.exists() and sft_en_va.exists()):
        print("  [EN SFT] Loading yahma/alpaca-cleaned...", flush=True)
        en_items: List[List[Tuple[str, str]]] = []
        ds_alp = load_dataset("yahma/alpaca-cleaned", split="train")
        for obj in ds_alp:
            inst = str(obj.get("instruction", "")).strip()
            inp = str(obj.get("input", "")).strip()
            out = str(obj.get("output", "")).strip()
            user = (inst + ("\n" + inp if inp else "")).strip()
            tot_b = len(user.encode("utf-8")) + len(out.encode("utf-8"))
            if 12 <= tot_b <= 720 and len(out.encode("utf-8")) >= 6:
                en_items.append([(user, out)])

        try:
            print("  [EN SFT] Streaming up to 20k clean multi-turn chats from HuggingFaceH4/ultrachat_200k...", flush=True)
            ds_uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
            uc_added = 0
            for ex in ds_uc:
                msgs = ex.get("messages") or []
                turns: List[Tuple[str, str]] = []
                tot_b = 0
                i = 0
                while i + 1 < len(msgs):
                    if msgs[i].get("role") == "user" and msgs[i + 1].get("role") == "assistant":
                        u = str(msgs[i].get("content", "")).strip()
                        a = str(msgs[i + 1].get("content", "")).strip()
                        sb = len(u.encode("utf-8")) + len(a.encode("utf-8")) + 3
                        if u and a and tot_b + sb <= 720:
                            turns.append((u, a))
                            tot_b += sb
                        else:
                            break
                    i += 2
                if turns and 20 <= tot_b <= 720:
                    en_items.append(turns)
                    uc_added += 1
                    if uc_added >= 20_000:
                        break
            print(f"    Added {uc_added:,} UltraChat multi-turn conversations", flush=True)
        except Exception as e:
            print(f"    [WARN] UltraChat streaming skipped ({e}); continuing with Alpaca-cleaned only.", flush=True)

        rng = np.random.default_rng(43)
        order = rng.permutation(len(en_items))
        en_va = [en_items[i] for i in order[:1500]]
        en_tr = [en_items[i] for i in order[1500:]]
        with open(sft_en_tr, "w", encoding="utf-8") as f:
            for item in en_tr:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        with open(sft_en_va, "w", encoding="utf-8") as f:
            for item in en_va:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"  [EN SFT Ready] train={len(en_tr):,} | val={len(en_va):,}", flush=True)

    meta = {
        "zh_train_bytes": int(tr_zh.stat().st_size),
        "zh_val_bytes": int(va_zh.stat().st_size),
        "en_train_bytes": int(tr_en.stat().st_size),
        "en_val_bytes": int(va_en.stat().st_size),
        "sft_zh_train": sum(1 for _ in open(sft_zh_tr, "r", encoding="utf-8")),
        "sft_zh_val": sum(1 for _ in open(sft_zh_va, "r", encoding="utf-8")),
        "sft_en_train": sum(1 for _ in open(sft_en_tr, "r", encoding="utf-8")),
        "sft_en_val": sum(1 for _ in open(sft_en_va, "r", encoding="utf-8")),
        "prep_seconds": round(time.perf_counter() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[ALL DATA READY] {meta}", flush=True)
    return meta


def load_sft_jsonl(path: Path) -> List[List[Tuple[str, str]]]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw = json.loads(line)
                items.append([(str(u), str(a)) for u, a in raw])
    return items


@torch.no_grad()
def eval_crystal_val(
    model: CrystalPotatoLM,
    arr: np.memmap,
    seq_len: int,
    device: torch.device,
    batch_size: int = 8,
    n_batches: int = 12,
    fixed_p: float = 0.50,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(2026)
    torch.manual_seed(2026)
    tot, acc, cnt = 0.0, 0.0, 0
    for _ in range(n_batches):
        idx = rng.integers(0, len(arr) - seq_len - 1, size=batch_size)
        xb = torch.from_numpy(np.stack([arr[i : i + seq_len] for i in idx]).astype(np.int64)).to(device)
        pb, mask, _ = sample_pretrain_probes(xb, block_size=model.block_size, fixed_p=fixed_p)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lg = model.forward_crystal(xb, pb, steps=model.default_steps)["logits"]
        lg_m, tg_m = lg[mask].float(), xb[mask]
        tot += float(F.cross_entropy(lg_m, tg_m, reduction="sum").item())
        acc += float((lg_m.argmax(dim=-1) == tg_m).float().sum().item())
        cnt += int(tg_m.numel())
    nats = tot / max(1, cnt)
    return {"bpb50": nats / LN2, "acc50": acc / max(1, cnt)}


@torch.no_grad()
def eval_sft_val(
    model: CrystalPotatoLM,
    zh_va: List[List[Tuple[str, str]]],
    en_va: List[List[Tuple[str, str]]],
    seq_len: int,
    device: torch.device,
    batch_size: int = 8,
    n_batches: int = 10,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(2027)
    torch.manual_seed(2027)
    tot, acc, cnt = 0.0, 0.0, 0
    for _ in range(n_batches):
        xb, asst_m = sample_sft_batch(zh_va, en_va, batch_size, seq_len, model.block_size, 0.60, rng, device)
        pb, mask, _ = sample_sft_probes(xb, asst_m, block_size=model.block_size, full_vac_prob=0.25)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lg = model.forward_crystal(xb, pb, steps=model.default_steps)["logits"]
        lg_m, tg_m = lg[mask].float(), xb[mask]
        tot += float(F.cross_entropy(lg_m, tg_m, reduction="sum").item())
        acc += float((lg_m.argmax(dim=-1) == tg_m).float().sum().item())
        cnt += int(tg_m.numel())
    nats = tot / max(1, cnt)
    return {"sft_bpb": nats / LN2, "sft_acc": acc / max(1, cnt)}


def preview_bilingual_samples(model: CrystalPotatoLM, mode: str = "pretrain", show_chat: bool = False) -> None:
    if mode == "sft":
        zh_hist = [BYTE_USR] + list("你好，请简单介绍一下你自己。".encode("utf-8")) + [BYTE_AST]
        en_hist = [BYTE_USR] + list("Hello! Who are you?".encode("utf-8")) + [BYTE_AST]
        zh_out, _ = model.crystallize_chat_reply(zh_hist, max_blocks=4, nuc_steps_per_block=12, utf8_coherent=True, seed=42)
        en_out, _ = model.crystallize_chat_reply(en_hist, max_blocks=4, nuc_steps_per_block=12, utf8_coherent=False, seed=42)
        print(f"    [ZH Chat] {zh_out[:140]}", flush=True)
        print(f"    [EN Chat] {en_out[:140]}", flush=True)
    else:
        zh_p = list("人工智能是一门研究".encode("utf-8"))
        en_p = list("Artificial intelligence is a field of ".encode("utf-8"))
        zh_out, _ = model.crystallize_generate(zh_p, n_blocks=3, nuc_steps_per_block=12, seed=42)
        en_out, _ = model.crystallize_generate(en_p, n_blocks=3, nuc_steps_per_block=12, seed=42)
        print(f"    [ZH Crystal] {zh_out[:140]}", flush=True)
        print(f"    [EN Crystal] {en_out[:140]}", flush=True)
        if show_chat:
            zh_hist = [BYTE_USR] + list("你好，请简单介绍一下你自己。".encode("utf-8")) + [BYTE_AST]
            en_hist = [BYTE_USR] + list("Hello! Who are you?".encode("utf-8")) + [BYTE_AST]
            zh_c, _ = model.crystallize_chat_reply(zh_hist, max_blocks=4, nuc_steps_per_block=12, rep_penalty=1.12, utf8_coherent=True, seed=42)
            en_c, _ = model.crystallize_chat_reply(en_hist, max_blocks=4, nuc_steps_per_block=12, rep_penalty=1.12, utf8_coherent=False, seed=42)
            print(f"    [ZH Chat]    {zh_c[:140]}", flush=True)
            print(f"    [EN Chat]    {en_c[:140]}", flush=True)


def _unwrap_model(model: nn.Module) -> CrystalPotatoLM:
    return model._orig_mod if hasattr(model, "_orig_mod") else model  # type: ignore[return-value]


def run_benchmark(args: argparse.Namespace) -> None:
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CRYSTAL_65M_CFG.copy()
    cfg["grad_checkpoint"] = (not args.no_grad_checkpoint)
    print(
        f"[Benchmark] 65M Crystal-Potato v2.0 | device={device} | seq_len={args.seq_len} "
        f"| grad_checkpoint={cfg['grad_checkpoint']}",
        flush=True,
    )
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)", flush=True)

    C = cfg["block_size"]
    seq_len = max(C, (args.seq_len // C) * C)
    model = CrystalPotatoLM(**cfg).to(device).train()
    jepa = CrystalJEPAHead(cfg["h_state"], cfg["d_psi"], horizons=(C, 2 * C, 3 * C)).to(device).train()
    tot_p, ne_p = model.count_parameters()
    jepa_p = sum(p.numel() for p in jepa.parameters() if p.requires_grad)
    print(f"  Crystal params={tot_p/1e6:.2f}M (non-emb={ne_p/1e6:.2f}M) | JEPA train-only={jepa_p/1e6:.2f}M", flush=True)

    bs_list = (4, 6, 8, 12) if not cfg["grad_checkpoint"] else (8, 12, 16)
    best_bs, best_bps = None, 0.0
    for bs in bs_list:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            opt = torch.optim.AdamW(list(model.parameters()) + [p for p in jepa.parameters() if p.requires_grad], lr=4e-4)
            xb = torch.randint(0, 256, (bs, seq_len), device=device)
            pb, mask, w_mat = sample_pretrain_probes(xb, block_size=C)

            # Warmup
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model.forward_crystal(xb, pb, steps=4, return_clean_psi=True)
                    ce = F.cross_entropy(out["logits"].reshape(-1, 256), xb.reshape(-1), reduction="none").view_as(xb)
                    loss = (ce * w_mat * mask.float()).sum() / (w_mat * mask.float()).sum().clamp(min=1.0)
                    loss = loss + 0.20 * jepa(out["x_c"], out["psi_c"]) + 0.001 * out["eq_loss"]
                loss.backward()
                opt.step()

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_it = 5
            for _ in range(n_it):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model.forward_crystal(xb, pb, steps=4, return_clean_psi=True)
                    ce = F.cross_entropy(out["logits"].reshape(-1, 256), xb.reshape(-1), reduction="none").view_as(xb)
                    loss = (ce * w_mat * mask.float()).sum() / (w_mat * mask.float()).sum().clamp(min=1.0)
                    loss = loss + 0.20 * jepa(out["x_c"], out["psi_c"]) + 0.001 * out["eq_loss"]
                loss.backward()
                opt.step()
                jepa.update_ema()
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / n_it
            bps = (bs * seq_len) / dt
            vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"  [eager]   bs={bs:2d} (B*L={bs*seq_len:6,d} B/step) | {bps:9,.0f} B/s | {dt*1000:6.1f} ms/it | peak_VRAM={vram:.2f} GB", flush=True)
            if bps > best_bps:
                best_bps = bps
                best_bs = bs
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"  [eager]   bs={bs:2d} | OOM", flush=True)
                torch.cuda.empty_cache()
            else:
                raise

    # Optionally test torch.compile at best fitting eager batch size
    if best_bs is not None and hasattr(torch, "compile"):
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            print(f"  Testing torch.compile at bs={best_bs} (warmup may take ~30-60s)...", flush=True)
            c_model = torch.compile(model)
            opt = torch.optim.AdamW(list(model.parameters()) + [p for p in jepa.parameters() if p.requires_grad], lr=4e-4)
            xb = torch.randint(0, 256, (best_bs, seq_len), device=device)
            pb, mask, w_mat = sample_pretrain_probes(xb, block_size=C)
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = c_model(xb, pb, steps=4, return_clean_psi=True)
                    ce = F.cross_entropy(out["logits"].reshape(-1, 256), xb.reshape(-1), reduction="none").view_as(xb)
                    loss = (ce * w_mat * mask.float()).sum() / (w_mat * mask.float()).sum().clamp(min=1.0)
                    loss = loss + 0.20 * jepa(out["x_c"], out["psi_c"]) + 0.001 * out["eq_loss"]
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_it = 5
            for _ in range(n_it):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = c_model(xb, pb, steps=4, return_clean_psi=True)
                    ce = F.cross_entropy(out["logits"].reshape(-1, 256), xb.reshape(-1), reduction="none").view_as(xb)
                    loss = (ce * w_mat * mask.float()).sum() / (w_mat * mask.float()).sum().clamp(min=1.0)
                    loss = loss + 0.20 * jepa(out["x_c"], out["psi_c"]) + 0.001 * out["eq_loss"]
                loss.backward()
                opt.step()
                jepa.update_ema()
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / n_it
            bps = (best_bs * seq_len) / dt
            vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"  [compile] bs={best_bs:2d} (B*L={best_bs*seq_len:6,d} B/step) | {bps:9,.0f} B/s | {dt*1000:6.1f} ms/it | peak_VRAM={vram:.2f} GB", flush=True)
        except Exception as e:
            print(f"  [compile] skipped/failed ({type(e).__name__}: {e})", flush=True)


def make_lr_fn(schedule: str, warmup: int, total_steps: int, decay_steps: int = 2000):
    """Build cosine or WSD (Warmup-Stable-Decay) LR multiplier function."""
    decay_start = max(warmup, total_steps - decay_steps)

    def lr_fn(s: int) -> float:
        if s < warmup:
            return (s + 1) / max(1, warmup)
        if schedule == "wsd":
            if s < decay_start:
                return 1.0
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - decay_start) / max(1, total_steps - decay_start)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))

    return lr_fn


def run_pretrain(args: argparse.Namespace) -> Path:
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CRYSTAL_65M_CFG.copy()
    cfg["grad_checkpoint"] = (not args.no_grad_checkpoint)
    C = cfg["block_size"]
    seq_len = max(C, (args.seq_len // C) * C)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    zh_tr = np.memmap(data_dir / "train_zh.bin", dtype=np.uint8, mode="r")
    zh_va = np.memmap(data_dir / "val_zh.bin", dtype=np.uint8, mode="r")
    en_tr = np.memmap(data_dir / "train_en.bin", dtype=np.uint8, mode="r")
    en_va = np.memmap(data_dir / "val_en.bin", dtype=np.uint8, mode="r")

    chat_zh_tr: List[List[Tuple[str, str]]] = []
    chat_en_tr: List[List[Tuple[str, str]]] = []
    if args.chat_mix > 0 and (data_dir / "sft_zh_train.jsonl").exists() and (data_dir / "sft_en_train.jsonl").exists():
        chat_zh_tr = load_sft_jsonl(data_dir / "sft_zh_train.jsonl")
        chat_en_tr = load_sft_jsonl(data_dir / "sft_en_train.jsonl")
        print(f"  [Chat Mid-Mix Enabled] ratio={args.chat_mix:.0%} | ZH={len(chat_zh_tr):,} | EN={len(chat_en_tr):,}", flush=True)

    torch.manual_seed(args.seed)
    model: nn.Module = CrystalPotatoLM(**cfg).to(device)
    jepa = CrystalJEPAHead(cfg["h_state"], cfg["d_psi"], horizons=(C, 2 * C, 3 * C), ema_decay=0.996).to(device)
    params = list(model.parameters()) + [p for p in jepa.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    lr_fn = make_lr_fn(args.lr_schedule, args.warmup, args.pretrain_steps, args.decay_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    start_step = 0
    latest_ckpt = out_dir / "latest_pretrain.pt"
    final_ckpt = out_dir / "crystal_65m_pretrain_final.pt"

    if args.auto_resume and latest_ckpt.exists():
        st = torch.load(latest_ckpt, map_location=device, weights_only=False)
        _unwrap_model(model).load_state_dict(st["model"])
        if "jepa" in st:
            jepa.load_state_dict(st["jepa"])
        opt.load_state_dict(st["opt"])
        start_step = int(st["step"])
        if args.lr_schedule == "wsd":
            # Reset LR cleanly to WSD schedule (do NOT inherit old cosine decay state!)
            for pg in opt.param_groups:
                pg["initial_lr"] = args.lr
                pg["lr"] = args.lr * lr_fn(start_step)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn, last_epoch=start_step)
        else:
            sched.load_state_dict(st["sched"])
        print(
            f"[Pretrain Auto-Resume] {latest_ckpt} at step {start_step}/{args.pretrain_steps} "
            f"| sched={args.lr_schedule} | resumed_lr={sched.get_last_lr()[0]:.2e}",
            flush=True,
        )
        if start_step >= args.pretrain_steps:
            if not final_ckpt.exists():
                atomic_torch_save({"model": _unwrap_model(model).state_dict(), "cfg": cfg}, final_ckpt)
            return final_ckpt

    if args.compile and hasattr(torch, "compile"):
        print("  [torch.compile] Compiling CrystalPotatoLM for pretrain...", flush=True)
        model = torch.compile(model)

    raw_model = _unwrap_model(model)
    tot_p, _ = raw_model.count_parameters()
    (out_dir / "config.json").write_text(json.dumps({"model_cfg": cfg, "args": vars(args), "params": tot_p}, indent=2), encoding="utf-8")
    print(f"\n{'='*92}", flush=True)
    print(
        f"STAGE PRETRAIN | Crystal-Potato v2.0 ({tot_p/1e6:.2f}M) + Field-JEPA | 60% ZH / 40% EN "
        f"| sched={args.lr_schedule} lr={args.lr:.2e} T_cfg={args.train_steps_T or 'rand3..5'} chat_mix={args.chat_mix:.0%}",
        flush=True,
    )
    print(f"  steps={start_step}->{args.pretrain_steps} | bs={args.batch_size} ga={args.grad_accum} L={seq_len} ({args.batch_size*args.grad_accum*seq_len:,} B/step)", flush=True)
    print(f"{'='*92}", flush=True)

    rng = np.random.default_rng(args.seed + start_step)
    t0 = time.perf_counter()
    sum_ce, sum_jepa, sum_n = 0.0, 0.0, 0
    metrics_path = out_dir / "metrics_pretrain.jsonl"
    use_chat_mix = bool(chat_zh_tr and chat_en_tr and args.chat_mix > 0)

    for step in range(start_step + 1, args.pretrain_steps + 1):
        model.train()
        jepa.train()
        raw_model.barrier_scale = min(1.0, 0.15 + 0.85 * (step / max(1, int(0.15 * args.pretrain_steps))))
        opt.zero_grad(set_to_none=True)
        s_ce, s_jp = 0.0, 0.0

        # Resolve step depth T (fixed fast T during WSD bulk, auto T=4 in final decay window!)
        if args.train_steps_T > 0:
            if args.lr_schedule == "wsd" and step > args.pretrain_steps - args.decay_steps:
                T_step = 4
            else:
                T_step = args.train_steps_T
        else:
            T_step = -1

        last_T = 4
        for _ in range(args.grad_accum):
            if use_chat_mix and rng.random() < args.chat_mix:
                xb, _ = sample_sft_batch(chat_zh_tr, chat_en_tr, args.batch_size, seq_len, C, 0.60, rng, device)
            else:
                xb = sample_bilingual_batch(zh_tr, en_tr, args.batch_size, seq_len, 0.60, rng, device)
            pb, mask, w_mat = sample_pretrain_probes(xb, block_size=C, full_vac_prob=0.20)
            T = T_step if T_step > 0 else int(rng.integers(3, 6))
            last_T = T
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(xb, pb, steps=T, return_clean_psi=True)
                ce_tok = F.cross_entropy(out["logits"].reshape(-1, 256), xb.reshape(-1), reduction="none").view_as(xb)
                m_f = mask.float()
                loss_ce = (ce_tok * w_mat * m_f).sum() / (w_mat * m_f).sum().clamp(min=1.0)
                loss_jp = jepa(out["x_c"], out["psi_c"])
                loss = loss_ce + args.lambda_jepa * loss_jp + 0.001 * out["eq_loss"]
            (loss / args.grad_accum).backward()
            s_ce += float(loss_ce.item()) / args.grad_accum
            s_jp += float(loss_jp.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        jepa.update_ema()

        sum_ce += s_ce
        sum_jepa += s_jp
        sum_n += 1

        if step % args.eval_every == 0 or step == args.pretrain_steps or step == 1:
            dt = max(1e-3, time.perf_counter() - t0)
            b_done = (step - start_step) * args.batch_size * args.grad_accum * seq_len
            bps = b_done / dt
            avg_ce, avg_jp = sum_ce / max(1, sum_n), sum_jepa / max(1, sum_n)
            sum_ce, sum_jepa, sum_n = 0.0, 0.0, 0
            cur_lr = sched.get_last_lr()[0]

            if step == 1:
                print(f"  [step {step:5d}/{args.pretrain_steps}] ce={avg_ce:.4f} jepa={avg_jp:.4f} | {bps:,.0f} B/s | lr={cur_lr:.2e} T={last_T}", flush=True)
            else:
                vz = eval_crystal_val(raw_model, zh_va, seq_len, device, batch_size=max(2, min(8, args.batch_size)), n_batches=10)
                ve = eval_crystal_val(raw_model, en_va, seq_len, device, batch_size=max(2, min(8, args.batch_size)), n_batches=10)
                inv_tau = float(raw_model.log_inv_temp.float().clamp(-1.0, 4.2).exp().item())
                print(
                    f"  [step {step:5d}/{args.pretrain_steps}] ce={avg_ce:.4f} jepa={avg_jp:.4f} | "
                    f"ZH {vz['bpb50']:.3f} ({vz['acc50']*100:.1f}%) | EN {ve['bpb50']:.3f} ({ve['acc50']*100:.1f}%) | "
                    f"1/tau={inv_tau:.1f} lr={cur_lr:.2e} T={last_T} | {bps:,.0f} B/s | {dt/3600:.2f}h",
                    flush=True,
                )
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({
                        "step": step, "ce": avg_ce, "jepa": avg_jp,
                        "zh_bpb50": vz["bpb50"], "zh_acc50": vz["acc50"],
                        "en_bpb50": ve["bpb50"], "en_acc50": ve["acc50"],
                        "inv_tau": inv_tau, "lr": cur_lr, "T": last_T,
                        "bytes_per_sec": bps, "hours": dt / 3600.0,
                    }) + "\n")
                if step % (args.eval_every * 2) == 0 or step == args.pretrain_steps:
                    preview_bilingual_samples(raw_model, mode="pretrain", show_chat=use_chat_mix)

        if step % args.save_every == 0 or step == args.pretrain_steps:
            atomic_torch_save({
                "step": step,
                "model": raw_model.state_dict(),
                "jepa": jepa.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "cfg": cfg,
            }, latest_ckpt)
            print(f"  [Saved] {latest_ckpt} (step {step})", flush=True)

    atomic_torch_save({"model": raw_model.state_dict(), "cfg": cfg}, final_ckpt)
    print(f"[PRETRAIN DONE] Final pure Crystal weights -> {final_ckpt}", flush=True)
    return final_ckpt


def run_sft(args: argparse.Namespace, pretrain_ckpt: Optional[Path] = None) -> Path:
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CRYSTAL_65M_CFG.copy()
    cfg["grad_checkpoint"] = (not args.no_grad_checkpoint)
    C = cfg["block_size"]
    seq_len = max(C, (args.seq_len // C) * C)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    zh_tr = load_sft_jsonl(data_dir / "sft_zh_train.jsonl")
    zh_va = load_sft_jsonl(data_dir / "sft_zh_val.jsonl")
    en_tr = load_sft_jsonl(data_dir / "sft_en_train.jsonl")
    en_va = load_sft_jsonl(data_dir / "sft_en_val.jsonl")

    torch.manual_seed(args.seed + 100)
    model: nn.Module = CrystalPotatoLM(**cfg).to(device)
    jepa = CrystalJEPAHead(cfg["h_state"], cfg["d_psi"], horizons=(C, 2 * C, 3 * C), ema_decay=0.996).to(device)
    params = list(model.parameters()) + [p for p in jepa.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.sft_lr, betas=(0.9, 0.95), weight_decay=0.05)

    def lr_fn(s: int) -> float:
        w = min(150, max(1, args.sft_steps // 10))
        if s < w:
            return (s + 1) / w
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, args.sft_steps - w)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    start_step = 0
    latest_ckpt = out_dir / "latest_sft.pt"
    final_ckpt = out_dir / "crystal_65m_chat_final.pt"

    if args.auto_resume and latest_ckpt.exists():
        st = torch.load(latest_ckpt, map_location=device, weights_only=False)
        _unwrap_model(model).load_state_dict(st["model"])
        if "jepa" in st:
            jepa.load_state_dict(st["jepa"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_step = int(st["step"])
        print(f"[SFT Auto-Resume] {latest_ckpt} at step {start_step}/{args.sft_steps}", flush=True)
        if start_step >= args.sft_steps:
            if not final_ckpt.exists():
                atomic_torch_save({"model": _unwrap_model(model).state_dict(), "cfg": cfg}, final_ckpt)
            return final_ckpt
    else:
        src = pretrain_ckpt or (out_dir / "crystal_65m_pretrain_final.pt")
        if not src.exists():
            src = out_dir / "latest_pretrain.pt"
        assert src.exists(), f"No pretrain checkpoint found at {src}!"
        st = torch.load(src, map_location=device, weights_only=False)
        _unwrap_model(model).load_state_dict(st["model"] if "model" in st else st)
        if "jepa" in st:
            jepa.load_state_dict(st["jepa"])
        print(f"[SFT Init] Loaded pretrain weights from {src}", flush=True)

    if args.compile and hasattr(torch, "compile"):
        print("  [torch.compile] Compiling CrystalPotatoLM for SFT...", flush=True)
        model = torch.compile(model)

    raw_model = _unwrap_model(model)
    print(f"\n{'='*92}", flush=True)
    print(f"STAGE SFT | Phase-Shifted Bilingual Crystal Chat (60% ZH / 40% EN) | ZERO extra decoder | grad_ckpt={cfg['grad_checkpoint']} | compile={args.compile}", flush=True)
    print(f"  steps={start_step}->{args.sft_steps} | bs={args.batch_size} ga={args.grad_accum} L={seq_len}", flush=True)
    print(f"{'='*92}", flush=True)

    rng = np.random.default_rng(args.seed + 5000 + start_step)
    t0 = time.perf_counter()
    sum_ce, sum_jp, sum_n = 0.0, 0.0, 0
    metrics_path = out_dir / "metrics_sft.jsonl"
    raw_model.barrier_scale = 1.0

    for step in range(start_step + 1, args.sft_steps + 1):
        model.train()
        jepa.train()
        opt.zero_grad(set_to_none=True)
        s_ce, s_jp = 0.0, 0.0

        for _ in range(args.grad_accum):
            xb, asst_m = sample_sft_batch(zh_tr, en_tr, args.batch_size, seq_len, C, 0.60, rng, device)
            pb, mask, w_mat = sample_sft_probes(xb, asst_m, block_size=C, full_vac_prob=0.25)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(xb, pb, steps=4, return_clean_psi=True)
                ce_tok = F.cross_entropy(out["logits"].reshape(-1, 256), xb.reshape(-1), reduction="none").view_as(xb)
                m_f = mask.float()
                loss_ce = (ce_tok * w_mat * m_f).sum() / (w_mat * m_f).sum().clamp(min=1.0)
                loss_jp = jepa(out["x_c"], out["psi_c"])
                loss = loss_ce + 0.05 * loss_jp + 0.001 * out["eq_loss"]
            (loss / args.grad_accum).backward()
            s_ce += float(loss_ce.item()) / args.grad_accum
            s_jp += float(loss_jp.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        jepa.update_ema()
        sum_ce += s_ce
        sum_jp += s_jp
        sum_n += 1

        if step % args.eval_every == 0 or step == args.sft_steps:
            dt = max(1e-3, time.perf_counter() - t0)
            b_done = (step - start_step) * args.batch_size * args.grad_accum * seq_len
            bps = b_done / dt
            avg_ce, avg_jp = sum_ce / max(1, sum_n), sum_jp / max(1, sum_n)
            sum_ce, sum_jp, sum_n = 0.0, 0.0, 0
            vs = eval_sft_val(raw_model, zh_va, en_va, seq_len, device, batch_size=max(2, min(8, args.batch_size)), n_batches=8)
            print(
                f"  [SFT {step:5d}/{args.sft_steps}] ce={avg_ce:.4f} jepa={avg_jp:.4f} | "
                f"val_sft={vs['sft_bpb']:.3f} BPB ({vs['sft_acc']*100:.1f}%) | {bps:,.0f} B/s | {dt/3600:.2f}h",
                flush=True,
            )
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps({"step": step, "ce": avg_ce, "jepa": avg_jp, **vs, "bytes_per_sec": bps, "hours": dt / 3600.0}) + "\n")
            preview_bilingual_samples(raw_model, mode="sft")

        if step % args.save_every == 0 or step == args.sft_steps:
            atomic_torch_save({
                "step": step,
                "model": raw_model.state_dict(),
                "jepa": jepa.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "cfg": cfg,
            }, latest_ckpt)
            print(f"  [Saved SFT] {latest_ckpt} (step {step})", flush=True)

    atomic_torch_save({"model": raw_model.state_dict(), "cfg": cfg}, final_ckpt)
    print(f"[SFT DONE] Pure Crystal-Potato 65M Chat weights -> {final_ckpt}", flush=True)
    return final_ckpt


def run_chat(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt) if args.ckpt else (Path(args.out_dir) / "crystal_65m_chat_final.pt")
    st = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = st.get("cfg", CRYSTAL_65M_CFG.copy())
    cfg["grad_checkpoint"] = False
    model = CrystalPotatoLM(**cfg).to(device).eval()
    model.load_state_dict(st["model"] if "model" in st else st)
    tot_p, _ = model.count_parameters()
    print(f"[Crystal-Potato Chat Loaded] {ckpt_path} ({tot_p/1e6:.2f}M, ZERO extra decoder weights)", flush=True)

    hist: List[int] = []
    prompts = [
        "你好！请用简洁的语言介绍一下你自己。",
        "为什么天空是蓝色的？",
        "Hi! Can you give me two tips for staying healthy?",
    ]
    for idx, q in enumerate(prompts):
        is_zh = len(CJK_RE.findall(q)) > 0
        hist.extend([BYTE_USR] + list(q.encode("utf-8")) + [BYTE_AST])
        reply, _ = model.crystallize_chat_reply(
            hist, max_blocks=8, nuc_steps_per_block=12, utf8_coherent=is_zh, seed=100 + idx
        )
        print(f"\nUser: {q}\nCrystal-Potato: {reply}", flush=True)
        hist.extend(list(reply.encode("utf-8")) + [BYTE_END])


def run_smoke_test() -> None:
    """Fast local 2-step synthetic verification (1 pretrain + 1 SFT + 1 crystallize_chat_reply)."""
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tiny_cfg = dict(
        n_real_particles=256, d_inv=128, h_state=192, d_psi=48, n_psi_heads=4,
        n_heads=4, n_field_heads=4, field_dim=32, block_size=24, ctx_window=48,
        mlp_x_dim=512, default_steps=3, stiefel_every=1, grad_checkpoint=True,
    )
    model = CrystalPotatoLM(**tiny_cfg).to(device)
    jepa = CrystalJEPAHead(tiny_cfg["h_state"], tiny_cfg["d_psi"], horizons=(24, 48, 72)).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + [p for p in jepa.parameters() if p.requires_grad], lr=5e-4)

    # 1. Pretrain step
    model.train()
    xb = torch.randint(0, 256, (2, 96), device=device)
    pb, mask, w_mat = sample_pretrain_probes(xb, block_size=24)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model.forward_crystal(xb, pb, steps=3, return_clean_psi=True)
        ce = F.cross_entropy(out["logits"].reshape(-1, 256), xb.reshape(-1), reduction="none").view_as(xb)
        l_ce = (ce * w_mat * mask.float()).sum() / (w_mat * mask.float()).sum().clamp(min=1.0)
        l_jp = jepa(out["x_c"], out["psi_c"])
        loss = l_ce + 0.20 * l_jp + 0.001 * out["eq_loss"]
    loss.backward()
    opt.step()
    jepa.update_ema()
    assert torch.isfinite(loss), f"Non-finite pretrain loss: {loss}"
    print(f"[Smoke 1/3] Pretrain step OK | ce={l_ce.item():.3f} jepa={l_jp.item():.3f}", flush=True)

    # 2. SFT step
    rng = np.random.default_rng(0)
    zh_c = [[("你好", "你好！我是土豆。")]]
    en_c = [[("Hi", "Hello there!")]]
    xb_s, am_s = sample_sft_batch(zh_c, en_c, 2, 96, 24, 0.5, rng, device)
    pb_s, m_s, w_s = sample_sft_probes(xb_s, am_s, block_size=24)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out_s = model.forward_crystal(xb_s, pb_s, steps=3, return_clean_psi=True)
        ce_s = F.cross_entropy(out_s["logits"].reshape(-1, 256), xb_s.reshape(-1), reduction="none").view_as(xb_s)
        l_s = (ce_s * w_s * m_s.float()).sum() / (w_s * m_s.float()).sum().clamp(min=1.0)
    l_s.backward()
    opt.step()
    assert torch.isfinite(l_s), f"Non-finite SFT loss: {l_s}"
    print(f"[Smoke 2/3] SFT step OK | sft_ce={l_s.item():.3f} masked_bytes={int(m_s.sum())}", flush=True)

    # 3. Chat crystallization reply (with odd tail length to verify tail alignment!)
    hist = [BYTE_USR] + list("你好，请问今天天气怎么样？".encode("utf-8")) + [BYTE_AST]
    assert len(hist) % 24 != 0
    reply, traces = model.crystallize_chat_reply(hist, max_blocks=2, nuc_steps_per_block=6, record_trace=True, seed=7)
    print(f"[Smoke 3/4] crystallize_chat_reply OK | tail={len(hist)%24}B | blocks={len(traces)} | reply_len={len(reply)}", flush=True)

    # 4. WSD resume LR verification (must resume at 3.00e-4, NOT decayed old cosine!)
    wsd_fn = make_lr_fn("wsd", warmup=300, total_steps=20000, decay_steps=2000)
    tmp_opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for pg in tmp_opt.param_groups:
        pg["lr"] = 4e-5  # simulate old 4000-step cosine decayed LR
        pg["initial_lr"] = 3e-4
        pg["lr"] = 3e-4 * wsd_fn(4000)
    tmp_sched = torch.optim.lr_scheduler.LambdaLR(tmp_opt, wsd_fn, last_epoch=4000)
    tmp_sched.step()
    resumed_lr = tmp_sched.get_last_lr()[0]
    assert abs(resumed_lr - 3e-4) < 1e-8, f"Expected WSD resumed lr=3e-4, got {resumed_lr}"
    end_lr = 3e-4 * wsd_fn(20000)
    assert abs(end_lr - 3e-5) < 1e-8, f"Expected WSD final lr=3e-5, got {end_lr}"
    print(f"[Smoke 4/4] WSD resume LR OK | step4001={resumed_lr:.2e} | step20000={end_lr:.2e}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Crystal-Potato v2.0 (65M Bilingual) Excitation-Field-Crystallization Chat Trainer")
    parser.add_argument("--stage", choices=["bench", "prep", "pretrain", "sft", "all", "chat"], default="all")
    parser.add_argument("--data-dir", type=str, default="/content/data_bilingual")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/Potato_Crystal_65M")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--zh-shards", type=int, default=45)
    parser.add_argument("--en-mb", type=int, default=400)
    parser.add_argument("--seq-len", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--pretrain-steps", "--steps", dest="pretrain_steps", type=int, default=12000)
    parser.add_argument("--sft-steps", type=int, default=2500)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--lr-schedule", choices=["cosine", "wsd"], default="wsd")
    parser.add_argument("--decay-steps", type=int, default=2000)
    parser.add_argument("--train-steps-T", type=int, default=0, help="0=random 3..5; >0=fixed fast T during bulk (auto T=4 in WSD decay)")
    parser.add_argument("--chat-mix", type=float, default=0.10, help="Fraction of pretrain micro-batches from bilingual chat dialogues")
    parser.add_argument("--sft-lr", type=float, default=1.5e-4)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--lambda-jepa", type=float, default=0.20)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--no-grad-checkpoint", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return
    if args.stage == "bench":
        run_benchmark(args)
    elif args.stage == "prep":
        prepare_bilingual_data(Path(args.data_dir), zh_shards=args.zh_shards, en_mb=args.en_mb)
    elif args.stage == "pretrain":
        run_pretrain(args)
    elif args.stage == "sft":
        run_sft(args)
    elif args.stage == "all":
        prepare_bilingual_data(Path(args.data_dir), zh_shards=args.zh_shards, en_mb=args.en_mb)
        pt = run_pretrain(args)
        run_sft(args, pretrain_ckpt=pt)
    elif args.stage == "chat":
        run_chat(args)


if __name__ == "__main__":
    main()
