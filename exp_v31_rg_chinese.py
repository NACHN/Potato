"""Experiment 19: Zero-Space Chinese UTF-8 Acid Test — RG-Potato v1.0 vs Fixed-6 vs Chinese BPE.

Directly tests the ultimate reviewer skepticism:
  "In English, words are separated by ASCII spaces (0x20). What if TDGL / RG-Potato is just
   a fancy space detector? Test it on ZERO-SPACE CHINESE RAW UTF-8 BYTES (vocab=256), where:
     1) There are ZERO spaces between words (ASCII spaces stripped completely!), AND
     2) Every Chinese character is 3 raw UTF-8 bytes (lead 0xE0..0xEF + 2 continuation bytes)!"

3-Way Equal-Parameter (~16.5M), Equal-Raw-Byte-Budget (52.43M raw UTF-8 Chinese bytes):
  1. RG-Potato v1.0 (Zero-Tokenizer, vocab=256, Dynamic TDGL RG, target_ratio=6.0 B ~ 2 汉字)
  2. Fixed-6-Patch Potato (Zero-Tokenizer, vocab=256, Static 6-byte chunking ablation control)
  3. Chinese BPE-Potato v3.1 (Trained Chinese BPE vocab=8192 on exact same corpus, unified BPB!)

Audits:
  - Unified Chinese Bits-Per-Byte (BPB) across 1024 B (1x) -> 2048 B (2x) -> 4096 B (4x)
  - 3-Byte UTF-8 Character Integrity (% of RG boundaries landing cleanly on completed UTF-8 chars)
  - Space-Free Chinese Word-Boundary Discovery (using jieba ONLY as external eval oracle:
    Intra-Word 词内字尾 vs Word-End 词尾字 vs Chinese Punctuation vs Article End, ROC-AUC!)
  - Literal printed Chinese Wikipedia sentences with `|` at every RG-Potato emergent boundary
  - Pure raw-byte (0..255) Chinese UTF-8 autoregressive text generation!
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import jieba
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from causal_pfd_net import verify_strict_causality
from causal_pfd_v3_fast import CausalPFDLMv3Fast
from exp_v31_byte_zero_tokenizer import roc_auc_binary, sample_byte_batch
from rg_potato import RGPotatoLM


LN2 = math.log(2.0)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
SPACE_RE = re.compile(r"[ \t\r\u3000]+")
MULTI_NL_RE = re.compile(r"\n{2,}")
ZH_PUNCT = set("，。！？；：、“”‘’（）《》【】—…·、,.!?;:()[]\"'")


def prepare_zh_wiki_dataset(
    out_dir: Path,
    train_bytes_target: int = 60_000_000,
    val_bytes_target: int = 5_000_000,
    bpe_vocab: int = 8192,
) -> Dict[str, object]:
    """Build strictly zero-space Chinese UTF-8 raw-byte memmaps + matched Chinese BPE memmaps."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if (
        meta_path.exists()
        and (out_dir / "train_bytes.bin").exists()
        and (out_dir / "val_bytes.bin").exists()
        and (out_dir / "train_bpe.bin").exists()
        and (out_dir / "val_bpe.bin").exists()
        and (out_dir / "bpe_tokenizer.json").exists()
    ):
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    parquet_path = hf_hub_download(
        repo_id="wikimedia/wikipedia",
        filename="20231101.zh/train-00002-of-00006.parquet",
        repo_type="dataset",
        local_files_only=False,
    )
    pf = pq.ParquetFile(parquet_path)
    print(f"[ZH Prep] Reading {parquet_path} ({pf.metadata.num_rows:,} articles)...", flush=True)

    train_texts: List[str] = []
    val_texts: List[str] = []
    tr_b_cnt, va_b_cnt = 0, 0
    done = False

    for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
        for raw_txt in batch.column("text").to_pylist():
            if not raw_txt or len(raw_txt) < 180:
                continue
            # Clean and STRIP ALL SPACES so acting as a "space detector" is MATHEMATICALLY IMPOSSIBLE!
            txt = SPACE_RE.sub("", raw_txt.strip())
            txt = MULTI_NL_RE.sub("\n", txt)
            # Require predominantly Chinese prose (>= 68% CJK chars)
            cjk_n = len(CJK_RE.findall(txt))
            if cjk_n < 120 or (cjk_n / max(1, len(txt))) < 0.68:
                continue
            b_len = len(txt.encode("utf-8")) + 1  # +1 for \x00 article separator
            if va_b_cnt < val_bytes_target:
                val_texts.append(txt)
                va_b_cnt += b_len
            elif tr_b_cnt < train_bytes_target:
                train_texts.append(txt)
                tr_b_cnt += b_len
            else:
                done = True
                break
        if done:
            break

    # Save pure raw UTF-8 uint8 byte streams (article separator = byte 0, ZERO ASCII spaces!)
    tr_raw = b"\x00".join(t.encode("utf-8") for t in train_texts) + b"\x00"
    va_raw = b"\x00".join(t.encode("utf-8") for t in val_texts) + b"\x00"
    np.frombuffer(tr_raw, dtype=np.uint8).tofile(out_dir / "train_bytes.bin")
    np.frombuffer(va_raw, dtype=np.uint8).tofile(out_dir / "val_bytes.bin")
    assert b" " not in tr_raw and b" " not in va_raw, "ASCII space leaked into zero-space Chinese dataset!"

    # Train matched ByteLevel Chinese BPE tokenizer (vocab=8192) on the EXACT SAME training text!
    print(f"[ZH Prep] Training matched Chinese BPE tokenizer (vocab={bpe_vocab})...", flush=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=bpe_vocab,
        min_frequency=2,
        special_tokens=["<|eos|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(train_texts[: min(len(train_texts), 30000)], trainer=trainer)
    tok.save(str(out_dir / "bpe_tokenizer.json"))
    eos_id = tok.token_to_id("<|eos|>")

    def encode_bpe_list(texts: List[str], dst: Path) -> int:
        ids_all: List[int] = []
        for s in range(0, len(texts), 512):
            encs = tok.encode_batch(texts[s : s + 512])
            for e in encs:
                ids_all.extend(e.ids)
                ids_all.append(eos_id)
        arr = np.asarray(ids_all, dtype=np.uint16)
        arr.tofile(dst)
        return len(arr)

    tr_bpe_n = encode_bpe_list(train_texts, out_dir / "train_bpe.bin")
    va_bpe_n = encode_bpe_list(val_texts, out_dir / "val_bpe.bin")

    meta = {
        "train_articles": len(train_texts),
        "val_articles": len(val_texts),
        "train_bytes": len(tr_raw),
        "val_bytes": len(va_raw),
        "train_bpe_tokens": tr_bpe_n,
        "val_bpe_tokens": va_bpe_n,
        "bpe_vocab": bpe_vocab,
        "bytes_per_bpe_token_train": len(tr_raw) / max(1, tr_bpe_n),
        "bytes_per_bpe_token_val": len(va_raw) / max(1, va_bpe_n),
        "ascii_space_count": 0,
        "prep_seconds": time.perf_counter() - t0,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[ZH Prep DONE in {meta['prep_seconds']:.1f}s] "
        f"train={len(tr_raw)/1e6:.2f}MB ({tr_bpe_n/1e6:.2f}M BPE tok) | "
        f"val={len(va_raw)/1e6:.2f}MB ({va_bpe_n/1e6:.2f}M BPE tok) | "
        f"exact={meta['bytes_per_bpe_token_val']:.3f} B/BPE-tok | ASCII spaces = 0!",
        flush=True,
    )
    return meta


@torch.no_grad()
def eval_rg_bpb(
    model: RGPotatoLM,
    val_bytes: np.memmap,
    seq_len: int,
    device: torch.device,
    zero_phi: bool = False,
    zero_psi: bool = False,
    n_batches: int = 16,
    batch_size: int = 8,
    seed: int = 2026,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    tot_loss, tot_ratio = 0.0, 0.0
    for _ in range(n_batches):
        xb, yb = sample_byte_batch(val_bytes, batch_size, seq_len, rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(xb, steps=4, zero_phi=zero_phi, zero_psi=zero_psi)
            loss = F.cross_entropy(out["logits"].reshape(-1, 256), yb.reshape(-1))
        tot_loss += float(loss.item())
        tot_ratio += float(out["compression_ratio"])
    nats = tot_loss / n_batches
    return {"nats": nats, "bpb": nats / LN2, "compression_ratio": tot_ratio / n_batches}


@torch.no_grad()
def eval_bpe_as_bpb(
    model: CausalPFDLMv3Fast,
    val_bpe: np.memmap,
    seq_len_tok: int,
    bytes_per_tok: float,
    device: torch.device,
    n_batches: int = 16,
    batch_size: int = 8,
    seed: int = 2026,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    tot = 0.0
    for _ in range(n_batches):
        idx = rng.integers(0, len(val_bpe) - seq_len_tok - 1, size=batch_size)
        xb = torch.from_numpy(np.stack([val_bpe[i : i + seq_len_tok] for i in idx]).astype(np.int64)).to(device)
        yb = torch.from_numpy(np.stack([val_bpe[i + 1 : i + seq_len_tok + 1] for i in idx]).astype(np.int64)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lg = model(xb, steps=4)["logits"]
            loss = F.cross_entropy(lg.reshape(-1, model.vocab_size), yb.reshape(-1))
        tot += float(loss.item())
    nats_tok = tot / n_batches
    return {
        "nats_per_tok": nats_tok,
        "tok_ppl": math.exp(min(20.0, nats_tok)),
        "bpb": nats_tok / (bytes_per_tok * LN2),
        "approx_bytes": int(round(seq_len_tok * bytes_per_tok)),
    }


def train_rg_chinese(
    label: str,
    patch_mode: str,
    tr_bytes: np.memmap,
    va_bytes: np.memmap,
    device: torch.device,
    steps: int = 1600,
    target_ratio: float = 6.0,
) -> Tuple[RGPotatoLM, dict]:
    torch.manual_seed(42)
    np.random.seed(42)
    model = RGPotatoLM(
        vocab_size=256, d_micro=256, micro_heads=4, micro_window=16, micro_mlp_dim=512,
        d_psi_micro=32, d_inv_macro=384, h_state_macro=512, d_psi_macro=64,
        macro_heads=8, macro_field_heads=6, macro_field_dim=48, macro_chunk_size=32,
        macro_window=64, macro_mlp_dim=6080, default_steps=4, stiefel_every=2,
        patch_mode=patch_mode, target_ratio=target_ratio,
    ).to(device)
    tot, ne = model.count_parameters()
    # Verify strict causality under IEEE FP32 (dynamic M_max changes cuBLAS tile -> float32 eps ~1e-6!)
    torch.set_float32_matmul_precision("highest")
    model.eval()
    with torch.no_grad():
        tx1 = torch.randint(0, 256, (2, 192), device=device)
        tx2 = tx1.clone()
        tx2[:, 96:] = torch.randint(0, 256, (2, 96), device=device)
        leak = float((model(tx1, steps=4)["logits"][:, :96] - model(tx2, steps=4)["logits"][:, :96]).abs().max().item())
    torch.set_float32_matmul_precision("high")
    assert leak < 1e-5, f"CAUSAL LEAK in {label}: {leak}"

    mb, ga, seq_len = 4, 8, 1024  # 32,768 raw UTF-8 bytes/step -> 52.43M bytes in 1,600 steps (low VRAM)!
    print(f"\n  [{label}] tot={tot:,} non_emb={ne:,} | leak={leak:.1e} | mode={patch_mode} (R={target_ratio}) | 52.43M ZH bytes", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_lambda(s: int) -> float:
        w = 120
        if s < w:
            return (s + 1) / w
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, steps - w)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(42)
    hist = {"step": [], "bytes_m": [], "val_bpb_1024": [], "ratio": []}
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        model.barrier_scale = min(1.0, 0.15 + 0.85 * (step / max(1, int(0.15 * steps))))
        opt.zero_grad(set_to_none=True)
        s_ce, s_rat = 0.0, 0.0
        for _ in range(ga):
            xb, yb = sample_byte_batch(tr_bytes, mb, seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                T = int(rng.integers(3, 6))
                out = model(xb, steps=T)
                ce = F.cross_entropy(out["logits"].reshape(-1, 256), yb.reshape(-1))
                loss = ce + 0.03 * out["ratio_loss"] + 0.001 * out["eq_loss"]
            (loss / ga).backward()
            s_ce += float(ce.item()) / ga
            s_rat += float(out["compression_ratio"]) / ga
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 400 == 0 or step == steps:
            vr = eval_rg_bpb(model, va_bytes, 1024, device, n_batches=16, batch_size=8, seed=101)
            bps = (step * mb * ga * seq_len) / max(1e-3, time.perf_counter() - t0)
            hist["step"].append(step); hist["bytes_m"].append(step * mb * ga * seq_len / 1e6)
            hist["val_bpb_1024"].append(vr["bpb"]); hist["ratio"].append(vr["compression_ratio"])
            print(
                f"    [{label}] step {step:4d}/{steps} | tr_bpb={s_ce/LN2:.3f} | "
                f"val_bpb@1024={vr['bpb']:.3f} | ratio={vr['compression_ratio']:.2f}x | {bps:,.0f} B/s | {time.perf_counter()-t0:5.1f}s",
                flush=True,
            )

    train_sec = time.perf_counter() - t0
    extrap = {
        "1024": eval_rg_bpb(model, va_bytes, 1024, device, n_batches=20, batch_size=8, seed=2026),
        "2048": eval_rg_bpb(model, va_bytes, 2048, device, n_batches=16, batch_size=4, seed=2026),
        "4096": eval_rg_bpb(model, va_bytes, 4096, device, n_batches=12, batch_size=2, seed=2026),
    }
    w_off = eval_rg_bpb(model, va_bytes, 2048, device, zero_phi=True, n_batches=12, batch_size=4, seed=2026)
    psi_off = eval_rg_bpb(model, va_bytes, 2048, device, zero_psi=True, n_batches=12, batch_size=4, seed=2026)
    print(
        f"  --> [{label} DONE {train_sec:.0f}s] ZH BPB: @1024B={extrap['1024']['bpb']:.3f} | "
        f"@2048B={extrap['2048']['bpb']:.3f} (W=0:{w_off['bpb']:.3f} | Psi=0:{psi_off['bpb']:.3f}) | "
        f"@4096B={extrap['4096']['bpb']:.3f} | ratio={extrap['1024']['compression_ratio']:.2f}x",
        flush=True,
    )
    res = {
        "total_params": tot, "non_emb_params": ne, "train_seconds": train_sec,
        "bytes_per_sec": (steps * mb * ga * seq_len) / max(1e-3, train_sec),
        "history": hist, "extrap": extrap, "w_off_2048": w_off, "psi_off_2048": psi_off,
    }
    return model, res


def train_zh_bpe_reference(
    tr_bpe: np.memmap,
    va_bpe: np.memmap,
    bpe_vocab: int,
    bytes_per_tok: float,
    device: torch.device,
    target_raw_bytes: int = 52_428_800,
) -> dict:
    """Train matched ~16.5M Chinese BPE-Potato v3.1 on the EXACT SAME 52.43M raw bytes!"""
    torch.manual_seed(42)
    np.random.seed(42)
    model = CausalPFDLMv3Fast(
        vocab_size=bpe_vocab, d_inv=384, h_state=512, d_psi=64, n_psi_heads=4,
        n_heads=8, n_field_heads=6, field_dim=48, chunk_size=64, window=64,
        mlp_x_dim=5504, default_steps=4, stiefel_every=1, alpha_mode="none",
    ).to(device)
    tot, ne = model.count_parameters()
    leak = verify_strict_causality(model, seq_len=128, steps=4)
    assert leak == 0.0

    # Match EXACT same raw byte budget (52.43M bytes) and matching context (~1024 B -> ~256 BPE tok)!
    mb, ga, seq_len_tok = 8, 4, 256
    bytes_per_step = mb * ga * seq_len_tok * bytes_per_tok
    steps = max(400, int(round(target_raw_bytes / bytes_per_step)))
    print(f"\n  [ZH BPE-Potato v3.1] tot={tot:,} non_emb={ne:,} | vocab={bpe_vocab} | leak={leak:.1e} | steps={steps} (= {steps*bytes_per_step/1e6:.2f}M raw bytes)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_lambda(s: int) -> float:
        w = 120
        if s < w:
            return (s + 1) / w
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, steps - w)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(42)
    hist = {"step": [], "bytes_m": [], "val_bpb_1x": []}
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        model.barrier_scale = min(1.0, 0.15 + 0.85 * (step / max(1, int(0.15 * steps))))
        opt.zero_grad(set_to_none=True)
        s_loss = 0.0
        for _ in range(ga):
            idx = rng.integers(0, len(tr_bpe) - seq_len_tok - 1, size=mb)
            xb = torch.from_numpy(np.stack([tr_bpe[i : i + seq_len_tok] for i in idx]).astype(np.int64)).to(device)
            yb = torch.from_numpy(np.stack([tr_bpe[i + 1 : i + seq_len_tok + 1] for i in idx]).astype(np.int64)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                T = int(rng.integers(3, 6))
                out = model(xb, steps=T, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, bpe_vocab), yb.reshape(-1))
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, bpe_vocab), yb.reshape(-1))
                loss = 0.25 * l0 + 0.75 * l1 + 0.001 * out["eq_loss"]
            (loss / ga).backward()
            s_loss += float(loss.item()) / ga
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % max(1, steps // 4) == 0 or step == steps:
            vr = eval_bpe_as_bpb(model, va_bpe, seq_len_tok, bytes_per_tok, device, n_batches=16, batch_size=8, seed=101)
            bps = (step * bytes_per_step) / max(1e-3, time.perf_counter() - t0)
            hist["step"].append(step); hist["bytes_m"].append(step * bytes_per_step / 1e6)
            hist["val_bpb_1x"].append(vr["bpb"])
            print(f"    [ZH BPE-Potato] step {step:4d}/{steps} | tr_bpb={s_loss/(bytes_per_tok*LN2):.3f} | val_bpb={vr['bpb']:.3f} | {bps:,.0f} B/s | {time.perf_counter()-t0:5.1f}s", flush=True)

    train_sec = time.perf_counter() - t0
    # Evaluate at matching ~1024 B, ~2048 B, ~4096 B context lengths (nearest multiple of 64 tokens!)
    extrap = {}
    for target_b, bs in [(1024, 8), (2048, 4), (4096, 2)]:
        ltok = max(64, int(round(target_b / bytes_per_tok / 64.0)) * 64)
        extrap[str(target_b)] = eval_bpe_as_bpb(model, va_bpe, ltok, bytes_per_tok, device, n_batches=16, batch_size=bs, seed=2026)
    print(
        f"  --> [ZH BPE-Potato DONE {train_sec:.0f}s] ZH BPB: "
        f"~1024B={extrap['1024']['bpb']:.3f} | ~2048B={extrap['2048']['bpb']:.3f} | ~4096B={extrap['4096']['bpb']:.3f}",
        flush=True,
    )
    del model, opt
    torch.cuda.empty_cache()
    return {
        "total_params": tot, "non_emb_params": ne, "train_seconds": train_sec,
        "bytes_per_sec": (steps * bytes_per_step) / max(1e-3, train_sec),
        "history": hist, "extrap": extrap,
    }


@torch.no_grad()
def audit_chinese_emergent_segmentation(
    rg_model: RGPotatoLM,
    val_bytes: np.memmap,
    device: torch.device,
) -> Dict[str, object]:
    """Zero-Space Chinese UTF-8 & Word-Segmentation Audit (jieba used ONLY as eval oracle!)."""
    rg_model.eval()
    # Decode 60 clean unseen validation blocks (~60k bytes, aligned to valid UTF-8 article starts!)
    raw_all = bytes(val_bytes[:120_000])
    articles = [a.decode("utf-8", errors="ignore") for a in raw_all.split(b"\x00") if len(a) > 300]

    # Classify EVERY byte position into 6 zero-space Chinese structural classes:
    #   0: CJK-Lead (byte 0 of a 3-byte 汉字)
    #   1: CJK-Cont1 (byte 1 of a 3-byte 汉字)
    #   2: CJK-IntraWord-End (byte 2 of a 汉字 that is NOT the end of a jieba word, e.g. 人 in 人工)
    #   3: CJK-WordEnd (byte 2 of a 汉字 that IS the end of a multi/single-char jieba word, e.g. 工 in 人工)
    #   4: ZH-Punct (end byte of Chinese punctuation ，。！？；：、“”（）《》)
    #   5: Newline / Article-End (\n or \x00)
    cat_p: Dict[str, List[float]] = {k: [] for k in ["CJK-Lead (B0)", "CJK-Cont1 (B1)", "Intra-Word (词内字)", "Word-End (词尾字)", "ZH-Punct (标点)", "Para/Doc (换行/篇尾)"]}
    cat_m: Dict[str, List[float]] = {k: [] for k in cat_p}
    cat_melt: Dict[str, List[float]] = {k: [] for k in cat_p}

    valid_char_end_flags: List[int] = []
    emitted_boundary_flags: List[int] = []
    sample_cut_lines: List[str] = []
    plot_excerpt = None

    for a_idx, art in enumerate(articles[:40]):
        art_b = art.encode("utf-8") + b"\x00"
        L = min(1024, len(art_b))
        # Trim to valid UTF-8 boundary
        while L > 64 and (art_b[L - 1] & 0xC0) == 0x80:
            L -= 1
        seg_b = art_b[:L]
        seg_txt = seg_b[:-1].decode("utf-8", errors="ignore") if seg_b[-1] == 0 else seg_b.decode("utf-8", errors="ignore")
        # Re-encode to guarantee 1-to-1 byte/char alignment
        seg_b = seg_txt.encode("utf-8") + (b"\x00" if art_b[L - 1] == 0 else b"")
        L = len(seg_b)
        if L < 128:
            continue

        xb = torch.tensor(list(seg_b), dtype=torch.long, device=device).unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            d = rg_model(xb, steps=4, return_diagnostics=True)
        p_arr = d["p_bnd"][0].float().cpu().numpy()                      # [L]
        m_arr = d["m_bnd"][0].float().cpu().numpy()                      # [L]
        melt_arr = (1.0 - d["micro_a_psi"][0].float().cpu().numpy().mean(axis=-1))

        # Run jieba ONLY as external ground-truth word-end oracle on seg_txt
        words = list(jieba.cut(seg_txt))
        byte_pos = 0
        char_records = []  # (char, p_end, m_end, melt_end, is_word_end, is_punct)

        for w in words:
            for c_i, ch in enumerate(w):
                cb = ch.encode("utf-8")
                n_cb = len(cb)
                is_cjk = bool(CJK_RE.match(ch))
                is_word_end = (c_i == len(w) - 1)
                is_punct = (ch in ZH_PUNCT)
                for j in range(n_cb):
                    pos = byte_pos + j
                    if pos == 0 or pos >= L:
                        continue
                    is_char_end = (j == n_cb - 1)
                    valid_char_end_flags.append(1 if is_char_end else 0)
                    emitted_boundary_flags.append(1 if m_arr[pos] > 0.5 else 0)

                    if is_cjk and n_cb == 3:
                        if j == 0:
                            ckey = "CJK-Lead (B0)"
                        elif j == 1:
                            ckey = "CJK-Cont1 (B1)"
                        else:
                            ckey = "Word-End (词尾字)" if is_word_end else "Intra-Word (词内字)"
                    elif is_punct and is_char_end:
                        ckey = "ZH-Punct (标点)"
                    elif ch == "\n":
                        ckey = "Para/Doc (换行/篇尾)"
                    else:
                        ckey = None

                    if ckey is not None:
                        cat_p[ckey].append(float(p_arr[pos]))
                        cat_m[ckey].append(float(m_arr[pos]))
                        cat_melt[ckey].append(float(melt_arr[pos]))

                end_pos = byte_pos + n_cb - 1
                if end_pos < L:
                    char_records.append((ch, float(p_arr[end_pos]), bool(m_arr[end_pos] > 0.5), float(melt_arr[end_pos]), is_word_end, is_punct))
                byte_pos += n_cb

        # Article-end \x00 byte
        if byte_pos < L and seg_b[byte_pos] == 0:
            cat_p["Para/Doc (换行/篇尾)"].append(float(p_arr[byte_pos]))
            cat_m["Para/Doc (换行/篇尾)"].append(float(m_arr[byte_pos]))
            cat_melt["Para/Doc (换行/篇尾)"].append(float(melt_arr[byte_pos]))

        # Capture human-readable segmented Chinese samples (first 4 clean articles!)
        if len(sample_cut_lines) < 4 and len(char_records) >= 45:
            # Slice first 55 chars cleanly (skipping initial 5 chars for warmup)
            sub_recs = char_records[0:55]
            rg_str = "".join((c + (" | " if is_cut else "")) for c, _, is_cut, _, _, _ in sub_recs).replace("\n", "↵")
            jb_str = "".join((c + (" | " if is_we else "")) for c, _, _, _, is_we, _ in sub_recs).replace("\n", "↵")
            sample_cut_lines.append({"rg_potato": rg_str, "jieba_ref": jb_str})
            if plot_excerpt is None:
                sub_p = char_records[0:48]
                plot_excerpt = {
                    "chars": [c if c != "\n" else "↵" for c, _, _, _, _, _ in sub_p],
                    "p_end": [p for _, p, _, _, _, _ in sub_p],
                    "m_end": [1 if mc else 0 for _, _, mc, _, _, _ in sub_p],
                    "melt_end": [ml for _, _, _, ml, _, _ in sub_p],
                    "jieba_we": [1 if we else 0 for _, _, _, _, we, _ in sub_p],
                }

    # Aggregate statistics
    cat_stats = {}
    for k in cat_p:
        arr_p = np.asarray(cat_p[k], dtype=np.float64)
        arr_m = np.asarray(cat_m[k], dtype=np.float64)
        arr_ml = np.asarray(cat_melt[k], dtype=np.float64)
        cat_stats[k] = {
            "count": int(len(arr_p)),
            "p_mean": float(arr_p.mean()) if len(arr_p) else 0.0,
            "fire_rate": float(arr_m.mean()) if len(arr_m) else 0.0,
            "melt_mean": float(arr_ml.mean()) if len(arr_ml) else 0.0,
        }

    # 1) UTF-8 3-Byte Character Integrity Precision!
    v_end = np.asarray(valid_char_end_flags)
    e_bnd = np.asarray(emitted_boundary_flags)
    char_end_precision = float(v_end[e_bnd == 1].mean()) if (e_bnd == 1).any() else 0.0
    baseline_char_end_rate = float(v_end.mean())

    # 2) ROC-AUC: Character-End vs Intra-UTF8-Byte (did it discover 3-byte UTF-8 encoding from raw 0..255?)
    in_utf8_p = np.asarray(cat_p["CJK-Lead (B0)"] + cat_p["CJK-Cont1 (B1)"])
    char_end_p = np.asarray(cat_p["Intra-Word (词内字)"] + cat_p["Word-End (词尾字)"] + cat_p["ZH-Punct (标点)"])
    auc_utf8 = roc_auc_binary(
        np.concatenate([in_utf8_p, char_end_p]),
        np.concatenate([np.zeros(len(in_utf8_p), dtype=np.int32), np.ones(len(char_end_p), dtype=np.int32)]),
    )

    # 3) ROC-AUC: TRUE ZERO-SPACE CHINESE WORD BOUNDARY (Word-End 词尾字 vs Intra-Word 词内字 — BOTH ARE BYTE-2 OF CJK!!)
    intra_w_p = np.asarray(cat_p["Intra-Word (词内字)"])
    word_e_p = np.asarray(cat_p["Word-End (词尾字)"])
    auc_zh_word_p = roc_auc_binary(
        np.concatenate([intra_w_p, word_e_p]),
        np.concatenate([np.zeros(len(intra_w_p), dtype=np.int32), np.ones(len(word_e_p), dtype=np.int32)]),
    )
    intra_w_ml = np.asarray(cat_melt["Intra-Word (词内字)"])
    word_e_ml = np.asarray(cat_melt["Word-End (词尾字)"])
    auc_zh_word_melt = roc_auc_binary(
        np.concatenate([intra_w_ml, word_e_ml]),
        np.concatenate([np.zeros(len(intra_w_ml), dtype=np.int32), np.ones(len(word_e_ml), dtype=np.int32)]),
    )

    return {
        "cat_stats": cat_stats,
        "char_end_precision": char_end_precision,
        "baseline_char_end_rate": baseline_char_end_rate,
        "auc_utf8_char_integrity": auc_utf8,
        "auc_zh_word_end_vs_intraword_p": auc_zh_word_p,
        "auc_zh_word_end_vs_intraword_melt": auc_zh_word_melt,
        "sample_cut_lines": sample_cut_lines,
        "plot_excerpt": plot_excerpt,
    }


@torch.no_grad()
def generate_zh_raw_bytes(
    model: RGPotatoLM,
    prompt_zh: str,
    device: torch.device,
    max_new_bytes: int = 240,
    temperature: float = 0.72,
    seed: int = 42,
) -> str:
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    ids = list(prompt_zh.encode("utf-8"))
    for _ in range(max_new_bytes):
        inp = torch.tensor([ids[-512:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(inp, steps=4)["logits"][0, -1].float()
        probs = F.softmax(logits / temperature, dim=-1)
        nxt = int(torch.multinomial(probs, num_samples=1, generator=g).item())
        if nxt == 0:
            break
        ids.append(nxt)
    return bytes(ids).decode("utf-8", errors="ignore")


def plot_zh_results(
    res_rg: dict,
    res_fix: dict,
    res_bpe: dict,
    audit: dict,
    out_path: Path,
) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(17.5, 9.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.40, wspace=0.22)

    # Panel A: Unseen Zero-Space Chinese Wikipedia Sentence with RG-Potato Emergent Cuts!
    ax_top = fig.add_subplot(gs[0, :])
    ex = audit["plot_excerpt"]
    if ex is not None:
        chars = ex["chars"]
        p_end = np.array(ex["p_end"])
        m_end = np.array(ex["m_end"])
        jb_we = np.array(ex["jieba_we"])
        xs = np.arange(len(chars))

        for i in range(len(chars)):
            if jb_we[i] == 1:
                ax_top.axvspan(i - 0.48, i + 0.48, color="#3B82F6", alpha=0.11)
            if m_end[i] == 1:
                ax_top.axvline(i + 0.5, color="#DC2626", ls="--", lw=1.35, alpha=0.78)

        ax_top.plot(xs, p_end, "-o", color="#DC2626", lw=2.0, ms=4.2, label="RG-Potato 涌现边界概率 p_bnd(字尾) [零空格/零分词器]")
        ax_top.axhline(0.5, color="#111827", ls=":", lw=1.2, alpha=0.7, label="粗粒化阈值 p = 0.5 (红虚线 = RG-Potato 实际切分点)")
        ax_top.set_xticks(xs)
        ax_top.set_xticklabels(chars, fontsize=9.8)
        ax_top.set_xlim(-0.6, len(chars) - 0.4)
        ax_top.set_ylim(-0.02, 1.08)
        ax_top.set_ylabel("边界概率 p_bnd")
        ax_top.set_title(
            "A. 零空格中文维基测试：RG-Potato 从 0..255 原始字节流自发涌现中文切分（蓝底=jieba参考词尾，红虚线=RG-Potato自动切分）",
            fontsize=11.4, fontweight="bold",
        )
        ax_top.grid(True, axis="y", alpha=0.25)
        ax_top.legend(loc="upper right", fontsize=8.8)

    # Panel B: Hierarchical Boundary Firing Rate across 6 UTF-8 & Chinese Linguistic Classes
    ax_b = fig.add_subplot(gs[1, 0])
    keys = ["CJK-Lead (B0)", "CJK-Cont1 (B1)", "Intra-Word (词内字)", "Word-End (词尾字)", "ZH-Punct (标点)", "Para/Doc (换行/篇尾)"]
    short_lbl = ["汉字B0\n(首字节)", "汉字B1\n(中字节)", "词内字尾\n(人|工前)", "词尾字尾\n(人工|后)", "中文标点\n(，。！？)", "换行/篇尾\n(\\n, eos)"]
    fire_rates = [audit["cat_stats"][k]["fire_rate"] * 100.0 for k in keys]
    p_means = [audit["cat_stats"][k]["p_mean"] * 100.0 for k in keys]
    x_pos = np.arange(len(keys))
    w = 0.36
    b1 = ax_b.bar(x_pos - w / 2, fire_rates, w, color="#DC2626", alpha=0.85, label="实际边界触发率 P(m=1) %")
    b2 = ax_b.bar(x_pos + w / 2, p_means, w, color="#059669", alpha=0.80, label="平均边界概率 mean(p_bnd) %")
    for rect, val in zip(b1, fire_rates):
        ax_b.text(rect.get_x() + rect.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#991B1B")
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(short_lbl, fontsize=8.6)
    ax_b.set_ylabel("触发率 / 概率 (%)")
    ax_b.set_ylim(0, max(108, max(fire_rates) + 14))
    ax_b.set_title(
        f"B. 零空格中文分层涌现审计 (字符完整率={audit['char_end_precision']*100:.1f}% vs 随机{audit['baseline_char_end_rate']*100:.1f}%)\n"
        f"UTF-8 3字节AUC={audit['auc_utf8_char_integrity']:.3f} | 纯汉字词尾vs词内AUC: p={audit['auc_zh_word_end_vs_intraword_p']:.3f}, Melt={audit['auc_zh_word_end_vs_intraword_melt']:.3f}",
        fontsize=9.6,
    )
    ax_b.grid(True, axis="y", alpha=0.25)
    ax_b.legend(fontsize=8.2, loc="upper left")

    # Panel C: 3-Way Unified Chinese Bits-Per-Byte (BPB) Extrapolation (1024 B -> 2048 B -> 4096 B)
    ax_c = fig.add_subplot(gs[1, 1])
    lens = [1024, 2048, 4096]
    y_rg = [res_rg["extrap"][str(L)]["bpb"] for L in lens]
    y_fix = [res_fix["extrap"][str(L)]["bpb"] for L in lens]
    y_bpe = [res_bpe["extrap"][str(L)]["bpb"] for L in lens]

    ax_c.plot(lens, y_fix, "-^", color="#6B7280", lw=2.0, ms=6.0, label=f"Fixed-6 静态分块 Potato (16.5M, 零分词器)")
    ax_c.plot(lens, y_bpe, "--s", color="#2563EB", lw=2.1, ms=5.8, label=f"中文 BPE-Potato v3.1 (16.5M, vocab=8192)")
    ax_c.plot(lens, y_rg, "-o", color="#DC2626", lw=2.7, ms=6.5, label=f"RG-Potato v1.0 动态TDGL粗粒化 (16.5M, 零分词器)")
    for xl, yr, yf, yb in zip(lens, y_rg, y_fix, y_bpe):
        ax_c.annotate(f"{yr:.3f}", (xl, yr), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.4, fontweight="bold", color="#991B1B")
        ax_c.annotate(f"{yf:.3f}", (xl, yf), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0, color="#374151")
        ax_c.annotate(f"{yb:.3f}", (xl, yb), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0, color="#1D4ED8")
    ax_c.set_xscale("log", base=2)
    ax_c.set_xticks(lens)
    ax_c.set_xticklabels(["1024 B\n(~340字, 1x)", "2048 B\n(~680字, 2x)", "4096 B\n(~1360字, 4x)"])
    ax_c.set_xlabel("上下文长度（原始中文 UTF-8 字节数）")
    ax_c.set_ylabel("验证集 BPB（Bits-Per-Byte，越低越好）")
    ax_c.set_title("C. 中文同参(16.5M)同字节(52.4M B)三方对决：BPB 1x -> 4x 外推", fontsize=10.2)
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(fontsize=8.2, loc="upper right")

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path("data/zh_wiki_bytes")
    out_dir = Path("runs/v31_rg_chinese")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print(f"{'#'*96}", flush=True)
    print("EXPERIMENT 19: ZERO-SPACE CHINESE UTF-8 ACID TEST — RG-POTATO vs FIXED-6 vs ZH BPE", flush=True)
    print(f"{'#'*96}", flush=True)

    meta = prepare_zh_wiki_dataset(data_dir)
    tr_bytes = np.memmap(data_dir / "train_bytes.bin", dtype=np.uint8, mode="r")
    va_bytes = np.memmap(data_dir / "val_bytes.bin", dtype=np.uint8, mode="r")
    tr_bpe = np.memmap(data_dir / "train_bpe.bin", dtype=np.uint16, mode="r")
    va_bpe = np.memmap(data_dir / "val_bpe.bin", dtype=np.uint16, mode="r")

    # 1. RG-Potato v1.0 (Zero-Tokenizer, Dynamic TDGL RG, target_ratio=6.0 B ~ 2 Chinese chars!)
    rg_model, res_rg = train_rg_chinese("RG-Potato v1.0 (ZH)", "rg_tdgl", tr_bytes, va_bytes, device, steps=1600, target_ratio=6.0)
    torch.save(rg_model.state_dict(), out_dir / "rg_potato_zh.pt")

    # Audit emergent zero-space Chinese segmentation right away!
    print(f"\n{'#'*96}", flush=True)
    print("ZERO-SPACE CHINESE EMERGENT SEGMENTATION AUDIT (0 SPACES, 0 TOKENIZER, 0 LABELS)", flush=True)
    print(f"{'#'*96}", flush=True)
    audit = audit_chinese_emergent_segmentation(rg_model, va_bytes, device)
    for k, v in audit["cat_stats"].items():
        print(f"  {k:22s} (n={v['count']:5d}) | P(cut)={v['fire_rate']*100:5.1f}% | mean(p)={v['p_mean']:.3f} | Melt={v['melt_mean']:.3f}", flush=True)
    print(
        f"\n  [UTF-8 Character Integrity] {audit['char_end_precision']*100:.2f}% of cuts land on valid UTF-8 char ends "
        f"(vs random {audit['baseline_char_end_rate']*100:.2f}%) | UTF-8 AUC = {audit['auc_utf8_char_integrity']:.4f}",
        flush=True,
    )
    print(
        f"  [ZERO-SPACE CHINESE WORD DISCOVERY (CJK-End ONLY)] Word-End vs Intra-Word ROC-AUC: "
        f"p_bnd = {audit['auc_zh_word_end_vs_intraword_p']:.4f} | TDGL Melt = {audit['auc_zh_word_end_vs_intraword_melt']:.4f}",
        flush=True,
    )
    print("\n  [Unsupervised Zero-Space Chinese Segmentation Examples]", flush=True)
    for idx, s in enumerate(audit["sample_cut_lines"]):
        print(f"    Ex {idx+1} [RG-Potato]: {s['rg_potato']}", flush=True)
        print(f"    Ex {idx+1} [jieba Ref]: {s['jieba_ref']}\n", flush=True)

    # Pure Raw-Byte Chinese Generation!
    print(f"{'#'*96}", flush=True)
    print("PURE ZERO-TOKENIZER RAW-BYTE CHINESE GENERATION (0..255 -> UTF-8)", flush=True)
    print(f"{'#'*96}", flush=True)
    zh_prompts = ["人工智能是一门研究", "中国历史悠久，", "地球是太阳系中"]
    gen_samples = []
    for idx, p in enumerate(zh_prompts):
        g_txt = generate_zh_raw_bytes(rg_model, p, device, max_new_bytes=210, temperature=0.72, seed=42 + idx)
        gen_samples.append({"prompt": p, "generated": g_txt})
        print(f"  [ZH Gen {idx+1}] {g_txt}\n", flush=True)

    del rg_model
    torch.cuda.empty_cache()

    # 2. Fixed-6-Patch Potato (Ablation Control: static 6-byte chunking, equal 16.5M params & 52.43M bytes!)
    fix_model, res_fix = train_rg_chinese("Fixed-6-Patch (ZH)", "fixed", tr_bytes, va_bytes, device, steps=1600, target_ratio=6.0)
    del fix_model
    torch.cuda.empty_cache()

    # 3. Matched 16.5M Chinese BPE-Potato v3.1 (vocab=8192, EXACT SAME 52.43M raw bytes!)
    res_bpe = train_zh_bpe_reference(
        tr_bpe, va_bpe, bpe_vocab=meta["bpe_vocab"], bytes_per_tok=meta["bytes_per_bpe_token_val"],
        device=device, target_raw_bytes=1600 * 8 * 4 * 1024,
    )

    plot_zh_results(res_rg, res_fix, res_bpe, audit, out_dir / "zh_rg_potato_segmentation.png")

    summary = {
        "total_minutes": (time.perf_counter() - t_all) / 60.0,
        "dataset_meta": meta,
        "rg_potato_zh": res_rg,
        "fixed6_potato_zh": res_fix,
        "bpe_potato_zh": res_bpe,
        "zh_segmentation_audit": {k: v for k, v in audit.items() if k != "plot_excerpt"},
        "zh_generation_samples": gen_samples,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nEXPERIMENT 19 (ZERO-SPACE CHINESE) COMPLETE in {summary['total_minutes']:.1f} min! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
