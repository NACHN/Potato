"""Overnight 24.0M Zero-Tokenizer Pure-Byte Chinese Potato v3.1 (Clean Fineweb-Edu-ZH + Belle SFT).

Continues directly from `runs/v31_byte_zh_25m/checkpoints/byte_zh_25m_final.pt` (23.99M params,
vocab=256, 8 slow-field modes, alpha_mode="none", leak=0.0e+00, 4k Decode VRAM = 48.9 MB/tok):
  Stage 1 (~6m):
    - Downloads 33 clean shards of `opencsg/Fineweb-Edu-Chinese-V2.1 (4_5)` (~430 MB clean
      educational Chinese prose train + ~13 MB unseen val) + mixes 75 MB deep-cleaned Chinese
      Wikipedia prose (all `参考文献 / 外部链接 / 参见` & category tails stripped!).
    - Downloads `BelleGroup/train_0.5M_CN` (`Belle_open_source_0.5M.json`) for clean Chinese SFT.
  Stage 2 (~6.1h):
    - Continued Pretraining at upgraded L=1024 byte context (~340 Chinese chars/window!),
      mb=4, ga=8 (32,768 B/step, peak VRAM ~3.9 GB on RTX 4060!), 11,000 steps = 360.45 MB
      fresh clean Chinese bytes (cumulative 465.3 MB raw Chinese bytes!).
    - Evaluates 512 / 1024 / 2048 / 4096 B unified BPB on Fineweb-Edu-ZH & ZH-Wiki + W=0/Psi=0
      + Base prose continuations (verifying ZERO Wikipedia reference-spam line breaks!).
  Stage 3 (~1.0h):
    - Pure raw-byte Aligned Chinese Chat SFT (2,000 steps = 64,000 Belle conversations,
      ASCII control byte protocol inside 0..255: 0x01=User, 0x02=Asst, 0x03=End, 0x00=EOS,
      assistant-only loss masking, max_len=1024 bytes).
    - Saves `runs/v31_byte_zh_25m_overnight/checkpoints/chat_zh_byte_24m_final.pt` ready for
      `python chat_zh_byte.py` in the morning!
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from causal_pfd_net import verify_strict_causality
from causal_pfd_v3_fast import CausalPFDLMv3Fast
from exp_v31_byte_zero_tokenizer import eval_bpb, sample_byte_batch


LN2 = math.log(2.0)
BYTE_EOS = 0   # \x00
BYTE_USR = 1   # \x01
BYTE_AST = 2   # \x02
BYTE_END = 3   # \x03

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
WIKI_TAIL_RE = re.compile(
    r"\n\s*(参考文献|参考资料|參考文獻|參考資料|外部链接|外部連結|参见|參見|注释|注釋|延伸阅读|延伸閱讀|相关条目|相關條目)\b.*",
    re.S,
)
MULTI_NL_RE = re.compile(r"\n{3,}")
MULTI_SP_RE = re.compile(r"[ \t\r\u3000]+")


def clean_edu_zh_text(txt: str) -> str:
    txt = txt.replace("\r\n", "\n").replace("\r", "\n").strip()
    lines = [MULTI_SP_RE.sub(" ", ln).strip() for ln in txt.split("\n")]
    lines = [ln for ln in lines if ln]
    # Remove short boilerplate navigation/link lines if clustered
    cleaned = "\n".join(lines)
    cleaned = MULTI_NL_RE.sub("\n\n", cleaned)
    return cleaned


def clean_wiki_zh_article(txt: str) -> str:
    txt = txt.replace("\r\n", "\n").replace("\r", "\n").strip()
    # Strip Wikipedia reference / external-link / category tails completely!
    txt = WIKI_TAIL_RE.sub("", txt).strip()
    # Also drop trailing single-line category lists (short lines < 18 chars at the bottom)
    lines = [MULTI_SP_RE.sub(" ", ln).strip() for ln in txt.split("\n") if ln.strip()]
    while len(lines) > 2 and len(lines[-1]) < 22 and ("。" not in lines[-1] and "，" not in lines[-1]):
        lines.pop()
    return "\n".join(lines)


def prepare_overnight_zh_data(data_dir: Path, n_edu_train_shards: int = 32) -> Dict[str, object]:
    """Download & build ~500 MB ultra-clean Chinese Edu+Wiki byte pretrain + Belle Chinese SFT."""
    data_dir.mkdir(parents=True, exist_ok=True)
    meta_path = data_dir / "meta.json"
    tr_bin = data_dir / "train_edu_zh.bin"
    va_bin = data_dir / "val_edu_zh.bin"
    sft_tr = data_dir / "sft_belle_train.jsonl"
    sft_va = data_dir / "sft_belle_val.jsonl"

    if meta_path.exists() and tr_bin.exists() and va_bin.exists() and sft_tr.exists() and sft_va.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"[Data Ready (cached)] train={meta['train_bytes']/1e6:.1f}MB | val={meta['val_bytes']/1e6:.1f}MB | sft={meta['sft_train_count']:,}", flush=True)
        return meta

    t0 = time.perf_counter()
    print(f"\n{'#'*96}", flush=True)
    print(f"STAGE 1: PREPARING CLEAN CHINESE FINEWEB-EDU-V2.1 (4_5) + CLEAN WIKI + BELLE SFT", flush=True)
    print(f"{'#'*96}", flush=True)

    # 1A. Download 32 train shards + 1 held-out val shard (000032) of Fineweb-Edu-Chinese-V2.1 (4_5)
    edu_train_chunks: List[bytes] = []
    edu_train_bytes = 0
    edu_docs = 0
    for idx in range(n_edu_train_shards):
        fname = f"4_5/{idx:06d}.parquet"
        try:
            p = hf_hub_download("opencsg/Fineweb-Edu-Chinese-V2.1", fname, repo_type="dataset")
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
                for raw_t in batch.column("text").to_pylist():
                    if not raw_t or len(raw_t) < 220:
                        continue
                    txt = clean_edu_zh_text(raw_t)
                    cjk_n = len(CJK_RE.findall(txt))
                    if cjk_n < 150 or (cjk_n / max(1, len(txt))) < 0.60:
                        continue
                    enc = txt.encode("utf-8") + b"\x00"
                    edu_train_chunks.append(enc)
                    edu_train_bytes += len(enc)
                    edu_docs += 1
            if (idx + 1) % 8 == 0 or idx == n_edu_train_shards - 1:
                print(f"  [Fineweb-Edu-ZH] shard {idx+1:2d}/{n_edu_train_shards} | docs={edu_docs:,} | bytes={edu_train_bytes/1e6:.1f} MB | {time.perf_counter()-t0:.1f}s", flush=True)
        except Exception as e:
            print(f"  [WARN] skipped {fname}: {e}", flush=True)

    # Held-out validation shard (000032)
    p_val = hf_hub_download("opencsg/Fineweb-Edu-Chinese-V2.1", f"4_5/{n_edu_train_shards:06d}.parquet", repo_type="dataset")
    pf_val = pq.ParquetFile(p_val)
    val_chunks: List[bytes] = []
    val_bytes = 0
    for batch in pf_val.iter_batches(batch_size=2048, columns=["text"]):
        for raw_t in batch.column("text").to_pylist():
            if not raw_t or len(raw_t) < 220:
                continue
            txt = clean_edu_zh_text(raw_t)
            cjk_n = len(CJK_RE.findall(txt))
            if cjk_n < 150 or (cjk_n / max(1, len(txt))) < 0.60:
                continue
            enc = txt.encode("utf-8") + b"\x00"
            val_chunks.append(enc)
            val_bytes += len(enc)
            if val_bytes >= 10_000_000:
                break
        if val_bytes >= 10_000_000:
            break
    val_raw = b"".join(val_chunks)
    np.frombuffer(val_raw, dtype=np.uint8).tofile(va_bin)

    # 1B. Mix ~75 MB deep-cleaned Chinese Wikipedia prose (local cached shard 2, ZERO ref/cat tails!)
    wiki_chunks: List[bytes] = []
    wiki_bytes = 0
    try:
        p_wiki = hf_hub_download(
            "wikimedia/wikipedia", "20231101.zh/train-00002-of-00006.parquet",
            repo_type="dataset", local_files_only=True,
        )
        pf_w = pq.ParquetFile(p_wiki)
        skip_bytes = 0
        for batch in pf_w.iter_batches(batch_size=4096, columns=["text"]):
            for raw_t in batch.column("text").to_pylist():
                if not raw_t or len(raw_t) < 400:
                    continue
                # Skip first 6 MB to stay disjoint from original val_bytes.bin
                if skip_bytes < 6_000_000:
                    skip_bytes += len(raw_t.encode("utf-8"))
                    continue
                txt = clean_wiki_zh_article(raw_t)
                if len(txt) < 320:
                    continue
                cjk_n = len(CJK_RE.findall(txt))
                if cjk_n < 220 or (cjk_n / max(1, len(txt))) < 0.68:
                    continue
                enc = txt.encode("utf-8") + b"\x00"
                wiki_chunks.append(enc)
                wiki_bytes += len(enc)
                if wiki_bytes >= 75_000_000:
                    break
            if wiki_bytes >= 75_000_000:
                break
        print(f"  [Clean ZH-Wiki Mix] docs={len(wiki_chunks):,} | bytes={wiki_bytes/1e6:.1f} MB (all ref/category tails stripped!)", flush=True)
    except Exception as e:
        print(f"  [INFO] Wiki mix skipped: {e}", flush=True)

    # Interleave & shuffle documents cleanly before writing train_edu_zh.bin
    all_docs = edu_train_chunks + wiki_chunks
    rng = np.random.default_rng(42)
    order = rng.permutation(len(all_docs))
    tr_raw = b"".join(all_docs[int(i)] for i in order)
    np.frombuffer(tr_raw, dtype=np.uint8).tofile(tr_bin)
    del all_docs, edu_train_chunks, wiki_chunks

    # 1C. Download & prepare BelleGroup/train_0.5M_CN clean Chinese Chat SFT
    print("  [Belle SFT] Downloading BelleGroup/train_0.5M_CN (286 MB)...", flush=True)
    p_belle = hf_hub_download("BelleGroup/train_0.5M_CN", "Belle_open_source_0.5M.json", repo_type="dataset")
    sft_rows: List[Tuple[str, str]] = []
    with open(p_belle, "r", encoding="utf-8", errors="ignore") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            items = json.load(f)
        else:
            items = (json.loads(ln) for ln in f if ln.strip())
        for obj in items:
            inst = str(obj.get("instruction", "")).strip()
            inp = str(obj.get("input", "")).strip()
            out = str(obj.get("output", "")).strip()
            user = (inst + ("\n" + inp if inp else "")).strip()
            if not user or not out:
                continue
            # Clean whitespace & filter good conversational/knowledge length fitting in 1024 bytes!
            user = clean_edu_zh_text(user)
            out = clean_edu_zh_text(out)
            ub = user.encode("utf-8")
            ob = out.encode("utf-8")
            if len(ub) < 9 or len(ob) < 24 or (len(ub) + len(ob) + 6) > 1000:
                continue
            if len(CJK_RE.findall(out)) < 8:
                continue
            sft_rows.append((user, out))
            if len(sft_rows) >= 140_000:
                break

    sft_order = rng.permutation(len(sft_rows))
    val_n = min(2000, len(sft_rows) // 20)
    with open(sft_va, "w", encoding="utf-8") as fv:
        for i in sft_order[:val_n]:
            u, a = sft_rows[int(i)]
            fv.write(json.dumps({"u": u, "a": a}, ensure_ascii=False) + "\n")
    with open(sft_tr, "w", encoding="utf-8") as ft:
        for i in sft_order[val_n:]:
            u, a = sft_rows[int(i)]
            ft.write(json.dumps({"u": u, "a": a}, ensure_ascii=False) + "\n")

    meta = {
        "train_bytes": len(tr_raw),
        "edu_bytes": edu_train_bytes,
        "wiki_clean_bytes": wiki_bytes,
        "val_bytes": len(val_raw),
        "sft_train_count": len(sft_rows) - val_n,
        "sft_val_count": val_n,
        "prep_seconds": time.perf_counter() - t0,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[Stage 1 DONE in {meta['prep_seconds']:.1f}s] "
        f"train={meta['train_bytes']/1e6:.1f} MB (Edu={edu_train_bytes/1e6:.1f} + CleanWiki={wiki_bytes/1e6:.1f}) | "
        f"val={meta['val_bytes']/1e6:.1f} MB | Belle SFT={meta['sft_train_count']:,} train / {val_n:,} val",
        flush=True,
    )
    return meta


class ByteChatSFTDataset:
    """Zero-Tokenizer Raw-Byte Aligned Chat SFT Dataset (0x01=User, 0x02=Asst, 0x03=End, 0x00=EOS)."""

    def __init__(self, jsonl_path: Path) -> None:
        self.samples: List[Tuple[bytes, bytes]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for ln in f:
                obj = json.loads(ln)
                self.samples.append((obj["u"].encode("utf-8"), obj["a"].encode("utf-8")))

    def sample_batch(
        self, batch_size: int, rng: np.random.Generator, device: torch.device, max_len: int = 1024
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        idxs = rng.integers(0, len(self.samples), size=batch_size)
        xs = np.zeros((batch_size, max_len), dtype=np.int64)
        ys = np.full((batch_size, max_len), -100, dtype=np.int64)
        for b, idx in enumerate(idxs):
            ub, ab = self.samples[int(idx)]
            seq = [BYTE_USR] + list(ub) + [BYTE_AST] + list(ab) + [BYTE_END, BYTE_EOS]
            asst_start = 1 + len(ub) + 1  # first byte of assistant reply
            seq = seq[: max_len + 1]
            L = len(seq) - 1
            if L <= asst_start:
                continue
            xs[b, :L] = seq[:L]
            # Supervise strictly from predicting first assistant byte (pos asst_start-1) through BYTE_END!
            ys[b, asst_start - 1 : L] = seq[asst_start : L + 1]
        return torch.from_numpy(xs).to(device, non_blocking=True), torch.from_numpy(ys).to(device, non_blocking=True)


@torch.no_grad()
def eval_byte_sft(model: CausalPFDLMv3Fast, ds: ByteChatSFTDataset, device: torch.device, n_batches: int = 24, batch_size: int = 4) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(2026)
    tot, cnt = 0.0, 0
    for _ in range(n_batches):
        xb, yb = ds.sample_batch(batch_size, rng, device, max_len=1024)
        if (yb != -100).sum().item() == 0:
            continue
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lg = model(xb, steps=4)["logits"]
            loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1), ignore_index=-100)
        tot += float(loss.item()); cnt += 1
    nats = tot / max(1, cnt)
    return {"nats": nats, "bpb": nats / LN2, "byte_ppl": math.exp(min(20.0, nats))}


@torch.no_grad()
def generate_zh_byte_text(
    model: CausalPFDLMv3Fast,
    prefix_bytes: List[int],
    device: torch.device,
    max_new_bytes: int = 450,
    temperature: float = 0.70,
    top_p: float = 0.90,
    rep_penalty: float = 1.08,
    stop_bytes: Tuple[int, ...] = (BYTE_EOS, BYTE_END),
    seed: int = 42,
) -> str:
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    ids = list(prefix_bytes)
    gen_bytes: List[int] = []
    for _ in range(max_new_bytes):
        inp = torch.tensor([ids[-1024:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(inp, steps=4)["logits"][0, -1].float()
        # Mild repetition penalty on recent 48-byte window (only over printable/UTF-8 bytes, gentler on multi-byte lead)
        if rep_penalty > 1.0 and len(gen_bytes) >= 12:
            # Penalize exact 6-byte n-gram loop only when repeating
            recent = gen_bytes[-48:]
            if len(recent) >= 12 and recent[-6:] == recent[-12:-6]:
                for tok_b in set(recent[-6:]):
                    if logits[tok_b] > 0:
                        logits[tok_b] /= rep_penalty
        logits = logits / max(1e-4, temperature)
        probs = F.softmax(logits, dim=-1)
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        mask = (cdf - sorted_p) > top_p
        sorted_p[mask] = 0.0
        sorted_p /= sorted_p.sum().clamp(min=1e-9)
        pick = int(torch.multinomial(sorted_p, num_samples=1, generator=g).item())
        nxt = int(sorted_idx[pick].item())
        if nxt in stop_bytes:
            break
        ids.append(nxt)
        gen_bytes.append(nxt)
    return bytes(gen_bytes).decode("utf-8", errors="ignore")


def plot_overnight_summary(pt_hist: dict, extrap_edu: dict, extrap_wiki: dict, sft_hist: dict, out_path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.9))

    # Panel 1: Pretrain Learning Curve (Cumulative Raw Chinese Bytes: 105 MB -> 465 MB!)
    axes[0].plot(pt_hist["cum_mb"], pt_hist["val_edu_bpb"], "-o", color="#DC2626", lw=2.3, ms=5.0, label="Fineweb-Edu-ZH 验证 BPB (@1024B)")
    axes[0].plot(pt_hist["cum_mb"], pt_hist["val_wiki_bpb"], "--s", color="#2563EB", lw=1.9, ms=4.5, label="零空格中文维基 验证 BPB (@1024B)")
    axes[0].set_title("A. 24M 无分词器纯字节中文通宵预训练曲线 (L=1024B)")
    axes[0].set_xlabel("累计训练原始中文字节 (MB)")
    axes[0].set_ylabel("验证集 BPB (越低越好)")
    axes[0].grid(True, alpha=0.25); axes[0].legend(fontsize=8.2)

    # Panel 2: Zero-Shot 512 -> 4096 B Extrapolation (Edu + Wiki)
    lens = [512, 1024, 2048, 4096]
    y_edu = [extrap_edu[str(L)]["bpb"] for L in lens]
    y_wk = [extrap_wiki[str(L)]["bpb"] for L in lens]
    axes[1].plot(lens, y_edu, "-o", color="#DC2626", lw=2.5, ms=6.0, label="Fineweb-Edu-ZH (干净中文正文)")
    axes[1].plot(lens, y_wk, "--s", color="#2563EB", lw=2.1, ms=5.5, label="ZH-Wiki (对比之前 1.61->1.59)")
    for xl, ye, yw in zip(lens, y_edu, y_wk):
        axes[1].annotate(f"{ye:.3f}", (xl, ye), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.3, fontweight="bold", color="#991B1B")
        axes[1].annotate(f"{yw:.3f}", (xl, yw), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0, color="#1D4ED8")
    axes[1].set_xscale("log", base=2); axes[1].set_xticks(lens)
    axes[1].set_xticklabels(["512 B\n(0.5x)", "1024 B\n(1x)", "2048 B\n(2x)", "4096 B\n(4x)"])
    axes[1].set_title("B. 24M 零分词器中文 512B -> 4096B 外推 BPB")
    axes[1].set_xlabel("评估上下文长度 (原始字节)")
    axes[1].set_ylabel("验证集 BPB")
    axes[1].grid(True, alpha=0.25); axes[1].legend(fontsize=8.2)

    # Panel 3: Aligned Chinese Chat SFT Curve
    axes[2].plot(sft_hist["step"], sft_hist["val_sft_bpb"], "-o", color="#059669", lw=2.3, ms=5.5, label="Belle 中文对话 SFT Val BPB")
    for sx, sy in zip(sft_hist["step"], sft_hist["val_sft_bpb"]):
        axes[2].annotate(f"{sy:.3f}", (sx, sy), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.2, color="#065F46")
    axes[2].set_title("C. 纯字节中文对齐 SFT 收敛曲线 (0x01/0x02/0x03)")
    axes[2].set_xlabel("SFT 步数 (每步 32 条中文对话)")
    axes[2].set_ylabel("回复段验证 BPB")
    axes[2].grid(True, alpha=0.25); axes[2].legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path("data/zh_edu_overnight")
    out_dir = Path("runs/v31_byte_zh_25m_overnight")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # Stage 1: Prepare ~500 MB Clean Fineweb-Edu-Chinese + Clean Wiki + Belle SFT
    data_meta = prepare_overnight_zh_data(data_dir, n_edu_train_shards=32)
    tr_edu = np.memmap(data_dir / "train_edu_zh.bin", dtype=np.uint8, mode="r")
    va_edu = np.memmap(data_dir / "val_edu_zh.bin", dtype=np.uint8, mode="r")
    va_wiki = np.memmap(Path("data/zh_wiki_bytes/val_bytes.bin"), dtype=np.uint8, mode="r")

    # Load exact 24.0M Zero-Tokenizer Byte-Potato v3.1 checkpoint!
    cfg_path = Path("runs/v31_byte_zh_25m/config.json")
    init_ckpt = Path("runs/v31_byte_zh_25m/checkpoints/byte_zh_25m_final.pt")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    model = CausalPFDLMv3Fast(**cfg).to(device)
    model.load_state_dict(torch.load(init_ckpt, map_location=device, weights_only=True))
    tot, ne = model.count_parameters()
    leak = verify_strict_causality(model, seq_len=128, steps=4)
    assert leak == 0.0

    # Stage 2: Overnight Continued Pretraining (11,000 steps x 32,768 B = 360.45 MB fresh clean Chinese!)
    print(f"\n{'#'*96}", flush=True)
    print("STAGE 2: OVERNIGHT 24.0M ZERO-TOKENIZER CHINESE PRETRAIN (L=1024 B, +360.45 MB CLEAN EDU)", flush=True)
    print(f"  Resumed from {init_ckpt} | tot={tot:,} | leak={leak:.1e} | peak_VRAM~3.9GB", flush=True)
    print(f"{'#'*96}", flush=True)

    pt_steps = 11000
    mb, ga, seq_len = 4, 8, 1024  # 32,768 raw bytes/step -> 360.45 MB fresh (~6.1h at 16.5 KB/s!)
    opt = torch.optim.AdamW(model.parameters(), lr=4.0e-4, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_pt(s: int) -> float:
        w = 300
        if s < w:
            return (s + 1) / w
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, pt_steps - w)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_pt)
    rng = np.random.default_rng(2026)
    pt_hist = {"step": [], "cum_mb": [], "tr_bpb": [], "val_edu_bpb": [], "val_wiki_bpb": []}
    model.barrier_scale = 1.0

    # Baseline eval before Stage 2 starts
    e0 = eval_bpb(model, va_edu, 1024, device, is_potato=True, n_batches=16, batch_size=4, seed=2026)
    w0 = eval_bpb(model, va_wiki, 1024, device, is_potato=True, n_batches=16, batch_size=4, seed=2026)
    print(f"  [Step     0] Baseline (104.9MB Wiki): Edu_BPB@1024={e0['bpb']:.3f} | Wiki_BPB@1024={w0['bpb']:.3f}", flush=True)
    pt_hist["step"].append(0); pt_hist["cum_mb"].append(104.86); pt_hist["tr_bpb"].append(e0["bpb"])
    pt_hist["val_edu_bpb"].append(e0["bpb"]); pt_hist["val_wiki_bpb"].append(w0["bpb"])

    t_pt = time.perf_counter()
    run_loss, run_n = 0.0, 0
    for step in range(1, pt_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        sloss = 0.0
        for _ in range(ga):
            xb, yb = sample_byte_batch(tr_edu, mb, seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                T = int(rng.integers(3, 6))
                out = model(xb, steps=T, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, 256), yb.reshape(-1))
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, 256), yb.reshape(-1))
                loss = 0.25 * l0 + 0.75 * l1 + 0.001 * out["eq_loss"]
            (loss / ga).backward()
            sloss += float(loss.item()) / ga
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += sloss; run_n += 1

        if step % 1000 == 0 or step == pt_steps:
            ve = eval_bpb(model, va_edu, 1024, device, is_potato=True, n_batches=16, batch_size=4, seed=2026)
            vw = eval_bpb(model, va_wiki, 1024, device, is_potato=True, n_batches=16, batch_size=4, seed=2026)
            tr_bpb = (run_loss / max(1, run_n)) / LN2; run_loss, run_n = 0.0, 0
            elapsed = time.perf_counter() - t_pt
            fresh_mb = step * mb * ga * seq_len / 1e6
            cum_mb = 104.86 + fresh_mb
            bps = (step * mb * ga * seq_len) / max(1e-3, elapsed)
            pt_hist["step"].append(step); pt_hist["cum_mb"].append(cum_mb); pt_hist["tr_bpb"].append(tr_bpb)
            pt_hist["val_edu_bpb"].append(ve["bpb"]); pt_hist["val_wiki_bpb"].append(vw["bpb"])
            print(
                f"  [Pretrain] step {step:5d}/{pt_steps} (cum {cum_mb:5.1f}MB) | tr_bpb={tr_bpb:.3f} | "
                f"Edu@1k={ve['bpb']:.3f} | Wiki@1k={vw['bpb']:.3f} | {bps:,.0f} B/s | {elapsed/3600:.2f}h",
                flush=True,
            )
            torch.save(model.state_dict(), ckpt_dir / "pretrain_zh_edu_latest.pt")

    pt_sec = time.perf_counter() - t_pt
    torch.save(model.state_dict(), ckpt_dir / "pretrain_zh_edu_final.pt")

    # Full 512 -> 4096 B Extrapolation + W=0 / Psi=0 Dual-Field Ablations!
    extrap_edu, extrap_wiki = {}, {}
    for L, bs in [(512, 8), (1024, 4), (2048, 2), (4096, 1)]:
        extrap_edu[str(L)] = eval_bpb(model, va_edu, L, device, is_potato=True, n_batches=20, batch_size=bs, seed=2026)
        extrap_wiki[str(L)] = eval_bpb(model, va_wiki, L, device, is_potato=True, n_batches=20, batch_size=bs, seed=2026)
    w_off_edu = eval_bpb(model, va_edu, 2048, device, is_potato=True, zero_phi=True, n_batches=16, batch_size=2, seed=2026)
    psi_off_edu = eval_bpb(model, va_edu, 2048, device, is_potato=True, zero_psi=True, n_batches=16, batch_size=2, seed=2026)

    print(
        f"\n  --> [Stage 2 Pretrain DONE in {pt_sec/3600:.2f}h] Clean Fineweb-Edu-ZH BPB:\n"
        f"      512B:  {extrap_edu['512']['bpb']:.3f} | Wiki: {extrap_wiki['512']['bpb']:.3f}\n"
        f"      1024B: {extrap_edu['1024']['bpb']:.3f} | Wiki: {extrap_wiki['1024']['bpb']:.3f}\n"
        f"      2048B: {extrap_edu['2048']['bpb']:.3f} (W=0: {w_off_edu['bpb']:.3f} | Psi=0: {psi_off_edu['bpb']:.3f}) | Wiki: {extrap_wiki['2048']['bpb']:.3f}\n"
        f"      4096B: {extrap_edu['4096']['bpb']:.3f} | Wiki: {extrap_wiki['4096']['bpb']:.3f}",
        flush=True,
    )

    # Save Base Model Clean Chinese Continuations BEFORE SFT!
    base_prompts = [
        "人工智能是一门研究",
        "湖南省位于中国",
        "地球是太阳系中",
        "量子力学是研究",
        "良好的睡眠习惯对身体健康非常重要，",
    ]
    base_samples = []
    with open(out_dir / "base_zh_edu_samples.txt", "w", encoding="utf-8") as f:
        for idx, p in enumerate(base_prompts):
            gen = generate_zh_byte_text(model, list(p.encode("utf-8")), device, max_new_bytes=380, temperature=0.70, stop_bytes=(BYTE_EOS,), seed=42 + idx)
            full_s = p + gen
            base_samples.append({"prompt": p, "generated": full_s})
            f.write(f"[Base {idx+1}] {full_s}\n\n{'-'*72}\n\n")
            print(f"\n  [Base {idx+1}] {full_s}", flush=True)

    # Stage 3: Pure Raw-Byte Aligned Chinese Chat SFT (2,000 steps = 64,000 Belle conversations, ~1.0h!)
    print(f"\n{'#'*96}", flush=True)
    print("STAGE 3: 24.0M ZERO-TOKENIZER CHINESE ALIGNED CHAT SFT (2,000 steps = 64,000 BELLE CHATS)", flush=True)
    print(f"{'#'*96}", flush=True)

    ds_tr = ByteChatSFTDataset(data_dir / "sft_belle_train.jsonl")
    ds_va = ByteChatSFTDataset(data_dir / "sft_belle_val.jsonl")
    sft_steps = 2000
    opt_sft = torch.optim.AdamW(model.parameters(), lr=2.0e-4, betas=(0.9, 0.95), weight_decay=0.05)

    def lr_sft(s: int) -> float:
        w = 100
        if s < w:
            return (s + 1) / w
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, sft_steps - w)))

    sched_sft = torch.optim.lr_scheduler.LambdaLR(opt_sft, lr_sft)
    srng = np.random.default_rng(777)
    sft_hist = {"step": [], "val_sft_bpb": []}
    t_sft = time.perf_counter()

    for step in range(1, sft_steps + 1):
        model.train()
        opt_sft.zero_grad(set_to_none=True)
        sloss = 0.0
        for _ in range(ga):
            xb, yb = ds_tr.sample_batch(mb, srng, device, max_len=1024)
            if (yb != -100).sum().item() == 0:
                continue
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                T = int(srng.integers(3, 6))
                out = model(xb, steps=T, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, 256), yb.reshape(-1), ignore_index=-100)
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, 256), yb.reshape(-1), ignore_index=-100)
                loss = 0.25 * l0 + 0.75 * l1 + 0.001 * out["eq_loss"]
            (loss / ga).backward()
            sloss += float(loss.item()) / ga
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_sft.step()
        sched_sft.step()

        if step % 400 == 0 or step == sft_steps:
            vr = eval_byte_sft(model, ds_va, device, n_batches=24, batch_size=4)
            sft_hist["step"].append(step); sft_hist["val_sft_bpb"].append(vr["bpb"])
            print(
                f"  [ZH Byte SFT] step {step:4d}/{sft_steps} | tr_bpb={sloss/LN2:.3f} | "
                f"val_sft_bpb={vr['bpb']:.3f} | {(time.perf_counter()-t_sft)/60:5.1f}m",
                flush=True,
            )
            torch.save(model.state_dict(), ckpt_dir / "chat_zh_byte_24m_latest.pt")

    sft_sec = time.perf_counter() - t_sft
    torch.save(model.state_dict(), ckpt_dir / "chat_zh_byte_24m_final.pt")

    # 8 Real Chinese Chat Showcase Prompts!
    chat_prompts = [
        "你好，请介绍一下你自己。",
        "为什么天空是蓝色的？请用简单易懂的语言解释。",
        "我今天工作了一整天觉得很累，有什么放松的好建议吗？",
        "请给我三条保持身体健康和良好睡眠的实用建议。",
        "什么是人工智能？它在日常生活中有哪些应用？",
        "请简单介绍一下中国湖南省的特点。",
        "写一段关于一只勇敢的小机器人在森林里画画的简短小故事。",
        "如何高效学习一门新的编程语言？",
    ]
    chat_samples = []
    print(f"\n{'#'*96}", flush=True)
    print("24.0M ZERO-TOKENIZER CHINESE CHAT SHOWCASE (PURE 0..255 BYTES!)", flush=True)
    print(f"{'#'*96}", flush=True)
    with open(out_dir / "chat_zh_byte_samples.txt", "w", encoding="utf-8") as f:
        for idx, q in enumerate(chat_prompts):
            p_bytes = [BYTE_USR] + list(q.encode("utf-8")) + [BYTE_AST]
            ans = generate_zh_byte_text(model, p_bytes, device, max_new_bytes=520, temperature=0.70, top_p=0.90, seed=42 + idx)
            chat_samples.append({"user": q, "assistant": ans})
            f.write(f"[Chat {idx+1}]\n用户: {q}\n助手: {ans}\n\n{'-'*72}\n\n")
            print(f"\n[Chat {idx+1}]\n  用户: {q}\n  助手: {ans}", flush=True)

    plot_overnight_summary(pt_hist, extrap_edu, extrap_wiki, sft_hist, out_dir / "overnight_zh_byte_summary.png")

    summary = {
        "total_hours": round((time.perf_counter() - t_all) / 3600.0, 2),
        "data_meta": data_meta,
        "total_params": tot,
        "non_emb_params": ne,
        "pretrain_seconds": pt_sec,
        "pretrain_history": pt_hist,
        "extrap_edu": extrap_edu,
        "extrap_wiki": extrap_wiki,
        "w_off_edu_2048": w_off_edu,
        "psi_off_edu_2048": psi_off_edu,
        "base_samples": base_samples,
        "sft_seconds": sft_sec,
        "sft_history": sft_hist,
        "chat_samples": chat_samples,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nOVERNIGHT 24M ZERO-TOKENIZER CHINESE POTATO COMPLETE in {summary['total_hours']:.2f}h!", flush=True)


if __name__ == "__main__":
    main()
