"""Experiment 21: 25M Zero-Tokenizer Native Byte-Potato v3.1 (Chinese, 105M Raw UTF-8 Bytes).

Scales up our strictly unconstrained Zero-Tokenizer Byte-Potato v3.1 (vocab=256,
ZERO tokenizer, ZERO spaces, ZERO target_ratio, ZERO ratio_loss, ZERO alpha!):
  - Model: ~25.0M params (24.9M non-emb dynamical core — matching 35M English LLM's h_state=640,
    d_psi=96, n_field_heads=8, field_dim=64, with 8 identically-initialized slow-field modes!)
  - Data:  104.86M raw zero-space Chinese UTF-8 bytes (~35M Chinese chars, 4x Exp 20!),
    drawn from locally cached Chinese Wikipedia shard 2 (keeping the EXACT SAME unseen 5 MB
    val_bytes.bin as Exp 19 & Exp 20 for 100% apples-to-apples BPB comparison against
    16M Chinese BPE-Potato v3.1: 1.691 / 1.702 / 1.731 BPB!).
  - Evaluates:
      1) 512 B (1x) -> 1024 B (2x) -> 2048 B (4x) -> 4096 B (8x) unified Chinese BPB + W=0/Psi=0;
      2) Spontaneous 8-Mode Slow-Field Timescale Spectrum (byte -> char -> word -> phrase -> doc);
      3) Persistent Excitation (H_right) Identifiability Law & Frequency-binned Word-Boundary AUC;
      4) Pure raw-byte (0..255 -> UTF-8) Chinese encyclopedic text generation on 6 prompts!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import jieba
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
from diagnostics import linear_cka
from exp_v31_byte_zero_tokenizer import eval_bpb, roc_auc_binary, sample_byte_batch
from exp_v31_rg_chinese import CJK_RE, MULTI_NL_RE, SPACE_RE, ZH_PUNCT
from exp_v31_zh_identifiability import (
    build_chinese_branching_entropy_table,
    pearson_corr,
    spearman_corr,
)


LN2 = math.log(2.0)


def ensure_150m_zh_train_bytes(data_dir: Path, val_bytes_target: int = 5_000_000, train_bytes_target: int = 150_000_000) -> Path:
    """Extract 150 MB zero-space Chinese train bytes from cached shard 2, strictly disjoint from val_bytes.bin."""
    out_path = data_dir / "train_bytes_150m.bin"
    if out_path.exists() and out_path.stat().st_size > 100_000_000:
        print(f"[ZH 150M Data] Using cached {out_path} ({out_path.stat().st_size/1e6:.2f} MB)", flush=True)
        return out_path

    t0 = time.perf_counter()
    parquet_path = hf_hub_download(
        repo_id="wikimedia/wikipedia",
        filename="20231101.zh/train-00002-of-00006.parquet",
        repo_type="dataset",
        local_files_only=True,
    )
    pf = pq.ParquetFile(parquet_path)
    va_b_cnt, tr_b_cnt = 0, 0
    tr_chunks: List[bytes] = []
    done = False

    for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
        for raw_txt in batch.column("text").to_pylist():
            if not raw_txt or len(raw_txt) < 180:
                continue
            txt = SPACE_RE.sub("", raw_txt.strip())
            txt = MULTI_NL_RE.sub("\n", txt)
            cjk_n = len(CJK_RE.findall(txt))
            if cjk_n < 120 or (cjk_n / max(1, len(txt))) < 0.68:
                continue
            enc = txt.encode("utf-8") + b"\x00"
            if va_b_cnt < val_bytes_target:
                # Exact same prefix articles reserved for val_bytes.bin -> ZERO train/val overlap!
                va_b_cnt += len(enc)
            elif tr_b_cnt < train_bytes_target:
                tr_chunks.append(enc)
                tr_b_cnt += len(enc)
            else:
                done = True
                break
        if done:
            break

    raw = b"".join(tr_chunks)
    assert b" " not in raw, "ASCII space leaked!"
    np.frombuffer(raw, dtype=np.uint8).tofile(out_path)
    print(f"[ZH 150M Data Ready in {time.perf_counter()-t0:.1f}s] {len(raw)/1e6:.2f} MB zero-space Chinese bytes (0 val overlap!)", flush=True)
    return out_path


@torch.no_grad()
def generate_zh_bytes_native(
    model: CausalPFDLMv3Fast,
    prompt_zh: str,
    device: torch.device,
    max_new_bytes: int = 300,
    temperature: float = 0.72,
    top_p: float = 0.92,
    seed: int = 42,
) -> str:
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    ids = list(prompt_zh.encode("utf-8"))
    for _ in range(max_new_bytes):
        inp = torch.tensor([ids[-512:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(inp, steps=4)["logits"][0, -1].float() / temperature
        probs = F.softmax(logits, dim=-1)
        # Nucleus (top-p) sampling for clean UTF-8 generation
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        mask = (cdf - sorted_p) > top_p
        sorted_p[mask] = 0.0
        sorted_p /= sorted_p.sum().clamp(min=1e-9)
        pick = int(torch.multinomial(sorted_p, num_samples=1, generator=g).item())
        nxt = int(sorted_idx[pick].item())
        if nxt == 0:
            break
        ids.append(nxt)
    return bytes(ids).decode("utf-8", errors="ignore")


@torch.no_grad()
def audit_8modes_and_pe(
    model: CausalPFDLMv3Fast,
    val_bytes: np.memmap,
    h_right: Dict[str, float],
    cnt_map: Dict[str, int],
    device: torch.device,
) -> Dict[str, object]:
    """Comprehensive 8-mode spontaneous timescale dissection + PE identifiability audit."""
    model.eval()
    n_modes = model.n_psi_heads
    raw_all = bytes(val_bytes[:120_000])
    articles = [a.decode("utf-8", errors="ignore") for a in raw_all.split(b"\x00") if len(a) > 250][:45]

    cats = ["B0 首字节", "B1 中字节", "词内字尾", "词尾字尾", "中文标点", "换行/篇尾"]
    vals = {c: [[] for _ in range(n_modes)] for c in cats}
    all_a = [[] for _ in range(n_modes)]
    dpsi_cats = {c: [] for c in cats}

    pe_h, pe_cnt, pe_we = [], [], []
    pe_melt_modes = [[] for _ in range(n_modes)]
    pe_dpsi, pe_ent = [], []
    cka_p, cka_x, cka_z, sv_list = [], [], [], []

    for a_idx, art in enumerate(articles):
        b = art.encode("utf-8")[:512]
        while len(b) > 64 and (b[-1] & 0xC0) == 0x80:
            b = b[:-1]
        txt = b.decode("utf-8", errors="ignore")
        b = txt.encode("utf-8") + b"\x00"
        L = len(b)
        if L < 96:
            continue
        xb = torch.tensor(list(b), dtype=torch.long, device=device).unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            d = model(xb, steps=4, return_diagnostics=True)
        ret = d["ret_final"][0].float().cpu().numpy()       # [L, n_modes]
        melt = 1.0 - ret
        psi = d["psi_final"][0].float().cpu().numpy()
        dpsi = np.zeros(L, dtype=np.float32)
        dpsi[1:] = np.linalg.norm(psi[1:] - psi[:-1], axis=-1)
        probs = F.softmax(d["logits"][0].float(), dim=-1)
        ent = -(probs * probs.clamp(min=1e-9).log2()).sum(dim=-1).cpu().numpy()

        for h in range(n_modes):
            all_a[h].extend(ret[4:, h].tolist())
        if a_idx < 8:
            cka_p.append(d["psi_final"][0].float().cpu())
            cka_x.append(d["x_final"][0].float().cpu())
            cka_z.append(d["z_invar"][0].float().cpu())
            sv_list.append(torch.linalg.svdvals(d["w_final"].float()).cpu().numpy().reshape(-1))

        bp = 0
        prev_ch = ""
        for w in jieba.cut(txt):
            for ci, ch in enumerate(w):
                nb = len(ch.encode("utf-8"))
                is_cjk = bool(CJK_RE.match(ch))
                is_we = (ci == len(w) - 1)
                is_p = (ch in ZH_PUNCT)
                for j in range(nb):
                    pos = bp + j
                    if pos <= 3 or pos >= L:
                        continue
                    ck = None
                    if is_cjk and nb == 3:
                        if j == 0:
                            ck = "B0 首字节"
                        elif j == 1:
                            ck = "B1 中字节"
                        else:
                            ck = "词尾字尾" if is_we else "词内字尾"
                            bg = prev_ch + ch
                            if len(bg) == 2 and bg in h_right:
                                pe_h.append(h_right[bg])
                                pe_cnt.append(cnt_map[bg])
                                pe_we.append(1 if is_we else 0)
                                pe_dpsi.append(float(dpsi[pos]))
                                pe_ent.append(float(ent[pos]))
                                for h in range(n_modes):
                                    pe_melt_modes[h].append(float(melt[pos, h]))
                    elif is_p and j == nb - 1:
                        ck = "中文标点"
                    elif ch == "\n":
                        ck = "换行/篇尾"
                    if ck:
                        dpsi_cats[ck].append(float(dpsi[pos]))
                        for h in range(n_modes):
                            vals[ck][h].append(float(melt[pos, h]))
                prev_ch = ch
                bp += nb
        if bp < L and b[bp] == 0:
            dpsi_cats["换行/篇尾"].append(float(dpsi[bp]))
            for h in range(n_modes):
                vals["换行/篇尾"][h].append(float(melt[bp, h]))

    # Compute per-mode timescale tau & word/UTF-8 AUCs
    mode_summary = []
    for h in range(n_modes):
        ma = float(np.mean(all_a[h]))
        tau = -1.0 / math.log(max(1e-6, min(0.9999, ma)))
        iw = np.asarray(vals["词内字尾"][h])
        we = np.asarray(vals["词尾字尾"][h])
        in_u = np.asarray(vals["B0 首字节"][h] + vals["B1 中字节"][h])
        end_u = np.asarray(vals["词内字尾"][h] + vals["词尾字尾"][h] + vals["中文标点"][h])
        auc_w = roc_auc_binary(np.concatenate([iw, we]), np.concatenate([np.zeros(len(iw)), np.ones(len(we))]))
        auc_u = roc_auc_binary(np.concatenate([in_u, end_u]), np.concatenate([np.zeros(len(in_u)), np.ones(len(end_u))]))
        mode_summary.append({
            "mode": h,
            "mean_a": ma,
            "tau_bytes": tau,
            "tau_chars": tau / 3.0,
            "auc_utf8": auc_u,
            "auc_word": auc_w,
            "cat_means": {c: float(np.mean(vals[c][h])) for c in cats},
        })

    # Mean melt & dPsi overall word AUC + best word mode + slowest phrase mode
    iw_d = np.asarray(dpsi_cats["词内字尾"]); we_d = np.asarray(dpsi_cats["词尾字尾"])
    auc_word_dpsi = roc_auc_binary(np.concatenate([iw_d, we_d]), np.concatenate([np.zeros(len(iw_d)), np.ones(len(we_d))]))

    pe_h_a = np.asarray(pe_h); pe_cnt_a = np.asarray(pe_cnt); pe_we_a = np.asarray(pe_we)
    pe_dpsi_a = np.asarray(pe_dpsi); pe_ent_a = np.asarray(pe_ent)
    pe_melt_mean = np.mean(np.stack([np.asarray(pe_melt_modes[h]) for h in range(n_modes)], axis=0), axis=0)
    auc_word_ent = roc_auc_binary(pe_ent_a, pe_we_a)

    # Frequency-binned identifiability curve
    freq_bins = []
    for lbl, lo, hi in [("低频 (<20)", 3, 20), ("中低频 (20-100)", 20, 100), ("中高频 (100-500)", 100, 500), ("高频 (>=500)", 500, 10**9)]:
        mask = (pe_cnt_a >= lo) & (pe_cnt_a < hi)
        if mask.sum() > 50 and (pe_we_a[mask] == 1).sum() > 10 and (pe_we_a[mask] == 0).sum() > 10:
            freq_bins.append({
                "label": lbl, "count": int(mask.sum()),
                "auc_melt": roc_auc_binary(pe_melt_mean[mask], pe_we_a[mask]),
                "auc_dpsi": roc_auc_binary(pe_dpsi_a[mask], pe_we_a[mask]),
                "auc_ent": roc_auc_binary(pe_ent_a[mask], pe_we_a[mask]),
                "rho_melt_H": spearman_corr(pe_h_a[mask], pe_melt_mean[mask]),
            })

    # Live probes on Hunan & AI sentences (return all 8 modes!)
    def probe_8m(s: str) -> dict:
        b = s.encode("utf-8")
        xb = torch.tensor(list(b), dtype=torch.long, device=device).unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            d = model(xb, steps=4, return_diagnostics=True)
        melt = 1.0 - d["ret_final"][0].float().cpu().numpy()
        probs = F.softmax(d["logits"][0].float(), dim=-1)
        ent = -(probs * probs.clamp(min=1e-9).log2()).sum(dim=-1).cpu().numpy()
        cs, ms, es = [], [], []
        bp = 0
        for ch in s:
            nb = len(ch.encode("utf-8"))
            ep = bp + nb - 1
            cs.append(ch); ms.append(melt[ep].tolist()); es.append(float(ent[ep]))
            bp += nb
        return {"text": s, "chars": cs, "modes_melt": ms, "ent": es}

    pf = torch.cat(cka_p, dim=0); xf = torch.cat(cka_x, dim=0); zf = torch.cat(cka_z, dim=0)
    sub_c = torch.linspace(0, pf.shape[0] - 1, min(2048, pf.shape[0])).long()
    svs = np.concatenate(sv_list)
    field_diag = {
        "cka_psi_x": float(linear_cka(pf[sub_c], xf[sub_c])),
        "cka_psi_z": float(linear_cka(pf[sub_c], zf[sub_c])),
        "w_sv_mean": float(svs.mean()), "w_sv_p50": float(np.median(svs)), "w_sv_p90": float(np.percentile(svs, 90)),
    }

    return {
        "mode_summary": mode_summary,
        "auc_word_dpsi": auc_word_dpsi,
        "auc_word_ent": auc_word_ent,
        "pearson_dpsi_H": pearson_corr(pe_h_a, pe_dpsi_a),
        "spearman_dpsi_H": spearman_corr(pe_h_a, pe_dpsi_a),
        "spearman_melt_H": spearman_corr(pe_h_a, pe_melt_mean),
        "freq_bins": freq_bins,
        "field_diag": field_diag,
        "probe_hunan": probe_8m("湖南省长沙市和湖南省邵阳市以及湖南省怀化市都是中国重要的城市。"),
        "probe_ai": probe_8m("人工智能正在深刻改变人类社会的生活方式与科学技术发展。"),
    }


def plot_25m_byte_zh(res: dict, audit: dict, out_path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(17.5, 11.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.0], hspace=0.42, wspace=0.22)

    # Sort modes by timescale tau_bytes (fast -> slow)
    modes_sorted = sorted(audit["mode_summary"], key=lambda x: x["tau_bytes"])
    best_word_m = max(audit["mode_summary"], key=lambda x: x["auc_word"])["mode"]
    slowest_m = modes_sorted[-1]["mode"]

    # Panel A (Top-Left): Unified Chinese BPB Showdown (512 -> 1024 -> 2048 -> 4096 B!)
    ax_a = fig.add_subplot(gs[0, 0])
    lens_25 = [512, 1024, 2048, 4096]
    y_25 = [res["extrap"][str(L)]["bpb"] for L in lens_25]
    ax_a.plot([512, 1024, 2048], [2.085, 2.082, 1.988], ":^", color="#9CA3AF", lw=1.8, ms=5.5, label="6M Byte-Potato v3.1 (26M B)")
    ax_a.plot([1024, 2048, 4096], [1.691, 1.702, 1.731], "--s", color="#2563EB", lw=2.1, ms=6.0, label="16M 中文 BPE-Potato v3.1 (vocab=8192, 52M B)")
    ax_a.plot(lens_25, y_25, "-o", color="#DC2626", lw=2.8, ms=6.8, label="25M 零分词器 Byte-Potato v3.1 (vocab=256, 105M B)")
    for xl, yv in zip(lens_25, y_25):
        ax_a.annotate(f"{yv:.3f}", (xl, yv), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, fontweight="bold", color="#991B1B")
    ax_a.set_xscale("log", base=2)
    ax_a.set_xticks(lens_25)
    ax_a.set_xticklabels(["512 B\n(1x)", "1024 B\n(2x)", "2048 B\n(4x)", "4096 B\n(8x)"])
    ax_a.set_ylabel("验证集 BPB（Bits-Per-Byte，越低越好）")
    ax_a.set_title("A. 25M 无分词器纯字节中文 LM 1x -> 8x 外推（统一 BPB）", fontsize=10.5, fontweight="bold")
    ax_a.grid(True, alpha=0.25); ax_a.legend(fontsize=8.2, loc="upper right")

    # Panel B (Top-Right): Spontaneous 8-Mode Timescale Spectrum & Frequency-Binned Word AUC!
    ax_b = fig.add_subplot(gs[0, 1])
    taus = [m["tau_bytes"] for m in modes_sorted]
    aucs_w = [m["auc_word"] for m in modes_sorted]
    m_lbls = [f"M{m['mode']}\n({m['tau_bytes']:.1f}B)" for m in modes_sorted]
    x_m = np.arange(len(modes_sorted))
    bars = ax_b.bar(x_m, taus, 0.55, color="#3B82F6", alpha=0.78, label="自发演化出的松弛时间常数 τ (字节)")
    ax_b2 = ax_b.twinx()
    ax_b2.plot(x_m, aucs_w, "-o", color="#DC2626", lw=2.2, ms=6.0, label="单模态纯汉字分词 ROC-AUC")
    for rect, tval in zip(bars, taus):
        ax_b.text(rect.get_x() + rect.get_width() / 2, tval + 0.3, f"{tval:.1f}B", ha="center", va="bottom", fontsize=7.8, color="#1D4ED8")
    ax_b.set_xticks(x_m); ax_b.set_xticklabels(m_lbls, fontsize=8.4)
    ax_b.set_ylabel("时间常数 τ (原始字节数)", color="#1D4ED8")
    ax_b2.set_ylabel("纯汉字词尾 ROC-AUC", color="#DC2626")
    ax_b.set_title("B. 8 个完全同初始慢场模态的自发时间尺度谱分裂（字→词→短语→长程）", fontsize=10.3, fontweight="bold")
    ax_b.grid(True, axis="y", alpha=0.25)
    l1, lb1 = ax_b.get_legend_handles_labels(); l2, lb2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.2)

    # Panel C & D (Middle & Bottom Full Width): Live Character-by-Character Word + Phrase Modes on Hunan & AI sentences!
    for row_idx, (pkey, title) in enumerate([
        ("probe_hunan", f"C. 25M 零分词器探针 1（零空格/零约束）：词级模态 M{best_word_m} (蓝) + 慢短语模态 M{slowest_m} (红) + 模型预测熵 (绿虚)"),
        ("probe_ai",    f"D. 25M 零分词器探针 2（零空格/零约束）：词级模态 M{best_word_m} (蓝) + 慢短语模态 M{slowest_m} (红) + 模型预测熵 (绿虚)"),
    ], start=1):
        ax = fig.add_subplot(gs[row_idx, :])
        pr = audit[pkey]
        cs = pr["chars"]
        mm = np.array(pr["modes_melt"])  # [N, 8]
        ent = np.array(pr["ent"])
        xs = np.arange(len(cs))
        pos = 0
        for wd in jieba.cut(pr["text"]):
            pos += len(wd)
            if pos - 1 < len(cs):
                ax.axvspan(pos - 1 - 0.44, pos - 1 + 0.44, color="#3B82F6", alpha=0.11)
        l1 = ax.plot(xs, mm[:, best_word_m], "-s", color="#2563EB", lw=2.0, ms=4.5, label=f"词级模态 M{best_word_m} 融化")
        l2 = ax.plot(xs, mm[:, slowest_m], "-o", color="#DC2626", lw=2.6, ms=5.5, label=f"最慢短语模态 M{slowest_m} 融化")
        axr = ax.twinx()
        l3 = axr.plot(xs, ent, ":", color="#059669", lw=1.7, alpha=0.85, label="模型下一字节预测熵 H(bits)")
        ax.set_xticks(xs); ax.set_xticklabels(cs, fontsize=11.5, fontweight="bold")
        ax.set_xlim(-0.5, len(cs) - 0.5)
        ax.set_ylabel("慢场模态融化 1 - a_psi")
        axr.set_ylabel("模型预测熵 (bits)", color="#059669")
        ax.set_title(title, fontsize=10.6, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.25)
        ll = l1 + l2 + l3
        ax.legend(ll, [x.get_label() for x in ll], loc="upper right", fontsize=8.4, ncol=3)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path("data/zh_wiki_bytes")
    out_dir = Path("runs/v31_byte_zh_25m")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print(f"{'#'*96}", flush=True)
    print("EXPERIMENT 21: 25M ZERO-TOKENIZER CHINESE BYTE-POTATO v3.1 (vocab=256, 105M RAW BYTES)", flush=True)
    print(f"{'#'*96}", flush=True)

    tr_path = ensure_150m_zh_train_bytes(data_dir)
    tr_bytes = np.memmap(tr_path, dtype=np.uint8, mode="r")
    va_bytes = np.memmap(data_dir / "val_bytes.bin", dtype=np.uint8, mode="r")

    cfg = dict(
        vocab_size=256, d_inv=384, h_state=640, d_psi=96, n_psi_heads=8,
        n_heads=10, n_field_heads=8, field_dim=64, chunk_size=64, window=64,
        mlp_x_dim=8960, default_steps=4, grad_checkpoint=False,
        stiefel_every=2, alpha_mode="none",
    )
    torch.manual_seed(42)
    np.random.seed(42)
    model = CausalPFDLMv3Fast(**cfg).to(device)
    tot, ne = model.count_parameters()
    leak = verify_strict_causality(model, seq_len=128, steps=4)
    b4k = model.bytes_per_token(4096) / 1e6
    assert leak == 0.0
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    steps, mb, ga, seq_len = 6400, 8, 4, 512  # 16,384 B/step x 6,400 = 104.86M raw Chinese UTF-8 bytes!
    print(f"  [25M Byte-Potato ZH] tot={tot:,} non_emb={ne:,} | leak={leak:.1e} | B/tok@4k={b4k:.2f}MB | 104.86M ZH bytes (0 spaces!)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_lambda(s: int) -> float:
        w = 300
        if s < w:
            return (s + 1) / w
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, steps - w)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(42)
    hist = {"step": [], "bytes_m": [], "val_bpb_512": []}
    t0 = time.perf_counter()
    run_loss, run_n = 0.0, 0

    for step in range(1, steps + 1):
        model.train()
        model.barrier_scale = min(1.0, 0.15 + 0.85 * (step / max(1, int(0.15 * steps))))
        opt.zero_grad(set_to_none=True)
        s_loss = 0.0
        for _ in range(ga):
            xb, yb = sample_byte_batch(tr_bytes, mb, seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                T = int(rng.integers(3, 6))
                out = model(xb, steps=T, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, 256), yb.reshape(-1))
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, 256), yb.reshape(-1))
                loss = 0.25 * l0 + 0.75 * l1 + 0.001 * out["eq_loss"]
            (loss / ga).backward()
            s_loss += float(loss.item()) / ga
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += s_loss; run_n += 1

        if step % 800 == 0 or step == steps:
            vr = eval_bpb(model, va_bytes, 512, device, is_potato=True, n_batches=20, batch_size=8, seed=2026)
            tr_bpb = (run_loss / max(1, run_n)) / LN2; run_loss, run_n = 0.0, 0
            elapsed = time.perf_counter() - t0
            bm = step * mb * ga * seq_len / 1e6
            bps = (step * mb * ga * seq_len) / max(1e-3, elapsed)
            hist["step"].append(step); hist["bytes_m"].append(bm); hist["val_bpb_512"].append(vr["bpb"])
            print(
                f"  [25M Byte-ZH] step {step:4d}/{steps} ({bm:6.2f}MB) | "
                f"tr_bpb={tr_bpb:.3f} | val_bpb@512={vr['bpb']:.3f} | {bps:,.0f} B/s | {elapsed/3600:.2f}h",
                flush=True,
            )
            torch.save(model.state_dict(), ckpt_dir / "byte_zh_25m_latest.pt")

    train_sec = time.perf_counter() - t0
    torch.save(model.state_dict(), ckpt_dir / "byte_zh_25m_final.pt")

    # 1x -> 8x Extrapolation + W=0 / Psi=0 Dual-Field Ablations!
    extrap = {}
    for L, bs in [(512, 8), (1024, 4), (2048, 2), (4096, 1)]:
        extrap[str(L)] = eval_bpb(model, va_bytes, L, device, is_potato=True, n_batches=16, batch_size=bs, seed=2026)
    w_off_2k = eval_bpb(model, va_bytes, 2048, device, is_potato=True, zero_phi=True, n_batches=12, batch_size=2, seed=2026)
    psi_off_2k = eval_bpb(model, va_bytes, 2048, device, is_potato=True, zero_psi=True, n_batches=12, batch_size=2, seed=2026)

    print(
        f"\n  --> [25M Byte-Potato ZH DONE in {train_sec/3600:.2f}h] Chinese BPB:\n"
        f"      512B (1x):  {extrap['512']['bpb']:.3f}\n"
        f"      1024B (2x): {extrap['1024']['bpb']:.3f}\n"
        f"      2048B (4x): {extrap['2048']['bpb']:.3f} (W=0: {w_off_2k['bpb']:.3f} | Psi=0: {psi_off_2k['bpb']:.3f})\n"
        f"      4096B (8x): {extrap['4096']['bpb']:.3f}",
        flush=True,
    )

    # 8-Mode Spontaneous Timescale Dissection + PE Identifiability Audit!
    h_right, cnt_map = build_chinese_branching_entropy_table(tr_bytes, max_bytes=40_000_000)
    audit = audit_8modes_and_pe(model, va_bytes, h_right, cnt_map, device)
    print("\n=== 8 Slow-Field Modal Components (Spontaneous Timescale Spectrum) ===", flush=True)
    for m_info in sorted(audit["mode_summary"], key=lambda x: x["tau_bytes"]):
        print(
            f"  Mode {m_info['mode']} | tau={m_info['tau_bytes']:5.1f}B ({m_info['tau_chars']:4.1f}字) | "
            f"UTF8_AUC={m_info['auc_utf8']:.3f} | Word_AUC={m_info['auc_word']:.3f} | "
            f"B0={m_info['cat_means']['B0 首字节']:.3f} 词内={m_info['cat_means']['词内字尾']:.3f} "
            f"词尾={m_info['cat_means']['词尾字尾']:.3f} 标点={m_info['cat_means']['中文标点']:.3f} 篇尾={m_info['cat_means']['换行/篇尾']:.3f}",
            flush=True,
        )
    print(f"\n  [Identifiability vs Frequency] dPsi Word-AUC={audit['auc_word_dpsi']:.4f} | Model-Ent Word-AUC={audit['auc_word_ent']:.4f} | rho(dPsi,H)={audit['spearman_dpsi_H']:+.3f}", flush=True)
    for b in audit["freq_bins"]:
        print(f"    {b['label']:16s} (n={b['count']:4d}) | Melt={b['auc_melt']:.3f} | dPsi={b['auc_dpsi']:.3f} | Ent={b['auc_ent']:.3f} | rho={b['rho_melt_H']:+.3f}", flush=True)
    fd = audit["field_diag"]
    print(f"  [Dual-Field] CKA(Psi,X)={fd['cka_psi_x']:.3f} | CKA(Psi,Z)={fd['cka_psi_z']:.3f} | W_SV: mean={fd['w_sv_mean']:.3f} p50={fd['w_sv_p50']:.3f}", flush=True)

    # Pure Raw-Byte Chinese Generation Showcase (6 encyclopedic prompts, ZERO tokenizer!)
    prompts = [
        "人工智能是一门研究",
        "湖南省位于中国",
        "地球是太阳系中",
        "唐朝是中国历史上",
        "量子力学是研究",
        "计算机科学的发展",
    ]
    samples = []
    print(f"\n{'#'*96}", flush=True)
    print("25M ZERO-TOKENIZER RAW-BYTE CHINESE GENERATION SHOWCASE (0..255 -> UTF-8)", flush=True)
    print(f"{'#'*96}", flush=True)
    with open(out_dir / "zh_25m_byte_samples.txt", "w", encoding="utf-8") as f:
        for idx, p in enumerate(prompts):
            gen = generate_zh_bytes_native(model, p, device, max_new_bytes=300, temperature=0.72, top_p=0.92, seed=42 + idx)
            samples.append({"prompt": p, "generated": gen})
            f.write(f"[Prompt {idx+1}] {p}\n{gen}\n\n{'-'*72}\n\n")
            print(f"\n  [Gen {idx+1}] {gen}", flush=True)

    res = {
        "config": cfg, "total_params": tot, "non_emb_params": ne, "bytes_per_token_4k_mb": round(b4k, 2),
        "train_seconds": train_sec, "bytes_per_sec": (steps * mb * ga * seq_len) / max(1e-3, train_sec),
        "history": hist, "extrap": extrap, "w_off_2048": w_off_2k, "psi_off_2048": psi_off_2k,
        "audit": audit, "samples": samples, "total_hours": round((time.perf_counter() - t_all) / 3600.0, 2),
    }
    (out_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_25m_byte_zh(res, audit, out_dir / "zh_25m_byte_potato_showcase.png")
    print(f"\nEXPERIMENT 21 (25M ZERO-TOKENIZER CHINESE BYTE-POTATO) COMPLETE in {res['total_hours']:.2f}h!", flush=True)


if __name__ == "__main__":
    main()
