"""Experiment 18: Zero-Tokenizer Byte-Level Potato v3.1 (vocab=256) vs Byte-Llama-TF.

Tests the core physical hypothesis:
  "If Potato v3.1's TDGL Slow Field Psi already learns spontaneous Vacuum Melt Domain Walls,
   does it need a BPE tokenizer at all — or will it spontaneously discover word, clause,
   sentence, and story boundaries directly from raw UTF-8 bytes (vocab=256)?"

Protocol (~10 min on RTX 4060):
  1. Decode TinyStories train.bin / val.bin into exact raw UTF-8 byte memmaps (uint8, 0..255),
     mapping <|eos|> -> byte 0 (\x00), and record exact `bytes_per_bpe_token` for unified BPB!
  2. Train equal-param (~6.1M, vocab=256) models on identical 26.21M raw bytes (1,600 steps,
     B=8, GA=4, L=512 bytes):
       - Byte-Potato v3.1 (alpha_mode="none", C=64, window=64, T=4)
       - Byte-Llama-TF 8L (Global RoPE, equal params)
  3. Measure unified Bits-Per-Byte (BPB) across 512 (1x) -> 1024 (2x) -> 2048 (4x) bytes,
     alongside BPE-Potato v3.1 BPB reference, W=0 / Psi=0 ablations, CKA(Psi,X), & Stiefel SVs!
  4. Quantitative Unsupervised Emergent Segmentation Audit across 50,000 validation bytes:
     Compare TDGL Vacuum Melt (1 - a_psi) and Domain-Wall Jump ||Delta Psi|| across
     Intra-Word letters vs Word-Start vs Space vs Punctuation vs Paragraph/Story boundaries
     (exact enrichment ratios + ROC-AUC with ZERO boundary supervision!).
  5. Character-by-character visualization plot + pure byte-level English text generation!
"""

from __future__ import annotations

import json
import math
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

from baseline_tf import BaselineTransformer
from causal_pfd_net import verify_strict_causality
from causal_pfd_v3_fast import CausalPFDLMv3Fast
from diagnostics import linear_cka


LN2 = math.log(2.0)


def prepare_tinystories_bytes(ts_dir: Path, max_train_toks: int = 12_000_000, max_val_toks: int = 1_500_000) -> Dict[str, float]:
    """Decode exact TinyStories BPE memmaps into raw UTF-8 uint8 byte memmaps (eos -> byte 0)."""
    meta_path = ts_dir / "bytes_meta.json"
    tr_out = ts_dir / "train_bytes.bin"
    va_out = ts_dir / "val_bytes.bin"
    if meta_path.exists() and tr_out.exists() and va_out.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    tok = Tokenizer.from_file(str(ts_dir / "tokenizer.json"))
    eos_id = tok.token_to_id("<|eos|>") or 0

    def decode_split(src_path: Path, dst_path: Path, max_toks: int) -> Tuple[int, int]:
        arr = np.memmap(src_path, dtype=np.uint16, mode="r")
        n_toks = min(len(arr), max_toks)
        chunk_toks = 250_000
        byte_chunks: List[np.ndarray] = []
        tot_bytes = 0
        for s in range(0, n_toks, chunk_toks):
            sub = arr[s : min(n_toks, s + chunk_toks)]
            # Split cleanly on <|eos|> so story boundary becomes exact single raw byte 0 (\x00)
            eos_idx = np.where(sub == eos_id)[0]
            parts: List[bytes] = []
            prev = 0
            for idx in eos_idx:
                if idx > prev:
                    parts.append(tok.decode(sub[prev:idx].tolist(), skip_special_tokens=True).encode("utf-8"))
                parts.append(b"\x00")
                prev = int(idx) + 1
            if prev < len(sub):
                parts.append(tok.decode(sub[prev:].tolist(), skip_special_tokens=True).encode("utf-8"))
            raw = b"".join(parts)
            b_arr = np.frombuffer(raw, dtype=np.uint8)
            byte_chunks.append(b_arr)
            tot_bytes += len(b_arr)
        full = np.concatenate(byte_chunks)
        full.tofile(dst_path)
        return n_toks, tot_bytes

    t0 = time.perf_counter()
    tr_t, tr_b = decode_split(ts_dir / "train.bin", tr_out, max_train_toks)
    va_t, va_b = decode_split(ts_dir / "val.bin", va_out, max_val_toks)
    meta = {
        "train_bpe_tokens": tr_t,
        "train_bytes": tr_b,
        "val_bpe_tokens": va_t,
        "val_bytes": va_b,
        "bytes_per_bpe_token_train": tr_b / max(1, tr_t),
        "bytes_per_bpe_token_val": va_b / max(1, va_t),
        "prep_seconds": time.perf_counter() - t0,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[Byte Data Ready in {meta['prep_seconds']:.1f}s] "
        f"train={tr_b/1e6:.2f}M bytes ({meta['bytes_per_bpe_token_train']:.3f} B/tok) | "
        f"val={va_b/1e6:.2f}M bytes ({meta['bytes_per_bpe_token_val']:.3f} B/tok)",
        flush=True,
    )
    return meta


def sample_byte_batch(data: np.memmap, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    idx = rng.integers(0, len(data) - seq_len - 1, size=batch_size)
    x = np.stack([data[i : i + seq_len] for i in idx]).astype(np.int64)
    y = np.stack([data[i + 1 : i + seq_len + 1] for i in idx]).astype(np.int64)
    return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


@torch.no_grad()
def eval_bpb(
    model: torch.nn.Module,
    val_bytes: np.memmap,
    seq_len: int,
    device: torch.device,
    is_potato: bool,
    steps: int = 4,
    zero_phi: bool = False,
    zero_psi: bool = False,
    n_batches: int = 20,
    batch_size: int = 8,
    seed: int = 2026,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    tot = 0.0
    for _ in range(n_batches):
        xb, yb = sample_byte_batch(val_bytes, batch_size, seq_len, rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if is_potato:
                lg = model(xb, steps=steps, zero_phi=zero_phi, zero_psi=zero_psi)["logits"]
            else:
                lg = model(xb)["logits"]
            loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1))
        tot += float(loss.item())
    nats = tot / n_batches
    return {"nats": nats, "bpb": nats / LN2, "byte_ppl": math.exp(min(20.0, nats))}


def roc_auc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC without sklearn dependency."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    pos_rank_sum = ranks[labels == 1].sum()
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    return float((pos_rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


@torch.no_grad()
def audit_emergent_segmentation(
    potato: CausalPFDLMv3Fast,
    llama: BaselineTransformer,
    val_bytes: np.memmap,
    out_dir: Path,
    device: torch.device,
) -> Dict[str, object]:
    """Quantify & plot whether TDGL Slow Field Psi spontaneously segments raw UTF-8 bytes!"""
    potato.eval()
    llama.eval()

    # 1. Quantitative audit over ~51,200 contiguous validation bytes (100 blocks x 512 bytes)
    n_blocks, L = 100, 512
    all_bytes: List[np.ndarray] = []
    all_melt: List[np.ndarray] = []
    all_dpsi: List[np.ndarray] = []
    all_mu: List[np.ndarray] = []
    all_dx_tf: List[np.ndarray] = []
    cka_p, cka_x, cka_z = [], [], []
    sv_list = []

    for b_idx in range(n_blocks):
        s = b_idx * L
        seg = val_bytes[s : s + L].astype(np.int64)
        xb = torch.from_numpy(seg[None, :]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            dp = potato(xb, steps=4, return_diagnostics=True)
            dl = llama(xb, return_diagnostics=True)
        psi = dp["psi_final"][0].float().cpu().numpy()       # [L, d_psi]
        ret = dp["ret_final"][0].float().cpu().numpy()       # [L, n_psi_heads]
        mu = dp["mu_final"][0].float().cpu().numpy()         # [L, d_psi]
        x_tf = dl["x_final"][0].float().cpu().numpy()        # [L, d_model]

        melt = 1.0 - ret.mean(axis=-1)                       # [L], higher = stronger TDGL reset
        dpsi = np.zeros(L, dtype=np.float32)
        dpsi[1:] = np.linalg.norm(psi[1:] - psi[:-1], axis=-1)
        dx_tf = np.zeros(L, dtype=np.float32)
        dx_tf[1:] = np.linalg.norm(x_tf[1:] - x_tf[:-1], axis=-1)

        all_bytes.append(seg)
        all_melt.append(melt)
        all_dpsi.append(dpsi)
        all_mu.append(mu.mean(axis=-1))
        all_dx_tf.append(dx_tf)

        if b_idx < 8:
            cka_p.append(dp["psi_final"][0].float().cpu())
            cka_x.append(dp["x_final"][0].float().cpu())
            cka_z.append(dp["z_invar"][0].float().cpu())
            sv_list.append(torch.linalg.svdvals(dp["w_final"].float()).cpu().numpy().reshape(-1))

    # Concatenate skipping position 0 of each block (no prev byte)
    b_cur = np.concatenate([a[1:] for a in all_bytes])
    b_prv = np.concatenate([a[:-1] for a in all_bytes])
    melt_v = np.concatenate([a[1:] for a in all_melt])
    dpsi_v = np.concatenate([a[1:] for a in all_dpsi])
    mu_v = np.concatenate([a[1:] for a in all_mu])
    dxtf_v = np.concatenate([a[1:] for a in all_dx_tf])

    is_alpha = ((b_cur >= 65) & (b_cur <= 90)) | ((b_cur >= 97) & (b_cur <= 122))
    prv_alpha = ((b_prv >= 65) & (b_prv <= 90)) | ((b_prv >= 97) & (b_prv <= 122))
    is_space = (b_cur == 32)
    is_punct = np.isin(b_cur, [ord(c) for c in ".,!?\"';:-"])
    is_sent_end = np.isin(b_cur, [ord(c) for c in ".!?"])
    is_para_eos = (b_cur == 10) | (b_cur == 0)

    cat_masks = {
        "Intra-Word\n(mid-letter)": is_alpha & prv_alpha,
        "Word-Start\n(1st letter)": is_alpha & (~prv_alpha),
        "Space\n(' ')": is_space,
        "Punctuation\n(.,!?\"')": is_punct,
        "Para / Story\n(\\n, <eos>)": is_para_eos,
    }
    cat_stats = {}
    for cname, mask in cat_masks.items():
        key = cname.replace("\n", " ")
        cat_stats[key] = {
            "count": int(mask.sum()),
            "melt_mean": float(melt_v[mask].mean()) if mask.any() else 0.0,
            "dpsi_mean": float(dpsi_v[mask].mean()) if mask.any() else 0.0,
            "mu_mean": float(mu_v[mask].mean()) if mask.any() else 0.0,
            "dxtf_mean": float(dxtf_v[mask].mean()) if mask.any() else 0.0,
        }

    # Unsupervised Boundary ROC-AUC (ZERO boundary labels during training!)
    intra_m = is_alpha & prv_alpha
    any_bnd = is_space | is_punct | is_para_eos
    sent_bnd = is_sent_end | is_para_eos

    sub1 = intra_m | any_bnd
    y1 = any_bnd[sub1].astype(np.int32)
    sub2 = intra_m | sent_bnd
    y2 = sent_bnd[sub2].astype(np.int32)

    aucs = {
        "any_boundary_vs_intraword_melt_auc": roc_auc_binary(melt_v[sub1], y1),
        "any_boundary_vs_intraword_dpsi_auc": roc_auc_binary(dpsi_v[sub1], y1),
        "any_boundary_vs_intraword_llama_dx_auc": roc_auc_binary(dxtf_v[sub1], y1),
        "sent_story_vs_intraword_melt_auc": roc_auc_binary(melt_v[sub2], y2),
        "sent_story_vs_intraword_dpsi_auc": roc_auc_binary(dpsi_v[sub2], y2),
        "sent_story_vs_intraword_llama_dx_auc": roc_auc_binary(dxtf_v[sub2], y2),
    }

    # CKA & Stiefel SVs
    pf = torch.cat(cka_p, dim=0)
    xf = torch.cat(cka_x, dim=0)
    zf = torch.cat(cka_z, dim=0)
    sub_c = torch.linspace(0, pf.shape[0] - 1, min(2048, pf.shape[0])).long()
    svs = np.concatenate(sv_list)
    field_diag = {
        "cka_psi_x": float(linear_cka(pf[sub_c], xf[sub_c])),
        "cka_psi_z": float(linear_cka(pf[sub_c], zf[sub_c])),
        "w_sv_mean": float(svs.mean()),
        "w_sv_p50": float(np.median(svs)),
        "w_sv_p90": float(np.percentile(svs, 90)),
    }

    # 2. Pick a crystal-clear ~140-byte excerpt containing real words, punctuation, and a \x00 story switch!
    chosen_s = 0
    for s in range(0, len(val_bytes) - 256, 64):
        w = val_bytes[s : s + 160]
        if (w == 0).sum() == 1:
            pos0 = int(np.where(w == 0)[0][0])
            if 65 <= pos0 <= 115:
                chosen_s = s
                break

    excerpt_L = 192  # divisible by 64
    raw_seg = val_bytes[chosen_s : chosen_s + excerpt_L].astype(np.int64)
    xb_ex = torch.from_numpy(raw_seg[None, :]).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        dex = potato(xb_ex, steps=4, return_diagnostics=True)
    psi_ex = dex["psi_final"][0].float().cpu().numpy()
    ret_ex = dex["ret_final"][0].float().cpu().numpy()
    melt_ex = 1.0 - ret_ex.mean(axis=-1)
    dpsi_ex = np.zeros(excerpt_L, dtype=np.float32)
    dpsi_ex[1:] = np.linalg.norm(psi_ex[1:] - psi_ex[:-1], axis=-1)

    # Display slice [16 : 156] (140 readable chars)
    sl0, sl1 = 16, 146
    chars = []
    for b in raw_seg[sl0:sl1]:
        if b == 0:
            chars.append("§")  # Story <eos>
        elif b == 10:
            chars.append("↵")
        elif b == 32:
            chars.append("·")
        elif 33 <= b <= 126:
            chars.append(chr(int(b)))
        else:
            chars.append("?")

    return {
        "cat_stats": cat_stats,
        "aucs": aucs,
        "field_diag": field_diag,
        "excerpt_chars": chars,
        "excerpt_bytes": raw_seg[sl0:sl1].tolist(),
        "excerpt_melt": melt_ex[sl0:sl1].tolist(),
        "excerpt_dpsi": dpsi_ex[sl0:sl1].tolist(),
    }


@torch.no_grad()
def generate_raw_bytes(
    model: CausalPFDLMv3Fast,
    prompt_str: str,
    device: torch.device,
    max_new_bytes: int = 180,
    temperature: float = 0.72,
    seed: int = 42,
) -> str:
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    ids = list(prompt_str.encode("utf-8"))
    for _ in range(max_new_bytes):
        inp = torch.tensor([ids[-512:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(inp, steps=4)["logits"][0, -1].float()
        probs = F.softmax(logits / temperature, dim=-1)
        nxt = int(torch.multinomial(probs, num_samples=1, generator=g).item())
        if nxt == 0:
            break
        ids.append(nxt)
    return bytes(ids).decode("utf-8", errors="replace")


def plot_zero_tokenizer_results(
    res_potato: dict,
    res_llama: dict,
    seg_audit: dict,
    bpe_ref_bpb: Dict[str, float],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(17.5, 9.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.22)

    # Top full-width Panel A: Character-by-Character Emergent Segmentation on Raw English Bytes!
    ax_top = fig.add_subplot(gs[0, :])
    chars = seg_audit["excerpt_chars"]
    raw_b = np.array(seg_audit["excerpt_bytes"])
    melt = np.array(seg_audit["excerpt_melt"])
    dpsi = np.array(seg_audit["excerpt_dpsi"])
    xs = np.arange(len(chars))

    # Color vertical highlights for spaces (light blue), punctuation (orange), story <eos> (red)
    for i, b in enumerate(raw_b):
        if b == 0:
            ax_top.axvspan(i - 0.5, i + 0.5, color="#DC2626", alpha=0.28)
        elif b == 10:
            ax_top.axvspan(i - 0.5, i + 0.5, color="#F59E0B", alpha=0.22)
        elif b in [ord(c) for c in ".!?"]:
            ax_top.axvspan(i - 0.5, i + 0.5, color="#EA580C", alpha=0.18)
        elif b == 32:
            ax_top.axvspan(i - 0.5, i + 0.5, color="#3B82F6", alpha=0.09)

    l1 = ax_top.plot(xs, melt, color="#059669", lw=1.9, marker="o", ms=3.0, label="TDGL Vacuum Melt  1 - a_psi(i)")
    ax_r = ax_top.twinx()
    l2 = ax_r.plot(xs, dpsi, color="#DC2626", lw=1.6, ls="-", alpha=0.85, label="Domain-Wall Jump  ||Psi(i) - Psi(i-1)||_2")
    ax_top.set_xticks(xs)
    ax_top.set_xticklabels(chars, fontsize=7.6, fontfamily="monospace")
    ax_top.set_xlim(-0.8, len(chars) - 0.2)
    ax_top.set_ylabel("Vacuum Melt (1 - a_psi)", color="#059669", fontsize=10)
    ax_r.set_ylabel("Domain-Wall Jump ||Delta Psi||", color="#DC2626", fontsize=10)
    ax_top.set_title(
        "A. Zero-Tokenizer Byte-Potato v3.1: Character-by-Character Emergent TDGL Domain Walls on Raw UTF-8 Text  "
        "(Shading: Blue=Space '·', Orange=Sent '.!?', Red=Story '§')",
        fontsize=11.2, fontweight="bold",
    )
    ax_top.grid(True, axis="y", alpha=0.25)
    ax_top.legend(l1 + l2, [x.get_label() for x in l1 + l2], loc="upper right", fontsize=8.8)

    # Bottom-Left Panel B: Quantitative Boundary Enrichment across 50,000 Validation Bytes
    ax_b = fig.add_subplot(gs[1, 0])
    cat_labels = ["Intra-Word\n(mid-letter)", "Word-Start\n(1st letter)", "Space\n(' ')", "Punctuation\n(.,!?\"')", "Para / Story\n(\\n, <eos>)"]
    cat_keys = [c.replace("\n", " ") for c in cat_labels]
    melt_means = [seg_audit["cat_stats"][k]["melt_mean"] for k in cat_keys]
    dpsi_means = [seg_audit["cat_stats"][k]["dpsi_mean"] for k in cat_keys]
    # Normalize both relative to Intra-Word baseline = 1.0x!
    melt_rel = [m / max(1e-6, melt_means[0]) for m in melt_means]
    dpsi_rel = [d / max(1e-6, dpsi_means[0]) for d in dpsi_means]

    x_pos = np.arange(len(cat_labels))
    w = 0.36
    b1 = ax_b.bar(x_pos - w / 2, melt_rel, w, color="#059669", alpha=0.85, label="Vacuum Melt (1 - a_psi) / Intra-Word")
    b2 = ax_b.bar(x_pos + w / 2, dpsi_rel, w, color="#DC2626", alpha=0.82, label="Domain-Wall ||Delta Psi|| / Intra-Word")
    ax_b.axhline(1.0, color="#111827", ls="--", lw=1.1, alpha=0.7)
    for rect, val in zip(b1, melt_rel):
        ax_b.text(rect.get_x() + rect.get_width() / 2, val + 0.04, f"{val:.2f}x", ha="center", va="bottom", fontsize=8.0, color="#065F46")
    for rect, val in zip(b2, dpsi_rel):
        ax_b.text(rect.get_x() + rect.get_width() / 2, val + 0.04, f"{val:.2f}x", ha="center", va="bottom", fontsize=8.0, color="#991B1B")

    aucs = seg_audit["aucs"]
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(cat_labels, fontsize=8.8)
    ax_b.set_ylabel("Relative Boundary Strength (Intra-Word = 1.00x)")
    ax_b.set_title(
        f"B. Unsupervised Boundary Enrichment (50k Bytes, 0 Labels)\n"
        f"Word/Punct AUC: Melt={aucs['any_boundary_vs_intraword_melt_auc']:.3f}, dPsi={aucs['any_boundary_vs_intraword_dpsi_auc']:.3f} | "
        f"Sent/Story AUC: Melt={aucs['sent_story_vs_intraword_melt_auc']:.3f}, dPsi={aucs['sent_story_vs_intraword_dpsi_auc']:.3f}",
        fontsize=9.8,
    )
    ax_b.grid(True, axis="y", alpha=0.25)
    ax_b.legend(fontsize=8.2, loc="upper left")

    # Bottom-Right Panel C: Unified Bits-Per-Byte (BPB) Extrapolation (512 -> 1024 -> 2048 Bytes)
    ax_c = fig.add_subplot(gs[1, 1])
    lens = [512, 1024, 2048]
    y_pot = [res_potato["extrap"][str(L)]["bpb"] for L in lens]
    y_lla = [res_llama["extrap"][str(L)]["bpb"] for L in lens]
    ax_c.plot(lens, y_lla, "-s", color="#2563EB", lw=2.2, ms=6, label=f"Byte-Llama-TF 8L ({res_llama['total_params']/1e6:.1f}M, vocab=256)")
    ax_c.plot(lens, y_pot, "-o", color="#DC2626", lw=2.6, ms=6.5, label=f"Byte-Potato v3.1 ({res_potato['total_params']/1e6:.1f}M, vocab=256, No-Alpha)")
    ax_c.axhline(bpe_ref_bpb["256_tok"], color="#111827", ls="--", lw=1.4, alpha=0.75,
                 label=f"Ref: 15.7M BPE-Potato v3.1 (~1k B ctx): {bpe_ref_bpb['256_tok']:.3f} BPB")
    for xl, yp, yl in zip(lens, y_pot, y_lla):
        ax_c.annotate(f"{yp:.3f}", (xl, yp), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.4, fontweight="bold", color="#991B1B")
        ax_c.annotate(f"{yl:.3f}", (xl, yl), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.2, color="#1D4ED8")
    ax_c.set_xscale("log", base=2)
    ax_c.set_xticks(lens)
    ax_c.set_xticklabels(["512 B\n(1x)", "1024 B\n(2x)", "2048 B\n(4x)"])
    ax_c.set_xlabel("Evaluation Context Length (Raw UTF-8 Bytes)")
    ax_c.set_ylabel("Validation Bits-Per-Byte (BPB, Lower is Better)")
    ax_c.set_title("C. Zero-Tokenizer Byte LM 1x -> 4x Extrapolation (Unified BPB)", fontsize=10.2)
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(fontsize=8.2, loc="upper left")

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_byte_model(
    name: str,
    model: torch.nn.Module,
    tr_bytes: np.memmap,
    va_bytes: np.memmap,
    device: torch.device,
    is_potato: bool,
    steps: int = 1600,
    mb: int = 8,
    ga: int = 4,
    seq_len: int = 512,
    lr: float = 8e-4,
) -> dict:
    tot = sum(p.numel() for p in model.parameters())
    leak = verify_strict_causality(model, seq_len=128, steps=4) if is_potato else 0.0
    print(f"\n  [{name}] params={tot:,} | vocab=256 (ZERO tokenizer) | leak={leak:.1e} | {steps*mb*ga*seq_len/1e6:.2f}M bytes", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_lambda(s: int) -> float:
        w = 120
        if s < w:
            return (s + 1) / w
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, steps - w)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(42)
    hist = {"step": [], "val_bpb_512": []}
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        if is_potato:
            model.barrier_scale = min(1.0, 0.15 + 0.85 * (step / max(1, int(0.15 * steps))))
        opt.zero_grad(set_to_none=True)
        s_loss = 0.0
        for _ in range(ga):
            xb, yb = sample_byte_batch(tr_bytes, mb, seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if is_potato:
                    T = int(rng.integers(3, 6))
                    out = model(xb, steps=T, return_tail_k=2)
                    l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, 256), yb.reshape(-1))
                    l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, 256), yb.reshape(-1))
                    loss = 0.25 * l0 + 0.75 * l1 + 0.001 * out["eq_loss"]
                else:
                    lg = model(xb)["logits"]
                    loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1))
            (loss / ga).backward()
            s_loss += float(loss.item()) / ga
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 400 == 0 or step == steps:
            vr = eval_bpb(model, va_bytes, 512, device, is_potato=is_potato, n_batches=16, batch_size=8, seed=101)
            hist["step"].append(step); hist["val_bpb_512"].append(vr["bpb"])
            bps = (step * mb * ga * seq_len) / max(1e-3, time.perf_counter() - t0)
            print(f"    [{name}] step {step:4d}/{steps} | tr_bpb={s_loss/LN2:.3f} | val_bpb@512={vr['bpb']:.3f} | {bps:,.0f} B/s | {time.perf_counter()-t0:5.1f}s", flush=True)

    train_sec = time.perf_counter() - t0
    extrap = {
        "512":  eval_bpb(model, va_bytes, 512,  device, is_potato=is_potato, n_batches=24, batch_size=8, seed=2026),
        "1024": eval_bpb(model, va_bytes, 1024, device, is_potato=is_potato, n_batches=16, batch_size=4, seed=2026),
        "2048": eval_bpb(model, va_bytes, 2048, device, is_potato=is_potato, n_batches=12, batch_size=2, seed=2026),
    }
    res = {
        "total_params": tot,
        "train_seconds": train_sec,
        "bytes_per_sec": (steps * mb * ga * seq_len) / max(1e-3, train_sec),
        "history": hist,
        "extrap": extrap,
    }
    if is_potato:
        res["w_off_1024"] = eval_bpb(model, va_bytes, 1024, device, is_potato=True, zero_phi=True, n_batches=16, batch_size=4, seed=2026)
        res["psi_off_1024"] = eval_bpb(model, va_bytes, 1024, device, is_potato=True, zero_psi=True, n_batches=16, batch_size=4, seed=2026)
        print(
            f"  --> [{name} DONE {train_sec:.0f}s] BPB: @512={extrap['512']['bpb']:.3f} | "
            f"@1024={extrap['1024']['bpb']:.3f} (W=0:{res['w_off_1024']['bpb']:.3f} | Psi=0:{res['psi_off_1024']['bpb']:.3f}) | "
            f"@2048={extrap['2048']['bpb']:.3f}",
            flush=True,
        )
    else:
        print(
            f"  --> [{name} DONE {train_sec:.0f}s] BPB: @512={extrap['512']['bpb']:.3f} | "
            f"@1024={extrap['1024']['bpb']:.3f} | @2048={extrap['2048']['bpb']:.3f}",
            flush=True,
        )
    return res


def main() -> None:
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ts_dir = Path("data/tinystories")
    out_dir = Path("runs/v31_byte_zero_tok")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print(f"{'#'*96}", flush=True)
    print("EXPERIMENT 18: ZERO-TOKENIZER BYTE-LEVEL POTATO v3.1 (vocab=256) vs BYTE-LLAMA-TF", flush=True)
    print(f"{'#'*96}", flush=True)

    meta = prepare_tinystories_bytes(ts_dir)
    tr_bytes = np.memmap(ts_dir / "train_bytes.bin", dtype=np.uint8, mode="r")
    va_bytes = np.memmap(ts_dir / "val_bytes.bin", dtype=np.uint8, mode="r")

    bpt = meta["bytes_per_bpe_token_val"]
    # Exact unified BPB of our archived 15.7M BPE-Potato v3.1 (none) on the EXACT same val split!
    bpe_ref_bpb = {
        "bytes_per_bpe_token": bpt,
        "256_tok": 2.0816 / (bpt * LN2),
        "512_tok": 2.0622 / (bpt * LN2),
        "1024_tok": 1.9915 / (bpt * LN2),
    }
    print(
        f"[Unified BPB Ref — 15.7M BPE-Potato v3.1] {bpt:.3f} B/tok -> "
        f"@256tok(~1kB)={bpe_ref_bpb['256_tok']:.3f} BPB | @1024tok(~4kB)={bpe_ref_bpb['1024_tok']:.3f} BPB",
        flush=True,
    )

    # Equal-param (~6.2M) Byte-Potato v3.1 (No-Alpha, vocab=256) vs Byte-Llama-TF 8L (vocab=256)
    torch.manual_seed(42)
    np.random.seed(42)
    potato = CausalPFDLMv3Fast(
        vocab_size=256, d_inv=192, h_state=384, d_psi=64, n_psi_heads=4,
        n_heads=6, n_field_heads=6, field_dim=48, chunk_size=64, window=64,
        mlp_x_dim=3072, default_steps=4, stiefel_every=1, alpha_mode="none",
    ).to(device)
    res_potato = train_byte_model("Byte-Potato v3.1", potato, tr_bytes, va_bytes, device, is_potato=True)
    torch.save(potato.state_dict(), out_dir / "byte_potato_v31.pt")

    torch.manual_seed(42)
    np.random.seed(42)
    llama = BaselineTransformer(
        vocab_size=256, d_model=256, n_layers=8, n_heads=8, d_ff=688, is_causal=True,
    ).to(device)
    res_llama = train_byte_model("Byte-Llama-TF 8L", llama, tr_bytes, va_bytes, device, is_potato=False)
    torch.save(llama.state_dict(), out_dir / "byte_llama_8l.pt")

    # Emergent Unsupervised Segmentation Audit!
    print(f"\n{'#'*96}", flush=True)
    print("UNSUPERVISED EMERGENT SEGMENTATION AUDIT (50,000 RAW VALIDATION BYTES, 0 LABELS)", flush=True)
    print(f"{'#'*96}", flush=True)
    seg_audit = audit_emergent_segmentation(potato, llama, va_bytes, out_dir, device)

    for k, v in seg_audit["cat_stats"].items():
        print(f"  {k:28s} (n={v['count']:5d}) | Melt(1-a)={v['melt_mean']:.4f} | dPsi={v['dpsi_mean']:.4f} | Llama_dX={v['dxtf_mean']:.4f}", flush=True)
    print("\n  [Unsupervised Boundary Detection ROC-AUC]", flush=True)
    for k, v in seg_audit["aucs"].items():
        print(f"    {k:44s}: {v:.4f}", flush=True)
    fd = seg_audit["field_diag"]
    print(f"\n  [Byte-Potato Dual-Field] CKA(Psi,X)={fd['cka_psi_x']:.3f} | CKA(Psi,Z)={fd['cka_psi_z']:.3f} | W_SV: mean={fd['w_sv_mean']:.3f} p50={fd['w_sv_p50']:.3f} p90={fd['w_sv_p90']:.3f}", flush=True)

    # Pure Raw-Byte Generation (ZERO Tokenizer!)
    prompts = [
        "Once upon a time, there was a little girl named Lily. ",
        "One sunny day, Max the puppy found a ",
        "Tom wanted to build a big red ",
    ]
    samples = []
    print(f"\n{'#'*96}", flush=True)
    print("PURE ZERO-TOKENIZER RAW-BYTE GENERATION (BYTE-POTATO v3.1)", flush=True)
    print(f"{'#'*96}", flush=True)
    for idx, p in enumerate(prompts):
        gen = generate_raw_bytes(potato, p, device, max_new_bytes=200, temperature=0.72, seed=42 + idx)
        samples.append({"prompt": p, "generated": gen})
        print(f"\n  [Sample {idx+1}] {gen}", flush=True)

    plot_zero_tokenizer_results(res_potato, res_llama, seg_audit, bpe_ref_bpb, out_dir / "byte_potato_emergent_segmentation.png")

    summary = {
        "total_minutes": (time.perf_counter() - t_all) / 60.0,
        "byte_data_meta": meta,
        "bpe_ref_bpb": bpe_ref_bpb,
        "byte_potato_v31": res_potato,
        "byte_llama_8l": res_llama,
        "emergent_segmentation": {
            "cat_stats": seg_audit["cat_stats"],
            "aucs": seg_audit["aucs"],
            "field_diag": seg_audit["field_diag"],
        },
        "samples": samples,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nEXPERIMENT 18 COMPLETE in {summary['total_minutes']:.1f} min! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
