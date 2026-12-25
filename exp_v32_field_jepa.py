"""Experiment 23: Beyond Next-Token Prediction — Field-JEPA + Multi-Byte Decoder Potato v3.2.

Controlled 3-way ablation on clean Chinese Fineweb-Edu-V2.1 raw bytes (vocab=256,
ZERO tokenizer, ZERO target_ratio, ZERO alpha, exact same 6.0M backbone, seed=42,
19.66M clean Chinese bytes each):
  1. Pure 1-Byte NTP          : Standard myopic next-byte Cross-Entropy b_{t+1}
  2. MTP-Only Decoder         : Multi-byte lookahead decoding b_{t+1, t+2, t+3, t+4, t+6}
  3. Field-JEPA + MTP Decoder : EMA Target Field (I-JEPA/V-JEPA) predicting future macroscopic
                                Slow Field Psi_{t+Delta} & Particle State X_{t+Delta} at
                                Delta in {6, 18, 36} bytes (word / phrase / clause horizons!)
                                + JEPA-conditioned Multi-Byte Decoder!

Evaluates 5 concrete metrics beyond raw 1-byte loss:
  1) Exact 1-Byte BPB across 512 B (1x) -> 1024 B (2x) -> 2048 B (4x) on unseen Fineweb-Edu-ZH;
  2) Dual-Field Synergy (W=0 & Psi=0 penalty at 1024 B — does JEPA wake up Slow Field Psi?);
  3) Generation Diversity & Repetition-Loop Killing (Rep-6 loop rate & Distinct-4 across 24 gens);
  4) Emergent Multi-Mode Chinese Word-Boundary AUC (zero boundary labels!);
  5) Representation Geometry (CKA(Psi, X), CKA(Psi, Z), Stiefel W singular values).
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import jieba
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_tf import RMSNorm
from causal_pfd_net import verify_strict_causality
from causal_pfd_v3_fast import CausalPFDLMv3Fast
from diagnostics import linear_cka
from exp_v31_byte_zero_tokenizer import eval_bpb, roc_auc_binary, sample_byte_batch
from exp_v31_rg_chinese import CJK_RE
from train_zh_byte_24m_overnight import BYTE_EOS, generate_zh_byte_text


LN2 = math.log(2.0)


class FieldJEPADecoderWrapper(nn.Module):
    """Wraps CausalPFDLMv3Fast with:
      - Multi-Byte Horizon Decoder (MTP: k in {2, 3, 4, 6} bytes conditioned on (X_t, Psi_t))
      - Multi-Horizon Latent Field-JEPA Predictor (Delta in {6, 18, 36} bytes -> EMA Target Field!)
    Strictly zero overhead & zero causality leak at inference (only backbone runs at decode!).
    """

    def __init__(
        self,
        backbone: CausalPFDLMv3Fast,
        use_mtp: bool = True,
        use_jepa: bool = True,
        mtp_horizons: Tuple[int, ...] = (2, 3, 4, 6),
        jepa_horizons: Tuple[int, ...] = (6, 18, 36),
        ema_decay: float = 0.996,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.use_mtp = use_mtp
        self.use_jepa = use_jepa
        self.mtp_horizons = mtp_horizons
        self.jepa_horizons = jepa_horizons
        self.ema_decay = ema_decay

        h_dim = backbone.h_state
        p_dim = backbone.d_psi
        d_inv = backbone.d_inv

        # Multi-byte decoder conditioned on BOTH X_t and Slow Field Psi_t!
        if use_mtp:
            self.mtp_proj = nn.ModuleList([
                nn.Sequential(
                    RMSNorm(h_dim + p_dim),
                    nn.Linear(h_dim + p_dim, d_inv, bias=False),
                    nn.SiLU(),
                    nn.Linear(d_inv, d_inv, bias=False),
                    RMSNorm(d_inv),
                )
                for _ in mtp_horizons
            ])
        else:
            self.mtp_proj = None

        # Multi-horizon Latent Field-JEPA Predictor: (X_t, Psi_t) -> future (Psi_{t+D}, X_{t+D})
        if use_jepa:
            self.jepa_psi_preds = nn.ModuleList([
                nn.Sequential(
                    RMSNorm(h_dim + p_dim),
                    nn.Linear(h_dim + p_dim, 2 * p_dim),
                    nn.GELU(),
                    nn.Linear(2 * p_dim, p_dim),
                )
                for _ in jepa_horizons
            ])
            self.jepa_x_preds = nn.ModuleList([
                nn.Sequential(
                    RMSNorm(h_dim + p_dim),
                    nn.Linear(h_dim + p_dim, h_dim),
                    nn.GELU(),
                    nn.Linear(h_dim, h_dim),
                )
                for _ in jepa_horizons
            ])
            # Frozen EMA Target Field Encoder (updated strictly via EMA, zero gradient!)
            self.target_backbone = copy.deepcopy(backbone)
            for p in self.target_backbone.parameters():
                p.requires_grad_(False)
            self.target_backbone.eval()
        else:
            self.jepa_psi_preds = None
            self.jepa_x_preds = None
            self.target_backbone = None

    @torch.no_grad()
    def update_ema(self) -> None:
        if self.target_backbone is None:
            return
        d = self.ema_decay
        for p_tgt, p_src in zip(self.target_backbone.parameters(), self.backbone.parameters()):
            p_tgt.data.mul_(d).add_(p_src.data, alpha=1.0 - d)

    def forward_train(self, xb: torch.Tensor, yb: torch.Tensor, steps: int) -> Dict[str, torch.Tensor]:
        """Compute combined NTP + MTP + Field-JEPA losses on batch xb [B, L], yb [B, L] (yb = shifted +1)."""
        # Online forward returning final X and Psi (KEEPING gradients through X & Psi!)
        # Note: CausalPFDLMv3Fast.forward detaches x_final/psi_final in diagnostics, so we run
        # the clean evolution loop here directly to preserve gradients into X & Psi!
        B, L_orig = xb.shape
        m = self.backbone
        C = m.chunk_size
        rem = L_orig % C
        pad = (C - rem) if rem != 0 else 0
        toks_pad = F.pad(xb, (0, pad), value=0) if pad > 0 else xb

        z = m.emb(toks_pad)
        zn = m.norm_z(z)
        z_drive = m.z_force(zn)
        x = m.init_x(zn)
        psi = torch.zeros((B, toks_pad.shape[1], m.d_psi), device=xb.device, dtype=x.dtype)

        tail_logits: List[torch.Tensor] = []
        prev_x = x
        for t in range(steps):
            prev_x = x
            x, psi, _, _, _ = m._evo_step(x, psi, zn, z_drive, t, False, False, False)
            if t >= steps - 2:
                tail_logits.append(m._readout(x[:, :L_orig], zn[:, :L_orig]))

        x_fin = x[:, :L_orig]
        psi_fin = psi[:, :L_orig]
        eq_loss = F.mse_loss(x_fin, prev_x[:, :L_orig])

        # 1. Exact 1-byte NTP loss (matches standard CausalPFDLMv3Fast)
        l0 = F.cross_entropy(tail_logits[0].reshape(-1, 256), yb.reshape(-1))
        l1 = F.cross_entropy(tail_logits[1].reshape(-1, 256), yb.reshape(-1))
        ntp_loss = 0.25 * l0 + 0.75 * l1

        # 2. Multi-Byte Horizon Decoder (MTP: predict b_{t+k} for k in {2, 3, 4, 6}!)
        # Note: yb[:, t] is already b_{t+1}, so target b_{t+k} is yb[:, t + k - 1]!
        mtp_loss = torch.zeros((), device=xb.device, dtype=torch.float32)
        if self.use_mtp and self.mtp_proj is not None:
            xp = torch.cat([x_fin, psi_fin], dim=-1)
            for head, k in zip(self.mtp_proj, self.mtp_horizons):
                shift = k - 1
                if L_orig > shift:
                    h_k = head(xp[:, : L_orig - shift])
                    lg_k = F.linear(h_k, m.emb.weight)
                    tgt_k = yb[:, shift:]
                    mtp_loss = mtp_loss + F.cross_entropy(lg_k.reshape(-1, 256), tgt_k.reshape(-1))
            mtp_loss = mtp_loss / len(self.mtp_horizons)

        # 3. Multi-Horizon Latent Field-JEPA Loss (predict EMA target Psi_{t+D} & X_{t+D}!)
        jepa_loss = torch.zeros((), device=xb.device, dtype=torch.float32)
        if self.use_jepa and self.target_backbone is not None and self.jepa_psi_preds is not None and self.jepa_x_preds is not None:
            with torch.no_grad():
                self.target_backbone.eval()
                self.target_backbone.barrier_scale = m.barrier_scale
                d_tgt = self.target_backbone(xb, steps=4, return_diagnostics=True)
                # Normalize target fields zero-mean unit-variance per token (I-JEPA LayerNorm stability!)
                psi_tgt = F.layer_norm(d_tgt["psi_final"].float(), (m.d_psi,))
                x_tgt = F.layer_norm(d_tgt["x_final"].float(), (m.h_state,))

            xp = torch.cat([x_fin, psi_fin], dim=-1)
            for p_head, x_head, delta in zip(self.jepa_psi_preds, self.jepa_x_preds, self.jepa_horizons):
                if L_orig > delta:
                    pred_psi = p_head(xp[:, : L_orig - delta]).float()
                    pred_x = x_head(xp[:, : L_orig - delta]).float()
                    tgt_psi = psi_tgt[:, delta:]
                    tgt_x = x_tgt[:, delta:]
                    loss_p = (1.0 - F.cosine_similarity(pred_psi, tgt_psi, dim=-1)).mean()
                    loss_x = (1.0 - F.cosine_similarity(pred_x, tgt_x, dim=-1)).mean()
                    jepa_loss = jepa_loss + (loss_p + 0.5 * loss_x)
            jepa_loss = jepa_loss / len(self.jepa_horizons)

        total = ntp_loss + (0.35 * mtp_loss if self.use_mtp else 0.0) + (0.35 * jepa_loss if self.use_jepa else 0.0) + 0.001 * eq_loss
        return {
            "loss": total,
            "ntp_loss": ntp_loss.detach(),
            "mtp_loss": mtp_loss.detach(),
            "jepa_loss": jepa_loss.detach(),
        }


def compute_repetition_metrics(texts: List[str]) -> Dict[str, float]:
    """Measure Distinct-4 char diversity & 6-char repetition loop rate across generated Chinese texts."""
    tot_4, uniq_4 = 0, set()
    loop_hits = 0
    total_chars = 0
    for txt in texts:
        chars = [c for c in txt if not c.isspace()]
        total_chars += len(chars)
        for i in range(max(0, len(chars) - 3)):
            uniq_4.add("".join(chars[i : i + 4]))
            tot_4 += 1
        # Check if any 4..8-char substring repeats >= 3 times consecutively (classic NTP loop!)
        has_loop = False
        for k in (2, 3, 4, 5, 6, 8):
            for i in range(max(0, len(chars) - 3 * k + 1)):
                seg = chars[i : i + k]
                if chars[i + k : i + 2 * k] == seg and chars[i + 2 * k : i + 3 * k] == seg:
                    has_loop = True
                    break
            if has_loop:
                break
        if has_loop:
            loop_hits += 1
    return {
        "distinct_4": float(len(uniq_4) / max(1, tot_4)),
        "loop_rate_pct": float(100.0 * loop_hits / max(1, len(texts))),
        "avg_chars": float(total_chars / max(1, len(texts))),
    }


@torch.no_grad()
def audit_zh_modes_and_diag(model: CausalPFDLMv3Fast, val_wiki: np.memmap, device: torch.device) -> Dict[str, float]:
    """Measure CKA(Psi,X), CKA(Psi,Z), Stiefel W_SV, and best slow-field mode Chinese word AUC."""
    model.eval()
    raw_all = bytes(val_wiki[:60_000])
    arts = [a.decode("utf-8", errors="ignore") for a in raw_all.split(b"\x00") if len(a) > 250][:25]
    n_modes = model.n_psi_heads
    iw_m = [[] for _ in range(n_modes)]
    we_m = [[] for _ in range(n_modes)]
    cka_p, cka_x, cka_z, sv_list = [], [], [], []

    for idx, art in enumerate(arts):
        b = art.encode("utf-8")[:512]
        while len(b) > 64 and (b[-1] & 0xC0) == 0x80:
            b = b[:-1]
        txt = b.decode("utf-8", errors="ignore")
        b = txt.encode("utf-8")
        if len(b) < 96:
            continue
        xb = torch.tensor(list(b), dtype=torch.long, device=device).unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            d = model(xb, steps=4, return_diagnostics=True)
        melt = 1.0 - d["ret_final"][0].float().cpu().numpy()
        if idx < 8:
            cka_p.append(d["psi_final"][0].float().cpu())
            cka_x.append(d["x_final"][0].float().cpu())
            cka_z.append(d["z_invar"][0].float().cpu())
            sv_list.append(torch.linalg.svdvals(d["w_final"].float()).cpu().numpy().reshape(-1))
        bp = 0
        for w in jieba.cut(txt):
            for ci, ch in enumerate(w):
                nb = len(ch.encode("utf-8"))
                ep = bp + nb - 1
                if ep > 3 and ep < len(b) and CJK_RE.match(ch) and nb == 3:
                    is_we = (ci == len(w) - 1)
                    for h in range(n_modes):
                        (we_m if is_we else iw_m)[h].append(float(melt[ep, h]))
                bp += nb

    mode_aucs = []
    for h in range(n_modes):
        iw, we = np.asarray(iw_m[h]), np.asarray(we_m[h])
        mode_aucs.append(roc_auc_binary(np.concatenate([iw, we]), np.concatenate([np.zeros(len(iw)), np.ones(len(we))])))
    pf = torch.cat(cka_p, dim=0); xf = torch.cat(cka_x, dim=0); zf = torch.cat(cka_z, dim=0)
    sub = torch.linspace(0, pf.shape[0] - 1, min(2048, pf.shape[0])).long()
    svs = np.concatenate(sv_list)
    return {
        "best_mode_word_auc": float(max(mode_aucs)),
        "mean_mode_word_auc": float(np.mean(mode_aucs)),
        "cka_psi_x": float(linear_cka(pf[sub], xf[sub])),
        "cka_psi_z": float(linear_cka(pf[sub], zf[sub])),
        "w_sv_mean": float(svs.mean()),
        "w_sv_p50": float(np.median(svs)),
    }


def run_condition(
    key: str,
    label: str,
    use_mtp: bool,
    use_jepa: bool,
    tr_edu: np.memmap,
    va_edu: np.memmap,
    va_wiki: np.memmap,
    device: torch.device,
    steps: int = 1200,
) -> dict:
    torch.manual_seed(42)
    np.random.seed(42)
    backbone = CausalPFDLMv3Fast(
        vocab_size=256, d_inv=192, h_state=384, d_psi=64, n_psi_heads=4,
        n_heads=6, n_field_heads=6, field_dim=48, chunk_size=64, window=64,
        mlp_x_dim=3072, default_steps=4, stiefel_every=1, alpha_mode="none",
    ).to(device)
    leak = verify_strict_causality(backbone, seq_len=128, steps=4)
    assert leak == 0.0
    tot_b, _ = backbone.count_parameters()

    wrapper = FieldJEPADecoderWrapper(backbone, use_mtp=use_mtp, use_jepa=use_jepa).to(device)
    train_params = [p for p in wrapper.parameters() if p.requires_grad]
    mb, ga, seq_len = 8, 4, 512  # 16,384 B/step x 1,200 = 19.66M clean Fineweb-Edu-ZH bytes!
    print(f"\n{'='*96}", flush=True)
    print(f"[{label}] backbone={tot_b:,} | mtp={use_mtp} | jepa={use_jepa} | leak={leak:.1e} | {steps*mb*ga*seq_len/1e6:.2f}M clean ZH bytes", flush=True)
    print(f"{'='*96}", flush=True)

    opt = torch.optim.AdamW(train_params, lr=8e-4, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_fn(s: int) -> float:
        w = 100
        if s < w:
            return (s + 1) / w
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, steps - w)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    rng = np.random.default_rng(42)
    hist = {"step": [], "val_bpb_512": [], "jepa_loss": [], "mtp_loss": []}
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        wrapper.train()
        backbone.barrier_scale = min(1.0, 0.15 + 0.85 * (step / max(1, int(0.15 * steps))))
        opt.zero_grad(set_to_none=True)
        s_ntp, s_mtp, s_jepa = 0.0, 0.0, 0.0
        for _ in range(ga):
            xb, yb = sample_byte_batch(tr_edu, mb, seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                T = int(rng.integers(3, 6))
                out = wrapper.forward_train(xb, yb, steps=T)
            (out["loss"] / ga).backward()
            s_ntp += float(out["ntp_loss"].item()) / ga
            s_mtp += float(out["mtp_loss"].item()) / ga
            s_jepa += float(out["jepa_loss"].item()) / ga
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()
        if use_jepa:
            wrapper.update_ema()

        if step % 300 == 0 or step == steps:
            vr = eval_bpb(backbone, va_edu, 512, device, is_potato=True, n_batches=16, batch_size=8, seed=101)
            bps = (step * mb * ga * seq_len) / max(1e-3, time.perf_counter() - t0)
            hist["step"].append(step); hist["val_bpb_512"].append(vr["bpb"])
            hist["jepa_loss"].append(s_jepa); hist["mtp_loss"].append(s_mtp)
            print(
                f"  [{key:10s}] step {step:4d}/{steps} | tr_ntp={s_ntp/LN2:.3f} | mtp={s_mtp/LN2:.3f} | "
                f"jepa={s_jepa:.3f} | val_bpb@512={vr['bpb']:.3f} | {bps:,.0f} B/s | {time.perf_counter()-t0:5.1f}s",
                flush=True,
            )

    train_sec = time.perf_counter() - t0
    extrap = {
        "512":  eval_bpb(backbone, va_edu, 512,  device, is_potato=True, n_batches=20, batch_size=8, seed=2026),
        "1024": eval_bpb(backbone, va_edu, 1024, device, is_potato=True, n_batches=16, batch_size=4, seed=2026),
        "2048": eval_bpb(backbone, va_edu, 2048, device, is_potato=True, n_batches=12, batch_size=2, seed=2026),
    }
    w_off = eval_bpb(backbone, va_edu, 1024, device, is_potato=True, zero_phi=True, n_batches=16, batch_size=4, seed=2026)
    psi_off = eval_bpb(backbone, va_edu, 1024, device, is_potato=True, zero_psi=True, n_batches=16, batch_size=4, seed=2026)
    diag = audit_zh_modes_and_diag(backbone, va_wiki, device)

    # Generation diversity & repetition-loop audit across 16 Chinese prompts (zero repetition penalty!)
    prompts = [
        "人工智能是一门研究", "良好的睡眠习惯对身体健康非常重要，", "在现代科学研究中，",
        "量子力学的发展改变了", "教育的核心目标不仅是", "地球的气候变化与",
        "计算机网络技术的进步使得", "中国传统文化中蕴含着",
    ]
    gens = []
    for pidx, p in enumerate(prompts):
        for s_off in (0, 100):
            g_txt = generate_zh_byte_text(
                backbone, list(p.encode("utf-8")), device, max_new_bytes=270,
                temperature=0.72, top_p=0.90, rep_penalty=1.0, stop_bytes=(BYTE_EOS,), seed=42 + pidx + s_off,
            )
            gens.append(p + g_txt)
    rep_stats = compute_repetition_metrics(gens)

    psi_delta = psi_off["bpb"] - extrap["1024"]["bpb"]
    w_delta = w_off["bpb"] - extrap["1024"]["bpb"]
    print(
        f"  --> [{label} DONE {train_sec:.0f}s] Edu BPB: @512={extrap['512']['bpb']:.3f} | "
        f"@1024={extrap['1024']['bpb']:.3f} (W=0:+{w_delta:.3f} | Psi=0:+{psi_delta:.3f}) | @2048={extrap['2048']['bpb']:.3f}\n"
        f"      Gen Diversity: Distinct-4={rep_stats['distinct_4']:.3f} | LoopRate={rep_stats['loop_rate_pct']:.1f}% | "
        f"BestModeWordAUC={diag['best_mode_word_auc']:.3f} | CKA(Psi,X)={diag['cka_psi_x']:.3f}",
        flush=True,
    )

    del wrapper, backbone, opt
    torch.cuda.empty_cache()
    return {
        "label": label, "use_mtp": use_mtp, "use_jepa": use_jepa,
        "train_seconds": train_sec, "history": hist, "extrap": extrap,
        "w_off_1024": w_off, "psi_off_1024": psi_off,
        "w_penalty_1024": w_delta, "psi_penalty_1024": psi_delta,
        "diagnostics": diag, "rep_stats": rep_stats, "sample_gens": gens[:4],
    }


def plot_jepa_comparison(results: Dict[str, dict], out_path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    order = ["ntp", "mtp", "jepa_mtp"]
    colors = {"ntp": "#6B7280", "mtp": "#2563EB", "jepa_mtp": "#DC2626"}
    markers = {"ntp": "^", "mtp": "s", "jepa_mtp": "o"}

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.0))

    # Panel 1: 1-Byte Unified BPB Extrapolation (512 -> 1024 -> 2048 B)
    lens = [512, 1024, 2048]
    for k in order:
        r = results[k]
        ys = [r["extrap"][str(L)]["bpb"] for L in lens]
        axes[0].plot(lens, ys, f"-{markers[k]}", color=colors[k], lw=2.4 if k == "jepa_mtp" else 1.9, ms=6.2, label=r["label"])
        for xl, yv in zip(lens, ys):
            dy = -14 if k == "jepa_mtp" else (7 if k == "ntp" else -2)
            axes[0].annotate(f"{yv:.3f}", (xl, yv), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8.0, color=colors[k])
    axes[0].set_xscale("log", base=2); axes[0].set_xticks(lens)
    axes[0].set_xticklabels(["512 B (1x)", "1024 B (2x)", "2048 B (4x)"])
    axes[0].set_title("A. 洁净中文 Edu 验证 BPB (同 6M 骨干, 19.7M B)")
    axes[0].set_ylabel("1-Byte BPB (越低越好)")
    axes[0].grid(True, alpha=0.25); axes[0].legend(fontsize=8.2)

    # Panel 2: Slow-Field Psi Indispensability (Psi=0 penalty) & Best Mode Word-Boundary AUC!
    x = np.arange(len(order))
    lbls = ["纯 1-Byte\nNTP", "多字节解码\nMTP-Only", "Field-JEPA\n+ 多字节解码"]
    psi_pens = [results[k]["psi_penalty_1024"] for k in order]
    w_aucs = [results[k]["diagnostics"]["best_mode_word_auc"] for k in order]
    bars = axes[1].bar(x - 0.18, psi_pens, 0.34, color=[colors[k] for k in order], alpha=0.85, label="关掉慢场 Psi=0 掉点 (+BPB)")
    for rect, v in zip(bars, psi_pens):
        axes[1].text(rect.get_x() + rect.get_width() / 2, v + 0.005, f"+{v:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax1r = axes[1].twinx()
    ax1r.plot(x + 0.18, w_aucs, "-D", color="#059669", lw=2.2, ms=6.5, label="最强慢模态中文分词 AUC")
    for xi, v in zip(x + 0.18, w_aucs):
        ax1r.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.2, color="#065F46")
    axes[1].set_xticks(x); axes[1].set_xticklabels(lbls, fontsize=9.2)
    axes[1].set_ylabel("慢场 Psi=0 惩罚 (+BPB，越高说明慢场越核心)")
    ax1r.set_ylabel("慢模态词边界 AUC", color="#059669")
    axes[1].set_title("B. Field-JEPA 是否真正激活了宏观慢场 Psi？")
    axes[1].grid(True, axis="y", alpha=0.25)
    l1, lb1 = axes[1].get_legend_handles_labels(); l2, lb2 = ax1r.get_legend_handles_labels()
    axes[1].legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.0)

    # Panel 3: Generation Quality — Distinct-4 Diversity & Repetition-Loop Rate (Zero rep_penalty!)
    d4 = [results[k]["rep_stats"]["distinct_4"] * 100.0 for k in order]
    lr = [results[k]["rep_stats"]["loop_rate_pct"] for k in order]
    b1 = axes[2].bar(x - 0.18, d4, 0.34, color="#059669", alpha=0.84, label="Distinct-4 多样性 % (越高越好)")
    b2 = axes[2].bar(x + 0.18, lr, 0.34, color="#DC2626", alpha=0.80, label="恶性复读率 % (越低越好)")
    for rect, v in zip(b1, d4):
        axes[2].text(rect.get_x() + rect.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#065F46")
    for rect, v in zip(b2, lr):
        axes[2].text(rect.get_x() + rect.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#991B1B")
    axes[2].set_xticks(x); axes[2].set_xticklabels(lbls, fontsize=9.2)
    axes[2].set_ylim(0, 108)
    axes[2].set_ylabel("百分比 (%)")
    axes[2].set_title("C. 无惩罚原生生成测试：多样性 vs 复读死循环率 (16次采样)")
    axes[2].grid(True, axis="y", alpha=0.25); axes[2].legend(fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("runs/v32_field_jepa")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    tr_edu = np.memmap(Path("data/zh_edu_overnight/train_edu_zh.bin"), dtype=np.uint8, mode="r")
    va_edu = np.memmap(Path("data/zh_edu_overnight/val_edu_zh.bin"), dtype=np.uint8, mode="r")
    va_wiki = np.memmap(Path("data/zh_wiki_bytes/val_bytes.bin"), dtype=np.uint8, mode="r")

    print(f"{'#'*96}", flush=True)
    print("EXPERIMENT 23: BEYOND NTP — FIELD-JEPA + MULTI-BYTE DECODER POTATO v3.2 (3-WAY ABLATION)", flush=True)
    print(f"{'#'*96}", flush=True)

    results = {}
    for key, label, u_mtp, u_jepa in [
        ("ntp",      "Pure 1-Byte NTP",            False, False),
        ("mtp",      "MTP-Only (k=1,2,3,4,6)",     True,  False),
        ("jepa_mtp", "Field-JEPA + MTP Decoder",   True,  True),
    ]:
        results[key] = run_condition(key, label, u_mtp, u_jepa, tr_edu, va_edu, va_wiki, device, steps=1200)
        (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_jepa_comparison(results, out_dir / "v32_field_jepa_comparison.png")
    print(f"\nEXPERIMENT 23 (FIELD-JEPA + DECODER) COMPLETE in {(time.perf_counter()-t_all)/60:.1f} min! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
