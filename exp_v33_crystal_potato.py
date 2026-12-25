"""Experiment 24: Crystal-Potato v1.0 — Vacuum-Probe Crystallization & Boltzmann Potential-Well Decoding.

100% Pure Particle-Field Encoding & Decoding (ZERO separate decoder heads, ZERO 1-byte NTP,
ZERO tokenizer, vocab = 256 real UTF-8 particles + 1 Vacuum Probe Particle VAC_ID=256):
  - Trains on 19.66M clean Fineweb-Edu-Chinese-V2.1 bytes (1,200 steps, B=8, GA=4, L=512 B,
    block_size=16 B = 32 crystal blocks/seq, strict inter-block causality leak == 0.00e+00!).
  - Evaluates:
      1) Multi-mask-level Crystallization BPB & Accuracy (p = 25%, 50%, 75%, 100% vacuum)
         across 512 B (1x) -> 1024 B (2x) -> 2048 B (4x) + W=0 / Psi=0 Dual-Field Ablations;
      2) Live Step-by-Step Crystal Nucleation Generation Traces (watching Chinese sentences
         crystallize out of pure vacuum ░░░░░░░░░░░░░░░░ in 8 steps = 2x parallel speed!);
      3) Bidirectional Middle-Infilling (impossible for strictly left-to-right NTP!).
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

from exp_v31_byte_zero_tokenizer import sample_byte_batch
from potato_crystal import CrystalPotatoLM, VAC_ID


LN2 = math.log(2.0)


def sample_block_vacuum_probes(
    clean_tokens: torch.Tensor,
    block_size: int = 16,
    fixed_p: float | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Corrupt each C-byte block independently with Vacuum Probes VAC_ID=256.

    Returns:
      probe_tokens: [B, L] with masked positions set to VAC_ID
      mask_bool:    [B, L] True where position is a Vacuum Probe
      weights:      [B, L] ELBO-balanced loss weights per block
    """
    B, L = clean_tokens.shape
    C = block_size
    N_blk = L // C
    dev = clean_tokens.device

    if fixed_p is not None:
        p_blk = torch.full((B, N_blk, 1), float(fixed_p), device=dev)
    else:
        p_blk = torch.empty((B, N_blk, 1), device=dev).uniform_(0.06, 1.0)
        # 15% pure full-vacuum blocks (p=1.0) so step-0 nucleation from pure vacuum is super crisp!
        full_vac = torch.rand((B, N_blk, 1), device=dev) < 0.15
        p_blk = torch.where(full_vac, torch.ones_like(p_blk), p_blk)

    u = torch.rand((B, N_blk, C), device=dev)
    mask = u < p_blk
    # Guarantee at least 1 vacuum probe in every block
    none_masked = ~mask.any(dim=-1, keepdim=True)
    if none_masked.any():
        rand_pos = torch.randint(0, C, (B, N_blk, 1), device=dev)
        one_hot = torch.zeros_like(mask).scatter_(-1, rand_pos, True)
        mask = mask | (none_masked & one_hot)

    mask_flat = mask.view(B, L)
    probe_tokens = torch.where(mask_flat, torch.full_like(clean_tokens, VAC_ID), clean_tokens)
    # Clamped inverse-p weighting (smooth MDLM/BD3-LM ELBO balance)
    w_blk = (1.0 / p_blk.clamp(min=0.25)).expand(B, N_blk, C).reshape(B, L)
    return probe_tokens, mask_flat, w_blk


@torch.no_grad()
def eval_crystal_bpb(
    model: CrystalPotatoLM,
    val_bytes: np.memmap,
    seq_len: int,
    device: torch.device,
    fixed_p: float | None = 0.50,
    zero_w: bool = False,
    zero_psi: bool = False,
    n_batches: int = 16,
    batch_size: int = 8,
    seed: int = 2026,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tot_nats, tot_acc, tot_cnt = 0.0, 0.0, 0
    for _ in range(n_batches):
        xb, _ = sample_byte_batch(val_bytes, batch_size, seq_len, rng, device)
        pb, mask, _ = sample_block_vacuum_probes(xb, block_size=model.block_size, fixed_p=fixed_p)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lg = model.forward_crystal(xb, pb, steps=4, zero_w=zero_w, zero_psi=zero_psi)["logits"]
        lg_m = lg[mask].float()
        tg_m = xb[mask]
        loss = F.cross_entropy(lg_m, tg_m, reduction="sum")
        acc = (lg_m.argmax(dim=-1) == tg_m).float().sum()
        tot_nats += float(loss.item())
        tot_acc += float(acc.item())
        tot_cnt += int(tg_m.numel())
    nats = tot_nats / max(1, tot_cnt)
    return {"nats": nats, "bpb": nats / LN2, "acc": tot_acc / max(1, tot_cnt)}


@torch.no_grad()
def bidirectional_infill_demo(
    model: CrystalPotatoLM,
    prefix: str,
    missing_true: str,
    suffix: str,
    device: torch.device,
) -> Dict[str, str]:
    """Bidirectional middle-infilling inside a 16-byte crystal block (IMPOSSIBLE for left-to-right NTP!)."""
    model.eval()
    C = model.block_size
    pre_b = list(prefix.encode("utf-8"))
    mid_b = list(missing_true.encode("utf-8"))
    suf_b = list(suffix.encode("utf-8"))

    # Place [mid_b + suf_b] inside the active 16-byte block!
    # Keep prefix aligned to multiple of C (left-pad with 0 if needed)
    rem = len(pre_b) % C
    lpad = (C - rem) if rem != 0 else 0
    hist = ([0] * lpad) + pre_b

    block_true = (mid_b + suf_b)[:C]
    if len(block_true) < C:
        block_true = block_true + [0] * (C - len(block_true))
    n_mid = min(len(mid_b), C)
    cur_blk = ([VAC_ID] * n_mid) + block_true[n_mid:]

    # Iteratively crystallize ONLY the middle vacuum bytes using BOTH left prefix AND right suffix!
    for _ in range(max(1, math.ceil(n_mid / 2))):
        vac_pos = [i for i in range(n_mid) if cur_blk[i] == VAC_ID]
        if not vac_pos:
            break
        clean_in = torch.tensor([hist + [0] * C], dtype=torch.long, device=device)
        probe_in = torch.tensor([hist + cur_blk], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lg = model.forward_crystal(clean_in, probe_in, steps=4)["logits"][0, -C:].float()
        probs = F.softmax(lg, dim=-1)
        cands = []
        for pos in vac_pos:
            v = int(probs[pos].argmax().item())
            cands.append((float(probs[pos, v].item()), pos, v))
        cands.sort(key=lambda x: x[0], reverse=True)
        for _, pos, v in cands[:2]:
            cur_blk[pos] = v

    infilled_mid = bytes(cur_blk[:n_mid]).decode("utf-8", errors="replace")
    return {
        "masked_input": f"{prefix}[{'░'*len(missing_true)}]{suffix}",
        "true_missing": missing_true,
        "crystallized": infilled_mid,
        "full_result": f"{prefix}【{infilled_mid}】{suffix}",
    }


def plot_crystal_summary(hist: dict, mask_curve: dict, extrap: dict, w_off: dict, psi_off: dict, out_path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.9))

    # Panel 1: Training convergence (p=50% crystallization BPB & Accuracy)
    axes[0].plot(hist["step"], hist["val_bpb_50"], "-o", color="#DC2626", lw=2.3, ms=5.5, label="50% 真空探针结晶 BPB (越低越好)")
    ax0r = axes[0].twinx()
    ax0r.plot(hist["step"], [a * 100.0 for a in hist["val_acc_50"]], "--s", color="#059669", lw=2.0, ms=5.0, label="50% 真空探针字节还原率 %")
    axes[0].set_title("A. Crystal-Potato v1.0 真空试探粒子结晶训练曲线")
    axes[0].set_xlabel("训练步数 (共 19.66M 洁净中文字节)")
    axes[0].set_ylabel("结晶 BPB", color="#DC2626")
    ax0r.set_ylabel("字节还原准确率 (%)", color="#059669")
    axes[0].grid(True, alpha=0.25)
    l1, lb1 = axes[0].get_legend_handles_labels(); l2, lb2 = ax0r.get_legend_handles_labels()
    axes[0].legend(l1 + l2, lb1 + lb2, fontsize=8.0, loc="center right")

    # Panel 2: Crystallization BPB & Accuracy across Mask Fractions (25% -> 50% -> 75% -> 100% Pure Vacuum!)
    ps = [0.25, 0.50, 0.75, 1.00]
    p_lbls = ["25% 真空\n(75%已结晶)", "50% 真空\n(半结晶)", "75% 真空\n(初成核)", "100% 纯真空\n(整块16B生成)"]
    bpbs = [mask_curve[str(p)]["bpb"] for p in ps]
    accs = [mask_curve[str(p)]["acc"] * 100.0 for p in ps]
    x = np.arange(len(ps))
    b1 = axes[1].bar(x - 0.18, bpbs, 0.34, color="#2563EB", alpha=0.85, label="结晶 BPB (越低越好)")
    for rect, v in zip(b1, bpbs):
        axes[1].text(rect.get_x() + rect.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, color="#1D4ED8")
    ax1r = axes[1].twinx()
    ax1r.plot(x + 0.18, accs, "-o", color="#DC2626", lw=2.2, ms=6.2, label="单步 Top-1 结晶准确率 %")
    for xi, v in zip(x + 0.18, accs):
        ax1r.annotate(f"{v:.1f}%", (xi, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.2, fontweight="bold", color="#991B1B")
    axes[1].set_xticks(x); axes[1].set_xticklabels(p_lbls, fontsize=8.6)
    axes[1].set_ylabel("结晶 BPB", color="#1D4ED8")
    ax1r.set_ylabel("Top-1 字节结晶准确率 (%)", color="#DC2626")
    axes[1].set_title("B. 双向协同效应：已结晶粒子越多 → 剩余真空粒子势阱越尖锐！")
    axes[1].grid(True, axis="y", alpha=0.25)
    l1, lb1 = axes[1].get_legend_handles_labels(); l2, lb2 = ax1r.get_legend_handles_labels()
    axes[1].legend(l1 + l2, lb1 + lb2, fontsize=8.0, loc="upper left")

    # Panel 3: Zero-Shot 1x -> 4x Extrapolation + Dual-Field Ablations (W=0 & Psi=0!)
    lens = [512, 1024, 2048]
    y_ex = [extrap[str(L)]["bpb"] for L in lens]
    axes[2].plot(lens, y_ex, "-o", color="#DC2626", lw=2.6, ms=6.5, label="Crystal-Potato v1.0 (50% 真空 BPB)")
    axes[2].scatter([1024], [w_off["bpb"]], color="#111827", marker="x", s=95, lw=2.4, zorder=5,
                    label=f"关掉快场 W=0 (@1kB): {w_off['bpb']:.3f} (+{w_off['bpb']-extrap['1024']['bpb']:.3f})")
    axes[2].scatter([1024], [psi_off["bpb"]], color="#7C3AED", marker="D", s=65, zorder=5,
                    label=f"关掉慢场 Psi=0 (@1kB): {psi_off['bpb']:.3f} (+{psi_off['bpb']-extrap['1024']['bpb']:.3f})")
    for xl, yv in zip(lens, y_ex):
        axes[2].annotate(f"{yv:.3f}", (xl, yv), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.4, fontweight="bold", color="#991B1B")
    axes[2].set_xscale("log", base=2); axes[2].set_xticks(lens)
    axes[2].set_xticklabels(["512 B (1x)", "1024 B (2x)", "2048 B (4x)"])
    axes[2].set_ylabel("50% 真空探针结晶 BPB")
    axes[2].set_title("C. 跨块 O(1) 势场 1x -> 4x 外推与双场消融 (W=0 / Psi=0)")
    axes[2].grid(True, alpha=0.25); axes[2].legend(fontsize=7.8, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("runs/v33_crystal_potato")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    tr_edu = np.memmap(Path("data/zh_edu_overnight/train_edu_zh.bin"), dtype=np.uint8, mode="r")
    va_edu = np.memmap(Path("data/zh_edu_overnight/val_edu_zh.bin"), dtype=np.uint8, mode="r")

    torch.manual_seed(42)
    np.random.seed(42)
    model = CrystalPotatoLM(
        n_real_particles=256, d_inv=192, h_state=384, d_psi=64, n_psi_heads=4,
        n_heads=6, n_field_heads=6, field_dim=48, block_size=16, ctx_window=32,
        mlp_x_dim=3072, default_steps=4, stiefel_every=2,
    ).to(device)
    tot, ne = model.count_parameters()

    steps, mb, ga, seq_len = 1200, 8, 4, 512  # Exact 19.66M clean Fineweb-Edu-ZH bytes (~16 min!)
    print(f"{'#'*96}", flush=True)
    print("EXPERIMENT 24: CRYSTAL-POTATO v1.0 — VACUUM-PROBE CRYSTALLIZATION + BOLTZMANN READOUT", flush=True)
    print(f"  tot={tot:,} non_emb={ne:,} | ZERO separate decoder | block_size=16 B | 19.66M clean ZH bytes", flush=True)
    print(f"{'#'*96}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_fn(s: int) -> float:
        w = 100
        if s < w:
            return (s + 1) / w
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, steps - w)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    rng = np.random.default_rng(42)
    hist = {"step": [], "val_bpb_50": [], "val_acc_50": [], "inv_tau": []}
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        model.barrier_scale = min(1.0, 0.15 + 0.85 * (step / max(1, int(0.15 * steps))))
        opt.zero_grad(set_to_none=True)
        s_ce = 0.0
        for _ in range(ga):
            xb, _ = sample_byte_batch(tr_edu, mb, seq_len, rng, device)
            pb, mask, w_mat = sample_block_vacuum_probes(xb, block_size=model.block_size)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                T = int(rng.integers(3, 6))
                out = model.forward_crystal(xb, pb, steps=T)
                ce_tok = F.cross_entropy(out["logits"].reshape(-1, 256), xb.reshape(-1), reduction="none").view_as(xb)
                m_f = mask.float()
                loss_ce = (ce_tok * w_mat * m_f).sum() / (w_mat * m_f).sum().clamp(min=1.0)
                loss = loss_ce + 0.001 * out["eq_loss"]
            (loss / ga).backward()
            s_ce += float(loss_ce.item()) / ga
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 300 == 0 or step == steps:
            vr = eval_crystal_bpb(model, va_edu, 512, device, fixed_p=0.50, n_batches=16, batch_size=8, seed=101)
            inv_t = float(model.log_inv_temp.float().clamp(-1.0, 4.2).exp().item())
            bps = (step * mb * ga * seq_len) / max(1e-3, time.perf_counter() - t0)
            hist["step"].append(step); hist["val_bpb_50"].append(vr["bpb"])
            hist["val_acc_50"].append(vr["acc"]); hist["inv_tau"].append(inv_t)
            print(
                f"  [Crystal] step {step:4d}/{steps} | tr_bpb={s_ce/LN2:.3f} | "
                f"val50_bpb={vr['bpb']:.3f} | val50_acc={vr['acc']*100:5.1f}% | 1/tau={inv_t:.1f} | {bps:,.0f} B/s | {time.perf_counter()-t0:5.1f}s",
                flush=True,
            )

    train_sec = time.perf_counter() - t0
    torch.save(model.state_dict(), out_dir / "crystal_potato_v1.pt")

    # 1. Multi-Mask Fraction Crystallization Curve (25% -> 50% -> 75% -> 100% Pure Vacuum!)
    mask_curve = {}
    print(f"\n{'#'*96}", flush=True)
    print("CRYSTALLIZATION CURVE ACROSS VACUUM FRACTIONS (512 B)", flush=True)
    print(f"{'#'*96}", flush=True)
    for p in (0.25, 0.50, 0.75, 1.00):
        r = eval_crystal_bpb(model, va_edu, 512, device, fixed_p=p, n_batches=16, batch_size=8, seed=2026)
        mask_curve[str(p)] = r
        print(f"  Vacuum Fraction p={p*100:5.1f}% | BPB={r['bpb']:.3f} | Top-1 Byte Acc={r['acc']*100:5.1f}%", flush=True)

    # 2. Zero-Shot 1x -> 4x Extrapolation + Dual-Field Ablations (W=0 & Psi=0!)
    extrap = {
        "512":  eval_crystal_bpb(model, va_edu, 512,  device, fixed_p=0.50, n_batches=20, batch_size=8, seed=2026),
        "1024": eval_crystal_bpb(model, va_edu, 1024, device, fixed_p=0.50, n_batches=16, batch_size=4, seed=2026),
        "2048": eval_crystal_bpb(model, va_edu, 2048, device, fixed_p=0.50, n_batches=12, batch_size=2, seed=2026),
    }
    w_off = eval_crystal_bpb(model, va_edu, 1024, device, fixed_p=0.50, zero_w=True, n_batches=16, batch_size=4, seed=2026)
    psi_off = eval_crystal_bpb(model, va_edu, 1024, device, fixed_p=0.50, zero_psi=True, n_batches=16, batch_size=4, seed=2026)
    print(
        f"\n  --> [1x->4x Extrap @50% Vac] 512B={extrap['512']['bpb']:.3f} | "
        f"1024B={extrap['1024']['bpb']:.3f} (W=0:{w_off['bpb']:.3f} | Psi=0:{psi_off['bpb']:.3f}) | 2048B={extrap['2048']['bpb']:.3f}",
        flush=True,
    )

    # 3. LIVE PHYSICAL CRYSTAL NUCLEATION GENERATION TRACES (Non-NTP Parallel Generation!)
    print(f"\n{'#'*96}", flush=True)
    print("LIVE PHYSICAL CRYSTAL NUCLEATION TRACES (CHINESE CRYSTALLIZING OUT OF PURE VACUUM!)", flush=True)
    print(f"{'#'*96}", flush=True)
    gen_prompts = [
        "人工智能是一门研究",
        "良好的睡眠习惯对身体健康非常",
        "在现代科学研究中，",
        "教育的核心目标不仅是",
    ]
    gen_records = []
    with open(out_dir / "crystal_nucleation_traces.txt", "w", encoding="utf-8") as f:
        for idx, pr in enumerate(gen_prompts):
            txt, traces = model.crystallize_generate(
                list(pr.encode("utf-8")), n_blocks=6, nuc_steps_per_block=8,
                temperature=0.72, top_p=0.90, seed=42 + idx, record_trace=True,
            )
            gen_records.append({"prompt": pr, "generated": txt, "block1_trace": traces[0] if traces else []})
            print(f"\n  [Crystal Gen {idx+1}] {txt}", flush=True)
            f.write(f"[Crystal Gen {idx+1}] Prompt: {pr}\nFull: {txt}\n")
            if traces:
                print(f"    -- Block 1 Nucleation Trace (16 bytes from pure vacuum in 8 parallel steps) --", flush=True)
                f.write("    -- Block 1 Nucleation Trace --\n")
                for s_i, frame in enumerate(traces[0]):
                    print(f"      Step {s_i}: {frame}", flush=True)
                    f.write(f"      Step {s_i}: {frame}\n")
            f.write("\n" + "-" * 72 + "\n\n")

    # 4. Bidirectional Middle-Infilling Demo (IMPOSSIBLE for Left-to-Right NTP!)
    print(f"\n{'#'*96}", flush=True)
    print("BIDIRECTIONAL MIDDLE-INFILLING (USING BOTH LEFT & RIGHT CONTEXT SIMULTANEOUSLY!)", flush=True)
    print(f"{'#'*96}", flush=True)
    infill_cases = [
        ("人工智能是计算机", "科学", "的重要分支。"),
        ("良好的睡眠习惯对", "身体", "健康非常重要。"),
        ("在现代社会的发展", "过程", "中，科技起着重要作用。"),
        ("中国是一个历史", "悠久", "的国家。"),
    ]
    infill_results = []
    for pre, true_m, suf in infill_cases:
        ir = bidirectional_infill_demo(model, pre, true_m, suf, device)
        infill_results.append(ir)
        print(f"  Input: {ir['masked_input']}  (True: {true_m})  -->  {ir['full_result']}", flush=True)

    plot_crystal_summary(hist, mask_curve, extrap, w_off, psi_off, out_dir / "crystal_potato_summary.png")

    summary = {
        "total_minutes": (time.perf_counter() - t_all) / 60.0,
        "total_params": tot, "non_emb_params": ne, "train_seconds": train_sec,
        "final_inv_tau": float(model.log_inv_temp.float().clamp(-1.0, 4.2).exp().item()),
        "history": hist, "mask_curve": mask_curve, "extrap": extrap,
        "w_off_1024": w_off, "psi_off_1024": psi_off,
        "gen_records": gen_records, "infill_results": infill_results,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nEXPERIMENT 24 (CRYSTAL-POTATO v1.0) COMPLETE in {summary['total_minutes']:.1f} min! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
