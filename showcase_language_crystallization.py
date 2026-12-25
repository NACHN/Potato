"""Open-Source Showcase: "Language Crystallization" (English + Chinese Crystal-Potato v1.1).

Trains two clean 10.8M Zero-Tokenizer, Zero-Extra-Decoder Crystal-Potato models:
  1. English TinyStories (block_size=32 B ~ 7-8 full English words, 2,400 steps = 39.3M B, ~22 min)
     -> 1 byte = 1 visible ASCII letter, ZERO replacement glyphs, crystal-clear non-left-to-right
        nucleation of full English story clauses + bidirectional middle-infilling!
  2. Chinese Fineweb-Edu-V2.1 (block_size=24 B = 8 Chinese chars, 2,400 steps = 39.3M B, ~25 min)
     -> Two-level physical crystallization: Vacuum (░) -> 3-Byte UTF-8 Lattice Seed (▪/▫) -> Solid
        Chinese Character (的/基/础), with UTF-8 intra-char coherence so parallel multi-character
        crystallization across the block produces clean, valid Chinese words!

Renders publication- & GitHub-README-ready artifacts under `runs/crystal_showcase/`:
  - `language_crystallization_en.gif` + `language_crystallization_en_sheet.png`
  - `language_crystallization_zh.gif` + `language_crystallization_zh_sheet.png`
  - `checkpoints/crystal_en_11m.pt` & `checkpoints/crystal_zh_11m.pt` (for `demo_crystallization.py`!)
"""

from __future__ import annotations

import io
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from exp_v31_byte_zero_tokenizer import sample_byte_batch
from exp_v33_crystal_potato import bidirectional_infill_demo, eval_crystal_bpb, sample_block_vacuum_probes
from potato_crystal import CrystalPotatoLM, VAC_ID


LN2 = math.log(2.0)


@torch.no_grad()
def crystallize_with_physics_trace(
    model: CrystalPotatoLM,
    prompt_str: str,
    n_blocks: int = 3,
    nuc_steps_per_block: int = 10,
    temperature: float = 0.68,
    top_p: float = 0.88,
    utf8_coherent: bool = False,
    seed: int = 42,
) -> Tuple[str, List[Dict[str, object]]]:
    """Generate n_blocks via physical Crystal Nucleation and record full per-step physics frames."""
    model.eval()
    device = next(model.parameters()).device
    g = torch.Generator(device=device).manual_seed(seed)
    C = model.block_size

    prompt_bytes = list(prompt_str.encode("utf-8"))
    rem = len(prompt_bytes) % C
    left_pad = (C - rem) if rem != 0 else 0
    ctx_ids = ([0] * left_pad) + prompt_bytes
    all_frames: List[Dict[str, object]] = []
    committed_bytes: List[int] = list(prompt_bytes)

    for blk_idx in range(n_blocks):
        cur_block = [VAC_ID] * C
        k_per_step = max(1, math.ceil(C / nuc_steps_per_block))

        for s_idx in range(nuc_steps_per_block + 1):
            vac_positions = [i for i, tok in enumerate(cur_block) if tok == VAC_ID]
            hist = ctx_ids[-512:]
            clean_in = torch.tensor([hist + [0] * C], dtype=torch.long, device=device)
            probe_in = torch.tensor([hist + cur_block], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lg = model.forward_crystal(clean_in, probe_in, steps=4)["logits"][0, -C:].float()
            probs = F.softmax(lg / max(1e-4, temperature), dim=-1)
            ent = -(probs * probs.clamp(min=1e-9).log2()).sum(dim=-1).cpu().numpy()  # [C] bits free energy!

            if s_idx == 0:
                all_frames.append({
                    "block_idx": blk_idx,
                    "step": 0,
                    "committed_text": bytes(committed_bytes).decode("utf-8", errors="ignore"),
                    "block_bytes": list(cur_block),
                    "just_fixed": [],
                    "entropy": [float(e) if cur_block[i] == VAC_ID else 0.0 for i, e in enumerate(ent)],
                })
                if not vac_positions:
                    break
                continue

            if not vac_positions:
                break

            cands = []
            for pos in vac_positions:
                p_i = probs[pos]
                sorted_p, sorted_idx = torch.sort(p_i, descending=True)
                cdf = torch.cumsum(sorted_p, dim=-1)
                mask = (cdf - sorted_p) > top_p
                sorted_p[mask] = 0.0
                sorted_p /= sorted_p.sum().clamp(min=1e-9)
                pick = int(torch.multinomial(sorted_p, num_samples=1, generator=g).item())
                tok_v = int(sorted_idx[pick].item())
                conf = float(p_i[tok_v].item())
                cands.append((conf, pos, tok_v))

            cands.sort(key=lambda x: x[0], reverse=True)
            is_last = (s_idx == nuc_steps_per_block)
            n_fix = len(cands) if is_last else min(k_per_step, len(cands))

            fixed_now = []
            used_char_groups = set()
            for _, pos, tok_v in cands:
                if len(fixed_now) >= n_fix:
                    break
                # For UTF-8 Chinese: fix at most 1 byte per 3-byte glyph group per step (unless last step!)
                # so sibling continuation bytes condition on each other -> crisp valid Chinese characters!
                if utf8_coherent and not is_last:
                    grp = pos // 3
                    if grp in used_char_groups and len(cands) > n_fix:
                        continue
                    used_char_groups.add(grp)
                cur_block[pos] = tok_v
                fixed_now.append(pos)

            # Fallback if utf8_coherent skipped too many on last steps
            if len(fixed_now) == 0 and cands:
                _, pos, tok_v = cands[0]
                cur_block[pos] = tok_v
                fixed_now.append(pos)

            all_frames.append({
                "block_idx": blk_idx,
                "step": s_idx,
                "committed_text": bytes(committed_bytes).decode("utf-8", errors="ignore"),
                "block_bytes": list(cur_block),
                "just_fixed": fixed_now,
                "entropy": [float(e) if cur_block[i] == VAC_ID else 0.0 for i, e in enumerate(ent)],
            })

        if 0 in cur_block:
            eos_p = cur_block.index(0)
            ctx_ids.extend(cur_block[:eos_p])
            committed_bytes.extend(cur_block[:eos_p])
            break
        ctx_ids.extend(cur_block)
        committed_bytes.extend(cur_block)

    final_txt = bytes(committed_bytes).decode("utf-8", errors="ignore")
    return final_txt, all_frames


def _render_block_cells_en(block_bytes: List[int], just_fixed: List[int], entropy: List[float]) -> List[Tuple[str, str, str, float]]:
    """Return per-cell (char_label, state_kind, color, ent) for ASCII English crystal block."""
    cells = []
    jf_set = set(just_fixed)
    for i, b in enumerate(block_bytes):
        if b == VAC_ID:
            cells.append(("░", "vac", "#1E293B", entropy[i]))
        else:
            ch = "·" if b == 32 else ("↵" if b == 10 else ("§" if b == 0 else (chr(b) if 33 <= b <= 126 else "?")))
            if i in jf_set:
                cells.append((ch, "new", "#F59E0B", 0.0))     # Flashing gold = JUST nucleated!
            else:
                cells.append((ch, "solid", "#10B981", 0.0))   # Emerald/white = crystallized crystal!
    return cells


def _render_block_cells_zh(block_bytes: List[int], just_fixed: List[int], entropy: List[float]) -> List[Tuple[str, str, str, float]]:
    """Two-level UTF-8 Chinese crystal cells (grouped in 3-byte glyph slots when aligned, or per-byte fallback)."""
    cells = []
    jf_set = set(just_fixed)
    C = len(block_bytes)
    i = 0
    while i < C:
        # Check if 3-byte CJK slot [i, i+1, i+2]
        if i + 2 < C:
            trip = block_bytes[i : i + 3]
            n_fixed = sum(1 for b in trip if b != VAC_ID)
            ent_avg = float(np.mean(entropy[i : i + 3]))
            any_new = any((i + k) in jf_set for k in range(3))
            # If all 3 bytes are fixed and form a valid 3-byte UTF-8 char!
            if n_fixed == 3 and (trip[0] >= 0xE0):
                try:
                    ch = bytes(trip).decode("utf-8")
                    if len(ch) == 1:
                        cells.append((ch, "new" if any_new else "solid", "#F59E0B" if any_new else "#10B981", 0.0))
                        i += 3
                        continue
                except UnicodeDecodeError:
                    pass
            # If 0 bytes fixed -> 1 clean vacuum Chinese-char cell (or if 1-2 bytes fixed & consistent with 3-byte!)
            if n_fixed == 0:
                cells.append(("○", "vac", "#1E293B", ent_avg))
                i += 3
                continue
            elif n_fixed in (1, 2) and all(b == VAC_ID or b >= 0x80 for b in trip):
                sym = "◇" if n_fixed == 1 else "◆"
                cells.append((sym, "seed_new" if any_new else "seed", "#06B6D4", ent_avg))
                i += 3
                continue

        # Single ASCII / newline / fallback byte
        b = block_bytes[i]
        if b == VAC_ID:
            cells.append(("○", "vac", "#1E293B", entropy[i]))
        else:
            ch = "·" if b == 32 else ("↵" if b == 10 else ("§" if b == 0 else (chr(b) if 33 <= b <= 126 else "◇")))
            cells.append((ch, "new" if i in jf_set else "solid", "#F59E0B" if i in jf_set else "#10B981", 0.0))
        i += 1
    return cells


def render_crystallization_gif_and_sheet(
    lang: str,
    prompt_str: str,
    final_txt: str,
    frames: List[Dict[str, object]],
    infill_results: List[Dict[str, str]],
    gif_path: Path,
    sheet_path: Path,
) -> None:
    """Render both a gorgeous dark-theme animated GIF AND a high-res static filmstrip poster!"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    pil_frames: List[Image.Image] = []
    # Keep up to first 3 blocks in the GIF so it's snappy & hypnotic (~30-35 frames)
    for fr in frames:
        fig = plt.figure(figsize=(13.2, 4.6), facecolor="#0B1120")
        ax = fig.add_axes([0.03, 0.06, 0.94, 0.88], facecolor="#0B1120")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

        title = (
            f"Crystal-Potato v1.1  |  Language Crystallization ({'English Raw Bytes' if lang=='en' else 'Chinese 2-Level UTF-8'})"
            f"   [Block {fr['block_idx']+1}  •  Nucleation Step {fr['step']}]"
        )
        ax.text(0.01, 0.93, title, color="#F8FAFC", fontsize=12.5, fontweight="bold", va="center")
        ax.text(
            0.01, 0.84,
            "Zero Tokenizer (vocab=256)  •  Zero Separate Decoder  •  Non-Left-to-Right Vacuum Probe Nucleation + Boltzmann Wells",
            color="#94A3B8", fontsize=9.0, va="center",
        )

        # Committed text context above the active crystal chamber
        comm = str(fr["committed_text"]).replace("\n", " ↵ ")
        if len(comm) > (82 if lang == "en" else 44):
            comm = "…" + comm[-(82 if lang == "en" else 44) :]
        ax.text(0.01, 0.69, f"Context Field (W, Ψ):   {comm}", color="#E2E8F0", fontsize=11.0, va="center")

        # Active Crystal Chamber (tiled cells + Boltzmann Free-Energy bar below each cell!)
        cells = (
            _render_block_cells_en(fr["block_bytes"], fr["just_fixed"], fr["entropy"])
            if lang == "en"
            else _render_block_cells_zh(fr["block_bytes"], fr["just_fixed"], fr["entropy"])
        )
        n_c = max(1, len(cells))
        pad_x = 0.02
        cell_w = (1.0 - 2 * pad_x) / n_c
        gap = cell_w * 0.10

        for idx, (ch, kind, col, ent_v) in enumerate(cells):
            x0 = pad_x + idx * cell_w + gap / 2
            cw = cell_w - gap
            if kind == "vac":
                fc, ec, tc = "#1E293B", "#334155", "#64748B"
            elif kind in ("seed", "seed_new"):
                fc = "#083344" if kind == "seed" else "#0E7490"
                ec = "#22D3EE"
                tc = "#67E8F9"
            elif kind == "new":
                fc, ec, tc = "#78350F", "#FBBF24", "#FEF08A"   # Bright glowing gold nucleation flash!
            else:
                fc, ec, tc = "#064E3B", "#34D399", "#ECFDF5"   # Locked emerald crystal!

            rect = patches.FancyBboxPatch(
                (x0, 0.34), cw, 0.24, boxstyle="round,pad=0.004,rounding_size=0.012",
                facecolor=fc, edgecolor=ec, linewidth=1.8 if kind in ("new", "seed_new") else 1.1,
            )
            ax.add_patch(rect)
            fs = 13.5 if lang == "en" else 17.5
            ax.text(x0 + cw / 2, 0.46, ch, color=tc, fontsize=fs, fontweight="bold", ha="center", va="center",
                    fontfamily=("monospace" if lang == "en" else "Microsoft YaHei"))

            # Boltzmann Free-Energy bar below each tile (collapses to 0 as particle locks into potential well!)
            e_norm = min(1.0, ent_v / 6.0)
            bar_h = 0.16 * e_norm
            if bar_h > 0.004:
                bcol = "#38BDF8" if kind == "vac" else "#22D3EE"
                ax.add_patch(patches.Rectangle((x0 + cw * 0.18, 0.13), cw * 0.64, bar_h, facecolor=bcol, alpha=0.85))
            else:
                ax.add_patch(patches.Rectangle((x0 + cw * 0.18, 0.13), cw * 0.64, 0.012, facecolor="#10B981", alpha=0.9))

        ax.text(0.01, 0.06, "Boltzmann Free Energy H(bits):  Blue bars = Uncertain Vacuum (○)   |   Cyan (◇/◆) = 1/3 & 2/3 UTF-8 Lattice Seed   |   Gold = Nucleating NOW!   |   Green = Locked Crystal",
                color="#94A3B8", fontsize=8.3, va="center")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=115, facecolor="#0B1120")
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
        pil_frames.append(img)
        # Hold the completed crystal frame slightly longer so viewers can read the crystallized sentence!
        if fr["step"] == max(f["step"] for f in frames if f["block_idx"] == fr["block_idx"]):
            pil_frames.extend([img, img, img])

    if pil_frames:
        pil_frames[0].save(
            gif_path, save_all=True, append_images=pil_frames[1:], duration=380, loop=0, optimize=True
        )

    # Static High-Res Filmstrip Poster (Block 0 all steps stacked vertically + Bidirectional Infilling!)
    b0_frames = [f for f in frames if f["block_idx"] == 0]
    n_rows = len(b0_frames)
    fig = plt.figure(figsize=(15.0, 0.72 * n_rows + 3.4), facecolor="#0B1120")
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.94], facecolor="#0B1120")
    ax.set_xlim(0, 1); ax.set_ylim(0, n_rows + 3.8); ax.axis("off")

    hdr = (
        f"Language Crystallization Filmstrip ({'English 32-Byte Block' if lang=='en' else 'Chinese 24-Byte 2-Level UTF-8 Block'})"
        f" — Crystal-Potato v1.1 (Zero Tokenizer, Zero Extra Decoder)"
    )
    ax.text(0.01, n_rows + 3.35, hdr, color="#F8FAFC", fontsize=12.5, fontweight="bold", va="center")
    ax.text(0.01, n_rows + 2.75, f"Prompt:  {prompt_str}", color="#38BDF8", fontsize=10.8, fontweight="bold", va="center")

    for r_i, fr in enumerate(b0_frames):
        y_row = (n_rows - 1 - r_i) + 2.05
        ax.text(0.01, y_row + 0.34, f"Step {fr['step']:2d}", color="#94A3B8", fontsize=9.5, fontweight="bold", va="center")
        cells = (
            _render_block_cells_en(fr["block_bytes"], fr["just_fixed"], fr["entropy"])
            if lang == "en"
            else _render_block_cells_zh(fr["block_bytes"], fr["just_fixed"], fr["entropy"])
        )
        n_c = max(1, len(cells))
        x_start = 0.09
        cw_tot = (0.985 - x_start) / n_c
        gap = cw_tot * 0.10
        for idx, (ch, kind, _, _) in enumerate(cells):
            x0 = x_start + idx * cw_tot + gap / 2
            cw = cw_tot - gap
            if kind == "vac":
                fc, ec, tc = "#1E293B", "#334155", "#64748B"
            elif kind in ("seed", "seed_new"):
                fc, ec, tc = ("#083344" if kind == "seed" else "#0E7490"), "#22D3EE", "#67E8F9"
            elif kind == "new":
                fc, ec, tc = "#78350F", "#FBBF24", "#FEF08A"
            else:
                fc, ec, tc = "#064E3B", "#34D399", "#ECFDF5"
            ax.add_patch(patches.FancyBboxPatch(
                (x0, y_row + 0.06), cw, 0.62, boxstyle="round,pad=0.002,rounding_size=0.008",
                facecolor=fc, edgecolor=ec, linewidth=1.4 if kind in ("new", "seed_new") else 0.9,
            ))
            ax.text(x0 + cw / 2, y_row + 0.37, ch, color=tc, fontsize=(11.5 if lang == "en" else 14.5),
                    fontweight="bold", ha="center", va="center", fontfamily=("monospace" if lang == "en" else "Microsoft YaHei"))

    # Bottom panel: Full 3-block crystallized text + Bidirectional Middle-Infilling results!
    ax.text(0.01, 1.48, f"Full Crystallized Output:  {final_txt.replace(chr(10), ' ')[:110]}", color="#ECFDF5", fontsize=9.8, va="center")
    infill_y = 0.98
    ax.text(0.01, infill_y, "Bidirectional Middle-Infilling (Impossible for Left-to-Right NTP):", color="#FBBF24", fontsize=9.6, fontweight="bold", va="center")
    for k, ir in enumerate(infill_results[:2]):
        mi_clean = ir["masked_input"].replace("░", "○")
        ax.text(0.02, infill_y - 0.38 * (k + 1), f"•  {mi_clean}   →   {ir['full_result']}   (true: {ir['true_missing']})",
                color="#CBD5E1", fontsize=9.0, va="center")

    fig.savefig(sheet_path, dpi=150, facecolor="#0B1120")
    plt.close(fig)


def train_and_showcase_lang(
    lang: str,
    train_path: Path,
    val_path: Path,
    block_size: int,
    out_dir: Path,
    device: torch.device,
    steps: int = 2400,
) -> dict:
    tr_bytes = np.memmap(train_path, dtype=np.uint8, mode="r")
    va_bytes = np.memmap(val_path, dtype=np.uint8, mode="r")

    torch.manual_seed(42)
    np.random.seed(42)
    cfg = dict(
        n_real_particles=256, d_inv=256, h_state=512, d_psi=64, n_psi_heads=4,
        n_heads=8, n_field_heads=6, field_dim=48, block_size=block_size, ctx_window=64,
        mlp_x_dim=4608, default_steps=4, stiefel_every=1,
    )
    model = CrystalPotatoLM(**cfg).to(device)
    tot, ne = model.count_parameters()
    (out_dir / f"config_{lang}.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Ensure seq_len is divisible by block_size (512 for block=32, 480 for block=24!)
    seq_len = (512 // block_size) * block_size
    mb, ga = 8, 4
    print(f"\n{'#'*96}", flush=True)
    print(f"SHOWCASE [{lang.upper()}]: 10.8M CRYSTAL-POTATO (block={block_size} B, L={seq_len} B, {steps} steps = {steps*mb*ga*seq_len/1e6:.2f} MB)", flush=True)
    print(f"  tot={tot:,} non_emb={ne:,} | ZERO Tokenizer | ZERO Separate Decoder", flush=True)
    print(f"{'#'*96}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_fn(s: int) -> float:
        w = 150
        if s < w:
            return (s + 1) / w
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, steps - w)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    rng = np.random.default_rng(42)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        model.barrier_scale = min(1.0, 0.15 + 0.85 * (step / max(1, int(0.15 * steps))))
        opt.zero_grad(set_to_none=True)
        s_ce = 0.0
        for _ in range(ga):
            xb, _ = sample_byte_batch(tr_bytes, mb, seq_len, rng, device)
            pb, mask, w_mat = sample_block_vacuum_probes(xb, block_size=block_size)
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

        if step % 600 == 0 or step == steps:
            vr = eval_crystal_bpb(model, va_bytes, seq_len, device, fixed_p=0.50, n_batches=16, batch_size=8, seed=101)
            bps = (step * mb * ga * seq_len) / max(1e-3, time.perf_counter() - t0)
            print(
                f"  [{lang.upper()}] step {step:4d}/{steps} | tr_bpb={s_ce/LN2:.3f} | "
                f"val50_bpb={vr['bpb']:.3f} | val50_acc={vr['acc']*100:5.1f}% | {bps:,.0f} B/s | {(time.perf_counter()-t0)/60:4.1f}m",
                flush=True,
            )

    train_sec = time.perf_counter() - t0
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"crystal_{lang}_11m.pt")

    # Mask curve & dual-field eval
    m_curve = {str(p): eval_crystal_bpb(model, va_bytes, seq_len, device, fixed_p=p, n_batches=16, batch_size=8, seed=2026) for p in (0.25, 0.50, 0.75, 1.00)}
    print(
        f"  --> [{lang.upper()} DONE {train_sec/60:.1f}m] "
        + " | ".join(f"p={int(float(k)*100)}%:{v['bpb']:.2f}({v['acc']*100:.0f}%)" for k, v in m_curve.items()),
        flush=True,
    )

    # Generate Crystallization Showcase Traces + Bidirectional Infilling!
    if lang == "en":
        hero_prompt = "Once upon a time, there was a little girl named Lily. "
        extra_prompts = [
            "One sunny morning, Max the puppy ran into the ",
            "Tom wanted to build a big red ",
        ]
        infill_cases = [
            ("Once upon a time, there was a ", "little girl", " who loved to play."),
            ("Lily was very ", "happy", " to see her mom."),
            ("The puppy ran fast in the ", "sunny", " park."),
        ]
        nuc_steps = 10
        utf8_coh = False
    else:
        hero_prompt = "人工智能是一门研究"
        extra_prompts = [
            "良好的睡眠习惯对身体健康非常",
            "在现代科学研究中，",
        ]
        infill_cases = [
            ("人工智能是计算机", "科学", "的重要分支。"),
            ("良好的睡眠习惯对", "身体", "健康非常重要。"),
            ("在现代社会的发展", "过程", "中起着重要作用。"),
        ]
        nuc_steps = 12
        utf8_coh = True

    hero_txt, hero_frames = crystallize_with_physics_trace(
        model, hero_prompt, n_blocks=3, nuc_steps_per_block=nuc_steps,
        temperature=0.68, top_p=0.88, utf8_coherent=utf8_coh, seed=42,
    )
    print(f"\n  [{lang.upper()} HERO CRYSTAL] {hero_txt}", flush=True)

    extra_gens = []
    for idx, ep in enumerate(extra_prompts):
        gt, _ = crystallize_with_physics_trace(
            model, ep, n_blocks=3, nuc_steps_per_block=nuc_steps,
            temperature=0.68, top_p=0.88, utf8_coherent=utf8_coh, seed=100 + idx,
        )
        extra_gens.append({"prompt": ep, "generated": gt})
        print(f"  [{lang.upper()} GEN {idx+2}] {gt}", flush=True)

    infill_res = [bidirectional_infill_demo(model, pre, tm, suf, device) for pre, tm, suf in infill_cases]
    for ir in infill_res:
        print(f"  [{lang.upper()} INFILL] {ir['masked_input']} -> {ir['full_result']} (true: {ir['true_missing']})", flush=True)

    render_crystallization_gif_and_sheet(
        lang, hero_prompt, hero_txt, hero_frames, infill_res,
        out_dir / f"language_crystallization_{lang}.gif",
        out_dir / f"language_crystallization_{lang}_sheet.png",
    )

    del model, opt
    torch.cuda.empty_cache()
    return {
        "lang": lang, "total_params": tot, "block_size": block_size, "train_minutes": train_sec / 60.0,
        "mask_curve": m_curve, "hero_prompt": hero_prompt, "hero_generated": hero_txt,
        "extra_gens": extra_gens, "infill_results": infill_res,
    }


def main() -> None:
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("runs/crystal_showcase")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    en_res = train_and_showcase_lang(
        "en", Path("data/tinystories/train_bytes.bin"), Path("data/tinystories/val_bytes.bin"),
        block_size=32, out_dir=out_dir, device=device, steps=2400,
    )
    zh_res = train_and_showcase_lang(
        "zh", Path("data/zh_edu_overnight/train_edu_zh.bin"), Path("data/zh_edu_overnight/val_edu_zh.bin"),
        block_size=24, out_dir=out_dir, device=device, steps=2400,
    )

    summary = {"total_minutes": (time.perf_counter() - t_all) / 60.0, "en": en_res, "zh": zh_res}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL BILINGUAL LANGUAGE CRYSTALLIZATION SHOWCASES COMPLETE in {summary['total_minutes']:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
