"""Interactive Terminal Visualizer for Potato "Language Crystallization" (Zero-Tokenizer!).

Watch English or Chinese sentences literally crystallize out of pure vacuum probes in real time
inside your terminal (with live ANSI glow: dim blue vacuum -> cyan UTF-8 seed -> gold flash -> emerald crystal!).

Usage:
    python demo_crystallization.py --lang en
    python demo_crystallization.py --lang zh
    python demo_crystallization.py --lang en --blocks 4 --steps 10 --delay 0.25
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from potato_crystal import CrystalPotatoLM
from showcase_language_crystallization import (
    _render_block_cells_en,
    _render_block_cells_zh,
    crystallize_with_physics_trace,
)


ANSI_RESET = "\033[0m"
ANSI_VAC = "\033[90m"         # dim gray-blue vacuum
ANSI_SEED = "\033[96m"        # glowing cyan UTF-8 lattice seed
ANSI_FLASH = "\033[1;93m"     # bright gold nucleation flash!
ANSI_CRYSTAL = "\033[1;92m"   # emerald locked crystal


def format_ansi_cells(cells: list) -> str:
    out = []
    for ch, kind, _, _ in cells:
        if kind == "vac":
            out.append(f"{ANSI_VAC}{ch}{ANSI_RESET}")
        elif kind in ("seed", "seed_new"):
            out.append(f"{ANSI_SEED}{ch}{ANSI_RESET}")
        elif kind == "new":
            out.append(f"{ANSI_FLASH}{ch}{ANSI_RESET}")
        else:
            out.append(f"{ANSI_CRYSTAL}{ch}{ANSI_RESET}")
    return "".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Terminal Visualizer for Crystal-Potato Language Crystallization")
    parser.add_argument("--lang", choices=["en", "zh"], default="en")
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--temp", type=float, default=0.68)
    parser.add_argument("--delay", type=float, default=0.28)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path("runs/crystal_showcase")
    cfg = json.loads((out_dir / f"config_{args.lang}.json").read_text(encoding="utf-8"))
    ckpt = out_dir / "checkpoints" / f"crystal_{args.lang}_11m.pt"

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CrystalPotatoLM(**cfg).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    print("=" * 78)
    print(f"Crystal-Potato v1.1 实时“语言结晶”终端演示 (lang={args.lang}, block={cfg['block_size']}B, ZERO Tokenizer)")
    print(f"图例: {ANSI_VAC}░ 真空探针{ANSI_RESET} | {ANSI_SEED}▪/▫ UTF-8 晶格种子{ANSI_RESET} | {ANSI_FLASH}金色 = 刚成核!{ANSI_RESET} | {ANSI_CRYSTAL}绿色 = 已结晶{ANSI_RESET}")
    print("输入任意开头即可观看非从左到右物理结晶过程，输入 quit 退出。")
    print("=" * 78)

    while True:
        try:
            prompt = input("\nPrompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt or prompt.lower() in ("quit", "exit", "q"):
            break
        if args.lang == "en" and not prompt.endswith(" "):
            prompt = prompt + " "

        final_txt, frames = crystallize_with_physics_trace(
            model, prompt, n_blocks=args.blocks, nuc_steps_per_block=args.steps,
            temperature=args.temp, top_p=0.88, utf8_coherent=(args.lang == "zh"), seed=args.seed,
        )
        cur_blk = -1
        for fr in frames:
            if fr["block_idx"] != cur_blk:
                if cur_blk >= 0:
                    print("")
                cur_blk = fr["block_idx"]
                print(f"\n[Crystal Block {cur_blk + 1}] Context: {fr['committed_text'][-60:]}")
            cells = (
                _render_block_cells_en(fr["block_bytes"], fr["just_fixed"], fr["entropy"])
                if args.lang == "en"
                else _render_block_cells_zh(fr["block_bytes"], fr["just_fixed"], fr["entropy"])
            )
            line = format_ansi_cells(cells)
            sys.stdout.write(f"\r  Step {fr['step']:2d}: {line}   ")
            sys.stdout.flush()
            time.sleep(args.delay)
        print(f"\n\n✨ 完整结晶结果:\n  {final_txt}")


if __name__ == "__main__":
    main()
