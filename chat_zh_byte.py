"""Interactive Zero-Tokenizer Pure-Byte Chinese Chat CLI for 24M Potato v3.1 (vocab=256).

Usage:
    python chat_zh_byte.py
    python chat_zh_byte.py --mode base        # test raw base continuation without chat markers
    python chat_zh_byte.py --temp 0.65 --max-bytes 600
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from causal_pfd_v3_fast import CausalPFDLMv3Fast


BYTE_EOS = 0
BYTE_USR = 1
BYTE_AST = 2
BYTE_END = 3


@torch.no_grad()
def stream_generate_bytes(
    model: CausalPFDLMv3Fast,
    prefix_bytes: list[int],
    device: torch.device,
    max_new_bytes: int = 600,
    temperature: float = 0.70,
    top_p: float = 0.90,
    steps: int = 4,
    stop_bytes: tuple[int, ...] = (BYTE_EOS, BYTE_END),
) -> str:
    model.eval()
    ids = list(prefix_bytes)
    buf = bytearray()
    printed_len = 0
    for _ in range(max_new_bytes):
        inp = torch.tensor([ids[-1024:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(inp, steps=steps)["logits"][0, -1].float() / max(1e-4, temperature)
        probs = F.softmax(logits, dim=-1)
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        mask = (cdf - sorted_p) > top_p
        sorted_p[mask] = 0.0
        sorted_p /= sorted_p.sum().clamp(min=1e-9)
        pick = int(torch.multinomial(sorted_p, num_samples=1).item())
        nxt = int(sorted_idx[pick].item())
        if nxt in stop_bytes:
            break
        ids.append(nxt)
        buf.append(nxt)
        # Stream valid completed UTF-8 chars immediately!
        try:
            decoded = buf.decode("utf-8")
            if len(decoded) > printed_len:
                print(decoded[printed_len:], end="", flush=True)
                printed_len = len(decoded)
        except UnicodeDecodeError:
            pass
    print("", flush=True)
    return buf.decode("utf-8", errors="ignore")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with 24M Zero-Tokenizer Pure-Byte Chinese Potato v3.1")
    parser.add_argument("--ckpt", type=str, default="runs/v31_byte_zh_25m_overnight/checkpoints/chat_zh_byte_24m_final.pt")
    parser.add_argument("--cfg", type=str, default="runs/v31_byte_zh_25m_overnight/config.json")
    parser.add_argument("--mode", choices=["chat", "base"], default="chat")
    parser.add_argument("--temp", type=float, default=0.70)
    parser.add_argument("--top-p", type=float, default=0.90)
    parser.add_argument("--max-bytes", type=int, default=600)
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.loads(Path(args.cfg).read_text(encoding="utf-8"))
    model = CausalPFDLMv3Fast(**cfg).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    model.eval()
    tot, _ = model.count_parameters()

    print("=" * 76)
    print(f"Potato v3.1 无分词器纯字节中文模型 ({tot/1e6:.2f}M, vocab=256, mode={args.mode})")
    print("输入中文即可直接按 UTF-8 原始字节流对话，输入 quit / exit 退出。")
    print("=" * 76)

    while True:
        try:
            user = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user or user.lower() in ("quit", "exit", "q"):
            break
        print("Potato: ", end="", flush=True)
        if args.mode == "chat":
            prefix = [BYTE_USR] + list(user.encode("utf-8")) + [BYTE_AST]
            stream_generate_bytes(model, prefix, device, args.max_bytes, args.temp, args.top_p, args.steps)
        else:
            prefix = list(user.encode("utf-8"))
            stream_generate_bytes(model, prefix, device, args.max_bytes, args.temp, args.top_p, args.steps, stop_bytes=(BYTE_EOS,))


if __name__ == "__main__":
    main()
