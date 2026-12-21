"""Interactive Real-Time Chat CLI for 35M PFD-Net v2.0 Small LLM (O(1) Decode Memory).

Usage:
  python chat_pfd.py                              # loads chat_final.pt (or latest available)
  python chat_pfd.py --steps 4 --temp 0.75        # customize latent thinking steps T & sampling
  python chat_pfd.py --self-test                  # verify exact incremental vs full forward equivalence

Interactive commands inside chat:
  /steps <T>   change latent thinking steps T (e.g. /steps 6)
  /temp <val>  change sampling temperature (e.g. /temp 0.6)
  /reset       clear conversation state (reset O(1) field Phi_W & window W)
  /quit        exit chat
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from baseline_tf import apply_rotary_pos_emb
from causal_pfd_v2 import CausalPFDLMv2


class IncrementalPFDv2Decoder:
    """Exact O(1)-memory incremental single-token decoder for CausalPFDLMv2."""

    def __init__(
        self,
        model: CausalPFDLMv2,
        steps: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        max_rope_len: int = 32768,
    ) -> None:
        self.model = model
        self.T = steps
        self.W = model.window
        self.C = model.chunk_size
        self.H = model.n_heads
        self.Dh = model.h_state // model.n_heads
        self.Hf = model.n_field_heads
        self.Dk = model.field_key_dim
        self.Dv = model.field_val_dim
        self.device = device
        self.dtype = dtype

        self.cos, self.sin = model.pp_attn.rope.get_cos_sin(max_rope_len, device, dtype)

        # Precompute step modulation vectors [T, 5, 1, 1, h_state]
        mods = []
        for t in range(steps):
            se = model.step_emb(t, device, dtype)
            mods.append(model.step_mlp(se).view(5, 1, 1, model.h_state))
        self.step_mods = torch.stack(mods, dim=0)
        self.reset()

    def reset(self) -> None:
        """Reset all O(1) state buffers (rolling local window W + live operator field Phi_W)."""
        self.pp_k_win = torch.zeros((self.T, 1, self.H, self.W, self.Dh), device=self.device, dtype=self.dtype)
        self.pp_v_win = torch.zeros((self.T, 1, self.H, self.W, self.Dh), device=self.device, dtype=self.dtype)
        # Live-weight operator potential field Phi_W kept in float32 for exact precision!
        base = self.model.op_field.phi_base.float().to(self.device)  # [1, Hf, Dk, Dv]
        self.phi_w = torch.stack([base.clone() for _ in range(self.T)], dim=0)  # [T, 1, Hf, Dk, Dv]
        self.chunk_xz = torch.zeros(
            (self.T, 1, self.C, self.model.h_state + self.model.d_inv),
            device=self.device,
            dtype=self.dtype,
        )
        self.pos = 0

    @torch.no_grad()
    def step(self, token_id: int) -> torch.Tensor:
        """Process one token in O(1) constant memory & time, returning next-token logits [V]."""
        m = self.model
        p = self.pos
        in_chunk = p % self.C
        win_slot = p % self.W
        valid_w = min(p + 1, self.W)

        tok_t = torch.tensor([[token_id]], dtype=torch.long, device=self.device)
        z = m.emb(tok_t)  # [1, 1, d_inv]
        zn = m.norm_z(z)
        z_drive = m.z_force(zn)
        x = m.init_x(zn)

        cos_p = self.cos[:, :, p : p + 1, :]
        sin_p = self.sin[:, :, p : p + 1, :]
        op = m.op_field
        pp = m.pp_attn

        for t in range(self.T):
            gamma_mid, beta_mid, dg_pf, dg_pp, dg_z = self.step_mods[t].unbind(dim=0)
            g_pf = 1.0 + dg_pf
            g_pp = 1.0 + dg_pp
            g_z = 0.25 + dg_z

            xn = m.norm_x(x)
            xz = torch.cat([xn, zn], dim=-1)  # [1, 1, h + d]
            self.chunk_xz[t, :, in_chunk : in_chunk + 1, :] = xz

            # Track 1: O(1) read from live-weight operator field Phi_W[t]
            h_op = op.norm_in(xz)
            q_op = F.normalize(op.w_q(h_op).view(1, 1, self.Hf, self.Dk).permute(0, 2, 1, 3).float(), dim=-1)
            read_op = torch.matmul(q_op, self.phi_w[t]).to(self.dtype)  # [1, Hf, 1, Dv]
            read_op = op.head_norm(read_op).permute(0, 2, 1, 3).contiguous().view(1, 1, self.Hf * self.Dv)
            f_pf = op.w_o(read_op)

            # Track 2: O(W) rolling sliding-window attention F_PP
            qkn = pp.norm_qk(xz)
            vn = pp.norm_v(x)
            q_pp = pp.w_q(qkn).view(1, 1, self.H, self.Dh).transpose(1, 2)
            k_pp = pp.w_k(qkn).view(1, 1, self.H, self.Dh).transpose(1, 2)
            v_pp = pp.w_v(vn).view(1, 1, self.H, self.Dh).transpose(1, 2)
            q_pp, k_pp = apply_rotary_pos_emb(q_pp, k_pp, cos_p, sin_p)
            self.pp_k_win[t, :, :, win_slot : win_slot + 1, :] = k_pp
            self.pp_v_win[t, :, :, win_slot : win_slot + 1, :] = v_pp
            k_win = self.pp_k_win[t, :, :, :valid_w, :]
            v_win = self.pp_v_win[t, :, :, :valid_w, :]
            f_pp = F.scaled_dot_product_attention(q_pp, k_win, v_win, is_causal=False)
            f_pp = pp.w_o(f_pp.transpose(1, 2).contiguous().view(1, 1, -1))

            # Step 3: Force superposition + Step-AdaLN + Damped SwiGLU
            x_mid = x + g_pf * f_pf + g_pp * f_pp + g_z * z_drive
            h_mod = m.norm_mid(x_mid) * (1.0 + gamma_mid) + beta_mid
            decay = torch.sigmoid(m.gate_decay(torch.cat([h_mod, zn], dim=-1)))
            x = (1.0 - decay) * x_mid + m.mlp_x(h_mod)

            # Amortized chunk-boundary Delta-Rule update of Phi_W[t] (every C=32 tokens!)
            if in_chunk == self.C - 1:
                h_c = op.norm_in(self.chunk_xz[t])  # [1, C, h+d]
                k_c = F.normalize(op.w_k(h_c).view(1, self.C, self.Hf, self.Dk).permute(0, 2, 1, 3).float(), dim=-1)
                v_c = op.w_v(h_c).view(1, self.C, self.Hf, self.Dv).permute(0, 2, 1, 3).float()
                b_c = torch.sigmoid(op.w_beta(h_c).float()).view(1, self.C, self.Hf).permute(0, 2, 1).unsqueeze(-1)
                a_c = torch.sigmoid(op.w_alpha(h_c).float()).view(1, self.C, self.Hf).permute(0, 2, 1).mean(dim=-1, keepdim=True).unsqueeze(-1)
                b_norm = b_c / (1.0 + b_c.sum(dim=-2, keepdim=True) / max(1.0, float(self.Dk) * 0.25))
                phi_dec = a_c * self.phi_w[t]
                err_v = v_c - torch.matmul(k_c, phi_dec)
                self.phi_w[t] = phi_dec + torch.matmul((b_norm * k_c).transpose(-1, -2), err_v)

        self.pos += 1
        return m._readout(x, zn)[0, 0, :].float()


def self_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    m = CausalPFDLMv2(
        vocab_size=256, d_inv=64, h_state=128, n_heads=4, n_field_heads=4,
        field_key_dim=32, field_val_dim=32, chunk_size=16, window=32, mlp_x_dim=256, default_steps=4,
    ).to(device).eval()
    tokens = torch.randint(0, 256, (1, 70), device=device)
    with torch.no_grad():
        full_lg = m(tokens, steps=4)["logits"][0]
        dec = IncrementalPFDv2Decoder(m, steps=4, device=device, dtype=torch.float32)
        inc_lg = torch.stack([dec.step(int(tokens[0, i].item())) for i in range(70)], dim=0)
    err = float((full_lg - inc_lg).abs().max().item())
    print(f"[Self-Test] CausalPFDLMv2 full vs O(1) incremental max_abs_diff = {err:.2e}")
    assert err < 1e-4, f"Mismatch: {err}"


def sample_next(logits: torch.Tensor, history: List[int], temperature: float, top_p: float, rep_penalty: float) -> int:
    if rep_penalty > 1.0 and history:
        for tid in set(history[-48:]):
            if logits[tid] > 0:
                logits[tid] /= rep_penalty
            else:
                logits[tid] *= rep_penalty
    if temperature <= 1e-4:
        return int(logits.argmax().item())
    probs = F.softmax(logits / temperature, dim=-1)
    sp, si = torch.sort(probs, descending=True)
    cdf = torch.cumsum(sp, dim=-1)
    rem = cdf > top_p
    rem[1:] = rem[:-1].clone()
    rem[0] = False
    sp[rem] = 0.0
    sp = sp / sp.sum()
    idx = int(torch.multinomial(sp, 1).item())
    return int(si[idx].item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, default="runs/small_llm_35m")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--temp", type=float, default=0.75)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    run_dir = Path(args.run_dir)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file("data/small_llm/tokenizer.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    if args.ckpt:
        ckpt_path = Path(args.ckpt)
    else:
        for cand in ("chat_final.pt", "chat_latest.pt", "pretrain_final.pt", "pretrain_latest.pt"):
            p = run_dir / "checkpoints" / cand
            if p.exists():
                ckpt_path = p
                break
        else:
            raise FileNotFoundError(f"No checkpoint found in {run_dir / 'checkpoints'}")

    model = CausalPFDLMv2(**cfg).to(device=device, dtype=dtype).eval()
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    tot, _ = model.count_parameters()

    id_eos = tok.token_to_id("<|eos|>")
    id_user = tok.token_to_id("<|user|>")
    id_asst = tok.token_to_id("<|assistant|>")
    id_end = tok.token_to_id("<|end|>")

    dec = IncrementalPFDv2Decoder(model, steps=args.steps, device=device, dtype=dtype)
    temp = args.temp

    print("=" * 72)
    print(f"PFD-Net v2.0 Small LLM Chat ({tot/1e6:.1f}M params, O(1) Delta-Field Decode)")
    print(f"Checkpoint: {ckpt_path} | Steps T={args.steps} | Temp={temp}")
    print("Commands: /steps <T>, /temp <v>, /reset, /quit")
    print("=" * 72)

    while True:
        try:
            user_in = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_in:
            continue
        if user_in == "/quit":
            break
        if user_in == "/reset":
            dec.reset()
            print("[State reset: Phi_W and rolling window cleared.]")
            continue
        if user_in.startswith("/steps "):
            new_t = int(user_in.split()[1])
            dec = IncrementalPFDv2Decoder(model, steps=new_t, device=device, dtype=dtype)
            print(f"[Switched latent thinking steps to T={new_t} and reset state.]")
            continue
        if user_in.startswith("/temp "):
            temp = float(user_in.split()[1])
            print(f"[Temperature set to {temp}]")
            continue

        # Feed user turn incrementally into O(1) state
        turn_ids = [id_user] + tok.encode(user_in).ids + [id_end, id_asst]
        logits = None
        for tid in turn_ids:
            logits = dec.step(tid)

        print("PFD > ", end="", flush=True)
        gen_ids: List[int] = []
        t0 = time.perf_counter()
        prev_text = ""
        for _ in range(args.max_tokens):
            assert logits is not None
            nxt = sample_next(logits, gen_ids, temperature=temp, top_p=args.top_p, rep_penalty=1.12)
            if nxt in (id_eos, id_end):
                dec.step(id_end)
                break
            gen_ids.append(nxt)
            cur_text = tok.decode(gen_ids, skip_special_tokens=True)
            delta = cur_text[len(prev_text):]
            if delta:
                print(delta, end="", flush=True)
                prev_text = cur_text
            logits = dec.step(nxt)

        dt = max(1e-4, time.perf_counter() - t0)
        vram_mb = torch.cuda.memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
        print(f"\n  [{len(gen_ids)} tok | {len(gen_ids)/dt:.1f} tok/s | ctx={dec.pos} | VRAM={vram_mb:.0f} MB | T={dec.T}]")


if __name__ == "__main__":
    main()
