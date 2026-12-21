"""Stage 1B Benchmark: Multi-Variable State Tracking with Late Global Reversal.

Initial state: (A, B) = (0, 0) in Z_8 x Z_8 (64 joint states, target = A * 8 + B).
Sequence consists of L_ops non-commutative operations followed by 1 Late Global
Reversal directive at the final token (total length L = L_ops + 1):

Operation tokens (0..20):
  0..7:   A = (A + k) mod 8
  8..15:  B = (B + k) mod 8
  16:     SWAP(A, B)
  17:     A = (A + B) mod 8
  18:     B = (B + A) mod 8
  19:     A = (A - B) mod 8
  20:     B = (B - A) mod 8

Late Global Reversal directives at position L - 1 (21..26):
  21: NORMAL        - execute all ops normally
  22: UNDO_ODD      - undo all odd-indexed ops (keep even indices only)
  23: UNDO_EVEN     - undo all even-indexed ops (keep odd indices only)
  24: SWAP_AB_ALL   - swap roles of A and B across the entire sequence
  25: NEGATE_ALL    - negate every +/- operation from the start
  26: IGNORE_SWAPS  - ignore all SWAP(A, B) operations from the start

Why this tests dynamic potential field Phi (Red Line 2):
  Because 6 non-commutative global rules are only revealed at the VERY END of
  the sequence, local causal window F_PP cannot transmit the directive backward
  to earlier particles. Only bidirectional global potential field Phi can
  broadcast the late reversal rule to all earlier particles for re-relaxation.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

NUM_OPS = 21
NUM_DIRECTIVES = 6
VOCAB_SIZE = NUM_OPS + NUM_DIRECTIVES  # 27 input tokens
NUM_STATES = 64  # (A, B) in Z_8 x Z_8

DIR_NORMAL = 21
DIR_UNDO_ODD = 22
DIR_UNDO_EVEN = 23
DIR_SWAP_AB = 24
DIR_NEGATE = 25
DIR_NO_SWAP = 26


def _apply_op(a: np.ndarray, b: np.ndarray, op: np.ndarray, directive: np.ndarray, idx: int) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized execution of op at position idx under late global directive."""
    # Determine which sequences skip this step
    skip = (
        ((directive == DIR_UNDO_ODD) & ((idx % 2) == 1))
        | ((directive == DIR_UNDO_EVEN) & ((idx % 2) == 0))
    )

    eff_op = op.copy()
    # SWAP_AB_ALL: swap A-ops (0..7) <-> B-ops (8..15), 17 <-> 18, 19 <-> 20
    swap_mask = directive == DIR_SWAP_AB
    if np.any(swap_mask):
        o = eff_op[swap_mask]
        o_new = o.copy()
        is_a_add = o < 8
        is_b_add = (o >= 8) & (o < 16)
        o_new[is_a_add] = o[is_a_add] + 8
        o_new[is_b_add] = o[is_b_add] - 8
        o_new[o == 17] = 18
        o_new[o == 18] = 17
        o_new[o == 19] = 20
        o_new[o == 20] = 19
        eff_op[swap_mask] = o_new

    # NEGATE_ALL: negate +k -> (-k mod 8), swap 17 <-> 19 and 18 <-> 20
    neg_mask = directive == DIR_NEGATE
    if np.any(neg_mask):
        o = eff_op[neg_mask]
        o_new = o.copy()
        is_a = o < 8
        is_b = (o >= 8) & (o < 16)
        o_new[is_a] = (-o[is_a]) % 8
        o_new[is_b] = 8 + (-(o[is_b] - 8)) % 8
        o_new[o == 17] = 19
        o_new[o == 19] = 17
        o_new[o == 18] = 20
        o_new[o == 20] = 18
        eff_op[neg_mask] = o_new

    # IGNORE_SWAPS: turn op 16 into NOP (0)
    eff_op[(directive == DIR_NO_SWAP) & (eff_op == 16)] = 0

    new_a = a.copy()
    new_b = b.copy()

    m = (~skip) & (eff_op < 8)
    new_a[m] = (a[m] + eff_op[m]) % 8

    m = (~skip) & (eff_op >= 8) & (eff_op < 16)
    new_b[m] = (b[m] + (eff_op[m] - 8)) % 8

    m = (~skip) & (eff_op == 16)
    new_a[m] = b[m]
    new_b[m] = a[m]

    m = (~skip) & (eff_op == 17)
    new_a[m] = (a[m] + b[m]) % 8

    m = (~skip) & (eff_op == 18)
    new_b[m] = (b[m] + a[m]) % 8

    m = (~skip) & (eff_op == 19)
    new_a[m] = (a[m] - b[m]) % 8

    m = (~skip) & (eff_op == 20)
    new_b[m] = (b[m] - a[m]) % 8

    return new_a, new_b


def generate_reversal_batch(
    batch_size: int,
    n_ops: int,
    rng: np.random.Generator,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate (tokens [B, n_ops+1], final_state [B], all_states [B, n_ops+1]).

    - tokens[:, :n_ops] are random ops in 0..20 (with slightly elevated SWAP/cross-var frequency)
    - tokens[:, n_ops] is the late global directive in 21..26
    - all_states[:, t] is the revised joint state A*8+B after op t under the late directive
    - final_state is all_states[:, -1] (state at the end token)
    """
    # Sample ops with balanced mix of scalar adds (0..15) and non-commutative mixing ops (16..20)
    probs = np.array([1.0] * 16 + [3.0] * 5, dtype=np.float64)
    probs /= probs.sum()
    ops = rng.choice(NUM_OPS, size=(batch_size, n_ops), p=probs).astype(np.int64)
    directives = rng.integers(DIR_NORMAL, DIR_NO_SWAP + 1, size=(batch_size, 1), dtype=np.int64)
    tokens = np.concatenate([ops, directives], axis=1)

    a = np.zeros(batch_size, dtype=np.int64)
    b = np.zeros(batch_size, dtype=np.int64)
    d = directives[:, 0]
    all_states = np.zeros((batch_size, n_ops + 1), dtype=np.int64)
    for t in range(n_ops):
        a, b = _apply_op(a, b, ops[:, t], d, t)
        all_states[:, t] = a * 8 + b
    all_states[:, n_ops] = a * 8 + b
    final_state = all_states[:, n_ops].copy()

    return (
        torch.from_numpy(tokens).to(device, non_blocking=True),
        torch.from_numpy(final_state).to(device, non_blocking=True),
        torch.from_numpy(all_states).to(device, non_blocking=True),
    )


def make_fixed_reversal_dataset(
    num_samples: int, n_ops: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    return generate_reversal_batch(num_samples, n_ops, rng, device="cpu")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    toks, y_fin, y_all = generate_reversal_batch(8, 12, rng)
    print(f"Stage 1B sanity check OK: tokens={tuple(toks.shape)}, final={tuple(y_fin.shape)}, all={tuple(y_all.shape)}")
