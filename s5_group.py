"""Stage 1A Benchmark: Non-Solvable Permutation Group Composition (A_5 / S_5).

Supports both:
  - A_5 (Alternating group, |A_5| = 60): the smallest non-solvable group,
    strictly NC^1-complete (identical circuit-complexity barrier to S_5, with
    4x smaller Cayley table for fast single-GPU falsification).
  - S_5 (Symmetric group, |S_5| = 120).

Each sequence consists of L elements g_0, ..., g_{L-1} sampled i.i.d. uniformly
from the group G. Target at position t is the prefix product:
    p_t = g_0 * g_1 * ... * g_t
"""

from __future__ import annotations

import itertools
from typing import Tuple

import numpy as np
import torch


def _is_even_perm(p: Tuple[int, ...]) -> bool:
    inv = 0
    n = len(p)
    for i in range(n):
        for j in range(i + 1, n):
            if p[i] > p[j]:
                inv += 1
    return (inv % 2) == 0


class PermutationGroupTask:
    """Fast vectorized generator for A_5 or S_5 prefix composition."""

    def __init__(self, group: str = "A5") -> None:
        group = group.upper()
        if group == "A5":
            perms = [p for p in itertools.permutations(range(5)) if _is_even_perm(p)]
        elif group == "S5":
            perms = list(itertools.permutations(range(5)))
        else:
            raise ValueError(f"Unsupported group: {group} (expected 'A5' or 'S5')")

        self.group = group
        self.perms = perms
        self.vocab_size = len(perms)
        perm_to_idx = {p: i for i, p in enumerate(perms)}
        self.identity_idx = perm_to_idx[(0, 1, 2, 3, 4)]

        mul_table = np.zeros((self.vocab_size, self.vocab_size), dtype=np.int64)
        for i, a in enumerate(perms):
            for j, b in enumerate(perms):
                c = tuple(b[a[k]] for k in range(5))
                mul_table[i, j] = perm_to_idx[c]
        self.mul_table = mul_table

    def generate_batch(
        self,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
        device: torch.device | str = "cpu",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        inputs = rng.integers(0, self.vocab_size, size=(batch_size, seq_len), dtype=np.int64)
        targets = np.empty_like(inputs)
        targets[:, 0] = inputs[:, 0]
        tbl = self.mul_table
        for t in range(1, seq_len):
            targets[:, t] = tbl[targets[:, t - 1], inputs[:, t]]
        x = torch.from_numpy(inputs).to(device, non_blocking=True)
        y = torch.from_numpy(targets).to(device, non_blocking=True)
        return x, y

    def make_fixed_dataset(
        self, num_samples: int, seq_len: int, seed: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(seed)
        return self.generate_batch(num_samples, seq_len, rng, device="cpu")


# Backwards-compatible S_5 module-level defaults
_S5_DEFAULT = PermutationGroupTask("S5")
MUL_TABLE_NP = _S5_DEFAULT.mul_table
S5_PERMS = _S5_DEFAULT.perms
VOCAB_SIZE = _S5_DEFAULT.vocab_size
IDENTITY_IDX = _S5_DEFAULT.identity_idx
generate_s5_batch = _S5_DEFAULT.generate_batch
make_fixed_dataset = _S5_DEFAULT.make_fixed_dataset
