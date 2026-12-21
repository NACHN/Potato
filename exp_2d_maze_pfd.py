"""Non-Language Proof-of-Concept: 2D Visual Maze Shortest-Path Planning (2D PFD-Net vs. 2D ViT).

Demonstrates that PFD-Net is a universal interacting-particle dynamical system —
not restricted to 1D language:
  - Input:  2D H x W visual grid (0=wall, 1=corridor, 2=start, 3=goal)
  - Target: binary segmentation mask marking the UNIQUE shortest path (Start -> Goal)
  - Train:  ONLY on 9x9 mazes (81 pixels)
  - Test:   Zero-shot 2D spatial extrapolation to 13x13 (169 px) and 17x17 (289 px)

Compares strictly parameter-matched (~1.3M params) models:
  1. 2D-ViT (8L Pre-RMSNorm + 2D Axial RoPE + SwiGLU, full O((HW)^2) self-attention)
  2. 2D PFD-Net (Constant visual invariant Z + Global modal field Phi + 2D 3x3
     shift-invariant neighborhood F_PP + shared damped dynamics, O(HW))
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_tf import RMSNorm, SwiGLU, apply_rotary_pos_emb
from pfd_net import MultiHeadCrossAttn, SwiGLUKernel


# ---------------------------------------------------------------------------
# 1. 2D Spanning-Tree Maze Generator (unique shortest path, odd grid sizes)
# ---------------------------------------------------------------------------

def generate_single_maze(size: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Generate an odd-sized HxW perfect maze with Start, Goal, and unique shortest path."""
    assert size % 2 == 1 and size >= 5
    grid = np.zeros((size, size), dtype=np.int64)  # 0 = wall, 1 = corridor

    # Randomized DFS carving on odd coordinates (1, 3, ..., size-2)
    start_r = int(rng.integers(0, size // 2)) * 2 + 1
    start_c = int(rng.integers(0, size // 2)) * 2 + 1
    grid[start_r, start_c] = 1
    stack = [(start_r, start_c)]
    dirs = [(-2, 0), (2, 0), (0, -2), (0, 2)]

    while stack:
        r, c = stack[-1]
        order = rng.permutation(4)
        carved = False
        for d_idx in order:
            dr, dc = dirs[d_idx]
            nr, nc = r + dr, c + dc
            if 1 <= nr < size - 1 and 1 <= nc < size - 1 and grid[nr, nc] == 0:
                grid[r + dr // 2, c + dc // 2] = 1
                grid[nr, nc] = 1
                stack.append((nr, nc))
                carved = True
                break
        if not carved:
            stack.pop()

    # Pick random corridor Start, then BFS to pick a far-away Goal (top-30% farthest)
    open_cells = np.argwhere(grid == 1)
    s_idx = int(rng.integers(0, len(open_cells)))
    sr, sc = int(open_cells[s_idx, 0]), int(open_cells[s_idx, 1])

    dist = np.full((size, size), -1, dtype=np.int64)
    parent: Dict[Tuple[int, int], Tuple[int, int] | None] = {(sr, sc): None}
    dist[sr, sc] = 0
    q = deque([(sr, sc)])
    while q:
        r, c = q.popleft()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size and grid[nr, nc] == 1 and dist[nr, nc] == -1:
                dist[nr, nc] = dist[r, c] + 1
                parent[(nr, nc)] = (r, c)
                q.append((nr, nc))

    # Choose goal among the farthest 25% of reachable cells so paths are non-trivial
    max_d = int(dist.max())
    far_cells = np.argwhere(dist >= max(2, int(0.75 * max_d)))
    g_idx = int(rng.integers(0, len(far_cells)))
    gr, gc = int(far_cells[g_idx, 0]), int(far_cells[g_idx, 1])

    path_mask = np.zeros((size, size), dtype=np.int64)
    cur: Tuple[int, int] | None = (gr, gc)
    while cur is not None:
        path_mask[cur[0], cur[1]] = 1
        cur = parent[cur]

    grid[sr, sc] = 2  # Start
    grid[gr, gc] = 3  # Goal
    return grid, path_mask


def make_maze_dataset(n_samples: int, size: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    xs = np.zeros((n_samples, size, size), dtype=np.int64)
    ys = np.zeros((n_samples, size, size), dtype=np.int64)
    for i in range(n_samples):
        xs[i], ys[i] = generate_single_maze(size, rng)
    return torch.from_numpy(xs), torch.from_numpy(ys)


# ---------------------------------------------------------------------------
# 2. Baseline 2D Vision Transformer (8L, 2D Axial RoPE + SwiGLU)
# ---------------------------------------------------------------------------

class AxialRoPE2D(nn.Module):
    """2D Axial Rotary Embedding (shift-invariant across arbitrary H x W grids)."""

    def __init__(self, head_dim: int, base: float = 100.0) -> None:
        super().__init__()
        assert head_dim % 4 == 0
        quarter = head_dim // 4
        inv_freq = 1.0 / (base ** (torch.arange(0, quarter).float() / quarter))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def get_cos_sin(self, H: int, W: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        rr = torch.arange(H, device=device, dtype=torch.float32)
        cc = torch.arange(W, device=device, dtype=torch.float32)
        fr = torch.outer(rr, self.inv_freq.to(device))  # [H, Dh/4]
        fc = torch.outer(cc, self.inv_freq.to(device))  # [W, Dh/4]
        fr_grid = fr[:, None, :].expand(H, W, -1)
        fc_grid = fc[None, :, :].expand(H, W, -1)
        half = torch.cat([fr_grid, fc_grid], dim=-1).reshape(H * W, -1)  # [HW, Dh/2]
        emb = torch.cat([half, half], dim=-1)  # [HW, Dh]
        return emb.cos().to(dtype)[None, None, :, :], emb.sin().to(dtype)[None, None, :, :]


class ViT2DBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, d_ff)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class BaselineViT2D(nn.Module):
    """8-Layer 2D Vision Transformer with 2D Axial RoPE + SwiGLU."""

    def __init__(self, d_model: int = 128, n_layers: int = 8, n_heads: int = 4, d_ff: int = 256) -> None:
        super().__init__()
        self.emb = nn.Embedding(4, d_model)
        self.rope = AxialRoPE2D(d_model // n_heads)
        self.blocks = nn.ModuleList([ViT2DBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_out = RMSNorm(d_model)
        self.head = nn.Linear(d_model, 2)

    def forward(self, grid: torch.Tensor, steps: int = 0, zero_phi: bool = False) -> Dict[str, torch.Tensor]:
        del steps, zero_phi
        B, H, W = grid.shape
        x = self.emb(grid.view(B, H * W))
        cos, sin = self.rope.get_cos_sin(H, W, x.device, x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        logits = self.head(self.norm_out(x)).view(B, H, W, 2)
        return {"logits": logits}

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# 3. 2D PFD-Net (Constant Visual Invariant Z + Global Phi + 2D 3x3 Local F_PP)
# ---------------------------------------------------------------------------

class LocalGridPPAttn2D(nn.Module):
    """Strictly 2D shift-invariant 3x3 neighborhood Particle-Particle interaction F_PP.

    Every cell (r, c) attends directly to its 9 local neighbors (3x3 window) with
    a learned 2D relative position bias [H, 9] — O(9 * HW) complexity and 100%
    grid-size agnostic!
    """

    def __init__(self, qk_dim: int, v_dim: int, hidden_dim: int, n_heads: int) -> None:
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.norm_qk = RMSNorm(qk_dim)
        self.norm_v = RMSNorm(v_dim)
        self.w_q = nn.Linear(qk_dim, hidden_dim, bias=False)
        self.w_k = nn.Linear(qk_dim, hidden_dim, bias=False)
        self.w_v = nn.Linear(v_dim, hidden_dim, bias=False)
        self.w_o = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(1, n_heads, 1, 9))

    def forward(self, xz: torch.Tensor, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, _ = xz.shape
        qkn = self.norm_qk(xz)
        vn = self.norm_v(x)
        q = self.w_q(qkn).view(B, N, self.n_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, Hh, N, Dh]
        k_map = self.w_k(qkn).transpose(1, 2).view(B, -1, H, W)
        v_map = self.w_v(vn).transpose(1, 2).view(B, -1, H, W)

        # Unfold 3x3 neighborhoods: [B, D*9, N] -> [B, Hh, Dh, 9, N] -> [B, Hh, N, 9, Dh]
        k_unf = F.unfold(k_map, kernel_size=3, padding=1).view(B, self.n_heads, self.head_dim, 9, N).permute(0, 1, 4, 3, 2)
        v_unf = F.unfold(v_map, kernel_size=3, padding=1).view(B, self.n_heads, self.head_dim, 9, N).permute(0, 1, 4, 3, 2)

        # Mask out-of-bounds zero-padded boundary neighbors cleanly
        ones = torch.ones((1, 1, H, W), device=xz.device, dtype=xz.dtype)
        valid = F.unfold(ones, kernel_size=3, padding=1).view(1, 1, 9, N).transpose(2, 3) > 0.5  # [1, 1, N, 9]

        scores = (q.unsqueeze(3) * k_unf).sum(dim=-1) * self.scale + self.rel_bias  # [B, Hh, N, 9]
        scores = scores.masked_fill(~valid, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = (attn.unsqueeze(-1) * v_unf).sum(dim=3)  # [B, Hh, N, Dh]
        out = out.transpose(1, 2).contiguous().view(B, N, -1)
        return self.w_o(out)


class PFDNet2D(nn.Module):
    """2D Spatial Particle-Field Dual-Track Network (parameter-matched with 8L 2D-ViT)."""

    def __init__(
        self,
        d_inv: int = 64,
        h_state: int = 128,
        h_phi: int = 64,
        n_heads: int = 4,
        n_phi_heads: int = 4,
        n_modes: int = 16,
        mlp_x_dim: int = 2304,
        mlp_phi_dim: int = 192,
        default_steps: int = 16,
    ) -> None:
        super().__init__()
        self.d_inv = d_inv
        self.h_state = h_state
        self.h_phi = h_phi
        self.n_modes = n_modes
        self.default_steps = default_steps

        # Constant visual invariant Z (wall / corridor / start / goal)
        self.emb = nn.Embedding(4, d_inv)
        self.norm_z = RMSNorm(d_inv)
        self.init_x = nn.Linear(d_inv, h_state, bias=False)
        self.z_force = nn.Linear(d_inv, h_state, bias=False)

        # Track 1: Position-free global dynamic modal potential field Phi
        self.phi_base = nn.Parameter(torch.randn(1, n_modes, h_phi) * 0.02)
        self.cross_write = MultiHeadCrossAttn(h_phi, h_state + d_inv, h_phi, n_phi_heads)
        self.norm_phi_s = RMSNorm(h_phi)
        self.norm_u_phi = RMSNorm(h_phi)
        self.gate_phi = nn.Linear(2 * h_phi, h_phi)
        self.mlp_phi = SwiGLUKernel(2 * h_phi, mlp_phi_dim, h_phi)
        self.cross_read = MultiHeadCrossAttn(h_state + d_inv, h_phi, h_state, n_heads)

        # Track 2: 2D 3x3 shift-invariant local neighborhood interaction F_PP
        self.pp_2d = LocalGridPPAttn2D(h_state + d_inv, h_state, h_state, n_heads)

        # Step 3: Force superposition + gated-damped SwiGLU state evolution
        self.norm_x = RMSNorm(h_state)
        self.norm_mid = RMSNorm(h_state)
        self.gate_x = nn.Linear(h_state + d_inv, h_state)
        self.mlp_x = SwiGLUKernel(h_state, mlp_x_dim, h_state)

        self.norm_out = RMSNorm(h_state)
        self.head = nn.Linear(h_state, 2)
        self._init_weights()

    def _step_fn(
        self,
        x: torch.Tensor,
        phi: torch.Tensor,
        zn: torch.Tensor,
        z_drive: torch.Tensor,
        H: int,
        W: int,
        zero_phi: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        xn = self.norm_x(x)
        xz = torch.cat([xn, zn], dim=-1)

        # Track 1: Global field write -> update -> read
        u_phi = self.cross_write(phi, xz)
        pc = torch.cat([self.norm_phi_s(phi), self.norm_u_phi(u_phi)], dim=-1)
        a_phi = torch.sigmoid(self.gate_phi(pc))
        phi_next = (1.0 - a_phi) * phi + a_phi * torch.tanh(self.mlp_phi(pc))
        f_pf = torch.zeros_like(x) if zero_phi else self.cross_read(xz, phi_next)

        # Track 2: 2D 3x3 shift-invariant local force
        f_pp = self.pp_2d(xz, x, H, W)

        # Step 3: Force superposition + bounded damped SwiGLU update (strictly stable to T=80+!)
        x_mid = x + f_pf + f_pp + 0.25 * z_drive
        h_mid = self.norm_mid(x_mid)
        a_x = torch.sigmoid(self.gate_x(torch.cat([h_mid, zn], dim=-1)))
        x_next = (1.0 - a_x) * x + a_x * torch.tanh(self.mlp_x(h_mid))
        return x_next, phi_next

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, 0.02)
        nn.init.constant_(self.gate_phi.bias, -1.5)
        nn.init.constant_(self.gate_x.bias, -1.5)

    def forward(
        self,
        grid: torch.Tensor,
        steps: int | None = None,
        return_tail_k: int = 1,
        return_snapshots: List[int] | None = None,
        zero_phi: bool = False,
    ) -> Dict[str, object]:
        T = self.default_steps if steps is None else steps
        B, H, W = grid.shape
        N = H * W

        zn = self.norm_z(self.emb(grid.view(B, N)))
        z_drive = self.z_force(zn)
        x = torch.tanh(self.init_x(zn))
        phi = torch.tanh(self.phi_base).expand(B, -1, -1).contiguous()

        tails: List[torch.Tensor] = []
        snaps: Dict[int, torch.Tensor] = {}
        prev_x = x

        for t in range(T):
            prev_x = x
            if self.training and torch.is_grad_enabled():
                x, phi = torch.utils.checkpoint.checkpoint(
                    self._step_fn, x, phi, zn, z_drive, H, W, zero_phi, use_reentrant=False
                )
            else:
                x, phi = self._step_fn(x, phi, zn, z_drive, H, W, zero_phi)

            step_num = t + 1
            if return_snapshots is not None and step_num in return_snapshots:
                snaps[step_num] = self.head(self.norm_out(x)).view(B, H, W, 2)
            if t >= T - return_tail_k:
                tails.append(self.head(self.norm_out(x)).view(B, H, W, 2))

        out: Dict[str, object] = {
            "logits": tails[-1],
            "eq_loss": F.mse_loss(x, prev_x),
        }
        if return_tail_k > 1:
            out["tail_logits"] = tails
        if return_snapshots is not None:
            out["snapshots"] = snaps
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def eval_mazes(
    model: nn.Module,
    vx: torch.Tensor,
    vy: torch.Tensor,
    device: torch.device,
    steps: int = 16,
    zero_phi: bool = False,
    batch_size: int = 128,
) -> Dict[str, float]:
    model.eval()
    exact_ok, tot_n = 0, 0
    tp, fp, fn = 0, 0, 0
    use_bf16 = device.type == "cuda"
    for i in range(0, vx.shape[0], batch_size):
        xb = vx[i : i + batch_size].to(device)
        yb = vy[i : i + batch_size].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            lg = model(xb, steps=steps, zero_phi=zero_phi)["logits"]
        pred = lg.argmax(dim=-1)
        exact_ok += int((pred == yb).all(dim=(1, 2)).sum().item())
        tot_n += int(xb.shape[0])
        tp += int(((pred == 1) & (yb == 1)).sum().item())
        fp += int(((pred == 1) & (yb == 0)).sum().item())
        fn += int(((pred == 0) & (yb == 1)).sum().item())
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    return {"exact_solve": exact_ok / tot_n, "path_f1": f1}


def train_2d_model(
    name: str,
    model: nn.Module,
    is_vit: bool,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    eval_sets: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    steps: int = 2000,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
) -> Tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    n_params = model.count_parameters()
    print(f"\n{'='*78}", flush=True)
    print(f"Training 2D Maze [{name}] | params={n_params:,} | train=9x9 ({len(train_x)} mazes)", flush=True)
    print(f"{'='*78}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

    def lr_lambda(s: int) -> float:
        w = 150
        if s < w:
            return (s + 1) / w
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, steps - w)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(seed + 300)
    use_bf16 = device.type == "cuda"
    hist = {"step": [], "exact_9": [], "f1_9": []}
    t0 = time.perf_counter()

    # Upweight positive path pixels slightly (path is ~20% of 9x9 grid)
    class_w = torch.tensor([1.0, 2.5], device=device)

    for step in range(1, steps + 1):
        model.train()
        idx = rng.integers(0, len(train_x), size=batch_size)
        xb = train_x[idx].to(device, non_blocking=True)
        yb = train_y[idx].to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if is_vit:
                lg = model(xb)["logits"]
                loss = F.cross_entropy(lg.reshape(-1, 2), yb.reshape(-1), weight=class_w)
            else:
                T = int(rng.integers(10, 19))  # T in [10, 18]
                out = model(xb, steps=T, return_tail_k=2)
                l0 = F.cross_entropy(out["tail_logits"][0].reshape(-1, 2), yb.reshape(-1), weight=class_w)
                l1 = F.cross_entropy(out["tail_logits"][1].reshape(-1, 2), yb.reshape(-1), weight=class_w)
                loss = 0.3 * l0 + 0.7 * l1 + 0.005 * out["eq_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 400 == 0 or step == steps:
            vr = eval_mazes(model, eval_sets[9][0], eval_sets[9][1], device, steps=18)
            hist["step"].append(step)
            hist["exact_9"].append(vr["exact_solve"])
            hist["f1_9"].append(vr["path_f1"])
            print(
                f"  step {step:4d}/{steps} | 9x9 exact_solve={vr['exact_solve']*100:6.2f}% | "
                f"path_F1={vr['path_f1']*100:6.2f}% | {time.perf_counter()-t0:5.1f}s",
                flush=True,
            )

    # Zero-shot 2D spatial & step extrapolation across 9x9, 13x13, 17x17
    extrap = {}
    t_by_size = {9: [10, 18, 32], 13: [18, 36, 56], 17: [18, 48, 80]}
    for sz, (vx, vy) in eval_sets.items():
        if is_vit:
            r = eval_mazes(model, vx, vy, device)
            extrap[str(sz)] = r
        else:
            by_t = {str(t): eval_mazes(model, vx, vy, device, steps=t) for t in t_by_size[sz]}
            best_t = t_by_size[sz][-1]
            z_phi = eval_mazes(model, vx, vy, device, steps=best_t, zero_phi=True)
            extrap[str(sz)] = {"by_T": by_t, "zero_phi_bestT": z_phi}

    return model, {
        "name": name,
        "params": n_params,
        "train_seconds": time.perf_counter() - t0,
        "history": hist,
        "extrap": extrap,
    }


def plot_maze_results(
    results: Dict[str, dict],
    vit_model: BaselineViT2D,
    pfd_model: PFDNet2D,
    eval_17: Tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
    out_dir: Path,
) -> None:
    # 1. Bar chart of Exact Solve Rate across 9x9 -> 13x13 -> 17x17
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    sizes = [9, 13, 17]
    vit_ex = [results["vit_2d"]["extrap"][str(s)]["exact_solve"] * 100 for s in sizes]
    pfd_t18 = [results["pfd_2d"]["extrap"][str(s)]["by_T"]["18"]["exact_solve"] * 100 for s in sizes]
    pfd_best = [results["pfd_2d"]["extrap"][str(s)]["by_T"][str([32, 56, 80][i])]["exact_solve"] * 100 for i, s in enumerate(sizes)]

    x_pos = np.arange(len(sizes))
    w = 0.25
    axes[0].bar(x_pos - w, vit_ex, width=w, color="#374151", label="2D-ViT 8L (1.3M, Full 2D RoPE Attn)")
    axes[0].bar(x_pos, pfd_t18, width=w, color="#F59E0B", label="2D PFD-Net (1.3M, Fixed T=18)")
    axes[0].bar(x_pos + w, pfd_best, width=w, color="#DC2626", label="2D PFD-Net (1.3M, Extrap T=32/56/80)")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(["9x9 (1.0x px)\nTrain size", "13x13 (2.1x px)\nZero-shot OOD", "17x17 (3.6x px)\nZero-shot OOD"])
    axes[0].set_ylabel("Exact Shortest-Path Solve Rate (%)")
    axes[0].set_ylim(0, 108)
    axes[0].set_title("2D Visual Maze Planning: Exact Solve Rate (100% Pixel Match)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    vit_f1 = [results["vit_2d"]["extrap"][str(s)]["path_f1"] * 100 for s in sizes]
    pfd_f1_best = [results["pfd_2d"]["extrap"][str(s)]["by_T"][str([32, 56, 80][i])]["path_f1"] * 100 for i, s in enumerate(sizes)]
    pfd_f1_zphi = [results["pfd_2d"]["extrap"][str(s)]["zero_phi_bestT"]["path_f1"] * 100 for s in sizes]
    axes[1].bar(x_pos - w, vit_f1, width=w, color="#374151", label="2D-ViT 8L")
    axes[1].bar(x_pos, pfd_f1_best, width=w, color="#DC2626", label="2D PFD-Net (Extrap T)")
    axes[1].bar(x_pos + w, pfd_f1_zphi, width=w, color="#F59E0B", hatch="//", label="2D PFD-Net (Phi=0)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(["9x9", "13x13", "17x17"])
    axes[1].set_ylabel("Shortest-Path F1 Score (%)")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("2D Maze Path F1 & Global Potential Field Phi Sensitivity")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "maze_2d_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Visual gallery on an unseen 17x17 maze: Input+GT vs ViT vs PFD relaxation snapshots!
    vx17, vy17 = eval_17
    sample_x = vx17[0:1].to(device)
    sample_y = vy17[0].numpy()
    grid_np = vx17[0].numpy()

    vit_model.eval()
    pfd_model.eval()
    with torch.no_grad():
        vit_prob = F.softmax(vit_model(sample_x)["logits"][0], dim=-1)[..., 1].cpu().numpy()
        snap_ts = [8, 24, 48, 80]
        pfd_out = pfd_model(sample_x, steps=80, return_snapshots=snap_ts)
        pfd_probs = {t: F.softmax(pfd_out["snapshots"][t][0], dim=-1)[..., 1].cpu().numpy() for t in snap_ts}

    def render_maze(ax, prob_map, title):
        rgb = np.zeros((17, 17, 3), dtype=np.float32)
        rgb[grid_np == 0] = [0.12, 0.14, 0.18]  # wall
        rgb[grid_np >= 1] = [0.95, 0.96, 0.98]  # corridor
        # Overlay path probability in vivid orange-red
        corr = grid_np >= 1
        p = np.clip(prob_map, 0.0, 1.0)
        rgb[corr, 0] = 0.95 * (1 - p[corr]) + 0.92 * p[corr]
        rgb[corr, 1] = 0.96 * (1 - p[corr]) + 0.22 * p[corr]
        rgb[corr, 2] = 0.98 * (1 - p[corr]) + 0.18 * p[corr]
        rgb[grid_np == 2] = [0.10, 0.78, 0.35]  # Start = green
        rgb[grid_np == 3] = [0.15, 0.45, 0.95]  # Goal = blue
        ax.imshow(rgb, interpolation="nearest")
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig, axes = plt.subplots(1, 6, figsize=(16.5, 3.2))
    render_maze(axes[0], sample_y.astype(np.float32), "17x17 Ground Truth\n(3.6x OOD Maze)")
    render_maze(axes[1], vit_prob, "2D-ViT 8L\n(Fixed Depth)")
    for idx, t in enumerate(snap_ts):
        render_maze(axes[2 + idx], pfd_probs[t], f"2D PFD-Net\nStep T={t}")
    fig.suptitle("Non-Language 2D Visual Spatial Planning: Potential Relaxation Wave on Unseen 17x17 Maze", y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "maze_17x17_relaxation_gallery.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Generating 2D mazes on CPU (train=9x9 x 12,000; eval=9x9, 13x13, 17x17)...", flush=True)
    t0 = time.perf_counter()
    train_x, train_y = make_maze_dataset(12000, 9, seed=42)
    eval_sets = {
        9: make_maze_dataset(512, 9, seed=1009),
        13: make_maze_dataset(512, 13, seed=1013),
        17: make_maze_dataset(256, 17, seed=1017),
    }
    print(f"Generated mazes in {time.perf_counter()-t0:.1f}s", flush=True)

    # Strictly parameter-matched (~1.30M params each)
    vit = BaselineViT2D(d_model=128, n_layers=8, n_heads=4, d_ff=256)
    pfd = PFDNet2D(d_inv=64, h_state=128, h_phi=64, n_heads=4, n_phi_heads=4, n_modes=16, mlp_x_dim=2688, mlp_phi_dim=192)
    print(f"Parameter alignment: 2D-ViT={vit.count_parameters():,} vs 2D-PFD={pfd.count_parameters():,}", flush=True)

    vit, res_vit = train_2d_model("vit_2d", vit, True, train_x, train_y, eval_sets, device, steps=2000)
    pfd, res_pfd = train_2d_model("pfd_2d", pfd, False, train_x, train_y, eval_sets, device, steps=2000)

    out_dir = Path("runs/exp_2d_maze")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"vit_2d": res_vit, "pfd_2d": res_pfd}
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 96)
    print("NON-LANGUAGE 2D VISUAL MAZE SHORTEST-PATH SUMMARY (Train ONLY on 9x9!)")
    print("=" * 96)
    print(f"{'Model':14s} | {'Params':>9s} | {'9x9 Exact':>10s} | {'13x13 Exact':>11s} | {'17x17 Exact':>11s} | {'17x17 F1':>9s} | {'Phi=0 F1@17':>11s}")
    print("-" * 96)
    v = res_vit["extrap"]
    print(f"{'2D-ViT 8L':14s} | {res_vit['params']:9,d} | {v['9']['exact_solve']*100:9.2f}% | {v['13']['exact_solve']*100:10.2f}% | {v['17']['exact_solve']*100:10.2f}% | {v['17']['path_f1']*100:8.2f}% | {'N/A':>11s}")
    p = res_pfd["extrap"]
    print(f"{'2D PFD (T=18)':14s} | {res_pfd['params']:9,d} | {p['9']['by_T']['18']['exact_solve']*100:9.2f}% | {p['13']['by_T']['18']['exact_solve']*100:10.2f}% | {p['17']['by_T']['18']['exact_solve']*100:10.2f}% | {p['17']['by_T']['18']['path_f1']*100:8.2f}% | {'N/A':>11s}")
    print(f"{'2D PFD (Extrap)':14s} | {res_pfd['params']:9,d} | {p['9']['by_T']['32']['exact_solve']*100:9.2f}% | {p['13']['by_T']['56']['exact_solve']*100:10.2f}% | {p['17']['by_T']['80']['exact_solve']*100:10.2f}% | {p['17']['by_T']['80']['path_f1']*100:8.2f}% | {p['17']['zero_phi_bestT']['path_f1']*100:10.2f}%")

    plot_maze_results(results, vit, pfd, eval_sets[17], device, out_dir)
    print(f"\nSaved plots to {out_dir}")


if __name__ == "__main__":
    main()
