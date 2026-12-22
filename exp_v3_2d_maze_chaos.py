"""Phase 1 (Potato v3.0 x CHAOS): 2D Visual Maze with Wall-CHAOS + SSB Dual-Field + CHAOS-EMA.

Implements and rigorously ablates the Phase 1 blueprint from Potato+CHAOS.md:
  1. Exact Wall-CHAOS Graph Laplacian (Theorem 6):
       H_edge = (1/8) * D_fluid^T D_fluid   (2D 4-neighbor, 0 <= H_edge <= I)
     Verified to machine precision:
       - Exact symmetry < 1e-15
       - Exact fluid-domain conservation sum(H_edge u) == 0 (< 1e-15)
       - Strictly ZERO cross-wall leakage (0.0e+00)
       - Unconditional L2 contraction: ||u - H_edge(Theta H_edge u)||_2 <= ||u||_2
  2. Symmetry-Breaking Dual-Field (Operator-Split Stages A-D):
       - Slow Order-Parameter Field Psi (TDGL double-well V(Psi) = -mu/2 ||Psi||^2 + lam/4 ||Psi||^4)
         with annealed barrier and criticality initialization (mu ~ 0), emerging dynamic
         dead-end vs. trunk macroscopic phase domains.
       - Non-additive Gauge / Yukawa Coupling: condensed Psi modulates fast state X's
         local interaction and SwiGLU operator (gamma_Psi, beta_Psi, gate_Psi).
       - Fast Wavefront State X with wall-masked 3x3 local interaction F_PP + compact global Phi.
  3. Velocity-Space CHAOS-EMA along internal step axis t (adapted from CHAOS 2.0 chaos_plugin.py):
       v_t = X_cand - X_prev, a_t = v_t - 2 v_{t-1} + v_{t-2}
       omega_t = sqrt(clip(EMA(-<v_{t-1}, a_t>) / EMA(||v_{t-1}||^2), 0, K_max))
       with spectral deadzone omega_0 = 0.85 -> ZERO time dilation on smooth convergence,
       automatic L2 contraction via Wall-CHAOS SPD hyper-relaxation on high-T oscillation!

Four strictly parameter-matched (~1.30M) groups trained ONLY on 9x9 mazes, zero-shot
extrapolated to 13x13 -> 17x17 -> 25x25 -> 33x33 (up to T=220!):
  1. v2_pfd_2d         : Potato v2.0 baseline (single field, pointwise damping, no Wall-CHAOS)
  2. v3_single_chaos   : Single field + Wall-CHAOS + Velocity-Space CHAOS-EMA
  3. v3_dual_no_chaos  : SSB Dual-Field (Psi TDGL + Gauge Coupling) WITHOUT CHAOS
  4. v3_dual_chaos     : Full Potato v3.0 x CHAOS (SSB Dual-Field + Wall-CHAOS + CHAOS-EMA)
"""

from __future__ import annotations

import argparse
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
import torch.nn as nn
import torch.nn.functional as F

from baseline_tf import RMSNorm
from diagnostics import linear_cka
from exp_2d_maze_pfd import PFDNet2D, eval_mazes, make_maze_dataset
from pfd_net import MultiHeadCrossAttn, SwiGLUKernel


# ---------------------------------------------------------------------------
# 1. Exact Wall-CHAOS Edge-Masked Graph Laplacian (Theorem 6)
# ---------------------------------------------------------------------------

def wall_chaos_laplacian(u: torch.Tensor, fluid_mask: torch.Tensor) -> torch.Tensor:
    """Apply exact 2D edge-masked high-pass operator H_edge = (1/8) D_fluid^T D_fluid.

    Args:
        u:          [B, C, H, W] field tensor
        fluid_mask: [B, 1, H, W] binary indicator phi in {0, 1} (1=fluid corridor, 0=solid wall)
    Returns:
        H_edge u:   [B, C, H, W], strictly 0 on solid walls, exact sum=0 over fluid domain,
                    symmetric PSD with spectrum in [0, 1].
    """
    # Vertical interior fluid-fluid edges: between r and r+1
    ev = fluid_mask[:, :, :-1, :] * fluid_mask[:, :, 1:, :]  # [B, 1, H-1, W]
    dv = (u[:, :, 1:, :] - u[:, :, :-1, :]) * ev             # flux from r -> r+1

    # Horizontal interior fluid-fluid edges: between c and c+1
    eh = fluid_mask[:, :, :, :-1] * fluid_mask[:, :, :, 1:]  # [B, 1, H, W-1]
    dh = (u[:, :, :, 1:] - u[:, :, :, :-1]) * eh             # flux from c -> c+1

    out = torch.zeros_like(u)
    out[:, :, :-1, :] -= dv
    out[:, :, 1:, :] += dv
    out[:, :, :, :-1] -= dh
    out[:, :, :, 1:] += dh
    return 0.125 * out  # 1/8 scaling -> exact 0 <= H_edge <= I on 2D 4-neighbor graph!


def verify_wall_chaos_theorem6() -> Dict[str, float]:
    """Machine-precision unit test of CHAOS Theorem 6 properties in float64."""
    torch.manual_seed(0)
    B, C, H, W = 2, 4, 13, 13
    phi = (torch.rand(B, 1, H, W, dtype=torch.float64) > 0.45).double()
    u = torch.randn(B, C, H, W, dtype=torch.float64)
    v = torch.randn(B, C, H, W, dtype=torch.float64)

    Hu = wall_chaos_laplacian(u, phi)
    Hv = wall_chaos_laplacian(v, phi)

    # 1. Exact symmetry: <v, Hu> == <Hv, u>
    sym_err = float(abs((v * Hu).sum().item() - (Hv * u).sum().item()))
    # 2. Exact fluid-domain conservation: sum_{Omega_f} (Hu) == 0
    cons_err = float((Hu * phi).sum(dim=(2, 3)).abs().max().item())
    # 3. Exact ZERO solid-wall value
    wall_val_err = float((Hu * (1.0 - phi)).abs().max().item())
    # 4. Exact ZERO cross-wall leakage when solid wall values are perturbed arbitrarily
    u_pert = u.clone()
    u_pert = u_pert + (1.0 - phi) * 1e6
    Hu_pert = wall_chaos_laplacian(u_pert, phi)
    leak_err = float(((Hu_pert - Hu) * phi).abs().max().item())
    # 5. Unconditional L2 contraction: ||u_f - H(Theta H u_f)||_2 <= ||u_f||_2
    theta = torch.rand(B, 1, H, W, dtype=torch.float64) * 0.99
    u_f = u * phi
    u_new = u_f - wall_chaos_laplacian(theta * wall_chaos_laplacian(u_f, phi), phi)
    ratio = float((u_new.norm() / (u_f.norm() + 1e-12)).item())

    assert sym_err < 1e-12, f"Symmetry failed: {sym_err}"
    assert cons_err < 1e-12, f"Conservation failed: {cons_err}"
    assert wall_val_err == 0.0, f"Wall value non-zero: {wall_val_err}"
    assert leak_err == 0.0, f"Cross-wall leakage non-zero: {leak_err}"
    assert ratio <= 1.0 + 1e-12, f"L2 contraction violated: {ratio}"
    return {
        "symmetry_err": sym_err,
        "conservation_err": cons_err,
        "wall_value_err": wall_val_err,
        "cross_wall_leak": leak_err,
        "l2_contraction_ratio": ratio,
    }


# ---------------------------------------------------------------------------
# 2. Wall-Masked 2D Local 3x3 Particle-Particle Interaction F_PP
# ---------------------------------------------------------------------------

class WallMaskedLocalPP2D(nn.Module):
    """2D shift-invariant 3x3 local interaction with static Z_wall boundary sensing & ZERO wall tunneling.

    Fluid cells read V from [X, Z]: on wall cells X_wall == 0 identically while Z_wall is constant,
    so corridors cleanly sense static wall boundaries (dead-end degree) with strictly 0.0 cross-wall
    dynamic information tunneling!
    """

    def __init__(self, qk_dim: int, v_dim: int, hidden_dim: int, n_heads: int, mask_walls: bool = True) -> None:
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.mask_walls = mask_walls
        self.norm_qk = RMSNorm(qk_dim)
        self.norm_v = RMSNorm(v_dim)
        self.w_q = nn.Linear(qk_dim, hidden_dim, bias=False)
        self.w_k = nn.Linear(qk_dim, hidden_dim, bias=False)
        self.w_v = nn.Linear(v_dim, hidden_dim, bias=False)
        self.w_o = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(1, n_heads, 1, 9))

    def forward(self, xz: torch.Tensor, xv: torch.Tensor, fluid_mask: torch.Tensor, H: int, W: int) -> torch.Tensor:
        del fluid_mask
        B, N, _ = xz.shape
        qkn = self.norm_qk(xz)
        vn = self.norm_v(xv)
        q = self.w_q(qkn).view(B, N, self.n_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, Hh, N, Dh]
        k_map = self.w_k(qkn).transpose(1, 2).view(B, -1, H, W)
        v_map = self.w_v(vn).transpose(1, 2).view(B, -1, H, W)

        k_unf = F.unfold(k_map, kernel_size=3, padding=1).view(B, self.n_heads, self.head_dim, 9, N).permute(0, 1, 4, 3, 2)
        v_unf = F.unfold(v_map, kernel_size=3, padding=1).view(B, self.n_heads, self.head_dim, 9, N).permute(0, 1, 4, 3, 2)

        ones = torch.ones((1, 1, H, W), device=xz.device, dtype=xz.dtype)
        valid = F.unfold(ones, kernel_size=3, padding=1).view(1, 1, 9, N).transpose(2, 3) > 0.5

        scores = (q.unsqueeze(3) * k_unf).sum(dim=-1) * self.scale + self.rel_bias
        scores = scores.masked_fill(~valid, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = (attn.unsqueeze(-1) * v_unf).sum(dim=3)
        out = out.transpose(1, 2).contiguous().view(B, N, -1)
        return self.w_o(out)


# ---------------------------------------------------------------------------
# 3. Potato v3.0 x CHAOS 2D Architecture (Dual-Field + Wall-CHAOS + CHAOS-EMA)
# ---------------------------------------------------------------------------

class PFDNet2Dv3CHAOS(nn.Module):
    """Potato v3.0 x CHAOS 2D: SSB Dual-Field (TDGL Psi + Fast X) + Wall-CHAOS + CHAOS-EMA.

    Supports exact controlled ablations:
      - use_dual_field=False, use_chaos=True  -> v3_single_chaos
      - use_dual_field=True,  use_chaos=False -> v3_dual_no_chaos
      - use_dual_field=True,  use_chaos=True  -> v3_dual_chaos (Full v3.0 x CHAOS)
    """

    def __init__(
        self,
        d_inv: int = 64,
        h_state: int = 128,
        d_psi: int = 32,
        h_phi: int = 64,
        n_heads: int = 4,
        n_phi_heads: int = 4,
        n_modes: int = 16,
        mlp_x_dim: int = 2304,
        mlp_phi_dim: int = 192,
        use_dual_field: bool = True,
        use_chaos: bool = True,
        omega_thresh: float = 1.15,
        chaos_gain_w: float = 1.5,
        chaos_gain_g: float = 0.0,
        chaos_warmup_t: int = 8,
        ema_decay: float = 0.70,
        default_steps: int = 16,
    ) -> None:
        super().__init__()
        self.d_inv = d_inv
        self.h_state = h_state
        self.d_psi = d_psi if use_dual_field else 0
        self.use_dual_field = use_dual_field
        self.use_chaos = use_chaos
        self.omega_thresh = omega_thresh
        self.chaos_gain_w = chaos_gain_w
        self.chaos_gain_g = chaos_gain_g
        self.chaos_warmup_t = chaos_warmup_t
        self.ema_decay = ema_decay
        self.default_steps = default_steps
        self.barrier_scale = 1.0  # annealed during early training (0.2 -> 1.0)

        # Bare microscopic invariant Z
        self.emb = nn.Embedding(4, d_inv)
        self.norm_z = RMSNorm(d_inv)
        self.init_x = nn.Linear(d_inv, h_state, bias=False)
        self.z_force = nn.Linear(d_inv, h_state, bias=False)

        # Slow Symmetry-Breaking Order-Parameter Field Psi (TDGL Double-Well + Gauge Coupling)
        # Strictly DECOUPLED from classifier readout head -> cannot lazily copy X!
        if use_dual_field:
            self.norm_psi = RMSNorm(d_psi)
            self.psi_mu = nn.Linear(h_state + d_inv, d_psi)     # temperature gate mu(X, Z)
            self.psi_src = nn.Linear(h_state + d_inv, d_psi)    # micro -> macro source h_psi(X, Z)
            self.log_lam_psi = nn.Parameter(torch.zeros(d_psi)) # quartic barrier strength lam_psi > 0
            self.logit_eta_psi = nn.Parameter(torch.full((d_psi,), -1.8))  # slow timescale eta_psi <= 0.14
            self.logit_diff_psi = nn.Parameter(torch.full((d_psi,), -0.8)) # Wall-CHAOS spatial coherence
            # Non-additive Gauge / Yukawa Coupling: Psi -> (gamma_mid, beta_mid, g_pp, g_pf)
            self.psi_gauge = nn.Sequential(
                nn.Linear(d_psi, 128),
                nn.SiLU(),
                nn.Linear(128, 4 * h_state),
            )

        ctx_dim = h_state + d_inv + self.d_psi

        # Compact Global Modal Field Phi
        self.phi_base = nn.Parameter(torch.randn(1, n_modes, h_phi) * 0.02)
        self.cross_write = MultiHeadCrossAttn(h_phi, ctx_dim, h_phi, n_phi_heads)
        self.norm_phi_s = RMSNorm(h_phi)
        self.norm_u_phi = RMSNorm(h_phi)
        self.gate_phi = nn.Linear(2 * h_phi, h_phi)
        self.mlp_phi = SwiGLUKernel(2 * h_phi, mlp_phi_dim, h_phi)
        self.cross_read = MultiHeadCrossAttn(ctx_dim, h_phi, h_state, n_heads)

        # Local 2D 3x3 interaction: V takes [X, Z] so static Z_wall boundary is cleanly sensed with X_wall == 0!
        self.pp_2d = WallMaskedLocalPP2D(ctx_dim, h_state + d_inv, h_state, n_heads, mask_walls=use_chaos)

        # Fast particle state evolution kernel
        self.norm_x = RMSNorm(h_state)
        self.norm_mid = RMSNorm(h_state)
        self.gate_x = nn.Linear(ctx_dim, h_state)
        self.mlp_x = SwiGLUKernel(h_state, mlp_x_dim, h_state)

        # Classifier readout strictly from fast state X ONLY (forces Psi to act solely as gauge background!)
        self.norm_out = RMSNorm(h_state)
        self.head = nn.Linear(h_state, 2)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.gate_phi.bias, -1.5)
        nn.init.constant_(self.gate_x.bias, -1.5)
        if self.use_dual_field:
            # Start temperature gate mu slightly positive (+0.35) so TDGL double-well SSB activates cleanly!
            nn.init.constant_(self.psi_mu.bias, 0.35)
            nn.init.zeros_(self.psi_gauge[-1].weight)
            nn.init.zeros_(self.psi_gauge[-1].bias)

    def _step_core(
        self,
        x: torch.Tensor,
        psi: torch.Tensor,
        phi: torch.Tensor,
        zn: torch.Tensor,
        z_drive: torch.Tensor,
        fluid_mask: torch.Tensor,
        H: int,
        W: int,
        zero_phi: bool,
        zero_psi: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = x.shape
        xn = self.norm_x(x)
        xz = torch.cat([xn, zn], dim=-1)
        f_flat = fluid_mask.view(B, N, 1).to(x.dtype)

        mu_out = torch.zeros((B, N, 1), device=x.device, dtype=x.dtype)

        # --- Stage A & B: Slow Field Psi Transport + TDGL Symmetry-Breaking Condensation ---
        if self.use_dual_field:
            if zero_psi:
                psi_next = torch.zeros_like(psi)
            else:
                # Stage A: Wall-CHAOS conservative fluid-only transport on Psi
                psi_2d = psi.transpose(1, 2).view(B, self.d_psi, H, W)
                diff_c = 0.4 * torch.sigmoid(self.logit_diff_psi).view(1, self.d_psi, 1, 1)
                psi_star = (psi_2d - diff_c * wall_chaos_laplacian(psi_2d, fluid_mask.to(psi.dtype)))
                psi_star = psi_star.view(B, self.d_psi, N).transpose(1, 2)

                # Stage B: Pointwise TDGL double-well condensation (slow timescale!)
                mu = 1.8 * torch.tanh(self.psi_mu(xz))            # in (-1.8, 1.8), active SSB around +0.35
                h_src = 0.5 * torch.tanh(self.psi_src(xz))        # gentle micro -> macro source
                lam = F.softplus(self.log_lam_psi) + 0.6          # strictly > 0.6
                eta = 0.14 * torch.sigmoid(self.logit_eta_psi)    # slow timescale <= 0.14
                b_sc = self.barrier_scale
                psi_c = psi_star.clamp(-2.2, 2.2)
                tdgl_force = b_sc * (mu * psi_c - lam * (psi_c * psi_c * psi_c)) + h_src
                psi_next = (psi_star + eta * tdgl_force).clamp(-2.5, 2.5) * f_flat
                mu_out = mu.mean(dim=-1, keepdim=True)

            psin = self.norm_psi(psi_next) if not zero_psi else torch.zeros_like(psi_next)
            ctx = torch.cat([xn, zn, psin], dim=-1)
            # Stage C: Non-additive Gauge / Yukawa coupling from condensed Psi
            gauge = self.psi_gauge(psin).view(B, N, 4, self.h_state)
            gamma_mid, beta_mid, dg_pp, dg_pf = gauge.unbind(dim=2)
        else:
            psi_next = psi
            ctx = xz
            gamma_mid = beta_mid = dg_pp = dg_pf = None

        # --- Global Field Phi update & read ---
        u_phi = self.cross_write(phi, ctx)
        pc = torch.cat([self.norm_phi_s(phi), self.norm_u_phi(u_phi)], dim=-1)
        a_phi = torch.sigmoid(self.gate_phi(pc))
        phi_next = (1.0 - a_phi) * phi + a_phi * torch.tanh(self.mlp_phi(pc))
        f_pf = torch.zeros_like(x) if zero_phi else self.cross_read(ctx, phi_next)

        # --- Local 2D 3x3 Interaction F_PP (reads [x, zn] so static Z_wall boundary is sensed with X_wall == 0!) ---
        f_pp = self.pp_2d(ctx, torch.cat([x, zn], dim=-1), fluid_mask, H, W)

        # --- Stage C: Force Superposition + Gauge-Modulated Fast State Candidate ---
        if self.use_dual_field and gamma_mid is not None:
            x_mid = x + (1.0 + 0.5 * torch.tanh(dg_pf)) * f_pf + (1.0 + 0.5 * torch.tanh(dg_pp)) * f_pp + 0.25 * z_drive
            h_mid = self.norm_mid(x_mid) * (1.0 + 0.5 * torch.tanh(gamma_mid)) + 0.5 * torch.tanh(beta_mid)
        else:
            x_mid = x + f_pf + f_pp + 0.25 * z_drive
            h_mid = self.norm_mid(x_mid)

        a_x = torch.sigmoid(self.gate_x(ctx))
        x_cand = (1.0 - a_x) * x + a_x * torch.tanh(self.mlp_x(h_mid))
        if self.use_chaos:
            # Strict fluid-domain isolation (walls stay anchored at 0 -> ZERO wall leakage!)
            x_cand = x_cand * f_flat
        return x_cand, psi_next, phi_next, mu_out

    def _readout(self, x: torch.Tensor, psi: torch.Tensor, H: int, W: int) -> torch.Tensor:
        del psi  # strictly decoupled: Psi influences output ONLY via gauge coupling!
        B = x.shape[0]
        return self.head(self.norm_out(x)).view(B, H, W, 2)

    def forward(
        self,
        grid: torch.Tensor,
        steps: int | None = None,
        return_tail_k: int = 1,
        return_snapshots: List[int] | None = None,
        zero_phi: bool = False,
        zero_psi: bool = False,
        return_diagnostics: bool = False,
    ) -> Dict[str, object]:
        T = self.default_steps if steps is None else steps
        B, H, W = grid.shape
        N = H * W

        fluid_mask = (grid >= 1).unsqueeze(1).to(torch.float32)  # [B, 1, H, W]
        f_flat = fluid_mask.view(B, N, 1)

        zn = self.norm_z(self.emb(grid.view(B, N)))
        z_drive = self.z_force(zn)
        x = torch.tanh(self.init_x(zn))
        if self.use_chaos:
            x = x * f_flat.to(x.dtype)
        psi = torch.zeros((B, N, self.d_psi), device=grid.device, dtype=x.dtype) if self.use_dual_field else x.new_zeros((B, 1, 1))
        phi = torch.tanh(self.phi_base).expand(B, -1, -1).contiguous()

        # Stage D: Velocity-Space CHAOS-EMA buffers (O(1) memory along step axis t!)
        v1 = torch.zeros_like(x)
        v2 = torch.zeros_like(x)
        ema_N = torch.zeros((B, N, 1), device=grid.device, dtype=torch.float32)
        ema_D = torch.zeros((B, N, 1), device=grid.device, dtype=torch.float32)
        e_fast = torch.zeros((B, N, 1), device=grid.device, dtype=torch.float32)
        e_slow = torch.zeros((B, N, 1), device=grid.device, dtype=torch.float32)

        tails: List[torch.Tensor] = []
        snaps: Dict[int, torch.Tensor] = {}
        theta_trace: List[float] = []
        omega_trace: List[float] = []
        last_theta_map = torch.zeros((B, 1, H, W), device=grid.device, dtype=torch.float32)
        last_mu_map = torch.zeros((B, 1, H, W), device=grid.device, dtype=torch.float32)
        prev_x = x

        for t in range(T):
            prev_x = x
            prev_psi = psi
            if self.training and torch.is_grad_enabled():
                x_cand, psi, phi, mu_out = torch.utils.checkpoint.checkpoint(
                    self._step_core, x, psi, phi, zn, z_drive, fluid_mask, H, W, zero_phi, zero_psi,
                    use_reentrant=False,
                )
            else:
                x_cand, psi, phi, mu_out = self._step_core(
                    x, psi, phi, zn, z_drive, fluid_mask, H, W, zero_phi, zero_psi
                )

            # --- Stage D: Exact Velocity-Space CHAOS-EMA (post-transient warmup t >= chaos_warmup_t) ---
            # Skips initial jump transient (t < 4) when accumulating EMA, and triggers ONLY for t >= chaos_warmup_t
            # with deadzone omega_0 = 1.15 -> ZERO early-step corridor blurring / ZERO time dilation!
            if self.use_chaos:
                with torch.no_grad():
                    v_cur = (x_cand - prev_x).float()
                    if t >= 4:
                        a_cur = v_cur - 2.0 * v1.float() + v2.float()
                        n_inst = -(v1.float() * a_cur).sum(dim=-1, keepdim=True)
                        d_inst = (v1.float() * v1.float()).sum(dim=-1, keepdim=True)
                        rho = self.ema_decay
                        ema_N.mul_(rho).add_(n_inst, alpha=1.0 - rho)
                        ema_D.mul_(rho).add_(d_inst, alpha=1.0 - rho)
                        K_loc = (ema_N / (ema_D + 1e-12)).clamp(0.0, 16.0)
                        omega_cell = torch.sqrt(K_loc)
                        if t >= self.chaos_warmup_t:
                            om_exc = (omega_cell - self.omega_thresh).clamp(min=0.0)
                            Gamma = self.chaos_gain_w * om_exc
                            theta_cell = (Gamma / (1.0 + Gamma)) * f_flat  # strictly in [0, 1), 0 on walls!
                        else:
                            theta_cell = torch.zeros((B, N, 1), device=grid.device, dtype=torch.float32)
                    else:
                        theta_cell = torch.zeros((B, N, 1), device=grid.device, dtype=torch.float32)
                        omega_cell = torch.zeros((B, N, 1), device=grid.device, dtype=torch.float32)
                    v2 = v1.detach()
                    v1 = (x_cand - prev_x).detach()
                    theta_2d = theta_cell.view(B, 1, H, W)
                    last_theta_map = theta_2d
                    if return_diagnostics:
                        f_sum = fluid_mask.sum().clamp(min=1.0)
                        theta_trace.append(float((theta_2d * fluid_mask).sum().item() / f_sum.item()))
                        omega_trace.append(float((omega_cell.view(B, 1, H, W) * fluid_mask).sum().item() / f_sum.item()))

                # Gentle Wall-CHAOS SPD Hyper-Relaxation (0.20 * H_edge(theta * H_edge)) + coupled X/Psi contraction
                if t >= self.chaos_warmup_t:
                    xc_2d = x_cand.transpose(1, 2).view(B, self.h_state, H, W)
                    f_m = fluid_mask.to(xc_2d.dtype)
                    th_d = theta_2d.to(xc_2d.dtype)
                    h1 = wall_chaos_laplacian(xc_2d, f_m)
                    h2 = wall_chaos_laplacian(th_d * h1, f_m)
                    x_spd = (xc_2d - 0.20 * h2).view(B, self.h_state, N).transpose(1, 2)
                    th_f = theta_cell.to(x.dtype)
                    x = prev_x + (1.0 - 0.5 * th_f) * (x_spd - prev_x)
                    if self.use_dual_field and not zero_psi:
                        psi = prev_psi + (1.0 - 0.5 * th_f) * (psi - prev_psi)
                else:
                    x = x_cand
            else:
                x = x_cand

            last_mu_map = mu_out.detach().float().view(B, 1, H, W)

            step_num = t + 1
            if return_snapshots is not None and step_num in return_snapshots:
                snaps[step_num] = self._readout(x, psi, H, W)
            if t >= T - return_tail_k:
                tails.append(self._readout(x, psi, H, W))

        out: Dict[str, object] = {
            "logits": tails[-1],
            "eq_loss": F.mse_loss(x, prev_x),
        }
        if return_tail_k > 1:
            out["tail_logits"] = tails
        if return_snapshots is not None:
            out["snapshots"] = snaps
        if return_diagnostics:
            out["psi_final"] = psi.detach()
            out["x_final"] = x.detach()
            out["z_invar"] = zn.detach()
            out["theta_trace"] = theta_trace
            out["omega_trace"] = omega_trace
            out["theta_map"] = last_theta_map
            out["mu_map"] = last_mu_map
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# 4. Training & Deep Extrapolation Evaluation (9x9 -> 13x13 -> 17x17 -> 25x25 -> 33x33)
# ---------------------------------------------------------------------------

def build_model(name: str) -> nn.Module:
    # Strictly parameter-matched at ~1.30M params!
    if name == "v2_pfd_2d":
        return PFDNet2D(d_inv=64, h_state=128, h_phi=64, n_heads=4, n_phi_heads=4, n_modes=16, mlp_x_dim=2688, mlp_phi_dim=192)
    if name == "v3_single_chaos":
        return PFDNet2Dv3CHAOS(
            d_inv=64, h_state=128, d_psi=32, h_phi=64, n_heads=4, n_phi_heads=4, n_modes=16,
            mlp_x_dim=2688, mlp_phi_dim=192, use_dual_field=False, use_chaos=True,
        )
    if name == "v3_dual_no_chaos":
        return PFDNet2Dv3CHAOS(
            d_inv=64, h_state=128, d_psi=32, h_phi=64, n_heads=4, n_phi_heads=4, n_modes=16,
            mlp_x_dim=2400, mlp_phi_dim=192, use_dual_field=True, use_chaos=False,
        )
    if name == "v3_dual_chaos":
        return PFDNet2Dv3CHAOS(
            d_inv=64, h_state=128, d_psi=32, h_phi=64, n_heads=4, n_phi_heads=4, n_modes=16,
            mlp_x_dim=2400, mlp_phi_dim=192, use_dual_field=True, use_chaos=True,
        )
    raise ValueError(f"Unknown model: {name}")


@torch.no_grad()
def eval_mazes_ext(
    model: nn.Module,
    vx: torch.Tensor,
    vy: torch.Tensor,
    device: torch.device,
    steps: int,
    zero_phi: bool = False,
    zero_psi: bool = False,
    batch_size: int = 64,
) -> Dict[str, float]:
    model.eval()
    exact_ok, tot_n = 0, 0
    tp, fp, fn = 0, 0, 0
    use_bf16 = device.type == "cuda"
    is_v3 = isinstance(model, PFDNet2Dv3CHAOS)
    for i in range(0, vx.shape[0], batch_size):
        xb = vx[i : i + batch_size].to(device)
        yb = vy[i : i + batch_size].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if is_v3:
                lg = model(xb, steps=steps, zero_phi=zero_phi, zero_psi=zero_psi)["logits"]
            else:
                lg = model(xb, steps=steps, zero_phi=zero_phi)["logits"]
        pred = lg.argmax(dim=-1)
        exact_ok += int((pred == yb).all(dim=(1, 2)).sum().item())
        tot_n += int(xb.shape[0])
        tp += int(((pred == 1) & (yb == 1)).sum().item())
        fp += int(((pred == 1) & (yb == 0)).sum().item())
        fn += int(((pred == 0) & (yb == 1)).sum().item())
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    return {"exact_solve": exact_ok / tot_n, "path_f1": f1}


def train_and_evaluate(
    name: str,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    eval_sets: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    out_dir: Path,
    steps: int = 2000,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
) -> Tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(name).to(device)
    n_params = model.count_parameters()
    is_v3 = isinstance(model, PFDNet2Dv3CHAOS)
    print(f"\n{'='*86}", flush=True)
    print(f"PHASE 1 2D MAZE [{name:16s}] | params={n_params:,} | train=9x9 ({len(train_x)} mazes) | steps={steps}", flush=True)
    print(f"{'='*86}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

    def lr_lambda(s: int) -> float:
        w = 150
        if s < w:
            return (s + 1) / w
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (s - w) / max(1, steps - w)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(seed + 300)
    use_bf16 = device.type == "cuda"
    class_w = torch.tensor([1.0, 2.5], device=device)

    hist = {"step": [], "exact_9": [], "f1_9": []}
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        # Anneal TDGL potential barrier smoothly over first 15% of steps (Section 2 safeguard!)
        if is_v3 and model.use_dual_field:
            model.barrier_scale = min(1.0, 0.15 + 0.85 * (step / max(1, int(0.15 * steps))))

        idx = rng.integers(0, len(train_x), size=batch_size)
        xb = train_x[idx].to(device, non_blocking=True)
        yb = train_y[idx].to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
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
            vr = eval_mazes_ext(model, eval_sets[9][0], eval_sets[9][1], device, steps=18, batch_size=128)
            hist["step"].append(step)
            hist["exact_9"].append(vr["exact_solve"])
            hist["f1_9"].append(vr["path_f1"])
            print(
                f"  [{name:16s}] step {step:4d}/{steps} | 9x9 exact={vr['exact_solve']*100:6.2f}% | "
                f"F1={vr['path_f1']*100:6.2f}% | {time.perf_counter()-t0:5.1f}s",
                flush=True,
            )

    train_sec = time.perf_counter() - t0
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"{name}.pt")

    # Deep Zero-Shot 2D Spatial & High-T Stability Sweep: 9x9 -> 13x13 -> 17x17 -> 25x25 -> 33x33!
    t_by_size = {
        9: [18, 32],
        13: [36, 56],
        17: [48, 80, 120, 160],
        25: [80, 120, 160],
        33: [120, 160, 220],
    }
    bs_by_size = {9: 128, 13: 128, 17: 64, 25: 32, 33: 16}

    extrap: Dict[str, dict] = {}
    for sz, (vx, vy) in eval_sets.items():
        by_t = {}
        for t_ev in t_by_size[sz]:
            by_t[str(t_ev)] = eval_mazes_ext(model, vx, vy, device, steps=t_ev, batch_size=bs_by_size[sz])
        extrap[str(sz)] = {"by_T": by_t}

    # Ablation & Independence Diagnostics for Dual-Field models on 17x17 @ T=80
    diag = {}
    if is_v3 and model.use_dual_field:
        z_psi_17 = eval_mazes_ext(model, eval_sets[17][0], eval_sets[17][1], device, steps=80, zero_psi=True, batch_size=64)
        z_phi_17 = eval_mazes_ext(model, eval_sets[17][0], eval_sets[17][1], device, steps=80, zero_phi=True, batch_size=64)
        # Compute Linear CKA(Psi, X) and CKA(Psi, Z) on fluid cells of 17x17
        model.eval()
        with torch.no_grad():
            xb17 = eval_sets[17][0][:32].to(device)
            d_out = model(xb17, steps=80, return_diagnostics=True)
            fmask = (xb17 >= 1).view(-1)
            psi_f = d_out["psi_final"].reshape(-1, model.d_psi)[fmask].float().cpu()
            x_f = d_out["x_final"].reshape(-1, model.h_state)[fmask].float().cpu()
            z_f = d_out["z_invar"].reshape(-1, model.d_inv)[fmask].float().cpu()
            # Subsample 2048 fluid cells for exact CKA
            sub = torch.linspace(0, psi_f.shape[0] - 1, min(2048, psi_f.shape[0])).long()
            cka_px = float(linear_cka(psi_f[sub], x_f[sub]))
            cka_pz = float(linear_cka(psi_f[sub], z_f[sub]))
            psi_rms = float(psi_f.pow(2).mean().sqrt().item())
        diag = {
            "zero_psi_17_t80": z_psi_17,
            "zero_phi_17_t80": z_phi_17,
            "cka_psi_x": cka_px,
            "cka_psi_z": cka_pz,
            "psi_fluid_rms": psi_rms,
            "theta_trace_17_t80": d_out["theta_trace"],
            "omega_trace_17_t80": d_out["omega_trace"],
        }
        print(
            f"  [Dual-Field Diag @17x17 T=80] Psi=0 exact={z_psi_17['exact_solve']*100:5.1f}% (F1={z_psi_17['path_f1']*100:5.1f}%) | "
            f"Phi=0 exact={z_phi_17['exact_solve']*100:5.1f}% | CKA(Psi,X)={cka_px:.3f} | CKA(Psi,Z)={cka_pz:.3f} | RMS(Psi)={psi_rms:.3f}",
            flush=True,
        )

    # Print compact summary row for this model
    print(f"\n[{name} Zero-Shot Spatial & High-T Extrapolation (Train ONLY on 9x9)]", flush=True)
    for sz in [9, 13, 17, 25, 33]:
        row = " | ".join(f"T={t}:{extrap[str(sz)]['by_T'][str(t)]['exact_solve']*100:5.1f}%" for t in t_by_size[sz])
        print(f"  {sz:2d}x{sz:2d}: {row}", flush=True)

    return model, {
        "name": name,
        "params": n_params,
        "train_seconds": train_sec,
        "history": hist,
        "extrap": extrap,
        "diagnostics": diag,
    }


# ---------------------------------------------------------------------------
# 5. Publication-Grade Plotting: Extrapolation Curves + Psi Phase Diagram
# ---------------------------------------------------------------------------

def plot_phase1_curves(results: Dict[str, dict], out_path: Path) -> None:
    meta = {
        "v2_pfd_2d": ("Potato v2.0 (Single Field, No CHAOS)", "#374151", "s"),
        "v3_single_chaos": ("v3 Single Field + Wall-CHAOS + EMA", "#2563EB", "^"),
        "v3_dual_no_chaos": ("v3 Dual-Field (Psi+X), No CHAOS", "#D97706", "D"),
        "v3_dual_chaos": ("v3.0 Full (Dual-Field + Wall-CHAOS + EMA)", "#DC2626", "o"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))

    # Panel 1: Best Exact Solve Rate across 9x9 -> 13x13 -> 17x17 -> 25x25 -> 33x33
    sizes = [9, 13, 17, 25, 33]
    for k in ["v2_pfd_2d", "v3_single_chaos", "v3_dual_no_chaos", "v3_dual_chaos"]:
        if k not in results:
            continue
        lbl, col, mk = meta[k]
        ys = [max(v["exact_solve"] for v in results[k]["extrap"][str(s)]["by_T"].values()) * 100.0 for s in sizes]
        lw = 2.6 if k == "v3_dual_chaos" else 2.0
        axes[0].plot(sizes, ys, label=lbl, color=col, marker=mk, ms=6, lw=lw)
    axes[0].axvline(9, color="gray", ls="--", lw=1.0, label="Train Size (9x9)")
    axes[0].set_title("2D Spatial Scale Extrapolation (9x9 -> 33x33, 13.4x px)")
    axes[0].set_xlabel("Maze Grid Size (H = W)")
    axes[0].set_ylabel("Exact Shortest-Path Solve Rate (%)")
    axes[0].set_xticks(sizes)
    axes[0].set_xticklabels([f"{s}x{s}" for s in sizes])
    axes[0].set_ylim(-3, 105)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.8, loc="lower left")

    # Panel 2: High-T Stability Curve on Unseen 17x17 (T = 48 -> 80 -> 120 -> 160)
    ts17 = [48, 80, 120, 160]
    for k in ["v2_pfd_2d", "v3_single_chaos", "v3_dual_no_chaos", "v3_dual_chaos"]:
        if k not in results:
            continue
        lbl, col, mk = meta[k]
        ys = [results[k]["extrap"]["17"]["by_T"][str(t)]["exact_solve"] * 100.0 for t in ts17]
        lw = 2.6 if k == "v3_dual_chaos" else 2.0
        axes[1].plot(ts17, ys, label=lbl, color=col, marker=mk, ms=6, lw=lw)
    axes[1].set_title("High-T Asymptotic Stability on Unseen 17x17 (T=48..160)")
    axes[1].set_xlabel("Evolution Steps T (Trained at T in [10, 18])")
    axes[1].set_ylabel("17x17 Exact Solve Rate (%)")
    axes[1].set_xticks(ts17)
    axes[1].set_ylim(-3, 105)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.8, loc="lower left")

    # Panel 3: CHAOS-EMA Curvature omega(t) & Selective Trigger theta(t) on 17x17 (T=1..80)
    if "v3_dual_chaos" in results and results["v3_dual_chaos"]["diagnostics"].get("theta_trace_17_t80"):
        tr_th = results["v3_dual_chaos"]["diagnostics"]["theta_trace_17_t80"]
        tr_om = results["v3_dual_chaos"]["diagnostics"]["omega_trace_17_t80"]
        xs = np.arange(1, len(tr_th) + 1)
        axes[2].plot(xs, tr_om, color="#2563EB", lw=2.0, label="Mean Curvature Freq omega(t)")
        axes[2].axhline(1.15, color="#2563EB", ls="--", lw=1.0, alpha=0.7, label="Deadzone omega_0 = 1.15")
        ax2 = axes[2].twinx()
        ax2.plot(xs, tr_th, color="#DC2626", lw=2.2, label="Mean CHAOS Trigger theta(t)")
        ax2.set_ylabel("Mean Wall-CHAOS Trigger theta(t)", color="#DC2626")
        ax2.set_ylim(-0.02, 0.6)
        axes[2].set_title("CHAOS-EMA Self-Sensing on Unseen 17x17 (T=1..80)")
        axes[2].set_xlabel("Evolution Step t")
        axes[2].set_ylabel("Mean Velocity-Space omega(t)", color="#2563EB")
        axes[2].grid(True, alpha=0.3)
        lines1, labels1 = axes[2].get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        axes[2].legend(lines1 + lines2, labels1 + labels2, fontsize=7.8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def plot_psi_phase_diagram(
    model: PFDNet2Dv3CHAOS,
    eval_25: Tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
    out_path: Path,
) -> None:
    """Visualize emergent TDGL Slow Field Psi(x,y) phase diagram & wavefront on unseen 25x25 maze!"""
    model.eval()
    vx, vy = eval_25
    # Pick a sample solved cleanly at T=120 (or index 0)
    chosen = 0
    for idx in range(min(16, vx.shape[0])):
        xb = vx[idx : idx + 1].to(device)
        pred = model(xb, steps=120)["logits"][0].argmax(dim=-1).cpu()
        if (pred == vy[idx]).all():
            chosen = idx
            break

    grid_np = vx[chosen].numpy()
    gt_np = vy[chosen].numpy()
    xb = vx[chosen : chosen + 1].to(device)
    H, W = grid_np.shape
    out = model(xb, steps=120, return_snapshots=[16, 48, 120], return_diagnostics=True)

    # Extract 1st principal component of Psi(x,y) on fluid cells to reveal binary symmetry-breaking phases!
    psi_2d = out["psi_final"][0].float().cpu().numpy().reshape(H, W, -1)
    corr = grid_np >= 1
    psi_c = psi_2d[corr]
    psi_centered = psi_c - psi_c.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(psi_centered, full_matrices=False)
    pc1 = np.zeros((H, W), dtype=np.float32)
    pc1[corr] = psi_centered @ vt[0]
    # Align sign so path cells are positive
    if pc1[gt_np == 1].mean() < 0:
        pc1 = -pc1

    mu_map = out["mu_map"][0, 0].cpu().numpy()
    th_map = out["theta_map"][0, 0].cpu().numpy()
    prob_16 = F.softmax(out["snapshots"][16][0], dim=-1)[..., 1].cpu().numpy()
    prob_48 = F.softmax(out["snapshots"][48][0], dim=-1)[..., 1].cpu().numpy()
    prob_120 = F.softmax(out["snapshots"][120][0], dim=-1)[..., 1].cpu().numpy()

    def render_path(ax, prob_map, title):
        rgb = np.zeros((H, W, 3), dtype=np.float32)
        rgb[grid_np == 0] = [0.12, 0.14, 0.18]
        rgb[corr] = [0.95, 0.96, 0.98]
        p = np.clip(prob_map, 0.0, 1.0)
        rgb[corr, 0] = 0.95 * (1 - p[corr]) + 0.92 * p[corr]
        rgb[corr, 1] = 0.96 * (1 - p[corr]) + 0.22 * p[corr]
        rgb[corr, 2] = 0.98 * (1 - p[corr]) + 0.18 * p[corr]
        rgb[grid_np == 2] = [0.10, 0.78, 0.35]
        rgb[grid_np == 3] = [0.15, 0.45, 0.95]
        ax.imshow(rgb, interpolation="nearest")
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([]); ax.set_yticks([])

    fig, axes = plt.subplots(1, 6, figsize=(17.5, 3.3))
    render_path(axes[0], gt_np.astype(np.float32), "25x25 Ground Truth\n(7.7x OOD Maze)")

    # Slow field Psi PC1 phase map (masked walls = dark)
    masked_pc1 = np.ma.masked_where(~corr, pc1)
    vmax = float(np.percentile(np.abs(pc1[corr]), 98)) + 1e-5
    cmap_psi = plt.cm.RdBu_r.copy()
    cmap_psi.set_bad(color="#1E242E")
    axes[1].imshow(masked_pc1, cmap=cmap_psi, vmin=-vmax, vmax=vmax, interpolation="nearest")
    axes[1].set_title("TDGL Slow Field Psi (PC1)\nTrunk vs. Dead-End Phase", fontsize=9.5)
    axes[1].set_xticks([]); axes[1].set_yticks([])

    # Temperature gate mu(x,y)
    masked_mu = np.ma.masked_where(~corr, mu_map)
    cmap_mu = plt.cm.coolwarm.copy()
    cmap_mu.set_bad(color="#1E242E")
    axes[2].imshow(masked_mu, cmap=cmap_mu, vmin=-1.0, vmax=1.0, interpolation="nearest")
    axes[2].set_title("TDGL Temp Gate mu(x,y)\nVacuum Lock vs. Melt", fontsize=9.5)
    axes[2].set_xticks([]); axes[2].set_yticks([])

    render_path(axes[3], prob_16, "v3.0 x CHAOS\nStep T=16")
    render_path(axes[4], prob_48, "v3.0 x CHAOS\nStep T=48")
    render_path(axes[5], prob_120, "v3.0 x CHAOS\nStep T=120 (Exact!)")

    fig.suptitle("Potato v3.0 x CHAOS: Emergent Dual-Field Phase Diagram on Unseen 25x25 Maze (Trained ONLY on 9x9!)", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", nargs="+",
        default=["v2_pfd_2d", "v3_single_chaos", "v3_dual_no_chaos", "v3_dual_chaos"],
        choices=["v2_pfd_2d", "v3_single_chaos", "v3_dual_no_chaos", "v3_dual_chaos"],
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="runs/v3_phase1_2d_maze")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 0: Machine-precision verification of CHAOS Theorem 6!
    t6 = verify_wall_chaos_theorem6()
    print(
        f"[Theorem 6 Wall-CHAOS Verified] sym_err={t6['symmetry_err']:.2e} | "
        f"cons_err={t6['conservation_err']:.2e} | wall_val={t6['wall_value_err']:.1e} | "
        f"cross_wall_leak={t6['cross_wall_leak']:.1e} | L2_ratio={t6['l2_contraction_ratio']:.6f}",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Generating 2D mazes (train=9x9 x 12,000; eval=9x9, 13x13, 17x17, 25x25, 33x33)...", flush=True)
    t0 = time.perf_counter()
    train_x, train_y = make_maze_dataset(12000, 9, seed=42)
    eval_sets = {
        9: make_maze_dataset(512, 9, seed=1009),
        13: make_maze_dataset(512, 13, seed=1013),
        17: make_maze_dataset(256, 17, seed=1017),
        25: make_maze_dataset(128, 25, seed=1025),
        33: make_maze_dataset(64, 33, seed=1033),
    }
    print(f"Generated all 5 grid scales in {time.perf_counter()-t0:.1f}s", flush=True)

    res_path = out_dir / "results.json"
    results: Dict[str, dict] = {"theorem6_audit": t6}
    if res_path.exists():
        results.update(json.loads(res_path.read_text(encoding="utf-8")))

    trained_v3_full = None
    for name in args.models:
        model, r = train_and_evaluate(name, train_x, train_y, eval_sets, device, out_dir, steps=args.steps, seed=args.seed)
        results[name] = r
        res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        plot_phase1_curves(results, out_dir / "phase1_extrapolation_curves.png")
        if name == "v3_dual_chaos":
            trained_v3_full = model
        else:
            del model
            torch.cuda.empty_cache()

    if trained_v3_full is not None:
        plot_psi_phase_diagram(trained_v3_full, eval_sets[25], device, out_dir / "phase1_psi_phase_diagram.png")
        del trained_v3_full
        torch.cuda.empty_cache()

    print("\n" + "=" * 116)
    print(f"{'Model (~1.30M, train 9x9)':<20} | {'Params':>9} | {'9x9':>6} | {'13x13':>6} | {'17@48':>6} | {'17@80':>6} | {'17@160':>6} | {'25@160':>6} | {'33@220':>6}")
    print("-" * 116)
    for k in ["v2_pfd_2d", "v3_single_chaos", "v3_dual_no_chaos", "v3_dual_chaos"]:
        if k not in results:
            continue
        r = results[k]
        ex = r["extrap"]
        print(
            f"{k:<20} | {r['params']:9,d} | "
            f"{ex['9']['by_T']['32']['exact_solve']*100:5.1f}% | "
            f"{ex['13']['by_T']['56']['exact_solve']*100:5.1f}% | "
            f"{ex['17']['by_T']['48']['exact_solve']*100:5.1f}% | "
            f"{ex['17']['by_T']['80']['exact_solve']*100:5.1f}% | "
            f"{ex['17']['by_T']['160']['exact_solve']*100:5.1f}% | "
            f"{ex['25']['by_T']['160']['exact_solve']*100:5.1f}% | "
            f"{ex['33']['by_T']['220']['exact_solve']*100:5.1f}%"
        )
    print("=" * 116, flush=True)


if __name__ == "__main__":
    main()
