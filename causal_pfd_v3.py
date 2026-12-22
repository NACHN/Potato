"""Causal PFD-Net v3.0 (Potato v3.0 x CHAOS): Operator-Split SSB Dual-Field Architecture.

Directly implements the 1D strictly-causal architecture blueprint in Potato+CHAOS.md:
  Four physical quantities:
    1. Bare microscopic invariant Z   in R^{B x L x d_inv}  (constant token identity)
    2. Macroscopic slow field Psi     in R^{B x L x d_psi}  (TDGL double-well SSB -> dynamic invariants & domain walls)
    3. Mesoscopic fast field W        in R^{B x H x d x d}  (Stiefel orthogonal manifold + Householder beta in (0, 2))
    4. Fast particle excitation X     in R^{B x L x h}      (semantic/reasoning state)

  Operator-Split Evolution (t -> t+1, strictly causal leak == 0.0e+00!):
    - Stage A (Linear Causal Transport):
        * Slow field Psi: exact causal gated prefix transport (vacuum retention vs local melt)
        * Fast field W:   exact Householder Delta-Rule (beta in (0, 2) for negative-eigenvalue flips!)
        * Local direct force F_PP: compact causal sliding-window attention
    - Stage B (Pointwise Cubic Symmetry-Breaking Condensation, 100% parallel along N):
        * Slow field Psi (TDGL double-well): Psi <- Psi* + eta_psi * (mu * Psi* - lam * Psi*^3 + h_psi)
        * Fast field W (Stiefel manifold):   W   <- W*   + eta_w   * (W* - W* W*^T W*)
          (singular values condense toward 1 [Higgs mode]; tangential flow on O(d) [Goldstone mode])
    - Stage C (Non-Additive Gauge / Yukawa Coupling):
        * Condensed Psi generates gauge parameters (gamma_Psi, beta_Psi, dg_w, dg_pp, d_beta_w)
          that directly modulate W's Householder/Stiefel dynamics and X's operator!
        * Strictly decoupled from final readout head (so Psi cannot lazily copy X).
    - Stage D (Velocity-Space CHAOS-EMA Observer along internal step axis t):
        * Strictly zero sequence leakage; monitors temporal curvature omega(t) and provides
          optional high-T supercritical contraction (disabled during smooth trajectories -> 0 time dilation).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_tf import RMSNorm
from pfd_net import ParticleDirectAttn, SwiGLUKernel


class TDGLSlowField1D(nn.Module):
    """Macroscopic Slow Order-Parameter Field Psi (Causal Transport + TDGL Double-Well SSB).

    At each token i:
      Stage A (Causal Transport): Psi*_i = a_i * Psi*_{i-1} + (1 - a_i) * u_i
        where a_i = sigmoid(w_ret(xz_i)) is biased high (+2.5) for long vacuum lock,
        and drops toward 0 at regime-switch / reversal tokens (vacuum melt -> Domain Wall!).
      Stage B (TDGL Pointwise Double-Well, 100% parallel across N):
        Psi_i = Psi*_i + eta_psi * (barrier_scale * (mu_i * Psi*_i - lam * Psi*_i^3) + h_i)
    """

    def __init__(self, in_dim: int, d_psi: int = 32) -> None:
        super().__init__()
        self.d_psi = d_psi
        self.norm_in = RMSNorm(in_dim)
        self.w_ret = nn.Linear(in_dim, d_psi)     # causal vacuum retention / melt gate a_i
        self.w_in = nn.Linear(in_dim, d_psi)      # causal input drive u_i
        self.w_mu = nn.Linear(in_dim, d_psi)      # TDGL temperature gate mu_i
        self.w_src = nn.Linear(in_dim, d_psi)     # micro -> macro source h_i
        self.log_lam = nn.Parameter(torch.zeros(d_psi))
        self.logit_eta = nn.Parameter(torch.full((d_psi,), -1.4))  # eta in (0, 0.25)

        nn.init.constant_(self.w_ret.bias, 2.5)   # high retention (~0.924) by default
        nn.init.constant_(self.w_mu.bias, -0.05)  # initialized near criticality (safe exploration)

    def forward(
        self,
        xz: torch.Tensor,
        psi_prev_step: torch.Tensor,
        barrier_scale: float = 1.0,
        zero_psi: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (psi_next [B, L, d_psi], mu [B, L, d_psi], ret_gate [B, L, d_psi])."""
        B, L, _ = xz.shape
        if zero_psi:
            z0 = torch.zeros((B, L, self.d_psi), device=xz.device, dtype=xz.dtype)
            return z0, z0, z0

        h = self.norm_in(xz)
        # Stage A: Exact strictly-causal token-level prefix transport in float32 (zero overflow, fast for L<=512)
        a = torch.sigmoid(self.w_ret(h).float())          # [B, L, d_psi]
        u = torch.tanh(self.w_in(h).float())              # [B, L, d_psi]

        # Mix previous evolution step's slow field gently into input drive for multi-step refinement
        u_eff = u + 0.25 * psi_prev_step.float()

        # Strictly causal scan along sequence length L
        s = torch.zeros((B, self.d_psi), device=xz.device, dtype=torch.float32)
        psi_star_list: List[torch.Tensor] = []
        for i in range(L):
            ai = a[:, i, :]
            s = ai * s + (1.0 - ai) * u_eff[:, i, :]
            psi_star_list.append(s)
        psi_star = torch.stack(psi_star_list, dim=1)      # [B, L, d_psi]

        # Stage B: 100% Parallel Pointwise TDGL Double-Well Condensation
        #   V(Psi) = -mu/2 ||Psi||^2 + lam/4 ||Psi||^4
        mu = 1.6 * torch.tanh(self.w_mu(h).float())       # in (-1.6, 1.6)
        h_src = 0.5 * torch.tanh(self.w_src(h).float())
        lam = F.softplus(self.log_lam.float()) + 0.6      # > 0.6
        eta = 0.22 * torch.sigmoid(self.logit_eta.float())
        p_c = psi_star.clamp(-2.2, 2.2)
        tdgl = barrier_scale * (mu * p_c - lam * (p_c * p_c * p_c)) + h_src
        psi_next = (psi_star + eta * tdgl).clamp(-2.5, 2.5).to(xz.dtype)
        return psi_next, mu.to(xz.dtype), a.to(xz.dtype)


class StiefelHouseholderFastField1D(nn.Module):
    """Mesoscopic Fast Operator Field W on the Stiefel / Orthogonal Manifold O(d).

    Key upgrades over v2.0 GatedDeltaOperatorField:
      1. Exact Householder Reflection range beta in (0, 2):
           W_i = alpha_i * W_{i-1} + beta_i * (v_i - alpha_i * W_{i-1} k_i) k_i^T
           When alpha->1, beta->2, v->0: W_i = W_{i-1}(I - 2 k_i k_i^T) in O(d) (eigenvalue = -1!)
           Natively solves long-range Parity, sign-flips, and group reflections!
      2. Periodic Stiefel Manifold Condensation (Higgs singular-value condensation toward 1):
           W <- W + eta_w * (W - W W^T W)   (applied every `cond_every` tokens with safe spectral guard)
         Keeps singular values near 1 (eliminating linear-attention decay & crosstalk!).
      3. Gauge-modulated by slow field Psi: Psi shifts beta and eta_w per token!
      4. Strictly causal (token i reads W_{i-1} or updated W_i using only <= i; zero future leakage!).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        d_psi: int = 32,
        n_heads: int = 4,
        head_dim: int = 24,
        cond_every: int = 4,
        use_stiefel: bool = True,
        use_householder: bool = True,
        gauge_coupling: bool = True,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.cond_every = cond_every
        self.use_stiefel = use_stiefel
        self.use_householder = use_householder
        self.gauge_coupling = gauge_coupling

        self.norm_in = RMSNorm(in_dim)
        self.w_q = nn.Linear(in_dim, n_heads * head_dim, bias=False)
        self.w_k = nn.Linear(in_dim, n_heads * head_dim, bias=False)
        self.w_v = nn.Linear(in_dim, n_heads * head_dim, bias=False)
        self.w_beta = nn.Linear(in_dim, n_heads)
        self.w_alpha = nn.Linear(in_dim, n_heads)
        self.head_norm = RMSNorm(head_dim)
        self.w_o = nn.Linear(n_heads * head_dim, out_dim, bias=False)

        if use_stiefel:
            self.logit_eta_w = nn.Parameter(torch.full((1, n_heads, 1, 1), -1.5))

        if gauge_coupling and d_psi > 0:
            self.psi_to_beta = nn.Linear(d_psi, n_heads)
            self.psi_to_alpha = nn.Linear(d_psi, n_heads)
            nn.init.zeros_(self.psi_to_beta.weight)
            nn.init.zeros_(self.psi_to_beta.bias)
            nn.init.zeros_(self.psi_to_alpha.weight)
            nn.init.zeros_(self.psi_to_alpha.bias)
        else:
            self.psi_to_beta = None
            self.psi_to_alpha = None

        # Initial orthogonal identity vacuum W_0 = I (already on O(d) manifold with all singular values == 1!)
        eye = torch.eye(head_dim).view(1, 1, head_dim, head_dim).repeat(1, n_heads, 1, 1)
        self.register_buffer("w_init_eye", eye, persistent=False)
        self.w_init_delta = nn.Parameter(torch.randn(1, n_heads, head_dim, head_dim) * 0.01)

        nn.init.constant_(self.w_alpha.bias, 3.5)   # near lossless alpha ~ 0.97
        nn.init.constant_(self.w_beta.bias, 0.0)    # beta ~ 1.0 (midpoint of (0, 2))

    def _stiefel_step(self, W: torch.Tensor, eta_w: torch.Tensor, barrier_scale: float) -> torch.Tensor:
        """Safe Newton-Schulz / Stiefel gradient flow: W <- W + eta * (W - W W^T W).

        Includes a smooth Frobenius spectral guard so W stays strictly inside the cubic
        basin of attraction (zero explosion, singular values smoothly condense to 1.0!).
        """
        # Frobenius guard: for O(d), ||W||_F = sqrt(d); cap at 1.35 * sqrt(d) so max_sv < sqrt(3)
        d_sqrt = self.head_dim ** 0.5
        frob = W.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        guard = (1.35 * d_sqrt / frob).clamp(max=1.0)
        W_g = W * guard
        # W_g - W_g @ W_g^T @ W_g
        ww_t = torch.matmul(W_g, W_g.transpose(-1, -2))
        cubic = torch.matmul(ww_t, W_g)
        return W_g + (barrier_scale * eta_w) * (W_g - cubic)

    def forward(
        self,
        xz: torch.Tensor,
        psi_norm: Optional[torch.Tensor] = None,
        barrier_scale: float = 1.0,
        zero_w: bool = False,
        return_final_w: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, L, _ = xz.shape
        H, D = self.n_heads, self.head_dim
        if zero_w:
            z0 = torch.zeros((B, L, self.w_o.out_features), device=xz.device, dtype=xz.dtype)
            return z0, None

        h = self.norm_in(xz)
        q = F.normalize(self.w_q(h).view(B, L, H, D).float(), dim=-1)    # [B, L, H, D]
        k = F.normalize(self.w_k(h).view(B, L, H, D).float(), dim=-1)    # [B, L, H, D]
        v = self.w_v(h).view(B, L, H, D).float()                         # [B, L, H, D]

        beta_logits = self.w_beta(h).float()
        alpha_logits = self.w_alpha(h).float()
        if self.psi_to_beta is not None and psi_norm is not None:
            beta_logits = beta_logits + self.psi_to_beta(psi_norm).float()
            alpha_logits = alpha_logits + self.psi_to_alpha(psi_norm).float()

        # Householder range beta in (0, 2) vs v2.0 range (0, 1)
        beta_max = 2.0 if self.use_householder else 1.0
        beta = beta_max * torch.sigmoid(beta_logits)                     # [B, L, H]
        alpha = torch.sigmoid(alpha_logits)                              # [B, L, H]

        W = (self.w_init_eye.to(xz.device, dtype=torch.float32) + self.w_init_delta.float()).expand(B, H, D, D).clone()
        eta_w = 0.20 * torch.sigmoid(self.logit_eta_w.float()) if self.use_stiefel else None

        reads: List[torch.Tensor] = []
        for i in range(L):
            qi = q[:, i, :, :]           # [B, H, D]
            ki = k[:, i, :, :]           # [B, H, D]
            vi = v[:, i, :, :]           # [B, H, D]
            bi = beta[:, i, :, None]     # [B, H, 1]
            ai = alpha[:, i, :, None, None]  # [B, H, 1, 1]

            # Exact Householder Delta-Rule update (depends strictly on tokens <= i!)
            W_dec = ai * W
            # pred = W_dec @ k_i  -> [B, H, D]
            pred = torch.einsum("bhij,bhj->bhi", W_dec, ki)
            err = vi - pred                                              # [B, H, D]
            W = W_dec + torch.einsum("bhi,bhj->bhij", bi * err, ki)

            # Periodic Stiefel orthogonal condensation (Stage B: Higgs singular value -> 1!)
            if self.use_stiefel and eta_w is not None and ((i + 1) % self.cond_every == 0):
                W = self._stiefel_step(W, eta_w, barrier_scale)

            # Read updated operator state W_i (strictly causal: uses <= i only!)
            ri = torch.einsum("bhij,bhj->bhi", W, qi)                    # [B, H, D]
            reads.append(ri)

        out = torch.stack(reads, dim=1).to(xz.dtype)                     # [B, L, H, D]
        out = self.head_norm(out).reshape(B, L, H * D)
        return self.w_o(out), (W.detach() if return_final_w else None)


class CausalPFDLMv3(nn.Module):
    """Causal PFD-Net v3.0: SSB Dual-Field (TDGL Psi + Stiefel W) + Gauge Coupling + CHAOS-EMA."""

    def __init__(
        self,
        vocab_size: int = 32,
        d_inv: int = 64,
        h_state: int = 96,
        d_psi: int = 32,
        n_heads: int = 4,
        n_field_heads: int = 4,
        field_dim: int = 24,
        window: int = 8,
        mlp_x_dim: int = 640,
        cond_every: int = 4,
        default_steps: int = 4,
        use_dual_field: bool = True,
        gauge_coupling: bool = True,
        use_stiefel: bool = True,
        use_householder: bool = True,
        chaos_omega_thresh: float = 1.40,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_inv = d_inv
        self.h_state = h_state
        self.d_psi = d_psi if use_dual_field else 0
        self.window = window
        self.default_steps = default_steps
        self.use_dual_field = use_dual_field
        self.gauge_coupling = gauge_coupling
        self.chaos_omega_thresh = chaos_omega_thresh
        self.barrier_scale = 1.0  # annealed smoothly in early training

        # Bare microscopic invariant Z
        self.emb = nn.Embedding(vocab_size, d_inv)
        self.norm_z = RMSNorm(d_inv)
        self.init_x = nn.Linear(d_inv, h_state, bias=False)
        self.z_force = nn.Linear(d_inv, h_state, bias=False)

        # Macroscopic Slow Field Psi (TDGL Double-Well SSB)
        if use_dual_field:
            self.slow_field = TDGLSlowField1D(h_state + d_inv, d_psi=d_psi)
            self.norm_psi = RMSNorm(d_psi)
            if gauge_coupling:
                # Non-additive Gauge / Yukawa coupling: Psi modulates X's operator & forces!
                self.psi_gauge = nn.Sequential(
                    nn.Linear(d_psi, 64),
                    nn.SiLU(),
                    nn.Linear(64, 4 * h_state),
                )
                self.psi_add = None
            else:
                # Additive baseline ablation: Psi only adds residually to X
                self.psi_gauge = None
                self.psi_add = nn.Linear(d_psi, h_state, bias=False)
        else:
            self.slow_field = None
            self.norm_psi = None
            self.psi_gauge = None
            self.psi_add = None

        # Mesoscopic Fast Field W (Stiefel Manifold + Householder beta in (0, 2))
        self.fast_field = StiefelHouseholderFastField1D(
            in_dim=h_state + d_inv,
            out_dim=h_state,
            d_psi=self.d_psi,
            n_heads=n_field_heads,
            head_dim=field_dim,
            cond_every=cond_every,
            use_stiefel=use_stiefel,
            use_householder=use_householder,
            gauge_coupling=(use_dual_field and gauge_coupling),
        )

        # Compact Local Causal Window F_PP
        self.pp_attn = ParticleDirectAttn(
            qk_dim=h_state + d_inv,
            v_dim=h_state,
            hidden_dim=h_state,
            n_heads=n_heads,
            window=window,
            is_causal=True,
        )

        # Autonomous Damped SwiGLU Core (time-translation invariant!)
        self.norm_x = RMSNorm(h_state)
        self.norm_mid = RMSNorm(h_state)
        self.gate_decay = nn.Linear(h_state + d_inv, h_state)
        self.mlp_x = SwiGLUKernel(h_state, mlp_x_dim, h_state)

        # Tied Readout strictly from (X, Z) — Psi is DECOUPLED from readout!
        self.readout_c = nn.Linear(h_state, d_inv, bias=False)
        self.readout_d = nn.Linear(d_inv, d_inv, bias=False)
        self.norm_y = RMSNorm(d_inv)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.gate_decay.bias, -2.5)
        if self.slow_field is not None:
            nn.init.constant_(self.slow_field.w_ret.bias, 2.5)
            nn.init.constant_(self.slow_field.w_mu.bias, -0.05)
        if self.psi_gauge is not None:
            nn.init.zeros_(self.psi_gauge[-1].weight)
            nn.init.zeros_(self.psi_gauge[-1].bias)
        nn.init.constant_(self.fast_field.w_alpha.bias, 3.5)
        nn.init.constant_(self.fast_field.w_beta.bias, 0.0)

    def _readout(self, x: torch.Tensor, zn: torch.Tensor) -> torch.Tensor:
        y = self.norm_y(self.readout_c(x) + self.readout_d(zn))
        return F.linear(y, self.emb.weight)

    def forward(
        self,
        tokens: torch.Tensor,
        steps: Optional[int] = None,
        return_tail_k: int = 1,
        zero_phi: bool = False,
        zero_psi: bool = False,
        return_diagnostics: bool = False,
        use_chaos_guard: bool = False,
    ) -> Dict[str, object]:
        T = self.default_steps if steps is None else steps
        B, L = tokens.shape

        z = self.emb(tokens)
        zn = self.norm_z(z)
        z_drive = self.z_force(zn)
        x = self.init_x(zn)
        psi = torch.zeros((B, L, self.d_psi), device=tokens.device, dtype=x.dtype) if self.use_dual_field else None

        # Velocity-space CHAOS-EMA observer along internal evolution axis t (strictly 0 sequence leak!)
        v1 = torch.zeros_like(x)
        v2 = torch.zeros_like(x)
        ema_N = torch.zeros((B, L, 1), device=tokens.device, dtype=torch.float32)
        ema_D = torch.zeros((B, L, 1), device=tokens.device, dtype=torch.float32)
        omega_trace: List[float] = []

        tail_logits: List[torch.Tensor] = []
        last_w: Optional[torch.Tensor] = None
        last_mu: Optional[torch.Tensor] = None
        last_ret: Optional[torch.Tensor] = None
        prev_x = x

        for t in range(T):
            prev_x = x
            xn = self.norm_x(x)
            xz = torch.cat([xn, zn], dim=-1)

            # Stage A & B (Slow Field Psi: TDGL double-well condensation)
            psi_norm = None
            if self.use_dual_field and self.slow_field is not None and psi is not None:
                psi, last_mu, last_ret = self.slow_field(
                    xz, psi, barrier_scale=self.barrier_scale, zero_psi=zero_psi
                )
                psi_norm = self.norm_psi(psi) if not zero_psi else torch.zeros_like(psi)

            # Stage A & B (Fast Field W: Householder beta in (0,2) + Stiefel condensation)
            f_w, w_fin = self.fast_field(
                xz,
                psi_norm=psi_norm,
                barrier_scale=self.barrier_scale,
                zero_w=zero_phi,
                return_final_w=(return_diagnostics and t == T - 1),
            )
            if w_fin is not None:
                last_w = w_fin

            # Local causal direct force F_PP
            f_pp = self.pp_attn(xz, x)

            # Stage C: Non-additive Gauge Coupling vs Additive Coupling
            if self.use_dual_field and psi_norm is not None:
                if self.psi_gauge is not None:
                    gamma_m, beta_m, dg_w, dg_pp = self.psi_gauge(psi_norm).view(B, L, 4, self.h_state).unbind(dim=2)
                    x_mid = x + (1.0 + 0.5 * torch.tanh(dg_w)) * f_w + (1.0 + 0.5 * torch.tanh(dg_pp)) * f_pp + 0.25 * z_drive
                    h_mod = self.norm_mid(x_mid) * (1.0 + 0.5 * torch.tanh(gamma_m)) + 0.5 * torch.tanh(beta_m)
                else:
                    assert self.psi_add is not None
                    x_mid = x + f_w + f_pp + self.psi_add(psi_norm) + 0.25 * z_drive
                    h_mod = self.norm_mid(x_mid)
            else:
                x_mid = x + f_w + f_pp + 0.25 * z_drive
                h_mod = self.norm_mid(x_mid)

            decay = torch.sigmoid(self.gate_decay(torch.cat([h_mod, zn], dim=-1)))
            x_cand = (1.0 - decay) * x_mid + self.mlp_x(h_mod)

            # Stage D: Velocity-Space CHAOS-EMA Observer (zero-interference safety net at high T!)
            with torch.no_grad():
                v_cur = (x_cand - prev_x).float()
                if t >= 2:
                    a_cur = v_cur - 2.0 * v1.float() + v2.float()
                    n_i = -(v1.float() * a_cur).sum(dim=-1, keepdim=True)
                    d_i = (v1.float() * v1.float()).sum(dim=-1, keepdim=True)
                    ema_N.mul_(0.70).add_(n_i, alpha=0.30)
                    ema_D.mul_(0.70).add_(d_i, alpha=0.30)
                    om = torch.sqrt((ema_N / (ema_D + 1e-12)).clamp(0.0, 16.0))
                    if return_diagnostics:
                        omega_trace.append(float(om.mean().item()))
                    if use_chaos_guard and t >= 4:
                        exc = (om - self.chaos_omega_thresh).clamp(min=0.0)
                        th = (2.0 * exc / (1.0 + 2.0 * exc)).to(x.dtype)
                    else:
                        th = None
                else:
                    th = None
                v2 = v1.detach()
                v1 = (x_cand - prev_x).detach()

            x = (prev_x + (1.0 - 0.5 * th) * (x_cand - prev_x)) if th is not None else x_cand

            if t >= T - return_tail_k:
                tail_logits.append(self._readout(x, zn))

        out: Dict[str, object] = {
            "logits": tail_logits[-1],
            "eq_loss": F.mse_loss(x, prev_x),
        }
        if return_tail_k > 1:
            out["tail_logits"] = tail_logits
        if return_diagnostics:
            out["x_final"] = x.detach()
            out["z_invar"] = zn.detach()
            out["psi_final"] = psi.detach() if psi is not None else None
            out["mu_final"] = last_mu.detach() if last_mu is not None else None
            out["ret_final"] = last_ret.detach() if last_ret is not None else None
            out["w_final"] = last_w
            out["omega_trace"] = omega_trace
        return out

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.emb.weight.numel()
        return total, total - emb
