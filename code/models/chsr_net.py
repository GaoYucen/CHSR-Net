"""
CHSR-Net: Causal Hierarchical Seasonal-Spatial Residual Network
Unifies Route A (Causal Adaptive Harmonic Prior + Horizon-Aware Gate + IQR Scaling)
and Route B (Correlation-Gated Spatial Common-Mode + Complementary Local Deviation)
with Split-Conformal 90% Prediction Intervals.

Designed for both:
  1. PyTorch end-to-end training (exact paper model `CHSRNetTorch` in `code/train_chsr_torch.py`)
  2. Fast closed-form causal ridge solver (`CHSRLinear`, pure NumPy, zero-dependency fallback)
"""

from __future__ import annotations
import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def harmonic_design(t_idx: np.ndarray, periods: tuple[float, ...] = (365.25, 182.625)) -> np.ndarray:
    """Construct causal Fourier harmonic basis [1, sin(2*pi*t/P_k), cos(2*pi*t/P_k), ...]."""
    cols = [np.ones_like(t_idx, dtype=np.float64)]
    for p in periods:
        w = 2.0 * np.pi * t_idx / float(p)
        cols.append(np.sin(w))
        cols.append(np.cos(w))
    return np.stack(cols, axis=-1)


def causal_adaptive_harmonic(
    xz: np.ndarray,
    obs_arr: np.ndarray,
    periods: tuple[float, ...] = (365.25, 182.625),
    lam_s: float = 2.0,
    decay: float = 0.9985,
    min_t: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal O(T * P^2) recursive exponentially-weighted ridge harmonic estimator.
    Eliminates moving-average phase distortion, Nyquist aliasing, and EMD mode mixing.

    Args:
        xz: (T, C) robustly normalized time series (causal forward-filled).
        obs_arr: (T, C) boolean mask of real observed timestamps.
    Returns:
        Phi: (T, P) harmonic basis matrix.
        betas: (T, C, P) causal harmonic coefficients estimated using ONLY t' <= t.
    """
    T, C = xz.shape
    Phi = harmonic_design(np.arange(T), periods)
    P = Phi.shape[1]
    reg = lam_s * np.eye(P, dtype=np.float64)
    reg[0, 0] = 1e-6
    betas = np.zeros((T, C, P), dtype=np.float64)

    for c in range(C):
        A = np.zeros((P, P), dtype=np.float64)
        b = np.zeros(P, dtype=np.float64)
        for t in range(T):
            A *= decay
            b *= decay
            if obs_arr[t, c]:
                phi = Phi[t]
                A += np.outer(phi, phi)
                b += phi * xz[t, c]
            if t >= min_t:
                betas[t, c] = np.linalg.solve(A + reg, b)
    return Phi, betas


def fit_causal_oos_horizon_gate(
    xz: np.ndarray,
    obs_arr: np.ndarray,
    Phi: np.ndarray,
    betas: np.ndarray,
    tr_origins: np.ndarray,
    H: int,
    shrink_prior: float = 10.0,
) -> np.ndarray:
    """
    Causal Out-of-Sample Horizon-Aware Skill Gate alpha[h, c] in [0, 1].
    Minimizes causal out-of-sample squared error of:
        prior_{t+h, c} = (1 - alpha[h, c]) * x_{t, c} + alpha[h, c] * s_{t+h, c}
    Automatically distinguishes true repeating seasonality (Hongfu, Jena, Melbourne, ETTh-OT)
    from non-stationary structural step-shifts (KW51 retrofitting) or non-seasonal load drift.
    """
    C = xz.shape[1]
    num = np.zeros((H, C), dtype=np.float64)
    den = np.zeros((H, C), dtype=np.float64)
    for t in tr_origins:
        B = betas[t]
        s_fut = Phi[t + 1 : t + H + 1] @ B.T
        x_t = xz[t, None, :]
        y_fut = xz[t + 1 : t + H + 1]
        m_fut = obs_arr[t + 1 : t + H + 1]
        diff_s = s_fut - x_t
        diff_y = y_fut - x_t
        num += np.where(m_fut, diff_s * diff_y, 0.0)
        den += np.where(m_fut, diff_s * diff_s, 0.0)
    return np.clip(num / (den + shrink_prior), 0.0, 1.0)


def fit_causal_spatial_weights(
    xz: np.ndarray,
    obs_arr: np.ndarray,
    train_end: int,
    diff_lag: int = 7,
    min_corr: float = 0.35,
    tau: float = 2.0,
) -> np.ndarray:
    """
    Causal correlation-gated spatial pooling matrix W_sp (C x C) fitted strictly on train[:train_end].
    Uses `diff_lag`-day increments to capture true co-movement rather than spurious level correlation.
    """
    C = xz.shape[1]
    if C == 1:
        return np.ones((1, 1), dtype=np.float64)
    diffs = xz[diff_lag:train_end] - xz[: train_end - diff_lag]
    valid = obs_arr[diff_lag:train_end].all(axis=1) & obs_arr[: train_end - diff_lag].all(axis=1)
    diffs_v = diffs[valid] if valid.sum() >= 20 else diffs
    d_center = diffs_v - diffs_v.mean(axis=0, keepdims=True)
    std = np.sqrt((d_center ** 2).mean(axis=0, keepdims=True)) + 1e-8
    corr = (d_center.T @ d_center) / (len(diffs_v) * (std.T @ std))
    corr = np.clip(corr, 0.0, 1.0)
    mask_strong = (corr >= min_corr) | np.eye(C, dtype=bool)
    W = np.where(mask_strong, corr ** tau, 0.0)
    W = W / (W.sum(axis=1, keepdims=True) + 1e-8)
    return W


def compute_robust_iqr_stats(x_arr: np.ndarray, obs_arr: np.ndarray, train_end: int) -> tuple[np.ndarray, np.ndarray]:
    """Causal median and IQR per channel fitted strictly on train[:train_end] (addresses R5 scale drift)."""
    C = x_arr.shape[1]
    med = np.zeros(C, dtype=np.float64)
    iqr = np.ones(C, dtype=np.float64)
    for c in range(C):
        vals = x_arr[:train_end, c][obs_arr[:train_end, c]]
        med[c] = np.median(vals)
        q75, q25 = np.percentile(vals, [75, 25])
        iqr[c] = max(float(q75 - q25), 1e-6)
    return med, iqr


def split_conformal_intervals(
    val_preds: np.ndarray,
    val_true: np.ndarray,
    val_mask: np.ndarray,
    alpha: float = 0.10,
) -> np.ndarray:
    """
    Horizon-wise Split-Conformal Prediction Interval half-widths q_{1-alpha}(h).
    Guarantees finite-sample marginal coverage >= 1 - alpha under exchangeability.
    """
    H = val_preds.shape[1]
    res = np.abs(val_preds - val_true)
    q = np.zeros(H, dtype=np.float64)
    for h in range(H):
        r_h = res[:, h, :][val_mask[:, h, :]]
        n = len(r_h)
        level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / max(n, 1))
        q[h] = np.quantile(r_h, level) if n > 0 else 0.0
    return q


class CHSRLinear:
    """
    Fast closed-form Causal Hierarchical Seasonal-Spatial Residual model (pure NumPy).
    Serves both as a lightweight, ultra-fast deployment model and as an interpretable linear counterpart
    to the deep CHSR-Net.
    """

    def __init__(
        self,
        H: int = 30,
        L: int = 149,
        periods: tuple[float, ...] = (365.25, 182.625),
        lam_s: float = 2.0,
        decay: float = 0.9985,
        lam_c: float = 30.0,
        lam_l: float = 60.0,
        use_oos_gate: bool = True,
    ):
        self.H = H
        self.L = L
        self.periods = periods
        self.lam_s = lam_s
        self.decay = decay
        self.lam_c = lam_c
        self.lam_l = lam_l
        self.use_oos_gate = use_oos_gate

    def _features(self, r_h: np.ndarray) -> np.ndarray:
        r0 = r_h[-1]
        feats = [r0]
        for win in (3, 7, 14, 30, 60, 90):
            w = min(win, r_h.shape[0])
            feats.append(r_h[-w:].mean(axis=0))
        for lag in (1, 7, 14, 30):
            if lag < r_h.shape[0]:
                feats.append(r0 - r_h[-1 - lag])
        return np.stack(feats, axis=-1)  # (C, F)

    def _fit_ridge_iqr(self, X: np.ndarray, Y: np.ndarray, M: np.ndarray, lam: float):
        med = np.median(X, axis=0)
        q75, q25 = np.percentile(X, [75, 25], axis=0)
        iqr = np.maximum(q75 - q25, 1e-6)
        Xn = (X - med) / iqr
        F = Xn.shape[1]
        W = np.zeros((F, self.H), dtype=np.float64)
        b = np.zeros(self.H, dtype=np.float64)
        for h in range(self.H):
            ok = M[:, h]
            if ok.sum() < 5:
                continue
            Xh = Xn[ok]
            yh = Y[ok, h]
            ym = yh.mean()
            W[:, h] = np.linalg.solve(Xh.T @ Xh + lam * np.eye(F), Xh.T @ (yh - ym))
            b[h] = ym
        return med, iqr, W, b

    def fit_and_predict(
        self,
        x_arr: np.ndarray,
        obs_arr: np.ndarray,
        train_end: int,
        eval_origins: np.ndarray,
        min_train_origin: int = 200,
        mode: str = "AB",
        dropout_sensor: int | None = None,
        dropout_days: int = 14,
    ) -> tuple[np.ndarray, dict]:
        T, C = x_arr.shape
        med0, iqr0 = compute_robust_iqr_stats(x_arr, obs_arr, train_end)
        xz = (x_arr - med0[None, :]) / iqr0[None, :]

        Phi, betas = causal_adaptive_harmonic(xz, obs_arr, self.periods, self.lam_s, self.decay)
        tr_start = max(self.L, min_train_origin)
        tr_origins = np.arange(tr_start, train_end - self.H)

        if self.use_oos_gate:
            alpha = fit_causal_oos_horizon_gate(xz, obs_arr, Phi, betas, tr_origins, self.H)
        else:
            alpha = np.ones((self.H, C), dtype=np.float64)

        W_sp = fit_causal_spatial_weights(xz, obs_arr, train_end)

        def decomp(t: int):
            B = betas[t]
            s_fut = Phi[t + 1 : t + self.H + 1] @ B.T
            s_hist = Phi[t - self.L + 1 : t + 1] @ B.T
            x_t = xz[t, None, :]
            prior_fut = alpha * s_fut + (1.0 - alpha) * x_t
            alpha_bar = alpha.mean(axis=0, keepdims=True)
            prior_hist = alpha_bar * s_hist + (1.0 - alpha_bar) * x_t
            r_hist = xz[t - self.L + 1 : t + 1] - prior_hist
            return prior_fut, r_hist

        Xc, Yc, Mc, Xl, Yl, Ml, Xu, Yu, Mu = [], [], [], [], [], [], [], [], []
        for t in tr_origins:
            prior_fut, r_hist = decomp(t)
            y_fut = xz[t + 1 : t + self.H + 1]
            m_fut = obs_arr[t + 1 : t + self.H + 1]
            target_r = y_fut - prior_fut

            r_comm = r_hist @ W_sp.T
            r_loc = r_hist - r_comm
            target_comm = target_r @ W_sp.T
            target_loc = target_r - target_comm

            Xc.append(self._features(r_comm))
            Yc.append(target_comm)
            Mc.append(m_fut)

            Xl.append(self._features(r_loc))
            Yl.append(target_loc)
            Ml.append(m_fut)

            Xu.append(self._features(r_hist))
            Yu.append(target_r)
            Mu.append(m_fut)

        Xc, Yc, Mc = np.array(Xc), np.array(Yc), np.array(Mc)
        Xl, Yl, Ml = np.array(Xl), np.array(Yl), np.array(Ml)
        Xu, Yu, Mu = np.array(Xu), np.array(Yu), np.array(Mu)
        Nt, _, F = Xl.shape

        med_c, iqr_c, W_c, b_c = self._fit_ridge_iqr(
            Xc.reshape(Nt * C, F), Yc.transpose(0, 2, 1).reshape(Nt * C, self.H),
            Mc.transpose(0, 2, 1).reshape(Nt * C, self.H), self.lam_c
        )
        med_l, iqr_l, W_l, b_l = self._fit_ridge_iqr(
            Xl.reshape(Nt * C, F), Yl.transpose(0, 2, 1).reshape(Nt * C, self.H),
            Ml.transpose(0, 2, 1).reshape(Nt * C, self.H), self.lam_l
        )
        med_u, iqr_u, W_u, b_u = self._fit_ridge_iqr(
            Xu.reshape(Nt * C, F), Yu.transpose(0, 2, 1).reshape(Nt * C, self.H),
            Mu.transpose(0, 2, 1).reshape(Nt * C, self.H), self.lam_l
        )

        preds = np.zeros((len(eval_origins), self.H, C), dtype=np.float64)
        for i, t in enumerate(eval_origins):
            prior_fut, r_hist = decomp(t)
            W_eff = W_sp.copy()
            if dropout_sensor is not None and C > 1:
                r_hist = r_hist.copy()
                r_hist[-dropout_days:, dropout_sensor] = r_hist[-dropout_days - 1, dropout_sensor]
                # Mask out faulty sensor from spatial pooling so healthy sensors reconstruct common mode
                W_eff[:, dropout_sensor] = 0.0
                row_sums = W_eff.sum(axis=1, keepdims=True)
                W_eff = np.where(row_sums > 1e-8, W_eff / np.maximum(row_sums, 1e-8), np.eye(C))

            r_comm = r_hist @ W_eff.T
            r_loc = r_hist - r_comm

            if mode == "persistence":
                p = np.repeat(xz[t, None, :], self.H, axis=0)
            elif mode == "prior":
                p = prior_fut
            elif mode == "A":
                fu = (self._features(r_hist) - med_u) / iqr_u
                p = prior_fut + (fu @ W_u + b_u).T
            elif mode == "AB":
                fc = (self._features(r_comm) - med_c) / iqr_c
                rc_pred = (fc @ W_c + b_c).T
                fl = (self._features(r_loc) - med_l) / iqr_l
                rl_pred = (fl @ W_l + b_l).T
                if dropout_sensor is not None and C > 1:
                    rl_pred[:, dropout_sensor] *= 0.25
                p = prior_fut + rc_pred + rl_pred
            else:
                raise ValueError(f"Unknown mode: {mode}")
            preds[i] = p * iqr0[None, :] + med0[None, :]

        info = {
            "alpha_h1_mean": float(alpha[0].mean()),
            "alpha_h30_mean": float(alpha[-1].mean()),
            "W_sp": W_sp.tolist(),
        }
        return preds, info


if HAS_TORCH:
    class MultiscalePatchEncoder(nn.Module):
        """Lightweight O(L) multi-scale depthwise-separable temporal encoder for residual windows."""

        def __init__(self, look_back: int, d_model: int = 48, dropout: float = 0.15):
            super().__init__()
            self.conv_short = nn.Conv1d(1, d_model // 2, kernel_size=7, padding=3)
            self.conv_long = nn.Conv1d(1, d_model // 2, kernel_size=21, padding=10)
            self.norm = nn.LayerNorm(d_model)
            self.act = nn.GELU()
            self.drop = nn.Dropout(dropout)
            self.pool_attn = nn.Linear(d_model, 1)
            self.proj_last = nn.Linear(1, d_model)

        def forward(self, r: torch.Tensor) -> torch.Tensor:
            # r: (B, L)
            x = r.unsqueeze(1)  # (B, 1, L)
            h = torch.cat([self.conv_short(x), self.conv_long(x)], dim=1).transpose(1, 2)  # (B, L, d)
            h = self.drop(self.act(self.norm(h)))
            w = torch.softmax(self.pool_attn(h), dim=1)  # (B, L, 1)
            pooled = (w * h).sum(dim=1)  # (B, d)
            return pooled + self.proj_last(r[:, -1:])

    class LegacyConvCHSRNet(nn.Module):
        """
        End-to-End PyTorch CHSR-Net (Route A + Route B):
          - Takes causal harmonic prior `s_fut` (B, H, C), anchor `x_t` (B, 1, C),
            de-seasonalized residual history `r_hist` (B, L, C), and causal spatial matrix `W_sp` (C, C).
          - Route A: Learnable horizon-aware seasonal-anchor gate alpha(h, c) + monotonic confidence gate g(h).
          - Route B: Correlation-gated spatial common-mode branch + complementary local-deviation branch.
          - Outputs point forecast (B, H, C) and optional quantile bounds (q05, q95) for 90% PI.
        Complexity: O(C * L * d) — strictly linear in both sequence length L and sensor count C!
        """

        def __init__(self, look_back: int = 149, horizon: int = 30, num_channels: int = 4, d_model: int = 48, dropout: float = 0.15):
            super().__init__()
            self.look_back = look_back
            self.horizon = horizon
            self.num_channels = num_channels

            # Learnable horizon-aware seasonal gate logits (initialized near causal OOS prior)
            self.alpha_logits = nn.Parameter(torch.zeros(horizon, num_channels))
            # Horizon-aware residual confidence gate logits
            self.res_gate_logits = nn.Parameter(torch.zeros(horizon, 1))

            # Route B: Shared common-mode encoder + shared local-deviation encoder
            self.common_enc = MultiscalePatchEncoder(look_back, d_model, dropout)
            self.local_enc = MultiscalePatchEncoder(look_back, d_model, dropout)

            self.common_head = nn.Linear(d_model, horizon)
            self.local_head = nn.Linear(d_model, horizon)
            # Optional quantile offsets (non-negative via softplus) for 90% PI
            self.q_low_head = nn.Linear(d_model, horizon)
            self.q_high_head = nn.Linear(d_model, horizon)

        def forward(
            self,
            x_t: torch.Tensor,
            s_fut: torch.Tensor,
            r_hist: torch.Tensor,
            W_sp: torch.Tensor,
            sensor_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """
            Args:
                x_t: (B, 1, C) anchor value at forecast origin t.
                s_fut: (B, H, C) causal harmonic prior trajectory.
                r_hist: (B, L, C) deseasonalized causal residual history.
                W_sp: (C, C) causal positive-correlation spatial pooling matrix.
                sensor_mask: optional (B, C) binary mask (1=healthy, 0=dropped sensor).
            Returns:
                y_hat: (B, H, C) point forecast
                y_low: (B, H, C) 5th-percentile lower bound
                y_high: (B, H, C) 95th-percentile upper bound
            """
            B, L, C = r_hist.shape
            alpha = torch.sigmoid(self.alpha_logits).unsqueeze(0)  # (1, H, C)
            prior_fut = alpha * s_fut + (1.0 - alpha) * x_t  # (B, H, C)

            # Spatial common-mode pooling (with optional faulty-sensor masking)
            if sensor_mask is not None:
                W_eff = W_sp.unsqueeze(0) * sensor_mask.unsqueeze(1)  # (B, C, C)
                W_eff = W_eff / (W_eff.sum(dim=-1, keepdim=True) + 1e-6)
                r_comm = torch.einsum("blj,bcj->blc", r_hist, W_eff)
            else:
                r_comm = torch.einsum("blj,cj->blc", r_hist, W_sp)
            r_loc = r_hist - r_comm

            # Flatten (B, C) for parameter-shared encoding (O(C * L * d))
            hc = self.common_enc(r_comm.transpose(1, 2).reshape(B * C, L))  # (B*C, d)
            hl = self.local_enc(r_loc.transpose(1, 2).reshape(B * C, L))    # (B*C, d)

            dr_c = self.common_head(hc).reshape(B, C, self.horizon).transpose(1, 2)  # (B, H, C)
            dr_l = self.local_head(hl).reshape(B, C, self.horizon).transpose(1, 2)   # (B, H, C)

            if sensor_mask is not None:
                # Shrink stale local residual on faulty sensors
                dr_l = dr_l * (0.25 + 0.75 * sensor_mask.unsqueeze(1))

            g_h = torch.sigmoid(self.res_gate_logits).unsqueeze(0)  # (1, H, 1)
            y_hat = prior_fut + g_h * (dr_c + dr_l)

            # Asymmetric non-negative interval half-widths
            h_comb = hc + hl
            w_low = torch.nn.functional.softplus(self.q_low_head(h_comb)).reshape(B, C, self.horizon).transpose(1, 2)
            w_high = torch.nn.functional.softplus(self.q_high_head(h_comb)).reshape(B, C, self.horizon).transpose(1, 2)
            return y_hat, y_hat - w_low, y_hat + w_high
