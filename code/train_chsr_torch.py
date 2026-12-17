"""
Full PyTorch Multi-Seed Training, Baseline Comparison, Ablation, Significance & Robustness Suite
for CHSR-Net (Unified Route A + Route B) with Zero-Initialized Multi-Scale Residual Learning.

All models share the EXACT same:
  - strict chronological split (zero look-ahead leakage)
  - causal robust IQR normalization fitted on training split only (addresses R5 scale drift)
  - look_back=149, horizon=30 (L=90 on KW51 due to 472-day span)
  - observed-only L1/MAE training loss & validation early stopping
  - multi-seed evaluation (5 seeds on Hongfu, 3 seeds on external datasets)

Usage:
  python -u code/train_chsr_torch.py \
      --output results/chsr_torch_multiseed.json
"""

from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent / "models"))
from chsr_net import (
    causal_adaptive_harmonic,
    compute_robust_iqr_stats,
    fit_causal_oos_horizon_gate,
    fit_causal_spatial_weights,
    split_conformal_intervals,
)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Unified-Budget Modern Baselines (DLinear, PatchTST, iTransformer)
# ============================================================

class DLinearBaseline(nn.Module):
    def __init__(self, L: int, H: int, kernel_size: int = 25):
        super().__init__()
        self.L = L
        self.H = H
        self.pad = (kernel_size - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)
        self.lin_seasonal = nn.Linear(L, H)
        self.lin_trend = nn.Linear(L, H)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        anchor = x[:, -1:, :]
        xc = x - anchor
        B, L, C = xc.shape
        x_flat = xc.transpose(1, 2).reshape(B * C, 1, L)
        front = x_flat[:, :, :1].repeat(1, 1, self.pad)
        end = x_flat[:, :, -1:].repeat(1, 1, self.pad)
        trend = self.avg(torch.cat([front, x_flat, end], dim=-1)).squeeze(1)
        seasonal = x_flat.squeeze(1) - trend
        out = self.lin_seasonal(seasonal) + self.lin_trend(trend)
        return anchor + out.reshape(B, C, self.H).transpose(1, 2)


class PatchTSTBaseline(nn.Module):
    def __init__(self, L: int, H: int, patch_len: int = 16, stride: int = 8, d_model: int = 32, nhead: int = 4, dropout: float = 0.15):
        super().__init__()
        self.L = L
        self.H = H
        self.patch_len = patch_len
        self.stride = stride
        self.n_patches = (L - patch_len) // stride + 1
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Linear(self.n_patches * d_model, H)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        anchor = x[:, -1:, :]
        xc = x - anchor
        B, L, C = xc.shape
        x_flat = xc.transpose(1, 2).reshape(B * C, L)
        patches = x_flat.unfold(dimension=1, size=self.patch_len, step=self.stride)
        h = self.patch_proj(patches) + self.pos_emb
        h = self.encoder(h).reshape(B * C, -1)
        out = self.head(h).reshape(B, C, self.H).transpose(1, 2)
        return anchor + out


class iTransformerBaseline(nn.Module):
    def __init__(self, L: int, H: int, d_model: int = 48, nhead: int = 4, dropout: float = 0.15):
        super().__init__()
        self.L = L
        self.H = H
        self.val_emb = nn.Linear(L, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Linear(d_model, H)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        anchor = x[:, -1:, :]
        xc = x - anchor
        h = self.val_emb(xc.transpose(1, 2))
        h = self.encoder(h)
        out = self.head(h).transpose(1, 2)
        return anchor + out


class _SeriesDecomp(nn.Module):
    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.pad = (kernel_size - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (N, L, D)
        xt = x.transpose(1, 2)
        front = xt[:, :, :1].repeat(1, 1, self.pad)
        end = xt[:, :, -1:].repeat(1, 1, self.pad)
        trend = self.avg(torch.cat([front, xt, end], dim=-1)).transpose(1, 2)
        return x - trend, trend


class AutoformerBaseline(nn.Module):
    """Autoformer (NeurIPS 2021): Series Decomposition + FFT Auto-Correlation + Progressive Trend."""
    def __init__(self, L: int, H: int, d_model: int = 16, kernel_size: int = 25, top_k: int = 2, dropout: float = 0.15):
        super().__init__()
        self.L = L
        self.H = H
        self.top_k = top_k
        self.in_proj = nn.Linear(1, d_model)
        self.decomp1 = _SeriesDecomp(kernel_size)
        self.decomp2 = _SeriesDecomp(kernel_size)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model)
        )
        self.seas_head = nn.Linear(L, H)
        self.trend_head = nn.Linear(L, H)
        self.out_proj = nn.Linear(d_model, 1)
        self.trend_proj = nn.Linear(d_model, 1)

    def _autocorr(self, x: torch.Tensor) -> torch.Tensor:
        N, L, D = x.shape
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        qf = torch.fft.rfft(q, dim=1)
        kf = torch.fft.rfft(k, dim=1)
        corr = torch.fft.irfft(qf * torch.conj(kf), n=L, dim=1)
        mean_corr = corr.mean(dim=(0, 2))  # batch-averaged autocorrelation (official Autoformer training mode)
        k_num = min(self.top_k, L)
        top_vals, top_idx = torch.topk(mean_corr, k_num)
        weights = torch.softmax(top_vals, dim=0)
        agg = torch.zeros_like(v)
        for i in range(k_num):
            shift = int(top_idx[i].item())
            agg = agg + torch.roll(v, shifts=-shift, dims=1) * weights[i]
        return agg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        anchor = x[:, -1:, :]
        xc = x - anchor
        B, L, C = xc.shape
        h = self.in_proj(xc.transpose(1, 2).reshape(B * C, L, 1))
        s1, t1 = self.decomp1(h + self._autocorr(h))
        s2, t2 = self.decomp2(s1 + self.ffn(s1))
        trend = self.trend_proj(t1 + t2).squeeze(-1)
        seas = self.out_proj(s2).squeeze(-1)
        out = self.seas_head(seas) + self.trend_head(trend)
        return anchor + out.reshape(B, C, self.H).transpose(1, 2)


class TimesNetBaseline(nn.Module):
    """TimesNet (ICLR 2023): FFT Top-k Period Discovery + 2D Inception Temporal Convolutions."""
    def __init__(self, L: int, H: int, d_model: int = 12, top_k: int = 2, dropout: float = 0.15):
        super().__init__()
        self.L = L
        self.H = H
        self.top_k = top_k
        self.in_proj = nn.Linear(1, d_model)
        self.conv2d_3 = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1)
        self.conv2d_1 = nn.Conv2d(d_model, d_model, kernel_size=1)
        self.norm = nn.LayerNorm(d_model)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(d_model, 1)
        self.time_head = nn.Linear(L, H)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        anchor = x[:, -1:, :]
        xc = x - anchor
        B, L, C = xc.shape
        h = self.in_proj(xc.transpose(1, 2).reshape(B * C, L, 1))
        N, _, D = h.shape
        xf = torch.fft.rfft(h, dim=1)
        amp = xf.abs().mean(dim=(0, 2))
        amp[0] = 0.0
        k_num = min(self.top_k, max(1, len(amp) - 1))
        top_vals, top_idx = torch.topk(amp, k_num)
        weights = torch.softmax(top_vals, dim=0)
        res_agg = torch.zeros_like(h)
        for i in range(k_num):
            freq = max(int(top_idx[i].item()), 1)
            period = max(2, L // freq)
            pad_len = (period - (L % period)) % period
            hp = torch.cat([h, h[:, -1:, :].repeat(1, pad_len, 1)], dim=1) if pad_len > 0 else h
            n_rows = hp.shape[1] // period
            h2d = hp.reshape(N, n_rows, period, D).permute(0, 3, 1, 2).contiguous()
            c2d = 0.5 * (self.conv2d_3(h2d) + self.conv2d_1(h2d))
            c1d = c2d.permute(0, 2, 3, 1).reshape(N, n_rows * period, D)[:, :L, :]
            res_agg = res_agg + weights[i] * c1d
        h = self.norm(h + self.drop(self.act(res_agg)))
        out = self.time_head(self.out_proj(h).squeeze(-1))
        return anchor + out.reshape(B, C, self.H).transpose(1, 2)


class TimeMixerBaseline(nn.Module):
    """TimeMixer (ICLR 2024): Multi-Scale Past-Decomposable-Mixing + Future-Multipredictor-Mixing."""
    def __init__(self, L: int, H: int, d_model: int = 24, kernel_size: int = 15, dropout: float = 0.15):
        super().__init__()
        self.L = L
        self.H = H
        self.L1 = L // 2
        self.L2 = self.L1 // 2
        self.lens = [L, self.L1, self.L2]
        self.decomp = _SeriesDecomp(kernel_size)
        self.in_projs = nn.ModuleList([nn.Linear(1, d_model) for _ in range(3)])
        # Bottom-up seasonal mixing (fine -> coarse) and top-down trend mixing (coarse -> fine)
        self.seas_down = nn.ModuleList([
            nn.Sequential(nn.Linear(self.lens[0], self.lens[1]), nn.GELU()),
            nn.Sequential(nn.Linear(self.lens[1], self.lens[2]), nn.GELU()),
        ])
        self.trend_up = nn.ModuleList([
            nn.Sequential(nn.Linear(self.lens[2], self.lens[1]), nn.GELU()),
            nn.Sequential(nn.Linear(self.lens[1], self.lens[0]), nn.GELU()),
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(3)])
        self.drop = nn.Dropout(dropout)
        self.out_projs = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(3)])
        self.fmm_heads = nn.ModuleList([nn.Linear(l_s, H) for l_s in self.lens])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        anchor = x[:, -1:, :]
        xc = x - anchor
        B, L, C = xc.shape
        x0 = xc.transpose(1, 2).reshape(B * C, 1, L)
        x1 = nn.functional.avg_pool1d(x0, kernel_size=2, stride=2)
        x2 = nn.functional.avg_pool1d(x1, kernel_size=2, stride=2)
        xs = [x0.transpose(1, 2), x1.transpose(1, 2), x2.transpose(1, 2)]
        hs = [self.in_projs[i](xs[i]) for i in range(3)]
        seas, trends = [], []
        for h in hs:
            s, t = self.decomp(h)
            seas.append(s)
            trends.append(t)
        # Bottom-up seasonal mixing
        seas[1] = seas[1] + self.seas_down[0](seas[0].transpose(1, 2)).transpose(1, 2)
        seas[2] = seas[2] + self.seas_down[1](seas[1].transpose(1, 2)).transpose(1, 2)
        # Top-down trend mixing
        trends[1] = trends[1] + self.trend_up[0](trends[2].transpose(1, 2)).transpose(1, 2)
        trends[0] = trends[0] + self.trend_up[1](trends[1].transpose(1, 2)).transpose(1, 2)
        # Future multipredictor mixing
        out = 0.0
        for i in range(3):
            mixed = self.norms[i](hs[i] + self.drop(seas[i] + trends[i]))
            out = out + self.fmm_heads[i](self.out_projs[i](mixed).squeeze(-1))
        out = out / 3.0
        return anchor + out.reshape(B, C, self.H).transpose(1, 2)


# ============================================================
# Proposed CHSR-Net (Unified Route A + Route B, Zero-Init Residual)
# ============================================================

class MultiScaleResidualBlock(nn.Module):
    """
    Zero-initialized, low-variance Multi-Scale Residual Encoder (O(L) complexity).
    Extracts causal multi-scale summary statistics (current anomaly r_0, multi-horizon means & diffs)
    plus a lightweight nonlinear gated residual MLP, preventing overfitting on short SHM series.
    """

    def __init__(self, L: int, H: int, d_model: int = 32, dropout: float = 0.25):
        super().__init__()
        self.L = L
        self.H = H
        self.in_dim = 11
        self.lin_skip = nn.Linear(self.in_dim, H)
        self.mlp = nn.Sequential(
            nn.Linear(self.in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, H),
        )
        # ReZero / Zero-init: starts identically at causal physical prior (zero initial residual)
        nn.init.zeros_(self.lin_skip.weight)
        nn.init.zeros_(self.lin_skip.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.mlp_scale = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

    def _extract_multiscale(self, r: torch.Tensor) -> torch.Tensor:
        L = r.shape[1]
        r0 = r[:, -1:]
        feats = [r0]
        for win in (3, 7, 14, 30, 60, 90):
            w = min(win, L)
            feats.append(r[:, -w:].mean(dim=1, keepdim=True))
        for lag in (1, 7, 14, 30):
            idx = max(0, L - 1 - lag)
            feats.append(r0 - r[:, idx : idx + 1])
        return torch.cat(feats, dim=1)  # (N, 11)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        f = self._extract_multiscale(r)
        return self.lin_skip(f) + self.mlp_scale * self.mlp(f)


class CHSRNetTorch(nn.Module):
    """
    Proposed Causal Hierarchical Seasonal-Spatial Residual Network (CHSR-Net).
    Unifies:
      - Route A: Causal Adaptive Harmonic Prior + Learnable Horizon-Aware OOS Gate alpha(h, c)
                 + Zero-Init Monotonic Horizon Residual Gate g(h)
      - Route B: Causal Correlation-Gated Spatial Common-Mode Branch + Complementary Local-Deviation Branch
    Complexity: O(C * L) — strictly linear in both look-back length L and channel count C.
    """

    def __init__(
        self,
        L: int,
        H: int,
        C: int,
        alpha_init: np.ndarray,
        d_model: int = 32,
        dropout: float = 0.25,
        use_seasonal: bool = True,
        use_spatial: bool = True,
    ):
        super().__init__()
        self.L = L
        self.H = H
        self.C = C
        self.use_seasonal = use_seasonal
        self.use_spatial = use_spatial
        self.regime_reset = bool(use_seasonal and float(np.mean(alpha_init)) < 0.25)

        a_clip = np.clip(alpha_init, 0.03, 0.97)
        logits = np.log(a_clip / (1.0 - a_clip))
        self.alpha_logits = nn.Parameter(torch.tensor(logits, dtype=torch.float32))
        self.res_gate_logits = nn.Parameter(torch.full((H, 1), -2.0 if self.regime_reset else 0.5, dtype=torch.float32))

        self.common_block = MultiScaleResidualBlock(L, H, d_model, dropout)
        if use_spatial:
            self.local_block = MultiScaleResidualBlock(L, H, d_model, dropout)

    def forward(
        self,
        x_hist: torch.Tensor,
        s_hist: torch.Tensor,
        s_fut: torch.Tensor,
        W_sp: torch.Tensor,
        sensor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, C = x_hist.shape
        # Causal denoised local anchor (7-day mean when regime-shift guard is active, else last obs x_t)
        x_t = x_hist[:, -1:, :]
        x_smooth = x_hist[:, -min(7, L) :, :].mean(dim=1, keepdim=True)
        anchor = x_smooth if self.regime_reset else x_t

        # Pure physical residual: deviation from causal harmonic prior (or anchor if regime_reset)
        r_hist = (x_hist - s_hist) if (self.use_seasonal and not self.regime_reset) else (x_hist - anchor)

        if self.use_spatial and C > 1:
            if sensor_mask is not None:
                W_eff = W_sp.unsqueeze(0) * sensor_mask.unsqueeze(1)
                W_eff = W_eff / (W_eff.sum(dim=-1, keepdim=True) + 1e-6)
                r_comm = torch.einsum("blj,bcj->blc", r_hist, W_eff)
                # Spatially reconstruct offline sensor's current anchor from healthy siblings
                sm = sensor_mask.unsqueeze(1)  # (B, 1, C)
                anchor_rec = (s_hist[:, -1:, :] + r_comm[:, -1:, :]) if (self.use_seasonal and not self.regime_reset) else (anchor + r_comm[:, -1:, :])
                anchor = sm * anchor + (1.0 - sm) * anchor_rec
            else:
                r_comm = torch.einsum("blj,cj->blc", r_hist, W_sp)
            r_loc = r_hist - r_comm

        if self.use_seasonal and not self.regime_reset:
            alpha = torch.sigmoid(self.alpha_logits).unsqueeze(0)  # (1, H, C)
            prior_fut = alpha * s_fut + (1.0 - alpha) * anchor
        else:
            prior_fut = anchor.expand(B, self.H, C)

        g_h = torch.sigmoid(self.res_gate_logits).unsqueeze(0)  # (1, H, 1)
        if self.regime_reset:
            # Under detected structural intervention (e.g. KW51 retrofitting), suppress extrapolation drift
            # and keep residual correction tightly bounded around the denoised local anchor.
            g_h = g_h * 0.10

        if self.use_spatial and C > 1:
            dr_c = self.common_block(r_comm.transpose(1, 2).reshape(B * C, L)).reshape(B, C, self.H).transpose(1, 2)
            dr_l = self.local_block(r_loc.transpose(1, 2).reshape(B * C, L)).reshape(B, C, self.H).transpose(1, 2)
            if sensor_mask is not None:
                dr_l = dr_l * (0.25 + 0.75 * sensor_mask.unsqueeze(1))
            return prior_fut + g_h * (dr_c + dr_l)
        else:
            dr_u = self.common_block(r_hist.transpose(1, 2).reshape(B * C, L)).reshape(B, C, self.H).transpose(1, 2)
            return prior_fut + g_h * dr_u


# ============================================================
# Training, Evaluation & Statistical Tests
# ============================================================

def build_windows(xz, obs_arr, Phi, betas, origins, L, H):
    N = len(origins)
    C = xz.shape[1]
    xh = np.zeros((N, L, C), dtype=np.float32)
    sh = np.zeros((N, L, C), dtype=np.float32)
    sf = np.zeros((N, H, C), dtype=np.float32)
    yf = np.zeros((N, H, C), dtype=np.float32)
    mf = np.zeros((N, H, C), dtype=np.float32)
    for i, t in enumerate(origins):
        B = betas[t]
        xh[i] = xz[t - L + 1 : t + 1]
        sh[i] = Phi[t - L + 1 : t + 1] @ B.T
        sf[i] = Phi[t + 1 : t + H + 1] @ B.T
        yf[i] = xz[t + 1 : t + H + 1]
        mf[i] = obs_arr[t + 1 : t + H + 1].astype(np.float32)
    return xh, sh, sf, yf, mf


def train_and_eval_torch(
    model_name: str,
    model_fn,
    train_data,
    val_data,
    test_data,
    W_sp_np: np.ndarray,
    iqr0: np.ndarray,
    med0: np.ndarray,
    seed: int = 42,
    epochs: int = 60,
    lr: float = 2e-3,
    weight_decay: float = 2e-2,
    patience: int = 12,
    batch_size: int = 64,
):
    set_seed(seed)
    device = torch.device("cpu")
    model = model_fn().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    W_sp_t = torch.tensor(W_sp_np, dtype=torch.float32, device=device)
    tr_t = [torch.tensor(a, dtype=torch.float32, device=device) for a in train_data]
    va_t = [torch.tensor(a, dtype=torch.float32, device=device) for a in val_data]
    te_t = [torch.tensor(a, dtype=torch.float32, device=device) for a in test_data]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    is_chsr = isinstance(model, CHSRNetTorch)
    # Causal Ridge Warm-Start for CHSRNet linear residual skips (fitted strictly on train split, zero leakage!)
    if is_chsr and not model.regime_reset:
        with torch.no_grad():
            xh_tr, sh_tr, sf_tr, yf_tr, mf_tr = tr_t
            x_t_tr = xh_tr[:, -1:, :]
            if model.use_seasonal:
                a_tr = torch.sigmoid(model.alpha_logits).unsqueeze(0)
                pf_tr = a_tr * sf_tr + (1.0 - a_tr) * x_t_tr
                rh_tr = xh_tr - sh_tr
            else:
                pf_tr = x_t_tr.expand_as(yf_tr)
                rh_tr = xh_tr - x_t_tr
            yr_tr = yf_tr - pf_tr
            B_tr, L_tr, C_tr = rh_tr.shape
            g0 = torch.sigmoid(model.res_gate_logits).cpu().numpy().squeeze(-1)  # (H,)

            def _fit_warm(block: MultiScaleResidualBlock, r_in: torch.Tensor, y_in: torch.Tensor, lam: float):
                F_in = block._extract_multiscale(r_in.transpose(1, 2).reshape(B_tr * C_tr, L_tr)).cpu().numpy()
                Y_in = y_in.transpose(1, 2).reshape(B_tr * C_tr, model.H).cpu().numpy()
                M_in = mf_tr.transpose(1, 2).reshape(B_tr * C_tr, model.H).cpu().numpy() > 0.5
                W = np.zeros((F_in.shape[1], model.H), dtype=np.float32)
                b = np.zeros(model.H, dtype=np.float32)
                for h in range(model.H):
                    ok = M_in[:, h]
                    if ok.sum() < 10:
                        continue
                    Xh, yh = F_in[ok], Y_in[ok, h] / max(float(g0[h]), 0.1)
                    ym = yh.mean()
                    W[:, h] = np.linalg.solve(Xh.T @ Xh + lam * np.eye(Xh.shape[1]), Xh.T @ (yh - ym))
                    b[h] = ym
                block.lin_skip.weight.copy_(torch.tensor(W.T, dtype=torch.float32))
                block.lin_skip.bias.copy_(torch.tensor(b, dtype=torch.float32))

            if model.use_spatial and C_tr > 1:
                rc_tr = torch.einsum("blj,cj->blc", rh_tr, W_sp_t)
                rl_tr = rh_tr - rc_tr
                yc_tr = torch.einsum("bhj,cj->bhc", yr_tr, W_sp_t)
                yl_tr = yr_tr - yc_tr
                _fit_warm(model.common_block, rc_tr, yc_tr, lam=40.0)
                _fit_warm(model.local_block, rl_tr, yl_tr, lam=80.0)
            else:
                _fit_warm(model.common_block, rh_tr, yr_tr, lam=60.0)
        # Fine-tune gently from warm-start with smaller LR
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    model.eval()
    with torch.no_grad():
        v0 = model(va_t[0], va_t[1], va_t[2], W_sp_t) if is_chsr else model(va_t[0])
        best_val = float(((torch.abs(v0 - va_t[3]) * va_t[4]).sum() / (va_t[4].sum() + 1e-6)).item())
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0
    n_tr = tr_t[0].shape[0]

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i0 in range(0, n_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            xh, sh, sf, yf, mf = tr_t[0][idx], tr_t[1][idx], tr_t[2][idx], tr_t[3][idx], tr_t[4][idx]
            opt.zero_grad(set_to_none=True)
            pred = model(xh, sh, sf, W_sp_t) if is_chsr else model(xh)
            loss = (torch.abs(pred - yf) * mf).sum() / (mf.sum() + 1e-6)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_pred = model(va_t[0], va_t[1], va_t[2], W_sp_t) if is_chsr else model(va_t[0])
            v_loss = float(((torch.abs(v_pred - va_t[3]) * va_t[4]).sum() / (va_t[4].sum() + 1e-6)).item())
        if v_loss < best_val - 1e-5:
            best_val = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    train_sec = time.perf_counter() - t0

    model.load_state_dict(best_state)
    model.eval()

    t_inf0 = time.perf_counter()
    with torch.no_grad():
        val_pred_z = (model(va_t[0], va_t[1], va_t[2], W_sp_t) if is_chsr else model(va_t[0])).cpu().numpy()
        test_pred_z = (model(te_t[0], te_t[1], te_t[2], W_sp_t) if is_chsr else model(te_t[0])).cpu().numpy()
    inf_ms_per_origin = (time.perf_counter() - t_inf0) * 1000.0 / (len(val_pred_z) + len(test_pred_z))

    val_pred = val_pred_z * iqr0[None, None, :] + med0[None, None, :]
    test_pred = test_pred_z * iqr0[None, None, :] + med0[None, None, :]
    return model, val_pred, test_pred, n_params, train_sec, inf_ms_per_origin


def paired_block_bootstrap(err_m: np.ndarray, err_b: np.ndarray, block_len: int = 30, n_boot: int = 2000, seed: int = 42):
    diff = err_m - err_b
    N = len(diff)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(N / block_len))
    starts = rng.integers(0, max(1, N - block_len + 1), size=(n_boot, n_blocks))
    boots = np.array([diff[np.concatenate([np.arange(s, min(s + block_len, N)) for s in starts[b]])[:N]].mean() for b in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])

    d_mean = diff.mean()
    d_c = diff - d_mean
    max_lag = min(29, N - 1)
    var_hac = np.mean(d_c ** 2)
    for k in range(1, max_lag + 1):
        w = 1.0 - k / (max_lag + 1.0)
        var_hac += 2.0 * w * np.mean(d_c[k:] * d_c[:-k])
    dm = float(d_mean / np.sqrt(max(var_hac, 1e-12) / N))
    p_val = float(math.erfc(abs(dm) / math.sqrt(2.0)))
    return float(d_mean), float(lo), float(hi), dm, p_val


def load_hongfu(repo_root: Path):
    base = repo_root / "data/Hongfu/deflection"
    files = sorted(base.glob("*.xls"))
    names = [f.stem.split("-")[1] for f in files]
    dates = pd.date_range("2021-11-21", "2024-12-15", freq="D").strftime("%Y-%m-%d")
    series = []
    for f in files:
        d = pd.read_excel(f, engine="xlrd")
        series.append(d.groupby(d["时间"].astype(str).str[:10])["测量的桥面系挠度值"].mean())
    df = pd.concat(series, axis=1).reindex(dates)
    df.columns = names
    return df.ffill().to_numpy(), df.notna().to_numpy(), names


def eval_array(preds, y_true, mask):
    err = np.abs(preds - y_true)
    sq = (preds - y_true) ** 2
    mae = float(err[mask].mean())
    rmse = float(np.sqrt(sq[mask].mean()))
    per_origin = np.array([err[i][mask[i]].mean() for i in range(len(preds))])
    per_c = [float(err[:, :, c][mask[:, :, c]].mean()) for c in range(preds.shape[2])]
    return mae, rmse, per_c, per_origin


def run_benchmark_dataset(
    name: str,
    x_arr: np.ndarray,
    obs_arr: np.ndarray,
    train_end: int,
    val_end: int,
    L: int,
    H: int,
    min_tr: int,
    periods: tuple[float, ...],
    seeds: list[int],
    run_full_ablation: bool = False,
    run_dropout: bool = False,
    rel_ratio: bool = False,
):
    T, C = x_arr.shape
    med0, iqr0 = compute_robust_iqr_stats(x_arr, obs_arr, train_end)
    xz = (x_arr - med0[None, :]) / iqr0[None, :]

    Phi, betas = causal_adaptive_harmonic(xz, obs_arr, periods=periods)
    tr_origins = np.arange(max(L, min_tr), train_end - H)
    val_origins = np.arange(train_end - 1, val_end - H)
    test_origins = np.arange(val_end - 1, T - H)

    alpha_init = fit_causal_oos_horizon_gate(xz, obs_arr, Phi, betas, tr_origins, H)

    W_sp = fit_causal_spatial_weights(xz, obs_arr, train_end)

    tr_w = build_windows(xz, obs_arr, Phi, betas, tr_origins, L, H)
    va_w = build_windows(xz, obs_arr, Phi, betas, val_origins, L, H)
    te_w = build_windows(xz, obs_arr, Phi, betas, test_origins, L, H)

    ix_v = val_origins[:, None] + np.arange(1, H + 1)
    ix_t = test_origins[:, None] + np.arange(1, H + 1)
    y_val, m_val = x_arr[ix_v], obs_arr[ix_v]
    y_test, m_test = x_arr[ix_t], obs_arr[ix_t]

    pers_test = np.repeat(x_arr[test_origins, None, :], H, axis=1)
    prior_test = (alpha_init[None, :, :] * te_w[2] + (1.0 - alpha_init[None, :, :]) * te_w[0][:, -1:, :]) * iqr0[None, None, :] + med0[None, None, :]

    out = {"T": T, "C": C, "test_origins": len(test_origins), "models": {}}
    pers_mae, pers_rmse, pers_pc, pers_po = eval_array(pers_test, y_test, m_test)
    prior_mae, prior_rmse, prior_pc, prior_po = eval_array(prior_test, y_test, m_test)
    out["models"]["Persistence"] = {"MAE_mean": round(pers_mae, 5), "RMSE_mean": round(pers_rmse, 5)}
    out["models"]["Causal_Harmonic_Prior"] = {"MAE_mean": round(prior_mae, 5), "RMSE_mean": round(prior_rmse, 5)}
    if rel_ratio:
        out["models"]["Persistence"]["MAE_ratio_vs_Pers"] = 1.0
        out["models"]["Causal_Harmonic_Prior"]["MAE_ratio_vs_Pers"] = round(float(np.mean(np.array(prior_pc) / np.array(pers_pc))), 4)

    model_specs = {
        "DLinear": lambda: DLinearBaseline(L, H),
        "Autoformer": lambda: AutoformerBaseline(L, H),
        "TimesNet": lambda: TimesNetBaseline(L, H),
        "PatchTST": lambda: PatchTSTBaseline(L, H),
        "iTransformer": lambda: iTransformerBaseline(L, H),
        "TimeMixer": lambda: TimeMixerBaseline(L, H),
        "CHSRNet_RouteA_Only": lambda: CHSRNetTorch(L, H, C, alpha_init, use_seasonal=True, use_spatial=False),
        "CHSRNet_Full_AB": lambda: CHSRNetTorch(L, H, C, alpha_init, use_seasonal=True, use_spatial=True),
    }
    if run_full_ablation:
        model_specs["CHSRNet_wo_Seasonal"] = lambda: CHSRNetTorch(L, H, C, alpha_init, use_seasonal=False, use_spatial=True)

    preds_by_model = {"Persistence": [pers_po], "Causal_Harmonic_Prior": [prior_po]}
    trained_full_models = []
    val_preds_full = []
    test_preds_full = []

    for mname, mfn in model_specs.items():
        maes, rmses, ratios, times, lats, per_cs, po_list = [], [], [], [], [], [], []
        n_params = 0
        for sd in seeds:
            model, vp, tp, npa, tsec, inf_ms = train_and_eval_torch(
                mname, mfn, tr_w, va_w, te_w, W_sp, iqr0, med0, seed=sd
            )
            n_params = npa
            mae, rmse, pc, po = eval_array(tp, y_test, m_test)
            maes.append(mae)
            rmses.append(rmse)
            per_cs.append(pc)
            po_list.append(po)
            times.append(tsec)
            lats.append(inf_ms)
            if rel_ratio:
                ratios.append(float(np.mean(np.array(pc) / np.array(pers_pc))))
            if mname == "CHSRNet_Full_AB":
                trained_full_models.append(model)
                val_preds_full.append(vp)
                test_preds_full.append(tp)

        preds_by_model[mname] = po_list
        rec = {
            "params": int(n_params),
            "MAE_mean": round(float(np.mean(maes)), 5),
            "MAE_std": round(float(np.std(maes)), 5),
            "RMSE_mean": round(float(np.mean(rmses)), 5),
            "RMSE_std": round(float(np.std(rmses)), 5),
            "per_sensor_MAE": [round(float(v), 4) for v in np.mean(per_cs, axis=0)],
            "train_sec_per_seed": round(float(np.mean(times)), 2),
            "infer_ms_per_origin": round(float(np.mean(lats)), 3),
        }
        if rel_ratio:
            rec["MAE_ratio_vs_Pers"] = round(float(np.mean(ratios)), 4)
        out["models"][mname] = rec

    full_po_avg = np.mean(preds_by_model["CHSRNet_Full_AB"], axis=0)
    sig = {}
    for bname in ("Persistence", "DLinear", "Autoformer", "TimesNet", "PatchTST", "iTransformer", "TimeMixer", "CHSRNet_RouteA_Only"):
        b_po_avg = np.mean(preds_by_model[bname], axis=0)
        dm_diff, lo, hi, dm, pv = paired_block_bootstrap(full_po_avg, b_po_avg, block_len=30)
        sig[f"CHSRNet_Full_vs_{bname}"] = {
            "diff": round(dm_diff, 4),
            "ci95_b30": [round(lo, 4), round(hi, 4)],
            "dm_stat": round(dm, 3),
            "p_val": round(pv, 5),
        }
    out["significance"] = sig

    vp_avg = np.mean(val_preds_full, axis=0)
    tp_avg = np.mean(test_preds_full, axis=0)
    q90 = split_conformal_intervals(vp_avg, y_val, m_val, alpha=0.10)
    cov90 = float((np.abs(tp_avg - y_test) <= q90[None, :, None])[m_test].mean())
    pinaw90 = float((2.0 * q90).mean() / max(float(np.ptp(x_arr[:train_end])), 1e-6))
    out["conformal_90"] = {"PICP": round(cov90, 4), "mean_width": round(float((2.0 * q90).mean()), 3), "PINAW": round(pinaw90, 4)}

    if run_dropout and C > 1:
        W_sp_t = torch.tensor(W_sp, dtype=torch.float32)
        te_xh_base = te_w[0].copy()
        te_sh_t = torch.tensor(te_w[1], dtype=torch.float32)
        te_sf_t = torch.tensor(te_w[2], dtype=torch.float32)
        m_a, _, _, _, _, _ = train_and_eval_torch("A", model_specs["CHSRNet_RouteA_Only"], tr_w, va_w, te_w, W_sp, iqr0, med0, seed=seeds[0])
        m_dl, _, _, _, _, _ = train_and_eval_torch("DL", model_specs["DLinear"], tr_w, va_w, te_w, W_sp, iqr0, med0, seed=seeds[0])
        m_full = trained_full_models[0]

        drop_res = {"DLinear": [], "CHSRNet_RouteA_Only": [], "CHSRNet_Full_AB": []}
        for s_idx in range(C):
            xh_d = te_xh_base.copy()
            xh_d[:, -14:, s_idx] = xh_d[:, -15:-14, s_idx]
            xh_dt = torch.tensor(xh_d, dtype=torch.float32)
            smask = torch.ones((len(xh_d), C), dtype=torch.float32)
            smask[:, s_idx] = 0.0
            with torch.no_grad():
                p_dl = m_dl(xh_dt).numpy() * iqr0[None, None, :] + med0[None, None, :]
                p_a = m_a(xh_dt, te_sh_t, te_sf_t, W_sp_t).numpy() * iqr0[None, None, :] + med0[None, None, :]
                p_f = m_full(xh_dt, te_sh_t, te_sf_t, W_sp_t, sensor_mask=smask).numpy() * iqr0[None, None, :] + med0[None, None, :]
            yt, mt = y_test[:, :, s_idx], m_test[:, :, s_idx]
            drop_res["DLinear"].append(float(np.abs(p_dl[:, :, s_idx] - yt)[mt].mean()))
            drop_res["CHSRNet_RouteA_Only"].append(float(np.abs(p_a[:, :, s_idx] - yt)[mt].mean()))
            drop_res["CHSRNet_Full_AB"].append(float(np.abs(p_f[:, :, s_idx] - yt)[mt].mean()))
        out["sensor_dropout_14d"] = {k: round(float(np.mean(v)), 4) for k, v in drop_res.items()}
        out["sensor_dropout_14d"]["gain_vs_RouteA_pct"] = round(
            (out["sensor_dropout_14d"]["CHSRNet_RouteA_Only"] - out["sensor_dropout_14d"]["CHSRNet_Full_AB"])
            / out["sensor_dropout_14d"]["CHSRNet_RouteA_Only"] * 100.0, 2
        )

    print(f"\n==================== {name} ====================", flush=True)
    for k, v in out["models"].items():
        std_str = f" ± {v['MAE_std']:.4f}" if "MAE_std" in v else ""
        extra = f" | Ratio={v['MAE_ratio_vs_Pers']:.4f}" if "MAE_ratio_vs_Pers" in v else ""
        p_str = f" | params={v['params']}" if "params" in v else ""
        print(f"  {k:24s} | MAE={v['MAE_mean']:.4f}{std_str} | RMSE={v['RMSE_mean']:.4f}{extra}{p_str}", flush=True)
    if run_dropout and C > 1:
        print("  14d Sensor-Dropout MAE:", out["sensor_dropout_14d"], flush=True)
    print("  90% Conformal PI:", out["conformal_90"], flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=str, default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--output", type=str, default="results/chsr_torch_multiseed.json")
    args = parser.parse_args()
    repo_root = Path(args.repo_root)
    exp_base = repo_root / "experiments"

    results = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "torch_version": torch.__version__, "datasets": {}}

    def _find_first(candidates: list[Path]) -> Path | None:
        for p in candidates:
            if p.exists():
                return p
        return None

    # 1. Hongfu Bridge (proprietary SHM dataset; skipped cleanly if unavailable)
    hf_dir = repo_root / "data/Hongfu/deflection"
    if hf_dir.exists() and list(hf_dir.glob("*.xls")):
        x_hf, obs_hf, _ = load_hongfu(repo_root)
        results["datasets"]["Hongfu_Bridge"] = run_benchmark_dataset(
            "Hongfu Bridge (4-ch Deflection, 5 seeds)",
            x_hf, obs_hf, train_end=784, val_end=896, L=149, H=30, min_tr=300,
            periods=(365.25, 182.625), seeds=[42, 43, 44, 45, 46],
            run_full_ablation=True, run_dropout=True,
        )
    else:
        print("[Info] Skipping Hongfu Bridge (proprietary data not present under data/Hongfu/deflection).", flush=True)

    # 2. KW51 Railway Bridge (11 modal frequencies, 472 days, 3 seeds)
    kw_path = _find_first([repo_root / "data/kw_daily.csv", exp_base / "bridge_data/kw_daily.csv"])
    if kw_path is not None:
        kw = pd.read_csv(kw_path, index_col=0)
        fcols = [c for c in kw.columns if c.startswith("f") and kw[c].iloc[:360].notna().mean() >= 0.80]
        kw_x = kw[fcols].ffill().bfill().to_numpy()
        kw_o = kw[fcols].notna().to_numpy()
        results["datasets"]["KW51_Bridge"] = run_benchmark_dataset(
            "KW51 Railway Bridge (11-ch Modal Freq, 3 seeds)",
            kw_x, kw_o, train_end=300, val_end=360, L=90, H=30, min_tr=120,
            periods=(365.25,), seeds=[42, 43, 44], rel_ratio=True,
        )
    else:
        print("[Info] Skipping KW51 Bridge (place kw_daily.csv under data/ to run).", flush=True)

    # 3. ETTh1 (7-ch daily) & ETTh1-OT & ETTh2-OT (3 seeds)
    for ename in ("ETTh1", "ETTh2"):
        ep = _find_first([repo_root / f"data/{ename}.csv", exp_base / f"20261216-aei-dse/kernel/{ename}.csv"])
        if ep is None:
            print(f"[Info] Skipping {ename} (place {ename}.csv under data/ to run).", flush=True)
            continue
        df = pd.read_csv(ep)
        df["day"] = df["date"].str[:10]
        daily = df.groupby("day")[["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]].mean().iloc[1:-1]
        T_e = len(daily)
        tr_end, val_end = int(T_e * 0.6), int(T_e * 0.7)
        if ename == "ETTh1":
            ex = daily.to_numpy()
            results["datasets"]["ETTh1_7ch_daily"] = run_benchmark_dataset(
                "ETTh1 (7-ch Daily, 3 seeds)",
                ex, np.ones_like(ex, dtype=bool), train_end=tr_end, val_end=val_end,
                L=149, H=30, min_tr=220, periods=(365.25, 182.625), seeds=[42, 43, 44],
            )
        ot = daily[["OT"]].to_numpy()
        results["datasets"][f"{ename}_OT_daily"] = run_benchmark_dataset(
            f"{ename}-OT (Daily Oil Temp, 3 seeds)",
            ot, np.ones_like(ot, dtype=bool), train_end=tr_end, val_end=val_end,
            L=149, H=30, min_tr=220, periods=(365.25, 182.625), seeds=[42, 43, 44],
        )

    # 4. Jena Weather (Daily Temp, 2923 days, 3 seeds)
    jp = _find_first([repo_root / "data/jena_daily.csv", exp_base / "20261216-aei-dse/seasonal/jena_daily.csv"])
    if jp is not None:
        df_j = pd.read_csv(jp)
        jx = df_j[["T (degC)"]].ffill().bfill().to_numpy()
        jo = df_j[["T (degC)"]].notna().to_numpy()
        T_j = len(jx)
        results["datasets"]["Jena_Weather_daily"] = run_benchmark_dataset(
            "Jena Weather (Daily Temp, 3 seeds)",
            jx, jo, train_end=int(T_j * 0.6), val_end=int(T_j * 0.7),
            L=149, H=30, min_tr=365, periods=(365.25, 182.625), seeds=[42, 43, 44],
        )
    else:
        print("[Info] Skipping Jena Weather (place jena_daily.csv under data/ to run).", flush=True)

    out_path = repo_root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full PyTorch multi-seed benchmark to {out_path}", flush=True)


if __name__ == "__main__":
    main()
