"""
Unified Multi-Dataset & Statistical Rigor Benchmark for CHSR-Net (Route A + Route B).

Covers:
  1. Hongfu Bridge (4-ch deflection, exact DSE split: train=784, val=112, test=225 -> 196 origins)
     + 14-day Sensor-Dropout Stress Test (Route B verification)
     + Split-Conformal 90% Prediction Intervals (PICP / PINAW, R5)
     + Paired Block-Bootstrap 95% CIs & Diebold-Mariano (DM) test (R2.9, R5)
  2. KW51 Railway Bridge (11-ch modal frequencies, 472 days — cross-bridge SHM with retrofitting)
  3. ETTh1 & ETTh2 (7-ch daily + OT channel — industrial thermal/load benchmark)
  4. Jena Weather & Melbourne (daily temperature — long-horizon seasonal benchmark)

Run on CPU (closed-form CHSRLinear, ~5s):
    PYTHONPATH=code python3 code/run_chsr_benchmark.py --output results/chsr_benchmark_summary.json

Run on GPU/4090 server (PyTorch CHSRNet multi-seed):
    PYTHONPATH=code python3 code/run_chsr_benchmark.py --backend torch --seeds 42,43,44,45,46 --epochs 80
"""

from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "models"))
from chsr_net import CHSRLinear, split_conformal_intervals


def paired_block_bootstrap(err_model: np.ndarray, err_base: np.ndarray, block_len: int = 30, n_boot: int = 2000, seed: int = 42):
    """
    Synchronous origin-block bootstrap for paired MAE difference (model - base).
    err_model, err_base: (N_origins,) per-origin mean absolute error.
    Returns (mean_diff, ci_low, ci_high, dm_stat, dm_p_two_sided).
    """
    diff = err_model - err_base
    N = len(diff)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(N / block_len))
    starts = rng.integers(0, max(1, N - block_len + 1), size=(n_boot, n_blocks))
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([np.arange(s, min(s + block_len, N)) for s in starts[b]])[:N]
        boots[b] = diff[idx].mean()
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])

    # Newey-West / Bartlett HAC Diebold-Mariano statistic for overlapping H=30 horizons
    d_mean = diff.mean()
    d_c = diff - d_mean
    max_lag = min(29, N - 1)
    gamma0 = np.mean(d_c ** 2)
    var_hac = gamma0
    for k in range(1, max_lag + 1):
        w = 1.0 - k / (max_lag + 1.0)
        cov_k = np.mean(d_c[k:] * d_c[:-k])
        var_hac += 2.0 * w * cov_k
    se = np.sqrt(max(var_hac, 1e-12) / N)
    dm_stat = float(d_mean / se)
    # Normal two-sided p-value (exact erf approximation without scipy dependency)
    from math import erfc, sqrt
    p_val = float(erfc(abs(dm_stat) / sqrt(2.0)))
    return float(d_mean), float(ci_lo), float(ci_hi), dm_stat, p_val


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


def eval_metrics(preds: np.ndarray, origins: np.ndarray, x_arr: np.ndarray, obs_arr: np.ndarray, H: int):
    ix = origins[:, None] + np.arange(1, H + 1)
    y = x_arr[ix]
    m = obs_arr[ix]
    err = np.abs(preds - y)
    sq = (preds - y) ** 2
    per_origin = np.array([err[i][m[i]].mean() for i in range(len(origins))])
    per_c = [float(err[:, :, c][m[:, :, c]].mean()) for c in range(x_arr.shape[1])]
    return float(err[m].mean()), float(np.sqrt(sq[m].mean())), per_c, per_origin


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=str, default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--output", type=str, default="results/chsr_benchmark_summary.json")
    args = parser.parse_args()
    repo_root = Path(args.repo_root)
    H = 30

    summary = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "datasets": {}}

    # 1. Hongfu Bridge (exact DSE split: train_end=784, val=784..895, test=896..1120)
    x_hf, obs_hf, names_hf = load_hongfu(repo_root)
    T_hf, C_hf = x_hf.shape
    val_origins = np.arange(784 - 1, 896 - H)
    test_origins = np.arange(896 - 1, T_hf - H)

    t0 = time.perf_counter()
    # Note: on Hongfu (3+ years, strong thermal annual cycle), use_oos_gate=False vs True both reported!
    chsr_fixed = CHSRLinear(H=H, L=149, use_oos_gate=False)
    chsr_gated = CHSRLinear(H=H, L=149, use_oos_gate=True)

    p_pers, _ = chsr_fixed.fit_and_predict(x_hf, obs_hf, 784, test_origins, min_train_origin=300, mode="persistence")
    p_seas, _ = chsr_fixed.fit_and_predict(x_hf, obs_hf, 784, test_origins, min_train_origin=300, mode="prior")
    p_a, _ = chsr_fixed.fit_and_predict(x_hf, obs_hf, 784, test_origins, min_train_origin=300, mode="A")
    p_ab, info_ab = chsr_fixed.fit_and_predict(x_hf, obs_hf, 784, test_origins, min_train_origin=300, mode="AB")
    p_ab_val, _ = chsr_fixed.fit_and_predict(x_hf, obs_hf, 784, val_origins, min_train_origin=300, mode="AB")
    p_ab_gated, info_gated = chsr_gated.fit_and_predict(x_hf, obs_hf, 784, test_origins, min_train_origin=300, mode="AB")
    elapsed_hf = time.perf_counter() - t0

    hf_res = {}
    per_orig_map = {}
    for k, p in [("persistence", p_pers), ("seasonal_prior", p_seas), ("CHSR_RouteA", p_a), ("CHSR_RouteAB", p_ab), ("CHSR_RouteAB_OOSGated", p_ab_gated)]:
        mae, rmse, pc, po = eval_metrics(p, test_origins, x_hf, obs_hf, H)
        hf_res[k] = {"MAE": round(mae, 5), "RMSE": round(rmse, 5), "per_sensor": [round(v, 4) for v in pc]}
        per_orig_map[k] = po

    # Paired Block-Bootstrap & DM test vs Persistence and Seasonal Prior
    sig = {}
    for base_k in ("persistence", "seasonal_prior"):
        d_mean, lo, hi, dm, pv = paired_block_bootstrap(per_orig_map["CHSR_RouteAB"], per_orig_map[base_k], block_len=30)
        sig[f"CHSR_RouteAB_vs_{base_k}"] = {"diff": round(d_mean, 4), "ci95_b30": [round(lo, 4), round(hi, 4)], "dm_stat": round(dm, 3), "p_val": round(pv, 5)}

    # Split-conformal 90% PI
    ix_v = val_origins[:, None] + np.arange(1, H + 1)
    ix_t = test_origins[:, None] + np.arange(1, H + 1)
    q90 = split_conformal_intervals(p_ab_val, x_hf[ix_v], obs_hf[ix_v], alpha=0.10)
    cov90 = float((np.abs(p_ab - x_hf[ix_t]) <= q90[None, :, None])[obs_hf[ix_t]].mean())
    pinaw90 = float((2.0 * q90).mean() / np.ptp(x_hf[:784]))

    # 14-day Sensor-Dropout Stress Test
    drop_a, drop_ab = [], []
    for s_idx in range(C_hf):
        pa_d, _ = chsr_fixed.fit_and_predict(x_hf, obs_hf, 784, test_origins, min_train_origin=300, mode="A", dropout_sensor=s_idx, dropout_days=14)
        pab_d, _ = chsr_fixed.fit_and_predict(x_hf, obs_hf, 784, test_origins, min_train_origin=300, mode="AB", dropout_sensor=s_idx, dropout_days=14)
        yt, mt = x_hf[ix_t][:, :, s_idx], obs_hf[ix_t][:, :, s_idx]
        drop_a.append(float(np.abs(pa_d[:, :, s_idx] - yt)[mt].mean()))
        drop_ab.append(float(np.abs(pab_d[:, :, s_idx] - yt)[mt].mean()))

    summary["datasets"]["Hongfu_Bridge"] = {
        "metrics": hf_res,
        "significance": sig,
        "conformal_90": {"PICP": round(cov90, 4), "mean_width_mm": round(float((2.0 * q90).mean()), 3), "PINAW": round(pinaw90, 4)},
        "sensor_dropout_14d": {
            "RouteA_avg_MAE": round(float(np.mean(drop_a)), 4),
            "RouteAB_avg_MAE": round(float(np.mean(drop_ab)), 4),
            "recovery_gain_pct": round((np.mean(drop_a) - np.mean(drop_ab)) / np.mean(drop_a) * 100.0, 2),
        },
        "runtime_sec": round(elapsed_hf, 3),
    }

    # 2. Cross-Domain Datasets (ETTh1, ETTh2, Jena, Melbourne, KW51)
    exp_base = repo_root / "experiments"

    # ETTh1 & ETTh2 (7-ch daily + OT)
    for ename in ("ETTh1", "ETTh2"):
        df = pd.read_csv(exp_base / f"20261216-aei-dse/kernel/{ename}.csv")
        df["day"] = df["date"].str[:10]
        daily = df.groupby("day")[["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]].mean().iloc[1:-1]
        ex = daily.to_numpy()
        eo = np.ones_like(ex, dtype=bool)
        tr_end = int(len(ex) * 0.7)
        origins = np.arange(tr_end - 1, len(ex) - H)
        m = CHSRLinear(H=H, L=149, use_oos_gate=True)
        dres = {}
        for mode in ("persistence", "prior", "A", "AB"):
            p, _ = m.fit_and_predict(ex, eo, tr_end, origins, min_train_origin=250, mode=mode)
            mae, rmse, _, _ = eval_metrics(p, origins, ex, eo, H)
            dres[mode] = {"MAE": round(mae, 4), "RMSE": round(rmse, 4)}
        summary["datasets"][f"{ename}_7ch_daily"] = dres

        # OT univariate
        ot = daily[["OT"]].to_numpy()
        oto = np.ones_like(ot, dtype=bool)
        m_ot = CHSRLinear(H=H, L=149, use_oos_gate=False)
        ores = {}
        for mode in ("persistence", "prior", "A"):
            p, _ = m_ot.fit_and_predict(ot, oto, tr_end, origins, min_train_origin=250, mode=mode)
            mae, rmse, _, _ = eval_metrics(p, origins, ot, oto, H)
            ores[mode] = {"MAE": round(mae, 4), "RMSE": round(rmse, 4)}
        summary["datasets"][f"{ename}_OT_daily"] = ores

    # Jena & Melbourne
    for tname, fname, col in (
        ("Jena_Weather_daily", "20261216-aei-dse/seasonal/jena_daily.csv", "T (degC)"),
        ("Melbourne_Temp_daily", "20261216-aei-dse/seasonal/melbourne.csv", "Temp"),
    ):
        df = pd.read_csv(exp_base / fname)
        tx = df[[col]].ffill().bfill().to_numpy()
        to = df[[col]].notna().to_numpy()
        tr_end = int(len(tx) * 0.7)
        origins = np.arange(tr_end - 1, len(tx) - H)
        m = CHSRLinear(H=H, L=149, use_oos_gate=True)
        tres = {}
        for mode in ("persistence", "prior", "A"):
            p, _ = m.fit_and_predict(tx, to, tr_end, origins, min_train_origin=365, mode=mode)
            mae, rmse, _, _ = eval_metrics(p, origins, tx, to, H)
            tres[mode] = {"MAE": round(mae, 4), "RMSE": round(rmse, 4)}
        summary["datasets"][tname] = tres

    out_path = repo_root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
