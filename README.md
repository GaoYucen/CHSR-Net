# CHSR-Net: Causal Hierarchical Seasonal-Spatial Residual Network

Official PyTorch implementation for the paper:
**"CHSR-Net: Causal Hierarchical Seasonal-Spatial Residual Network for Long-Horizon Bridge and Physical-Monitoring Forecasting"**
*Hui Gao, Xuening Wang, Yueling Xu, Shuhao Zhang, Xueqing Zhang, and Yucen Gao\**

## Overview
CHSR-Net is a strictly causal, linear-complexity ($O(CL)$) forecasting framework tailored for low-sample, non-stationary daily physical-sensor streams (such as bridge structural health monitoring and thermally driven telemetry):
- **Train-Only Robust IQR Scaling**: Resists test-time variance shifts without look-ahead leakage or seasonal amplitude distortion.
- **Route A (Causal RLS Harmonic Prior + Automatic OOS Gate & Regime-Shift Guard)**: Models annual/semi-annual cycles causally while automatically disabling periodic extrapolation during structural retrofitting.
- **Route B (7-Day-Increment Spatial Factorization + $O(CL)$ Zero-Init Multi-Scale Residual Blocks)**: Separates common-mode and local deviations and reconstructs offline sensor anchors during 3--30-day telemetry blackouts.
- **Distribution-Free 90% Split-Conformal Prediction Intervals**: Delivers calibrated intervals with Pareto-optimal sharpness.

## Repository Structure
- `code/models/chsr_net.py`: Core causal harmonic basis, OOS skill gate, spatial weights, and conformal utilities.
- `code/train_chsr_torch.py`: Unified compact PyTorch implementations of CHSR-Net and 6 neural baselines (`DLinear`, `Autoformer`, `TimesNet`, `PatchTST`, `iTransformer`, `TimeMixer`).
- `code/run_chsr_benchmark.py`: Multi-seed chronological evaluation, moving-block bootstrap CIs, and HAC Diebold--Mariano tests.
- `code/eval_dse_diagnostics.py`: 90% split-conformal Winkler score comparison, 3--30-day sensor-dropout stress tests, and hyperparameter sensitivity diagnostics.
- `scripts/plot_chsr_figures.py`: Publication-grade vector figure generator.

## Quick Start
```bash
pip install -r requirements.txt
python code/train_chsr_torch.py
python code/eval_dse_diagnostics.py
```

## Public Benchmarks
- **KW51 Railway Bridge**: Publicly available on Zenodo (`10.5281/zenodo.3745914`).
- **ETTh1 / ETTh2 & Jena Weather**: Publicly available standard time-series benchmarks aggregated to daily resolution.
- **Hongfu Bridge**: Proprietary infrastructure-owner monitoring records are omitted due to confidentiality agreements.
