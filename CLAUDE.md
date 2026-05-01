# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

**IoT-Based Supply Chain Monitoring with Machine Learning for Backorder Prediction.** Single-file Python research script — no packages, no multi-module structure.

## Run

```
pip install -r requirements.txt
python iot.py
```

Outputs go to `./output/` (auto-created). All plots saved as PNG at 300 DPI.

## Dependencies

| Package | Version |
|---------|---------|
| pandas | 2.0.0 |
| numpy | 1.24.0 |
| matplotlib | 3.7.0 |
| seaborn | 0.12.0 |
| scikit-learn | 1.3.0 |
| xgboost | 2.0.0 |
| statsmodels | 0.14.0 |

Requires Python 3.8+. No testing framework, no linting, no Docker.

## Architecture

- **Single entry point**: `iot.py` — no imports needed, runs end-to-end.
- **Two independent parts**:
  - **Part 1** — IoT analysis (`bdt_mba_supplychain_dataset_2024.csv`, 500 rows):
    - EDA, ML risk models (RF + XGBoost), IsolationForest anomaly detection, ARIMA(5,1,0) forecasting, cost-benefit analysis.
  - **Part 2** — Backorder prediction (`Training_BOP.csv` → `Testing_BOP.csv`, 1.7M / 242K rows):
    - Train/Val split on training set only; final evaluation on held-out test set.
- **CRITICAL BOP rule**: `Training_BOP.csv` and `Testing_BOP.csv` must NEVER be concatenated. Drop `sku` column (ID, not a feature). Drop rows where `went_on_backorder` is NaN BEFORE encoding.

## Key Design Decisions

- `XGBClassifier(scale_pos_weight)` instead of SMOTE for class imbalance — avoids synthetic sample generation overhead on 1.69M rows.
- Median imputation (train-derived) applied to both train and test to avoid leakage.
- IsolationForest contamination=0.1 (labeled as "anomaly" vs "normal", mapped from -1/1).
- ARIMA(5,1,0) with ADF pre-test; forecast is 24 steps ahead; risk bands are ±1.5 units.