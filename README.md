# Collision Risk Predictor (Autonomous SG 2026 — AI & Aerospace, Challenge #1)

Model-only pipeline that predicts the final collision risk (log10 Pc) and risk tier
(Safe / Elevated / Critical) of a conjunction event, refreshed at every CDM (rolling forecast).
Results and explanation: [outputs/model_report.md](outputs/model_report.md).

## Setup
```bash
brew install libomp            # required by LightGBM on macOS
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```
Raw data: `data/raw/train_data.csv`, `data/raw/test_data.csv` (never modified).

## Reproduce the final model
```bash
.venv/bin/python -m src.train     # OOF evaluation, final training -> models/, outputs/model_report.md
.venv/bin/python -m src.predict   # outputs/test_predictions_row.csv, outputs/test_predictions_event.csv
```

## Pipeline modules
| Module | Purpose |
|---|---|
| `src/config.py` | paths, allowed columns, flags (`USE_PAST_RISK`, `INCLUDE_LT2_POINTS`), constants |
| `src/data.py` | loading, tier rule, final-CDM targets, prediction points |
| `src/features.py` | rolling (expanding-window) features, one function for train and test |
| `src/evaluate.py` | metrics, per-horizon tables, first-warning lead time |
| `src/models.py` | event-level folds, LightGBM / CatBoost components, OOF training, calibration |
| `src/thresholds.py` | F2-optimal decision rules, cross-fitted thresholds |
| `src/train.py`, `src/predict.py` | final training + report, test predictions |
| `src/audit.py`, `src/baselines.py`, `src/leakage_audit.py`, `src/experiments.py`, `src/tune.py`, `src/optimize.py` | phase 1–5 analyses |
