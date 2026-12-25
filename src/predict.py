"""Phase 6 - rolling predictions on test_data with the final model (run src.train first).

Every test CDM is a prediction point; its features use only CDMs of the same event with
time_to_tca >= its own (same build_features as training).

Outputs:
  outputs/test_predictions_row.csv    one row per test CDM
  outputs/test_predictions_event.csv  prediction from the latest available CDM of each event
  outputs/test_summary.md

Run: python -m src.predict
"""
import json

import joblib
import numpy as np
import pandas as pd

from src import config as C
from src.data import load_raw
from src.features import build_features
from src.models import apply_calibrator, predict_component
from src.report import md_table
from src.thresholds import decide
from src.train import CONFIG_PATH, MODEL_PATH


def main():
    cfg = json.loads(CONFIG_PATH.read_text())
    bundle = joblib.load(MODEL_PATH)
    use_past_risk = cfg["use_past_risk"]

    test = load_raw(C.TEST_CSV, with_target=use_past_risk)   # `risk` only loaded if allowed
    X, names = build_features(test, use_past_risk)
    assert names == cfg["features"], "feature list differs from training"

    proba = apply_calibrator(bundle["calibrator"], predict_component("CLF_cb", bundle["classifier"], X))
    tiers = decide(proba, test["miss_distance"].to_numpy(), cfg["rule"], cfg["thresholds"])
    risk = np.clip(bundle["risk_regressor"].predict(X), cfg["risk_clip"], None)

    rows = pd.DataFrame({
        "event_id": test["event_id"].to_numpy(),
        "time_to_tca": test["time_to_tca"].to_numpy(),
        "predicted_risk": risk,
        "predicted_pc": 10.0 ** risk,
        "prob_safe": proba[:, 0],
        "prob_elevated": proba[:, 1],
        "prob_critical": proba[:, 2],
        "predicted_tier": np.asarray(cfg["tiers"])[tiers],
    })
    assert rows.notna().all().all(), "NaN in predictions"
    assert np.allclose(proba.sum(axis=1), 1.0)
    events = rows.groupby("event_id", sort=True).tail(1).reset_index(drop=True)   # latest CDM per event

    rows.to_csv(C.OUTPUTS_DIR / "test_predictions_row.csv", index=False)
    events.to_csv(C.OUTPUTS_DIR / "test_predictions_event.csv", index=False)

    dist = pd.DataFrame({
        "all test CDMs": rows["predicted_tier"].value_counts(normalize=True),
        "latest CDM per event": events["predicted_tier"].value_counts(normalize=True),
        "events (count)": events["predicted_tier"].value_counts(),
    }).reindex(C.TIERS)
    md = ["# Test predictions summary", "",
          f"- Test rows predicted: {len(rows)}; events: {len(events)}",
          f"- Decision rule: {cfg['rule']}, thresholds {cfg['thresholds']}",
          f"- Latest CDM time_to_tca per event: min {events.time_to_tca.min():.2f} d, median {events.time_to_tca.median():.2f} d",
          "", "Predicted tier distribution:", "", md_table(dist, floatfmt=".3f"), "",
          "Predicted risk (latest CDM per event):", "",
          md_table(events["predicted_risk"].describe().to_frame().T, floatfmt=".3f"), ""]
    (C.OUTPUTS_DIR / "test_summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
