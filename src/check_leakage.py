"""Empirical leakage check for the rolling features.

For a random sample of (event, CDM k) points we rebuild the features using ONLY CDMs 1..k
(all later CDMs physically removed) and verify they equal the features computed on the full
data. If any feature used a future CDM, the two would differ.

Also checks that no target column (final risk / final miss_distance / tier) is a feature.

Run: python -m src.check_leakage
"""
import numpy as np
import pandas as pd

from src import config as C
from src.data import TARGET_COLUMNS, add_event_targets, load_raw
from src.features import build_features

N_SAMPLES = 300


def check(df, use_past_risk, rng):
    X_full, names = build_features(df, use_past_risk)
    assert not set(names) & (set(TARGET_COLUMNS) | {C.TARGET_COL})
    # pick random rows; truncate their events right after that row
    rows = rng.choice(len(df), size=N_SAMPLES, replace=False)
    pos_in_event = df.groupby("event_id").cumcount().to_numpy()
    keep = np.zeros(len(df), bool)
    targets = {}
    for r in rows:
        ev = df["event_id"].iat[r]
        targets[ev] = max(targets.get(ev, -1), pos_in_event[r])
    for ev, k in targets.items():
        keep |= (df["event_id"].to_numpy() == ev) & (pos_in_event <= k)
    truncated = df[keep]
    X_trunc, _ = build_features(truncated, use_past_risk)
    # compare the LAST row of every truncated event (the prediction point) with the full-data row
    last_idx = truncated.groupby("event_id").tail(1).index
    a = X_full.loc[last_idx, names]
    b = X_trunc.loc[last_idx, names]
    num = [n for n in names if n != "c_object_type"]
    equal = np.isclose(a[num].to_numpy(float), b[num].to_numpy(float), rtol=1e-9, atol=1e-9, equal_nan=True)
    bad = [num[j] for j in np.where(~equal.all(axis=0))[0]]
    assert (a["c_object_type"].astype(str) == b["c_object_type"].astype(str)).all()
    return len(last_idx), bad


def main():
    rng = np.random.default_rng(C.RANDOM_STATE)
    train = add_event_targets(load_raw(C.TRAIN_CSV))
    for use_past_risk in [False, True]:
        n, bad = check(train, use_past_risk, rng)
        mode = "past_risk_ON" if use_past_risk else "past_risk_OFF"
        assert not bad, f"{mode}: features depend on future CDMs: {bad}"
        print(f"{mode}: OK - {n} truncated prediction points, features identical to full-data features")
    print("No target columns among features. Leakage check passed.")


if __name__ == "__main__":
    main()
