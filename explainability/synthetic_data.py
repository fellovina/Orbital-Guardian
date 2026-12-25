"""SYNTHETIC demonstration data and a TEMPORARY Random Forest model.

Everything in this module is synthetic and exists only to exercise the
explainability pipeline until the production model is delivered. The physics
is deliberately simplified (an isotropic Gaussian collision-probability
approximation) and the feature set, preprocessing and performance are NOT
representative of the production model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .feature_metadata import RISK_PLACEHOLDER
from .telemetry import TIER_NAMES, build_early_features, final_labels_for_evaluation

SYNTHETIC_LABEL = "SYNTHETIC DATA - for demonstration only"
HARD_BODY_RADIUS_M = 15.0


def _log10_pc(miss_m: np.ndarray, sigma_m: np.ndarray) -> np.ndarray:
    """Simplified isotropic 2-D Gaussian Pc, as log10, floored at the -30 placeholder."""
    log_pc = (
        np.log10(HARD_BODY_RADIUS_M**2 / (2 * sigma_m**2))
        - (miss_m**2 / (2 * sigma_m**2)) / np.log(10)
    )
    return np.maximum(log_pc, RISK_PLACEHOLDER)


def generate_synthetic_cdms(n_events: int = 600, seed: int = 0) -> pd.DataFrame:
    """Generate a SYNTHETIC CDM table (one row per CDM) for ``n_events`` encounters.

    ``event_id`` runs from 0 in every call, mirroring the competition data where
    IDs restart between train and test.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for eid in range(n_events):
        final_md = 10 ** rng.uniform(2.0, 4.5)
        bias = rng.normal(0.0, 1.0)
        speed = rng.uniform(1_000, 15_000)
        c0, t0 = rng.uniform(20, 300), rng.uniform(5, 60)
        f10, ap = rng.uniform(70, 200), rng.uniform(2, 60)
        direction = rng.normal(size=3) * np.array([0.3, 1.0, 1.0])
        direction /= np.linalg.norm(direction)

        n = int(rng.integers(4, 19))
        times = np.sort(rng.uniform(0.05, 7.0, n))[::-1]
        times[0] = rng.uniform(3.0, 7.0)
        times[-1] = rng.uniform(0.05, 1.0)
        times = np.sort(times)[::-1]

        frac = times / 7.0
        md = final_md * np.exp(bias * frac + rng.normal(0, 0.15, n))
        c_sig = c0 * (0.3 + 1.5 * frac) * np.exp(rng.normal(0, 0.05, n))
        t_sig = t0 * (0.3 + 1.5 * frac) * np.exp(rng.normal(0, 0.05, n))
        sigma = np.sqrt(c_sig**2 + t_sig**2)
        risk = _log10_pc(md, sigma)
        max_risk = np.maximum(np.log10(HARD_BODY_RADIUS_M**2 / (md**2 * np.e)), risk)

        for k in range(n):
            pos = md[k] * direction
            rows.append({
                "event_id": eid,
                "time_to_tca": times[k],
                "miss_distance": md[k],
                "relative_speed": speed + rng.normal(0, 5),
                "relative_position_r": pos[0],
                "relative_position_t": pos[1],
                "relative_position_n": pos[2],
                "c_sigma_r": c_sig[k],
                "t_sigma_r": t_sig[k],
                "risk": risk[k],
                "max_risk_estimate": max_risk[k],
                "F10": f10 + rng.normal(0, 2),
                "AP": max(0.0, ap + rng.normal(0, 3)),
            })
    return pd.DataFrame(rows)


@dataclass
class SyntheticSplit:
    """One SYNTHETIC dataset split. ``labels`` are for training/evaluation only."""

    cdms: pd.DataFrame      # all CDMs, including late ones (display shows only permitted)
    features: pd.DataFrame  # leak-free early features, indexed by event_id
    labels: pd.DataFrame    # final_* outcome columns, indexed by event_id - NEVER model inputs


def make_split(n_events: int, seed: int) -> SyntheticSplit:
    cdms = generate_synthetic_cdms(n_events, seed)
    features = build_early_features(cdms)
    labels = final_labels_for_evaluation(cdms).loc[features.index]
    return SyntheticSplit(cdms, features, labels)


def train_demo_model(features: pd.DataFrame, final_tier: pd.Series, seed: int = 0) -> RandomForestClassifier:
    """Train the TEMPORARY multiclass Random Forest (Safe / Elevated / Critical).

    Trained on a DataFrame so ``feature_names_in_`` records the column order.
    """
    model = RandomForestClassifier(
        n_estimators=150, max_depth=8, min_samples_leaf=3, class_weight="balanced",
        random_state=seed, n_jobs=-1,
    )
    model.fit(features, final_tier.loc[features.index])
    return model


def build_demo(n_train: int = 600, n_test: int = 150, seed: int = 0):
    """Return ``(model, train_split, test_split)`` for the SYNTHETIC demo.

    Train and test are generated independently and their event IDs overlap on
    purpose; they are never joined.
    """
    train = make_split(n_train, seed)
    test = make_split(n_test, seed + 1000)
    model = train_demo_model(train.features, train.labels["final_tier"], seed)
    if set(model.classes_) != set(TIER_NAMES):
        raise RuntimeError(f"Synthetic training data did not contain all tiers: {list(model.classes_)}")
    return model, train, test
