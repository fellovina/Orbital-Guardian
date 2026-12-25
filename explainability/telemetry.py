"""Early-CDM telemetry handling: cutoff filtering, leak-free feature engineering,
and the risk-tier definition.

These helpers are a reference implementation. The ML team may use their own
feature pipeline; the explainer only requires the final, ordered feature vector.
Whatever pipeline is used must respect the same rules:

* only CDMs with ``time_to_tca >= 2`` days are used;
* trends are computed from permitted early CDMs only;
* ``event_id`` is a grouping key within ONE dataset (it restarts between train
  and test, so never concatenate/join the two on it).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .exceptions import DataLeakageError, FeatureValidationError
from .feature_metadata import EARLY_CUTOFF_DAYS, RISK_PLACEHOLDER, is_forbidden_feature

TIER_NAMES: tuple[str, str, str] = ("Safe", "Elevated", "Critical")

#: Per-CDM columns that are aggregated into ``latest_<col>`` features by default.
DEFAULT_LATEST_COLUMNS: tuple[str, ...] = (
    "time_to_tca", "miss_distance", "relative_speed",
    "relative_position_r", "relative_position_t", "relative_position_n",
    "c_sigma_r", "t_sigma_r", "risk", "max_risk_estimate", "F10", "AP",
)


def assign_risk_tier(risk_log10_pc: float, miss_distance_m: float) -> str:
    """Return the tier for one (log10 Pc, miss distance) pair with severity precedence.

    * Critical: Pc >= 1e-4 OR miss distance < 1,000 m
    * Elevated: 1e-6 <= Pc < 1e-4 OR 1,000 m <= miss distance <= 5,000 m
    * Safe:     Pc < 1e-6 AND miss distance > 5,000 m

    ``risk = -30`` is a placeholder for near-zero probability and falls below 1e-6.
    """
    if risk_log10_pc >= -4 or miss_distance_m < 1_000:
        return "Critical"
    if risk_log10_pc >= -6 or miss_distance_m <= 5_000:
        return "Elevated"
    return "Safe"


def filter_early_cdms(
    cdms: pd.DataFrame,
    cutoff_days: float = EARLY_CUTOFF_DAYS,
    time_col: str = "time_to_tca",
) -> pd.DataFrame:
    """Return only CDMs with ``time_col >= cutoff_days``; drop future-outcome columns.

    Raises
    ------
    FeatureValidationError
        If ``time_col`` is missing or contains NaN (the cutoff cannot be enforced).
    """
    if time_col not in cdms.columns:
        raise FeatureValidationError(f"CDM history must contain '{time_col}' to enforce the 2-day cutoff.")
    if cdms[time_col].isna().any():
        raise FeatureValidationError(f"'{time_col}' contains missing values; cannot enforce the cutoff.")
    outcome_cols = [c for c in cdms.columns if is_forbidden_feature(c)]
    return cdms.loc[cdms[time_col] >= cutoff_days].drop(columns=outcome_cols).copy()


def build_early_features(
    cdms: pd.DataFrame,
    group_col: str = "event_id",
    latest_columns: Sequence[str] = DEFAULT_LATEST_COLUMNS,
    cutoff_days: float = EARLY_CUTOFF_DAYS,
) -> pd.DataFrame:
    """Build one leak-free feature row per event from a single dataset's CDMs.

    The cutoff filter is always applied first, so later CDMs can never influence
    any feature (including trends). Events without any permitted CDM are dropped.

    Returns a DataFrame indexed by ``group_col`` (the identifier is the index,
    not a column, so it cannot be mistaken for a feature) with columns:
    ``latest_<col>`` for each col in ``latest_columns``, ``min_miss_distance``,
    ``delta_miss_distance``, ``delta_risk``, ``n_early_cdms``.
    """
    if group_col not in cdms.columns:
        raise FeatureValidationError(f"CDM data must contain the grouping column '{group_col}'.")
    early = filter_early_cdms(cdms, cutoff_days)
    missing = [c for c in (*latest_columns, "miss_distance", "risk") if c not in early.columns]
    if missing:
        raise FeatureValidationError(f"CDM data is missing required columns: {sorted(set(missing))}")

    # Chronological order = decreasing time_to_tca.
    early = early.sort_values([group_col, "time_to_tca"], ascending=[True, False])
    g = early.groupby(group_col, sort=True)
    first, last = g.first(), g.last()

    feats = pd.DataFrame(index=last.index)
    for col in latest_columns:
        feats[f"latest_{col}"] = last[col]
    feats["min_miss_distance"] = g["miss_distance"].min()
    feats["delta_miss_distance"] = last["miss_distance"] - first["miss_distance"]
    feats["delta_risk"] = last["risk"] - first["risk"]
    feats["n_early_cdms"] = g.size().astype(float)
    return feats


def final_labels_for_evaluation(cdms: pd.DataFrame, group_col: str = "event_id") -> pd.DataFrame:
    """Derive final outcome labels from the LAST CDM of each event.

    EVALUATION / TRAINING-LABEL USE ONLY. The returned columns (``final_*``) are
    forbidden as model inputs and are rejected by the explainer.
    """
    last = cdms.sort_values([group_col, "time_to_tca"], ascending=[True, False]).groupby(group_col).last()
    out = pd.DataFrame(index=last.index)
    out["final_risk_log10_pc"] = last["risk"]
    out["final_miss_distance_m"] = last["miss_distance"]
    out["final_tier"] = [assign_risk_tier(r, m) for r, m in zip(last["risk"], last["miss_distance"])]
    return out


def summarize_early_history(
    cdm_history: pd.DataFrame | None,
    cutoff_days: float = EARLY_CUTOFF_DAYS,
    columns: Sequence[str] | None = None,
) -> dict:
    """JSON-friendly summary of an encounter's permitted early CDMs (display only).

    Later CDMs are excluded (and counted), outcome columns are dropped. The
    history is never used to compute predictions or SHAP values.
    """
    if cdm_history is None:
        return {"provided": False}
    if not isinstance(cdm_history, pd.DataFrame):
        raise FeatureValidationError("cdm_history must be a pandas DataFrame.")
    early = filter_early_cdms(cdm_history, cutoff_days).sort_values("time_to_tca", ascending=False)
    keep = [c for c in (columns or early.columns) if c in early.columns and c != "event_id"]
    records = early[keep].replace({np.nan: None}).to_dict(orient="records")
    return {
        "provided": True,
        "cutoff_days": cutoff_days,
        "n_permitted_cdms": int(len(early)),
        "n_excluded_late_cdms": int(len(cdm_history) - len(early)),
        "latest_permitted_time_to_tca_days": float(early["time_to_tca"].min()) if len(early) else None,
        "columns": keep,
        "records": records,
        "contains_risk_placeholder": bool(
            "risk" in early.columns and np.isclose(early["risk"], RISK_PLACEHOLDER).any()
        ),
    }


def assert_feature_vector_is_early(features: pd.Series, cutoff_days: float = EARLY_CUTOFF_DAYS) -> None:
    """Raise if a time-to-TCA feature shows the vector was built from post-cutoff CDMs."""
    for name in ("time_to_tca", "latest_time_to_tca"):
        if name in features.index and pd.notna(features[name]) and float(features[name]) < cutoff_days:
            raise DataLeakageError(
                f"Feature '{name}' = {float(features[name]):g} days is below the {cutoff_days:g}-day "
                "cutoff: this feature vector was built using CDMs that are not permitted."
            )