"""Data loading and risk-tier logic."""
import numpy as np
import pandas as pd

from src import config as C


def load_raw(path, with_target=True):
    """Load only the allowed columns (+ risk), sorted by event and decreasing time_to_tca."""
    cols = C.ALLOWED_COLS + ([C.TARGET_COL] if with_target else [])
    df = pd.read_csv(path, usecols=cols)
    df = df.sort_values(["event_id", "time_to_tca"], ascending=[True, False])
    return df.reset_index(drop=True)


def risk_tier(risk, miss_distance):
    """Vectorised tier rule. Returns int array: 0=Safe, 1=Elevated, 2=Critical.

    Evaluated in order: Critical, then Elevated, else Safe.
    NaN risk is treated as 'no risk information' (only miss_distance decides).
    """
    risk = np.asarray(risk, dtype=float)
    md = np.asarray(miss_distance, dtype=float)
    with np.errstate(invalid="ignore"):
        critical = (risk >= C.CRITICAL_RISK) | (md < C.CRITICAL_MD)
        elevated = ((risk >= C.ELEVATED_RISK) & (risk < C.CRITICAL_RISK)) | (
            (md >= C.CRITICAL_MD) & (md <= C.ELEVATED_MD)
        )
    return np.select([critical, elevated], [2, 1], default=0)


def final_cdm(df):
    """The final CDM (smallest time_to_tca) of every event."""
    return df.groupby("event_id", sort=True).tail(1).set_index("event_id")


# Columns holding event-level TARGET information. They are attached to every row for
# convenience but must NEVER be used as features (src.features asserts this).
TARGET_COLUMNS = ["final_risk", "final_md", "final_ttc", "y_risk", "y_log_md", "y_tier", "is_final"]


def add_event_targets(df):
    """Attach the final-CDM targets of each event to all of its rows (train only)."""
    fin = final_cdm(df)
    tier = pd.Series(risk_tier(fin[C.TARGET_COL], fin["miss_distance"]), index=fin.index)
    out = df.copy()
    out["final_risk"] = out["event_id"].map(fin[C.TARGET_COL])
    out["final_md"] = out["event_id"].map(fin["miss_distance"])
    out["final_ttc"] = out["event_id"].map(fin["time_to_tca"])
    out["y_risk"] = out["final_risk"].clip(lower=C.RISK_CLIP)       # regression target
    out["y_log_md"] = np.log10(out["final_md"])                      # M1b distance target
    out["y_tier"] = out["event_id"].map(tier).astype(int)            # classification target
    out["is_final"] = out.groupby("event_id").cumcount(ascending=False) == 0
    return out


def select_points(df, include_lt2=False):
    """Prediction points: every CDM except the event's final one, with time_to_tca >= 2
    (optionally also < 2). Adds `weight` = 1 / number of points in the event."""
    mask = ~df["is_final"]
    if not include_lt2:
        mask &= df["time_to_tca"] >= C.MIN_TTC_DAYS
    pts = df[mask].copy()
    pts["weight"] = 1.0 / pts.groupby("event_id")["event_id"].transform("size")
    return pts.reset_index(drop=True)
