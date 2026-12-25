"""Evaluation helpers shared by baselines and models.

All metrics are computed on prediction points (one row per (event, CDM k)).
Expected columns in the points frame: event_id, time_to_tca, y_tier, y_risk, y_log_md,
miss_distance (latest md at the point).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, fbeta_score, precision_recall_fscore_support

from src import config as C

HIGH_RISK = -6.0       # "high-risk events" = true final risk >= -6
MD_BOUNDARIES = [C.CRITICAL_MD, C.ELEVATED_MD]


def tier_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    out = {"F2_critical": fbeta_score(y_true == 2, y_pred == 2, beta=2, zero_division=0),
           "macro_F1": f.mean()}
    for i, t in enumerate(C.TIERS):
        out[f"recall_{t}"] = r[i]
        out[f"precision_{t}"] = p[i]
        out[f"F1_{t}"] = f[i]
    return out


def risk_metrics(y_risk, pred_risk):
    """MAE/MSE of the clipped final risk, on all points and on high-risk points."""
    y, p = np.asarray(y_risk), np.clip(np.asarray(pred_risk), C.RISK_CLIP, None)
    hi = y >= HIGH_RISK
    err = p - y
    return {"MAE_risk": np.abs(err).mean(), "MSE_risk": (err ** 2).mean(),
            "MAE_risk_high": np.abs(err[hi]).mean() if hi.any() else np.nan,
            "MSE_risk_high": (err[hi] ** 2).mean() if hi.any() else np.nan}


def md_metrics(y_log_md, pred_log_md, latest_md):
    """MAE of log10 miss_distance and how well predictions cross the 1 km / 5 km boundaries.

    For each boundary b:
      side_acc     - share of points where prediction is on the same side of b as the final md
      true_cross   - points whose final md is on the other side of b than the latest md
      cross_caught - share of true crossings where the prediction ends on the correct side
      false_cross  - share of non-crossing points where the prediction wrongly crosses b
    """
    y_md, p_md, l_md = 10 ** np.asarray(y_log_md), 10 ** np.asarray(pred_log_md), np.asarray(latest_md)
    out = {"MAE_log_md": np.abs(np.asarray(pred_log_md) - np.asarray(y_log_md)).mean()}
    for b in MD_BOUNDARIES:
        tb, pb, lb = y_md < b, p_md < b, l_md < b
        crossing = tb != lb
        tag = f"{int(b)}m"
        out[f"side_acc_{tag}"] = (pb == tb).mean()
        out[f"true_cross_{tag}"] = int(crossing.sum())
        out[f"cross_caught_{tag}"] = (pb[crossing] == tb[crossing]).mean() if crossing.any() else np.nan
        out[f"false_cross_{tag}"] = (pb[~crossing] != lb[~crossing]).mean()
    return out


def evaluate(pts, pred_tier, pred_risk=None, pred_log_md=None):
    out = {"n_points": len(pts), "n_events": pts["event_id"].nunique()}
    out.update(tier_metrics(pts["y_tier"], pred_tier))
    if pred_risk is not None:
        out.update(risk_metrics(pts["y_risk"], pred_risk))
    if pred_log_md is not None:
        out.update(md_metrics(pts["y_log_md"], pred_log_md, pts["miss_distance"]))
    return out


def horizon_masks(pts):
    """Masks for: all points, latest point per event (= test scenario), each horizon bucket."""
    ttc = pts["time_to_tca"].to_numpy()
    latest = (pts.groupby("event_id").cumcount(ascending=False) == 0).to_numpy()
    masks = {"overall": np.ones(len(pts), bool), "latest": latest}
    for lo, hi in C.HORIZON_BUCKETS:
        masks[f"[{lo}-{hi}d]"] = (ttc >= lo) & (ttc < hi)
    return masks


def by_horizon(pts, pred_tier, pred_risk=None, pred_log_md=None):
    """Metrics for overall / latest point / each horizon bucket -> DataFrame (one row each)."""
    rows = []
    sel = lambda a, m: None if a is None else np.asarray(a)[m]
    for name, m in horizon_masks(pts).items():
        r = evaluate(pts[m], np.asarray(pred_tier)[m], sel(pred_risk, m), sel(pred_log_md, m))
        rows.append({"horizon": name, **r})
    return pd.DataFrame(rows)


def confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return pd.DataFrame(cm, index=[f"true {t}" for t in C.TIERS], columns=[f"pred {t}" for t in C.TIERS])


def lead_time(pts, pred_tier):
    """First-warning lead time for events whose TRUE final tier is Critical.

    Lead time = time_to_tca at the start of the final uninterrupted run of Critical predictions
    that lasts until the event's latest prediction point. 0 warnings -> missed (NaN).
    """
    d = pts[["event_id", "time_to_tca", "y_tier"]].copy()
    d["crit"] = np.asarray(pred_tier) == 2
    d = d[d["y_tier"] == 2]
    leads = {}
    for ev, g in d.groupby("event_id", sort=False):       # rows already sorted by decreasing ttc
        crit, ttc = g["crit"].to_numpy(), g["time_to_tca"].to_numpy()
        if not crit[-1]:
            leads[ev] = np.nan
            continue
        start = len(crit) - 1
        while start > 0 and crit[start - 1]:
            start -= 1
        leads[ev] = ttc[start]
    s = pd.Series(leads, name="lead_days")
    warned = s.notna()
    summary = {"critical_events": len(s), "warned_at_latest_point": warned.mean(),
               "median_lead_days": s.median(), "mean_lead_days": s.mean()}
    for days in [3, 4, 5, 6]:
        summary[f"warned_lead>={days}d"] = (s >= days).mean()
    return summary, s
