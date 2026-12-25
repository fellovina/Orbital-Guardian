"""Phase 2 - baselines, evaluated at every prediction point and per horizon bucket.

B1 (naive persistence): final risk = latest available risk (USE_PAST_RISK) else latest
    max_risk_estimate; final miss_distance = latest miss_distance; tier = rule(B1 risk, latest md).
B2 (rule-based tier from latest CDM): tier = rule(latest risk, latest md) if USE_PAST_RISK,
    else rule on latest miss_distance only (risk is not an allowed input).

Run: python -m src.baselines   (evaluates both USE_PAST_RISK modes)
"""
import numpy as np
import pandas as pd

from src import config as C
from src.data import add_event_targets, load_raw, risk_tier, select_points
from src.evaluate import by_horizon, confusion, lead_time
from src.report import md_table


def baseline_predictions(pts, use_past_risk):
    """Return {name: dict(pred_tier, pred_risk, pred_log_md)} for B1 and B2."""
    latest_md = pts["miss_distance"].to_numpy()
    latest_log_md = np.log10(latest_md)
    b1_risk_raw = pts[C.TARGET_COL] if use_past_risk else pts["max_risk_estimate"]
    b1_risk = b1_risk_raw.clip(lower=C.RISK_CLIP).to_numpy()
    b2_risk = pts[C.TARGET_COL].to_numpy() if use_past_risk else np.full(len(pts), np.nan)
    return {
        "B1_persistence": dict(pred_tier=risk_tier(b1_risk, latest_md), pred_risk=b1_risk,
                               pred_log_md=latest_log_md),
        "B2_rule_latest": dict(pred_tier=risk_tier(b2_risk, latest_md),
                               pred_risk=None, pred_log_md=latest_log_md),
    }


def main():
    train = add_event_targets(load_raw(C.TRAIN_CSV))
    pts = select_points(train, include_lt2=False)
    print(f"Prediction points: {len(pts)} from {pts.event_id.nunique()} events")

    tables, lead_rows, md = [], [], ["# Baselines (Phase 2)", ""]
    md += ["Evaluated on every prediction point (CDM with time_to_tca >= 2 d, excluding the final CDM). "
           "`latest` = the latest available point per event (exactly the test scenario).", ""]
    for use_past_risk in [False, True]:
        mode = "past_risk_ON" if use_past_risk else "past_risk_OFF"
        for name, p in baseline_predictions(pts, use_past_risk).items():
            t = by_horizon(pts, **p)
            t.insert(0, "model", name)
            t.insert(0, "mode", mode)
            tables.append(t)
            lt, _ = lead_time(pts, p["pred_tier"])
            lead_rows.append({"mode": mode, "model": name, **lt})
            if name == "B2_rule_latest":
                latest = (pts.groupby("event_id").cumcount(ascending=False) == 0).to_numpy()
                md += [f"Confusion matrix, {mode} {name}, latest point:", "",
                       md_table(confusion(pts.y_tier[latest], p["pred_tier"][latest])), ""]
    res = pd.concat(tables, ignore_index=True)
    res.to_csv(C.OUTPUTS_DIR / "baselines_metrics.csv", index=False)
    leads = pd.DataFrame(lead_rows)

    main_cols = ["mode", "model", "horizon", "F2_critical", "recall_Critical", "precision_Critical",
                 "recall_Elevated", "recall_Safe", "macro_F1", "MAE_risk", "MAE_risk_high", "MAE_log_md"]
    md += ["## Overall and latest point", "",
           md_table(res[res.horizon.isin(["overall", "latest"])][main_cols], index=False), ""]
    md += ["## By horizon bucket", "",
           md_table(res[~res.horizon.isin(["overall", "latest"])][main_cols], index=False), ""]
    md += ["## First-warning lead time (true final tier = Critical)", "",
           "median/mean computed over warned events; `warned_lead>=Xd` over all Critical events.", "",
           md_table(leads, index=False), ""]
    md += ["Notes:", "",
           "- With USE_PAST_RISK on, B1 and B2 give identical tiers (clipping at -10 does not move a tier boundary).",
           "- Persistence never changes the miss distance, so it never crosses the 1 km / 5 km boundaries "
           "(cross_caught = 0 by construction); see baselines_metrics.csv for boundary columns.", ""]
    (C.OUTPUTS_DIR / "baselines.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
