"""Phase 4 - train model components out-of-fold, assemble models, compare with baselines.

Models (all on the same event-level folds, both USE_PAST_RISK modes, with and without
event weighting):
  M1   tier = rule(R_abs risk, LATEST miss_distance)
  M1b  tier = rule(R_abs risk, PREDICTED final miss_distance)   (D = best distance component)
  M2   tier = argmax of class-weighted multiclass LightGBM; probabilities calibrated
  M3   tier = rule(R_delta risk, LATEST miss_distance)           (USE_PAST_RISK only)
  M3b  tier = rule(R_delta risk, PREDICTED final miss_distance)  (USE_PAST_RISK only)
  M4   CatBoost version of the best of the above

Run: python -m src.experiments M1 M1b M2 ...   (OOF component predictions are cached in
data/processed/oof/, the report is regenerated from everything cached)
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from src import config as C
from src.baselines import baseline_predictions
from src.data import risk_tier
from src.evaluate import by_horizon, confusion, lead_time
from src.models import calibrate_oof, load_training_points, oof_component, to_prediction
from src.report import md_table

OOF_DIR = C.PROCESSED_DIR / "oof"
MODES = {"past_risk_OFF": False, "past_risk_ON": True}
WEIGHTINGS = {"event_w": True, "no_w": False}

# which components each model needs; "D" = best distance component (chosen on OOF MAE)
MODEL_SPECS = {
    "M1": {"risk": "R_abs"},
    "M1b": {"risk": "R_abs", "md": "D"},
    "M2": {"clf": "CLF"},
    "M3": {"risk": "R_delta"},
    "M3b": {"risk": "R_delta", "md": "D"},
    "M4": {"clf": "CLF_cb"},   # CatBoost version of M2 (best Critical average precision at the latest point)
}
PAST_RISK_ONLY = {"M3", "M3b"}
DISTANCE_COMPONENTS = ["D_abs", "D_delta"]


def oof_path(mode, comp, weighting):
    return OOF_DIR / f"{mode}__{comp}__{weighting}.npy"


def get_oof(mode, comp, weighting, data):
    """Load cached OOF predictions or train them."""
    path = oof_path(mode, comp, weighting)
    if path.exists():
        return np.load(path)
    pts, X, _, folds = data
    t0 = time.time()
    raw = oof_component(comp, X, pts, folds, WEIGHTINGS[weighting])
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, raw)
    print(f"  trained {mode} {comp} {weighting} in {time.time() - t0:.0f}s")
    return raw


def best_distance(mode, weighting, pts, data):
    maes = {}
    for comp in DISTANCE_COMPONENTS:
        p = to_prediction(comp, get_oof(mode, comp, weighting, data), pts)["pred_log_md"]
        maes[comp] = np.abs(p - pts["y_log_md"].to_numpy()).mean()
    return min(maes, key=maes.get), maes


def assemble(model, mode, weighting, pts, data):
    """Return dict(pred_tier, pred_risk, pred_log_md, proba) for a model."""
    spec = dict(MODEL_SPECS[model])
    out = {"pred_risk": None, "pred_log_md": None, "proba": None}
    if spec.get("md") == "D":
        spec["md"], _ = best_distance(mode, weighting, pts, data)
    if "clf" in spec:
        raw = get_oof(mode, spec["clf"], weighting, data)
        out["proba"] = calibrate_oof(raw, pts["y_tier"].to_numpy(), data[3])
        out["pred_tier"] = raw.argmax(axis=1)           # class-weighted decision
        out["proba_raw"] = raw
        return out
    out["pred_risk"] = to_prediction(spec["risk"], get_oof(mode, spec["risk"], weighting, data), pts)["pred_risk"]
    md = pts["miss_distance"].to_numpy()
    if "md" in spec:
        out["pred_log_md"] = to_prediction(spec["md"], get_oof(mode, spec["md"], weighting, data), pts)["pred_log_md"]
        md = 10 ** out["pred_log_md"]
    out["pred_tier"] = risk_tier(out["pred_risk"], md)
    return out


def available_models(mode, requested):
    return [m for m in requested if not (m in PAST_RISK_ONLY and not MODES[mode])]


def components_of(model):
    spec = MODEL_SPECS[model]
    comps = [v for v in spec.values() if v != "D"]
    return comps + (DISTANCE_COMPONENTS if spec.get("md") == "D" else [])


def is_cached(mode, model):
    return all(oof_path(mode, c, w).exists() for c in components_of(model) for w in WEIGHTINGS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=[], help="models to train (cached ones are reused)")
    args = ap.parse_args()

    all_rows, lead_rows, md = [], [], ["# Phase 4 - models vs baselines (out-of-fold)", ""]
    md += ["All numbers are out-of-fold on the 5 event-level folds (same folds for every model). "
           "`overall` = all prediction points (>= 2 d), `latest` = latest point per event (test scenario). "
           "`event_w` = sample weight 1/(points per event); `no_w` = unweighted.", ""]
    for mode, use_past_risk in MODES.items():
        data = load_training_points(use_past_risk)
        pts = data[0]
        y = pts["y_tier"].to_numpy()
        for model in available_models(mode, args.models):
            for w in WEIGHTINGS:
                for comp in components_of(model):
                    get_oof(mode, comp, w, data)
        md += [f"## {mode}", ""]

        results = {}
        for name, p in baseline_predictions(pts, use_past_risk).items():
            results[(name, "-")] = p
        trained = [m for m in available_models(mode, list(MODEL_SPECS)) if is_cached(mode, m)]
        for model in trained:
            for w in WEIGHTINGS:
                results[(model, w)] = assemble(model, mode, w, pts, data)

        for (model, w), p in results.items():
            t = by_horizon(pts, p["pred_tier"], p["pred_risk"], p["pred_log_md"])
            t.insert(0, "weighting", w)
            t.insert(0, "model", model)
            t.insert(0, "mode", mode)
            all_rows.append(t)
            lt, _ = lead_time(pts, p["pred_tier"])
            lead_rows.append({"mode": mode, "model": model, "weighting": w, **lt})

        res = pd.concat([r for r in all_rows if r["mode"].iat[0] == mode], ignore_index=True)
        cols = ["model", "weighting", "F2_critical", "recall_Critical", "precision_Critical",
                "recall_Elevated", "recall_Safe", "macro_F1", "MAE_risk", "MAE_risk_high", "MAE_log_md"]
        for h in ["overall", "latest"]:
            md += [f"### {h}", "", md_table(res[res.horizon == h][cols], index=False), ""]

        # horizon table: F2 and MAE per bucket, one row per model (event weighting) + baselines
        hz = res[~res.horizon.isin(["overall", "latest"])]
        hz = hz[hz.weighting.isin(["-", "event_w"])]
        for metric in ["F2_critical", "macro_F1", "MAE_risk", "MAE_log_md"]:
            piv = hz.pivot_table(index="model", columns="horizon", values=metric, sort=False)
            piv = piv[[f"[{lo}-{hi}d]" for lo, hi in C.HORIZON_BUCKETS]]
            if piv.notna().any().any():
                md += [f"### {metric} by horizon (event_w)", "", md_table(piv.dropna(how="all")), ""]

        # distance component choice and boundary crossing (M1b requirement)
        if "M1b" in trained:
            for w in WEIGHTINGS:
                choice, maes = best_distance(mode, w, pts, data)
                md += [f"- Distance component ({w}): OOF MAE log10 md " +
                       ", ".join(f"{k}={v:.4f}" for k, v in maes.items()) + f" -> **{choice}**"]
            bcols = ["model", "horizon", "MAE_log_md", "side_acc_1000m", "true_cross_1000m", "cross_caught_1000m",
                     "false_cross_1000m", "side_acc_5000m", "true_cross_5000m", "cross_caught_5000m", "false_cross_5000m"]
            bt = res[res.model.isin(["B1_persistence", "M1b"]) & res.weighting.isin(["-", "event_w"])][bcols]
            md += ["", "### Distance prediction: MAE and 1 km / 5 km boundary crossing (event_w)", "",
                   "`cross_caught` = among points whose final md is on the other side of the boundary than the "
                   "latest md, share predicted on the correct side; `false_cross` = among non-crossing points, "
                   "share where the prediction wrongly crosses.", "", md_table(bt, index=False), ""]

        if "M2" in trained:
            for w in WEIGHTINGS:
                p = results[("M2", w)]
                cal = {"weighting": w,
                       "logloss_raw": log_loss(y, p["proba_raw"]), "logloss_calibrated": log_loss(y, p["proba"]),
                       "brier_crit_raw": brier_score_loss(y == 2, p["proba_raw"][:, 2]),
                       "brier_crit_calibrated": brier_score_loss(y == 2, p["proba"][:, 2])}
                md += [f"- M2 calibration ({w}): " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else v
                                                                 for k, v in cal.items())]
            md += [""]

        lt_tab = pd.DataFrame([r for r in lead_rows if r["mode"] == mode]).drop(columns="mode")
        md += ["### First-warning lead time (true final tier Critical)", "", md_table(lt_tab, index=False), ""]

        best = res[(res.horizon == "overall") & (res.weighting != "-")].sort_values("F2_critical").iloc[-1]
        p = results[(best.model, best.weighting)]
        latest = (pts.groupby("event_id").cumcount(ascending=False) == 0).to_numpy()
        md += [f"Confusion matrix of best model by overall F2 ({best.model}, {best.weighting}), latest point:", "",
               md_table(confusion(y[latest], p["pred_tier"][latest])), ""]

    pd.concat(all_rows, ignore_index=True).to_csv(C.OUTPUTS_DIR / "phase4_metrics.csv", index=False)
    pd.DataFrame(lead_rows).to_csv(C.OUTPUTS_DIR / "phase4_lead_time.csv", index=False)
    (C.OUTPUTS_DIR / "phase4_models.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
