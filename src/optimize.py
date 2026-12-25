"""Phase 5b - optimisation on out-of-fold predictions (train only; test is never touched).

Steps (both USE_PAST_RISK modes unless noted):
  1. Tuned M4 (CatBoost multiclass with outputs/best_params.json), OOF on the same folds.
  2. Feature importance (past_risk_OFF): CatBoost gain-type importance + permutation importance
     (drop in Critical average precision on the validation fold). Features whose permutation
     importance is negative are removed; the reduced set is kept only if the OOF score improves.
  3. Simple ensembles: average of calibrated probabilities of tuned M4 with (a) the LightGBM
     classifier M2 and (b) regressor-derived probabilities (cross-fitted multinomial logistic
     regression on predicted final risk + predicted final log10 md + latest log10 md).
     Kept only if the OOF score improves.
  4. Decision rules (src.thresholds): model-only (T1), union (T1 or latest md < T2), and the
     distance-only baseline (tuned T2) - all with CROSS-FITTED thresholds (headline numbers);
     "optimistic" thresholds tuned on all OOF are reported as a note only.
  5. Experiment (past_risk_OFF): INCLUDE_LT2_POINTS - also train on points < 2 d, evaluate on >= 2 d.
Selection criterion everywhere: cross-fitted OOF F2-Critical over all prediction points.

Run: python -m src.optimize
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, fbeta_score

from src import config as C
from src.baselines import baseline_predictions
from src.evaluate import by_horizon, confusion, lead_time
from src.models import (calibrate_oof, load_training_points, oof_component, predict_component,
                        to_prediction)
from src.report import md_table
from src.thresholds import cross_fitted, decide, tune

OOF_DIR = C.PROCESSED_DIR / "oof"
MODES = {"past_risk_OFF": False, "past_risk_ON": True}
PERM_REPEATS = 2


def tuned_params():
    return json.loads((C.OUTPUTS_DIR / "best_params.json").read_text())["params"]


def cached_oof(mode, tag, compute):
    path = OOF_DIR / f"{mode}__{tag}__event_w.npy"
    if not path.exists():
        OOF_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, compute())
    return np.load(path)


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
def feature_importance(X, pts, folds, features, models):
    """Gain-type (CatBoost PredictionValuesChange) + permutation importance per feature."""
    rng = np.random.default_rng(C.RANDOM_STATE)
    y_crit = (pts["y_tier"].to_numpy() == 2)
    gain = np.mean([m.get_feature_importance() for m in models], axis=0)
    perm = {f: [] for f in features}
    for f, model in enumerate(models):
        va = folds == f
        Xv = X.loc[va, features].reset_index(drop=True)
        base = average_precision_score(y_crit[va], predict_component("CLF_cb", model, Xv)[:, 2])
        for feat in features:
            for _ in range(PERM_REPEATS):
                Xp = Xv.copy()
                Xp[feat] = Xv[feat].to_numpy()[rng.permutation(len(Xv))]
                ap = average_precision_score(y_crit[va], predict_component("CLF_cb", model, Xp)[:, 2])
                perm[feat].append(base - ap)
    return pd.DataFrame({"feature": features, "gain": gain,
                         "perm_AP_drop_mean": [np.mean(perm[f]) for f in features],
                         "perm_AP_drop_std": [np.std(perm[f]) for f in features]}
                        ).sort_values("perm_AP_drop_mean", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Probability sources
# ---------------------------------------------------------------------------
def regressor_proba(mode, pts, folds):
    """Cross-fitted multinomial LR on regressor outputs -> class probabilities."""
    r = to_prediction("R_abs", np.load(OOF_DIR / f"{mode}__R_abs__event_w.npy"), pts)["pred_risk"]
    d = to_prediction("D_delta", np.load(OOF_DIR / f"{mode}__D_delta__event_w.npy"), pts)["pred_log_md"]
    Z = np.column_stack([r, d, np.log10(pts["miss_distance"].to_numpy())])
    y = pts["y_tier"].to_numpy()
    out = np.zeros((len(pts), 3))
    for f in range(C.N_FOLDS):
        m = folds == f
        out[m] = LogisticRegression(max_iter=1000).fit(Z[~m], y[~m]).predict_proba(Z[m])
    return out


# ---------------------------------------------------------------------------
# Candidate evaluation
# ---------------------------------------------------------------------------
def evaluate_candidate(proba, rule, pts, folds):
    md, y = pts["miss_distance"].to_numpy(), pts["y_tier"].to_numpy()
    tiers, per_fold = cross_fitted(proba, md, y, folds, rule)
    th_all = tune(proba, md, y, rule)
    optimistic = fbeta_score(y == 2, decide(proba, md, rule, th_all) == 2, beta=2)
    return tiers, th_all, optimistic, per_fold


def f2_crossfit(proba, rule, pts, folds):
    tiers, *_ = evaluate_candidate(proba, rule, pts, folds)
    return fbeta_score(pts["y_tier"].to_numpy() == 2, tiers == 2, beta=2)


def run_mode(mode, use_past_risk, state, md_out):
    pts, X, names, folds = load_training_points(use_past_risk)
    y = pts["y_tier"].to_numpy()
    params = tuned_params()
    md_out += [f"## {mode}", ""]

    # 1. tuned M4 ------------------------------------------------------------
    models_holder = {}

    def train_tuned():
        oof, models = oof_component("CLF_cb", X, pts, folds, True, params, return_models=True)
        models_holder["models"] = models
        return oof

    raw_tuned = cached_oof(mode, "CLF_cb_tuned", train_tuned)
    p_tuned = calibrate_oof(raw_tuned, y, folds)

    # 2. feature importance + removal (decided in past_risk_OFF, reused in ON) --
    features = names
    if mode == "past_risk_OFF":
        fi_path = C.OUTPUTS_DIR / "feature_importance.csv"
        if not fi_path.exists():
            if "models" not in models_holder:   # OOF was cached: refit fold models once
                _, models_holder["models"] = oof_component("CLF_cb", X, pts, folds, True, params, return_models=True)
            feature_importance(X, pts, folds, names, models_holder["models"]).to_csv(fi_path, index=False)
        fi = pd.read_csv(fi_path)
        state["harmful"] = fi.loc[fi["perm_AP_drop_mean"] < 0, "feature"].tolist()
        md_out += ["### Feature importance (tuned M4, mean over folds)", "",
                   "Permutation importance = drop in Critical average precision when the feature is shuffled "
                   "in the validation fold (2 repeats x 5 folds).", "",
                   md_table(fi.head(20), index=False, floatfmt=".4g"), "",
                   f"Features with negative permutation importance ({len(state['harmful'])}): "
                   f"{', '.join(state['harmful']) or 'none'}", ""]
    reduced = [f for f in names if f not in state["harmful"]]
    if state["harmful"]:
        raw_fs = cached_oof(mode, "CLF_cb_tuned_fs",
                            lambda: oof_component("CLF_cb", X[reduced], pts, folds, True, params))
        p_fs = calibrate_oof(raw_fs, y, folds)
        if mode == "past_risk_OFF":
            full, red = f2_crossfit(p_tuned, "union", pts, folds), f2_crossfit(p_fs, "union", pts, folds)
            state["keep_reduced"] = red > full
            md_out += [f"- Cross-fitted F2 (union rule): all {len(names)} features = {full:.4f}, "
                       f"without harmful features ({len(reduced)}) = {red:.4f} -> "
                       f"**{'use reduced set' if state['keep_reduced'] else 'keep all features'}**", ""]
        if state["keep_reduced"]:
            p_tuned, raw_tuned, features = p_fs, raw_fs, reduced

    # 3. probability sources + ensembles --------------------------------------
    p_m2 = calibrate_oof(np.load(OOF_DIR / f"{mode}__CLF__event_w.npy"), y, folds)
    p_m4 = calibrate_oof(np.load(OOF_DIR / f"{mode}__CLF_cb__event_w.npy"), y, folds)
    p_reg = regressor_proba(mode, pts, folds)
    sources = {"M4 (Phase 4 params)": p_m4, "M4-tuned": p_tuned,
               "ENS(M4-tuned+M2)": (p_tuned + p_m2) / 2, "ENS(M4-tuned+REG)": (p_tuned + p_reg) / 2}

    # 4. decision rules ---------------------------------------------------------
    rows, horizon_tables, lead_rows, cand = [], [], [], {}
    b2 = baseline_predictions(pts, use_past_risk)["B2_rule_latest"]["pred_tier"]
    cand["B2 rule (fixed 1 km / 5 km)"] = (b2, None, np.nan, "fixed")
    t, th, opt, _ = evaluate_candidate(None, "distance", pts, folds)
    cand["Distance-only (tuned T2)"] = (t, th, opt, "distance")
    cand["M4 argmax (Phase 4)"] = (np.load(OOF_DIR / f"{mode}__CLF_cb__event_w.npy").argmax(1), None, np.nan, "argmax")
    for src, proba in sources.items():
        for rule in ["model", "union"]:
            t, th, opt, _ = evaluate_candidate(proba, rule, pts, folds)
            cand[f"{src} | {rule}"] = (t, th, opt, rule)
    for name, (tiers, th, opt, rule) in cand.items():
        h = by_horizon(pts, tiers)
        h.insert(0, "candidate", name)
        h.insert(0, "mode", mode)
        horizon_tables.append(h)
        lt, _ = lead_time(pts, tiers)
        lead_rows.append({"candidate": name, **lt})
        ov, la = h[h.horizon == "overall"].iloc[0], h[h.horizon == "latest"].iloc[0]
        rows.append({"candidate": name, "F2_crit (cross-fit)": ov.F2_critical,
                     "F2_crit optimistic": opt, "F2_crit latest": la.F2_critical,
                     "recall_Crit": ov.recall_Critical, "prec_Crit": ov.precision_Critical,
                     "recall_Elev": ov.recall_Elevated, "recall_Safe": ov.recall_Safe,
                     "macro_F1": ov.macro_F1, "macro_F1 latest": la.macro_F1,
                     "T1": th["T1"] if th else np.nan, "T2": th["T2"] if th else np.nan,
                     "TE": th.get("TE", np.nan) if th else np.nan})
    table = pd.DataFrame(rows)
    md_out += ["### Candidates (thresholds cross-fitted; `F2_crit optimistic` = thresholds tuned and "
               "scored on the same OOF points, for reference only)", "",
               md_table(table, index=False, floatfmt=".4g"), "",
               "T1/T2/TE shown = thresholds tuned on ALL OOF points (used for the final model).", ""]

    # choose best probability-based candidate; ensembles must beat M4-tuned to be kept
    model_rows = table[table.candidate.str.contains(r"\|")].set_index("candidate")
    best = model_rows["F2_crit (cross-fit)"].idxmax()
    for rule in ["model", "union"]:
        for ens in ["ENS(M4-tuned+M2)", "ENS(M4-tuned+REG)"]:
            gain = model_rows.at[f"{ens} | {rule}", "F2_crit (cross-fit)"] - model_rows.at[f"M4-tuned | {rule}", "F2_crit (cross-fit)"]
            md_out.append(f"- {ens} vs M4-tuned ({rule} rule): {gain:+.4f} F2 -> {'improves' if gain > 0 else 'not kept'}")
    md_out += ["", f"**Best in {mode}: {best}** (cross-fitted F2 {model_rows.at[best, 'F2_crit (cross-fit)']:.4f})", ""]

    hz = pd.concat(horizon_tables, ignore_index=True)
    show = ["B2 rule (fixed 1 km / 5 km)", "Distance-only (tuned T2)", "M4 argmax (Phase 4)", best]
    piv = hz[hz.candidate.isin(show)].pivot_table(index="candidate", columns="horizon", values="F2_critical", sort=False)
    md_out += ["### F2-Critical by horizon (cross-fitted)", "",
               md_table(piv[["overall", "latest"] + [f"[{lo}-{hi}d]" for lo, hi in C.HORIZON_BUCKETS]].loc[show]), ""]
    leads = pd.DataFrame(lead_rows).set_index("candidate").loc[show].reset_index()
    md_out += ["### First-warning lead time", "", md_table(leads, index=False), ""]
    latest = (pts.groupby("event_id").cumcount(ascending=False) == 0).to_numpy()
    md_out += [f"Confusion matrix ({best}), latest point:", "",
               md_table(confusion(y[latest], cand[best][0][latest])), ""]

    state["results"][mode] = {"best": best, "table": table, "horizon": hz, "features": features,
                              "rule": cand[best][3], "thresholds": cand[best][1],
                              "f2": model_rows.at[best, "F2_crit (cross-fit)"]}
    return pts, X, folds, features, params


def lt2_experiment(features, params, rule, md_out):
    """Train also on < 2 d points (and events that only have < 2 d CDMs); evaluate on >= 2 d."""
    pts_all, X_all, _, folds_all = load_training_points(False, include_lt2=True)
    eval_mask = pts_all["time_to_tca"].to_numpy() >= C.MIN_TTC_DAYS
    raw = cached_oof("past_risk_OFF", "CLF_cb_tuned_lt2",
                     lambda: oof_component("CLF_cb", X_all[features], pts_all, folds_all, True, params,
                                           eval_mask=eval_mask))
    pts = pts_all[eval_mask].reset_index(drop=True)
    pts["weight"] = 1.0 / pts.groupby("event_id")["event_id"].transform("size")
    folds = folds_all[eval_mask]
    p = calibrate_oof(raw[eval_mask], pts["y_tier"].to_numpy(), folds)
    f2 = f2_crossfit(p, rule, pts, folds)
    md_out += ["## Experiment: INCLUDE_LT2_POINTS (past_risk_OFF)", "",
               f"Training points: {len(pts_all)} (incl. {(~eval_mask).sum()} points < 2 d from "
               f"{pts_all.event_id.nunique()} events); evaluated on the same {len(pts)} points >= 2 d.", "",
               f"- Cross-fitted F2-Critical ({rule} rule): **{f2:.4f}**", ""]
    return pts, f2


def main():
    state = {"harmful": [], "keep_reduced": False, "results": {}}
    md_out = ["# Phase 5 - optimisation (out-of-fold, train only)", ""]
    bp = json.loads((C.OUTPUTS_DIR / "best_params.json").read_text())
    md_out += [f"Optuna: {bp['n_trials']} trials, objective = {bp['objective']}, best value {bp['best_value']:.4f}.",
               f"Tuned params: `{bp['params']}`", ""]
    for mode, upr in MODES.items():
        pts, X, folds, features, params = run_mode(mode, upr, state, md_out)
        print(f"{mode}: best = {state['results'][mode]['best']} F2 = {state['results'][mode]['f2']:.4f}", flush=True)
        if mode == "past_risk_OFF":
            ref_pts = pts

    off = state["results"]["past_risk_OFF"]
    lt2_pts, lt2_f2 = lt2_experiment(off["features"], tuned_params(), off["rule"], md_out)
    assert (lt2_pts["row_index"].to_numpy() == ref_pts["row_index"].to_numpy()).all()
    # compare with the same model (tuned M4, same features and rule) trained on >= 2 d points only
    tab = off["table"].set_index("candidate")
    ref_f2 = tab.at[f"M4-tuned | {off['rule']}", "F2_crit (cross-fit)"]
    md_out += [f"- Same model trained on >= 2 d points only: **{ref_f2:.4f}** -> "
               f"{'INCLUDE_LT2_POINTS helps' if lt2_f2 > ref_f2 else 'INCLUDE_LT2_POINTS does not help; keep False'}", ""]

    pd.concat([r["horizon"] for r in state["results"].values()], ignore_index=True).to_csv(
        C.OUTPUTS_DIR / "phase5_metrics_by_horizon.csv", index=False)
    pd.concat([r["table"].assign(mode=m) for m, r in state["results"].items()], ignore_index=True).to_csv(
        C.OUTPUTS_DIR / "phase5_candidates.csv", index=False)
    chosen = {
        "use_past_risk": False,
        "candidate": off["best"],
        "rule": off["rule"],
        "thresholds_from_all_oof": off["thresholds"],
        "cv_f2_critical_crossfit": off["f2"],
        "features": off["features"],
        "catboost_params": tuned_params(),
        "event_weighting": True,
        "include_lt2_points": bool(lt2_f2 > ref_f2),
        "note": "USE_PAST_RISK kept False (input rule unclear); past_risk_ON results reported in phase5_optimization.md",
    }
    (C.OUTPUTS_DIR / "chosen_config.json").write_text(json.dumps(chosen, indent=2, default=float))
    (C.OUTPUTS_DIR / "phase5_optimization.md").write_text("\n".join(md_out))
    print("\n".join(md_out))


if __name__ == "__main__":
    main()
