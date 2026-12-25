"""Phase 6 - train the final model on all training data and write the model report.

Final pipeline (USE_PAST_RISK = False):
  * Tier + probabilities: CatBoost multiclass (Optuna-tuned, outputs/best_params.json), event
    weighting, calibrated with a multinomial logistic regression fitted on all OOF predictions.
    Critical rule chosen between "model" (prob_critical >= T1) and "union"
    (prob_critical >= T1 OR latest miss_distance < T2) by cross-fitted OOF F2-Critical.
    Thresholds T1 / T2 / TE for the final model are tuned on ALL OOF train predictions.
  * predicted_risk: LightGBM regressor on the clipped final risk (M1 component).

Headline metrics are out-of-fold with CROSS-FITTED calibration and thresholds.

Run: python -m src.train
"""
import json

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score

from src import config as C
from src.baselines import baseline_predictions
from src.data import add_event_targets, final_cdm, load_raw, risk_tier
from src.evaluate import by_horizon, confusion, lead_time
from src.models import (apply_calibrator, calibrate_oof, fit_calibrator, fit_component,
                        load_training_points, oof_component, to_prediction)
from src.optimize import evaluate_candidate
from src.report import md_table
from src.thresholds import tune

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OOF_DIR = C.PROCESSED_DIR / "oof"
MODE = "past_risk_OFF"
MODEL_PATH = C.MODELS_DIR / "final_model.joblib"
CONFIG_PATH = C.MODELS_DIR / "final_config.json"
HORIZONS = [f"[{lo}-{hi}d]" for lo, hi in C.HORIZON_BUCKETS]
COLORS = {"model": "#2a78d6", "baseline": "#eb6834", "baseline2": "#1baf7a"}


def cached_oof(tag, compute):
    path = OOF_DIR / f"{MODE}__{tag}__event_w.npy"
    if not path.exists():
        OOF_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, compute())
    return np.load(path)


def plot_horizon(hz, path):
    """Two panels (separate y-axes): F2-Critical and MAE of risk vs horizon, model vs baselines."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(HORIZONS))
    panels = [("F2_critical", "F2-Critical (higher is better)",
               [("Final model", "model"), ("B2 rule (1 km / 5 km)", "baseline"), ("Distance-only, tuned T2", "baseline2")]),
              ("MAE_risk", "MAE of final risk, log10 Pc (lower is better)",
               [("Final model", "model"), ("B1 persistence", "baseline")])]
    for ax, (metric, title, series) in zip(axes, panels):
        for name, color in series:
            vals = hz[hz.model == name].set_index("horizon").loc[HORIZONS, metric].to_numpy()
            ax.plot(x, vals, marker="o", markersize=6, linewidth=2, color=COLORS[color], label=name)
            if color != "baseline2":   # selective end labels (the tuned-distance line ends next to the model's)
                ax.annotate(f"{vals[-1]:.2f}", (x[-1], vals[-1]), textcoords="offset points", xytext=(8, 0),
                            va="center", fontsize=9, color="#52514e")
        ax.set_xticks(x, [h.strip("[]") for h in HORIZONS])
        ax.set_xlabel("Days to TCA at prediction time")
        ax.set_title(title, fontsize=11, loc="left", color="#0b0b0b")
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.set_xlim(-0.3, len(x) - 0.4)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Out-of-fold metrics by prediction horizon (train, 5-fold by event)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


def main():
    bp = json.loads((C.OUTPUTS_DIR / "best_params.json").read_text())
    params = bp["params"]
    pts, X, names, folds = load_training_points(use_past_risk=False)
    y = pts["y_tier"].to_numpy()
    md = pts["miss_distance"].to_numpy()
    all_idx = np.arange(len(pts))

    # ---- OOF predictions of the final components (same folds as Phases 4-5) ------------
    raw = cached_oof("CLF_cb_tuned", lambda: oof_component("CLF_cb", X, pts, folds, True, params))
    risk_oof = to_prediction("R_abs", cached_oof("R_abs", lambda: oof_component("R_abs", X, pts, folds, True)), pts)["pred_risk"]
    p_cf = calibrate_oof(raw, y, folds)

    # ---- choose the Critical rule by cross-fitted F2 ------------------------------------
    cands = {}
    for rule in ["model", "union"]:
        tiers, _, optimistic, per_fold = evaluate_candidate(p_cf, rule, pts, folds)
        cands[rule] = {"tiers": tiers, "optimistic": optimistic, "per_fold": per_fold,
                       "f2": fbeta_score(y == 2, tiers == 2, beta=2)}
    rule = max(cands, key=lambda r: cands[r]["f2"])
    print(f"cross-fitted F2: model={cands['model']['f2']:.4f} union={cands['union']['f2']:.4f} -> {rule}")

    # ---- final calibrator + thresholds from ALL OOF train predictions -------------------
    calibrator = fit_calibrator(raw, y)
    thresholds = tune(apply_calibrator(calibrator, raw), md, y, rule)

    # ---- retrain on all prediction points -------------------------------------------------
    clf = fit_component("CLF_cb", X, pts, y, all_idx, True, params)
    reg = fit_component("R_abs", X, pts, pts["y_risk"].to_numpy(), all_idx, True)
    C.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"classifier": clf, "risk_regressor": reg, "calibrator": calibrator}, MODEL_PATH)
    config = {"use_past_risk": False, "features": names, "rule": rule,
              "thresholds": {k: float(v) for k, v in thresholds.items() if k != "F2"},
              "catboost_params": params, "event_weighting": True,
              "risk_clip": C.RISK_CLIP, "tiers": C.TIERS}
    CONFIG_PATH.write_text(json.dumps(config, indent=2))
    print(f"saved {MODEL_PATH} and {CONFIG_PATH}; thresholds={config['thresholds']}")

    # ---- evaluation tables (all out-of-fold) -----------------------------------------------
    b = baseline_predictions(pts, use_past_risk=False)
    dist_tiers, dist_th, dist_opt, _ = evaluate_candidate(None, "distance", pts, folds)
    m4_phase4 = np.load(OOF_DIR / f"{MODE}__CLF_cb__event_w.npy").argmax(1)
    other = "union" if rule == "model" else "model"
    systems = {
        "Final model": dict(pred_tier=cands[rule]["tiers"], pred_risk=risk_oof),
        f"Tuned M4, {other} rule": dict(pred_tier=cands[other]["tiers"], pred_risk=risk_oof),
        "M4 argmax (Phase 4)": dict(pred_tier=m4_phase4, pred_risk=None),
        "B1 persistence": dict(pred_tier=b["B1_persistence"]["pred_tier"], pred_risk=b["B1_persistence"]["pred_risk"]),
        "B2 rule (1 km / 5 km)": dict(pred_tier=b["B2_rule_latest"]["pred_tier"], pred_risk=None),
        "Distance-only, tuned T2": dict(pred_tier=dist_tiers, pred_risk=None),
    }
    hz_rows, lead_rows = [], []
    for name, p in systems.items():
        t = by_horizon(pts, p["pred_tier"], p["pred_risk"])
        t.insert(0, "model", name)
        hz_rows.append(t)
        lt, _ = lead_time(pts, p["pred_tier"])
        lead_rows.append({"model": name, **lt})
    hz = pd.concat(hz_rows, ignore_index=True)
    hz.to_csv(C.OUTPUTS_DIR / "metrics_by_horizon.csv", index=False)
    plot_horizon(hz, C.OUTPUTS_DIR / "metrics_by_horizon.png")
    leads = pd.DataFrame(lead_rows)

    # ---- report ------------------------------------------------------------------------------
    train_all = add_event_targets(load_raw(C.TRAIN_CSV))
    fin = final_cdm(train_all)
    via_risk = fin["risk"].to_numpy() >= C.CRITICAL_RISK
    via_md = fin["miss_distance"].to_numpy() < C.CRITICAL_MD
    n_crit = int((risk_tier(fin["risk"], fin["miss_distance"]) == 2).sum())
    importance = pd.DataFrame({"feature": names, "importance": clf.get_feature_importance()}
                              ).sort_values("importance", ascending=False).head(15)
    p4 = pd.read_csv(C.OUTPUTS_DIR / "phase4_metrics.csv")
    latest = (pts.groupby("event_id").cumcount(ascending=False) == 0).to_numpy()

    def row(name, h):
        r = hz[(hz.model == name) & (hz.horizon == h)].iloc[0]
        return r

    main_cols = ["F2_critical", "recall_Critical", "precision_Critical", "F1_Critical",
                 "recall_Elevated", "precision_Elevated", "F1_Elevated",
                 "recall_Safe", "precision_Safe", "F1_Safe", "macro_F1",
                 "MAE_risk", "MSE_risk", "MAE_risk_high", "MSE_risk_high"]
    tab = {h: hz[hz.horizon == h].set_index("model")[main_cols] for h in ["overall", "latest"]}
    f2_piv = hz.pivot_table(index="model", columns="horizon", values="F2_critical", sort=False)[["overall", "latest"] + HORIZONS]
    mae_piv = hz.pivot_table(index="model", columns="horizon", values="MAE_risk", sort=False)[["overall", "latest"] + HORIZONS].dropna()
    macro_piv = hz.pivot_table(index="model", columns="horizon", values="macro_F1", sort=False)[["overall", "latest"] + HORIZONS]
    m1b = p4[(p4["mode"] == MODE) & (p4.weighting.isin(["-", "event_w"])) & (p4.model.isin(["B1_persistence", "M1b"]))]
    m1b = m1b[["model", "horizon", "MAE_log_md", "cross_caught_1000m", "false_cross_1000m", "cross_caught_5000m", "false_cross_5000m"]]
    on_off = p4[(p4.horizon.isin(["overall", "latest"])) & (p4.weighting.isin(["-", "event_w"])) &
                (p4.model.isin(["B2_rule_latest", "M1", "M2", "M3", "M4"]))]
    on_off = on_off.pivot_table(index=["model"], columns=["mode", "horizon"], values="F2_critical", sort=False)
    on_off.columns = [f"{m} {h}" for m, h in on_off.columns]
    fr = row("Final model", "overall")
    fl = row("Final model", "latest")
    b2o, b2l = row("B2 rule (1 km / 5 km)", "overall"), row("B2 rule (1 km / 5 km)", "latest")
    dto = row("Distance-only, tuned T2", "overall")
    final_lead = leads.set_index("model").loc["Final model"]
    b2_lead = leads.set_index("model").loc["B2 rule (1 km / 5 km)"]
    th = config["thresholds"]
    rule_txt = (f"Critical if prob_critical >= {th['T1']:.3f} OR latest miss_distance < {th['T2']:.0f} m"
                if rule == "union" else f"Critical if prob_critical >= {th['T1']:.3f}")

    md = [
        "# Collision risk predictor - model report",
        "",
        "Autonomous SG 2026, AI & Aerospace track, Challenge #1 (ESA Kelvins Collision Avoidance data).",
        "",
        "## Task framing",
        "",
        "- One sample = one (event, CDM k) pair. Features for point k use **only CDMs 1..k** "
        "(time_to_tca >= that of CDM k). The target is the risk / tier of the event's **final CDM**.",
        f"- Prediction points: every CDM with time_to_tca >= 2 days except the final CDM: "
        f"**{len(pts)} points from {pts.event_id.nunique()} events**. 1,212 events have no CDM >= 2 d and "
        "18 more have only their final CDM >= 2 d; these are dropped (see outputs/audit.md).",
        "- Validation: 5 event-level folds, stratified on the final tier (all points of an event stay in one "
        "fold), random_state = 42. Every number below is out-of-fold. Test data was used once, for the final predictions.",
        "- Leakage audit (outputs/leakage_audit.md): naive point-by-point recomputation, final-CDM perturbation, "
        "shuffle and truncation tests all pass.",
        "",
        "## Key insight: Critical is driven by miss distance",
        "",
        f"Of the **{n_crit}** training events whose final tier is Critical, **{int((~via_risk & via_md).sum())}** are "
        f"Critical only because miss_distance < 1 km, **{int((via_risk & via_md).sum())}** because of both "
        f"conditions, and only **{int((via_risk & ~via_md).sum())}** because risk >= -4 alone. Predicting the "
        "final tier is therefore mostly about predicting whether the final miss distance falls below 1 km "
        "(and 5 km for Elevated), not about predicting log10 Pc. A risk regressor converted to a tier "
        "(M1) reproduces the latest-CDM rule exactly, because its predictions almost never cross -6 or -4.",
        "",
        "## Chosen configuration",
        "",
        f"- **Tier and probabilities:** CatBoost multiclass classifier on {len(names)} rolling features, "
        f"Optuna-tuned (`{params}`), sample weight = 1/(points per event) x class weight^"
        f"{params['class_weight_power']:.2f}, probabilities calibrated by multinomial logistic regression on OOF predictions.",
        f"- **Decision rule ({rule}):** {rule_txt}; otherwise Elevated if prob_elevated >= {th['TE']:.3f}, else Safe. "
        "Thresholds were tuned on all OOF train predictions to maximise F2-Critical (TE: macro-F1).",
        "- **predicted_risk:** LightGBM regressor on the final risk clipped at -10; predicted_pc = 10^predicted_risk.",
        "- USE_PAST_RISK = False (it is unclear whether earlier `risk` values are allowed as input). INCLUDE_LT2_POINTS = False.",
        f"- Optuna: {bp['n_trials']} trials (stopped early for time; best trial {bp['best_trial']}, "
        f"OOF max-F2 {bp['best_value']:.4f} vs 0.7354 with the Phase 4 parameters).",
        "",
        "## Final metrics vs baselines (out-of-fold)",
        "",
        "Thresholds of the final model, the alternative rule and the tuned distance baseline are **cross-fitted**: "
        "fold f is scored with thresholds tuned on the other four folds.",
        "",
        "### All prediction points (>= 2 d)",
        "",
        md_table(tab["overall"], floatfmt=".3f"),
        "",
        "### Latest available point per event (= the test scenario)",
        "",
        md_table(tab["latest"], floatfmt=".3f"),
        "",
        f"Optimistic reference (not a headline number): with thresholds tuned and scored on the same OOF points, "
        f"F2-Critical is {cands[rule]['optimistic']:.4f} for the final model and {dist_opt:.4f} for the distance-only rule.",
        "",
        "High-risk = events whose true final risk >= -6. MAE/MSE are on log10 Pc with both truth and prediction clipped at -10.",
        "",
        "## Metrics by horizon",
        "",
        "![metrics by horizon](metrics_by_horizon.png)",
        "",
        "F2-Critical:",
        "",
        md_table(f2_piv, floatfmt=".3f"),
        "",
        "Macro-F1:",
        "",
        md_table(macro_piv, floatfmt=".3f"),
        "",
        "MAE of final risk (log10 Pc):",
        "",
        md_table(mae_piv, floatfmt=".3f"),
        "",
        "## First-warning lead time (events whose true final tier is Critical)",
        "",
        "Lead time = time_to_tca at the start of the final uninterrupted run of Critical predictions that lasts "
        "until the event's latest point (>= 2 d). Median/mean over warned events; `warned_lead>=Xd` over all Critical events.",
        "",
        md_table(leads, index=False, floatfmt=".3f"),
        "",
        "## Confusion matrices (final model)",
        "",
        "All points:",
        "",
        md_table(confusion(y, cands[rule]["tiers"])),
        "",
        "Latest point per event:",
        "",
        md_table(confusion(y[latest], cands[rule]["tiers"][latest])),
        "",
        "## Top features (final CatBoost, PredictionValuesChange importance)",
        "",
        md_table(importance, index=False, floatfmt=".2f"),
        "",
        "## Other experiments",
        "",
        "### M1b - predicting the final miss distance (Phase 4, event weighting)",
        "",
        "`cross_caught` = among points whose final md lies on the other side of the boundary than the latest md, "
        "share predicted on the correct side; `false_cross` = share of non-crossing points wrongly crossed.",
        "",
        md_table(m1b, index=False, floatfmt=".3f"),
        "",
        "The L2 distance regressor shrinks small distances upward, which lowers Critical recall (F2 0.612 overall vs 0.691 for B2).",
        "",
        "### USE_PAST_RISK on vs off (Phase 4, F2-Critical, event weighting)",
        "",
        md_table(on_off, floatfmt=".3f"),
        "",
        "Past risk does not improve the tier prediction (it mainly helps the risk MAE: M1 overall 0.364 vs 0.413).",
        "",
        "### Not run (time limit)",
        "",
        "Permutation-importance feature removal, probability ensembles, and the INCLUDE_LT2_POINTS experiment are "
        "implemented in src/optimize.py but were not run. Event weighting vs no weighting was compared in Phase 4 "
        "(differences <= 0.01 F2; event weighting slightly better), see outputs/phase4_models.md. "
        "Horizon-specific thresholds were checked on Phase 4 OOF predictions and gave no gain.",
        "",
        "## Five points for the judges",
        "",
        f"1. **Honest, leakage-free rolling forecast.** A prediction is produced at every CDM using only the CDMs "
        "received so far; event-level 5-fold CV with cross-fitted calibration and thresholds; leakage tests pass.",
        f"2. **The physics of the label matters.** {int((~via_risk & via_md).sum())} of {n_crit} Critical events are "
        "Critical because of the 1 km miss-distance rule, so the problem is mostly forecasting the final miss distance.",
        f"3. **A strong baseline.** A threshold on the latest miss distance already gives F2 {b2o.F2_critical:.3f} "
        f"(fixed 1 km) / {dto.F2_critical:.3f} (tuned). The final model reaches **{fr.F2_critical:.3f} overall and "
        f"{fl.F2_critical:.3f} at the latest point** (B2: {b2l.F2_critical:.3f}), with gains at every horizon. The margin over the tuned distance threshold is small.",
        f"4. **Earlier warnings.** {final_lead['warned_lead>=5d']:.0%} of Critical events are flagged continuously from "
        f">= 5 days before TCA (B2: {b2_lead['warned_lead>=5d']:.0%}); "
        f"{final_lead['warned_at_latest_point']:.0%} are flagged at the latest point (B2: {b2_lead['warned_at_latest_point']:.0%}).",
        "5. **Recall-first decision rule.** Calibrated probabilities plus an explicit F2-optimal threshold "
        f"({rule_txt}) make the false-alarm / missed-event trade-off a transparent, tunable choice for operators.",
        "",
        "## Reproduce",
        "",
        "```bash",
        ".venv/bin/python -m src.train     # OOF evaluation, final training, this report",
        ".venv/bin/python -m src.predict   # test predictions (outputs/test_predictions_*.csv)",
        "```",
        "",
        "Test prediction summary: outputs/test_summary.md.",
    ]
    (C.OUTPUTS_DIR / "model_report.md").write_text("\n".join(md))
    print(f"F2 overall {fr.F2_critical:.4f} latest {fl.F2_critical:.4f} | B2 {b2o.F2_critical:.4f}/{b2l.F2_critical:.4f} | dist-tuned {dto.F2_critical:.4f}")


if __name__ == "__main__":
    main()
