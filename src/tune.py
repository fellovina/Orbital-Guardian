"""Phase 5a - Optuna hyperparameter tuning of the best model (M4: CatBoost multiclass).

Objective: out-of-fold F2-Critical (best threshold on prob_critical) on the same 5 event-level
folds, USE_PAST_RISK=False, event weighting. Trials report the running score after each fold
so clearly bad trials are pruned early. Results: outputs/best_params.json, outputs/optuna_trials.csv.

Run: python -m src.tune [--trials 40]
"""
import argparse
import json
import time

import numpy as np
import optuna

from src import config as C
from src.models import load_training_points, oof_component
from src.thresholds import best_critical_rule

COMPONENT = "CLF_cb"
ITERATIONS = 800


def search_space(trial):
    return {
        "iterations": ITERATIONS,
        "depth": trial.suggest_int("depth", 4, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.1, 5.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 2.0),
        "class_weight_power": trial.suggest_float("class_weight_power", 0.0, 1.0),
    }


def max_f2(proba, pts, mask):
    y_crit = (pts["y_tier"].to_numpy() == 2)[mask]
    md = pts["miss_distance"].to_numpy()[mask]
    return best_critical_rule(proba[mask, 2], md, y_crit, "model")["F2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    args = ap.parse_args()

    pts, X, _, folds = load_training_points(use_past_risk=False)

    def objective(trial):
        params = search_space(trial)
        t0 = time.time()

        def report(f, oof, done):
            trial.report(max_f2(oof, pts, done), step=f)
            if trial.should_prune():
                raise optuna.TrialPruned()

        oof = oof_component(COMPONENT, X, pts, folds, event_weighting=True, params=params,
                            fold_callback=report)
        score = max_f2(oof, pts, np.ones(len(pts), bool))
        print(f"trial {trial.number}: F2={score:.4f} ({time.time() - t0:.0f}s) {params}", flush=True)
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=C.RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )
    # trial 0 = the untuned Phase 4 configuration, as a reference point
    study.enqueue_trial({"depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 3.0, "random_strength": 1.0,
                         "bagging_temperature": 1.0, "class_weight_power": 1.0})
    study.optimize(objective, n_trials=args.trials)

    best = {"iterations": ITERATIONS, **study.best_params}
    (C.OUTPUTS_DIR / "best_params.json").write_text(json.dumps(
        {"component": COMPONENT, "objective": "OOF max F2-Critical (past_risk_OFF, event_w)",
         "best_value": study.best_value, "n_trials": len(study.trials), "params": best}, indent=2))
    study.trials_dataframe().to_csv(C.OUTPUTS_DIR / "optuna_trials.csv", index=False)
    print(f"best F2={study.best_value:.4f} params={best}")


if __name__ == "__main__":
    main()
