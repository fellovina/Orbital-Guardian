"""Decision rules and threshold tuning (all on out-of-fold predictions).

Critical rule (one of):
  model     : prob_critical >= T1
  distance  : latest miss_distance < T2
  union     : prob_critical >= T1  OR  latest miss_distance < T2
T1/T2 maximise F2 for the Critical class.

Elevated vs Safe (for points not flagged Critical):
  model rules    : prob_elevated >= TE (TE maximises macro-F1)
  distance rule  : latest miss_distance <= 5000 m (challenge rule)

Cross-fitted thresholds: the thresholds applied to fold f are tuned on the OTHER folds only,
so the reported score is not optimistically biased by threshold selection. "Optimistic" =
thresholds tuned on all OOF points and evaluated on the same points (shown only as a note).
"""
import numpy as np
from sklearn.metrics import f1_score

from src import config as C

N_GRID = 200
T2_GRID = np.arange(500.0, 5001.0, 50.0)     # meters
NO_T1 = np.inf                               # disables the probability part
NO_T2 = 0.0                                  # disables the distance part


def f_beta_counts(tp, fp, fn, beta=2.0):
    b2 = beta * beta
    denom = (1 + b2) * tp + b2 * fn + fp
    return np.where(denom > 0, (1 + b2) * tp / np.maximum(denom, 1e-12), 0.0)


def best_critical_rule(p_crit, md, y_crit, rule):
    """Grid-search T1 (probability) and/or T2 (distance) maximising F2-Critical."""
    t1_grid = np.unique(np.quantile(p_crit, np.linspace(0.5, 0.999, N_GRID))) if rule != "distance" else [NO_T1]
    t2_grid = T2_GRID if rule != "model" else [NO_T2]
    best = (-1.0, NO_T1, NO_T2)
    for t2 in t2_grid:
        by_md = md < t2
        # vectorised over all T1 values: positives = by_md OR p >= t1
        rest_p, rest_y = p_crit[~by_md], y_crit[~by_md]
        tp_md, fp_md = (y_crit & by_md).sum(), (~y_crit & by_md).sum()
        order = np.sort(rest_p)
        pos_sorted = np.sort(rest_p[rest_y])
        t1s = np.asarray(t1_grid)
        n_ge = len(order) - np.searchsorted(order, t1s, side="left")       # rest points with p >= t1
        tp_ge = len(pos_sorted) - np.searchsorted(pos_sorted, t1s, side="left")
        tp = tp_md + tp_ge
        fp = fp_md + (n_ge - tp_ge)
        fn = y_crit.sum() - tp
        f2 = f_beta_counts(tp, fp, fn)
        i = int(np.argmax(f2))
        if f2[i] > best[0]:
            best = (float(f2[i]), float(t1s[i]), float(t2))
    return {"F2": best[0], "T1": best[1], "T2": best[2]}


def apply_critical_rule(p_crit, md, th):
    return (p_crit >= th["T1"]) | (md < th["T2"])


def best_elevated_threshold(p_elev, is_crit, y):
    """TE maximising macro-F1 given the Critical decisions."""
    grid = np.unique(np.quantile(p_elev, np.linspace(0.3, 0.995, 100)))
    scores = [f1_score(y, tiers_from(is_crit, p_elev >= te), average="macro") for te in grid]
    return float(grid[int(np.argmax(scores))])


def tiers_from(is_crit, is_elev):
    return np.where(is_crit, 2, np.where(is_elev, 1, 0))


def decide(proba, md, rule, th):
    """Final tier from calibrated probabilities (or distance only) and thresholds."""
    p_crit = proba[:, 2] if proba is not None else np.zeros(len(md))
    is_crit = apply_critical_rule(p_crit, md, th)
    is_elev = (md <= C.ELEVATED_MD) if rule == "distance" else (proba[:, 1] >= th["TE"])
    return tiers_from(is_crit, is_elev)


def tune(proba, md, y, rule):
    p_crit = proba[:, 2] if proba is not None else np.zeros(len(md))
    th = best_critical_rule(p_crit, md, y == 2, rule)
    if rule != "distance":
        th["TE"] = best_elevated_threshold(proba[:, 1], apply_critical_rule(p_crit, md, th), y)
    return th


def cross_fitted(proba, md, y, folds, rule):
    """Tiers where fold f uses thresholds tuned on the other folds. Returns (tiers, per-fold thresholds)."""
    tiers = np.zeros(len(y), int)
    per_fold = []
    for f in range(C.N_FOLDS):
        m = folds == f
        th = tune(None if proba is None else proba[~m], md[~m], y[~m], rule)
        tiers[m] = decide(None if proba is None else proba[m], md[m], rule, th)
        per_fold.append(th)
    return tiers, per_fold
