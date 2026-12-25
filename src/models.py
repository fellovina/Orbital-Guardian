"""Model components, cross-validation folds and out-of-fold (OOF) training.

Components (each trained with the same 5 event-level folds):
  R_abs    LightGBM regressor -> clipped final risk
  R_delta  LightGBM regressor -> final risk - latest risk (USE_PAST_RISK only)
  D_abs    LightGBM regressor -> log10(final miss_distance)
  D_delta  LightGBM regressor -> log10(final miss_distance) - log10(latest miss_distance)
  CLF      LightGBM multiclass classifier -> final tier (class-weighted), with cross-fitted
           probability calibration
  *_cb     CatBoost versions of the above (M4)

Final miss_distance / final risk are only ever used as TARGETS (y_*), never as features.
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src import config as C
from src.data import add_event_targets, load_raw, select_points
from src.features import build_features

FOLDS_PATH = C.PROCESSED_DIR / "folds.csv"
EPS = 1e-6

LGB_PARAMS = dict(n_estimators=800, learning_rate=0.03, num_leaves=63, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=C.RANDOM_STATE, deterministic=True, force_row_wise=True, verbose=-1,
                  n_jobs=4)  # 4 threads: faster than all cores here (less contention), identical results
CB_PARAMS = dict(iterations=1500, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
                 random_seed=C.RANDOM_STATE, verbose=0, allow_writing_files=False, thread_count=-1)


# ---------------------------------------------------------------------------
# Data + folds
# ---------------------------------------------------------------------------
def make_folds(train):
    """Event-level stratified folds on the final tier. Splitting unique events (not rows) means
    all prediction points of an event land in the same fold (= StratifiedGroupKFold by event)."""
    events = train.groupby("event_id")["y_tier"].first()
    skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    fold = pd.Series(-1, index=events.index, name="fold")
    for f, (_, va) in enumerate(skf.split(events.index, events.values)):
        fold.iloc[va] = f
    return fold


def load_folds(train):
    if FOLDS_PATH.exists():
        fold = pd.read_csv(FOLDS_PATH, index_col="event_id")["fold"]
    else:
        fold = make_folds(train)
        C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        fold.to_csv(FOLDS_PATH)
    assert set(train["event_id"].unique()) <= set(fold.index), "folds file does not cover all events"
    return fold


def load_training_points(use_past_risk, include_lt2=False):
    """Prediction points (with targets) + their feature matrix + fold ids."""
    train = add_event_targets(load_raw(C.TRAIN_CSV))
    X_all, names = build_features(train, use_past_risk)
    pts = select_points(train.assign(row_index=train.index), include_lt2=include_lt2)
    X = X_all.loc[pts["row_index"].to_numpy(), names].reset_index(drop=True)
    folds = pts["event_id"].map(load_folds(train)).to_numpy()
    return pts, X, names, folds


# ---------------------------------------------------------------------------
# Targets for each component
# ---------------------------------------------------------------------------
def component_target(name, pts):
    base = name.removesuffix("_cb")
    if base == "R_abs":
        return pts["y_risk"].to_numpy()
    if base == "R_delta":
        return (pts["y_risk"] - pts[C.TARGET_COL].clip(lower=C.RISK_CLIP)).to_numpy()
    if base == "D_abs":
        return pts["y_log_md"].to_numpy()
    if base == "D_delta":
        return (pts["y_log_md"] - np.log10(pts["miss_distance"])).to_numpy()
    if base == "CLF":
        return pts["y_tier"].to_numpy()
    raise ValueError(name)


def to_prediction(name, raw, pts):
    """Convert a component's raw OOF output into risk / log10 md / probabilities."""
    base = name.removesuffix("_cb")
    if base == "R_abs":
        return {"pred_risk": np.clip(raw, C.RISK_CLIP, None)}
    if base == "R_delta":
        return {"pred_risk": np.clip(pts[C.TARGET_COL].clip(lower=C.RISK_CLIP).to_numpy() + raw, C.RISK_CLIP, None)}
    if base == "D_abs":
        return {"pred_log_md": raw}
    if base == "D_delta":
        return {"pred_log_md": np.log10(pts["miss_distance"].to_numpy()) + raw}
    return {"proba": raw}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def make_model(name, params=None):
    is_clf = name.removesuffix("_cb") == "CLF"
    if name.endswith("_cb"):
        p = {**CB_PARAMS, **(params or {})}
        return CatBoostClassifier(loss_function="MultiClass", **p) if is_clf else CatBoostRegressor(loss_function="RMSE", **p)
    p = {**LGB_PARAMS, **(params or {})}
    return LGBMClassifier(objective="multiclass", **p) if is_clf else LGBMRegressor(objective="regression", **p)


def training_weights(pts_idx, pts, y, is_clf, event_weighting, class_weight_power=1.0):
    """event weight (1 / points per event) x balanced class weight ** power (classifier only;
    power 1 = fully balanced, 0 = no class weighting). Class weights are computed on the
    TRAINING fold only. Normalised to mean 1."""
    w = pts["weight"].to_numpy()[pts_idx] if event_weighting else np.ones(len(pts_idx))
    if is_clf:
        yt = y[pts_idx]
        counts = np.bincount(yt, weights=w, minlength=3)
        w = w * ((w.sum() / (3 * counts)) ** class_weight_power)[yt]
    return w / w.mean()


def prepare_X(name, X):
    """CatBoost needs string categories without NaN; LightGBM uses pandas 'category' directly."""
    if not name.endswith("_cb"):
        return X
    Xc = X.copy()
    Xc["c_object_type"] = Xc["c_object_type"].astype(str)   # NaN -> 'nan' category
    return Xc


def fit_component(name, X, pts, y, train_idx, event_weighting, params=None):
    is_clf = name.removesuffix("_cb") == "CLF"
    params = dict(params or {})
    class_weight_power = params.pop("class_weight_power", 1.0)   # not a model parameter
    model = make_model(name, params)
    w = training_weights(train_idx, pts, y, is_clf, event_weighting, class_weight_power)
    Xp = prepare_X(name, X)
    kw = {"cat_features": ["c_object_type"]} if name.endswith("_cb") else {}
    model.fit(Xp.iloc[train_idx], y[train_idx], sample_weight=w, **kw)
    return model


def predict_component(name, model, X):
    Xp = prepare_X(name, X)
    return model.predict_proba(Xp) if name.removesuffix("_cb") == "CLF" else model.predict(Xp)


def oof_component(name, X, pts, folds, event_weighting, params=None, eval_mask=None,
                  return_models=False, fold_callback=None):
    """Out-of-fold raw predictions of one component.

    eval_mask: points that are predicted/evaluated (default all). Training always uses every
               point of the other folds (lets INCLUDE_LT2_POINTS train on < 2 d points).
    fold_callback(f, oof, done_mask): optional hook after each fold (used for Optuna pruning)."""
    y = component_target(name, pts)
    is_clf = name.removesuffix("_cb") == "CLF"
    eval_mask = np.ones(len(pts), bool) if eval_mask is None else eval_mask
    oof = np.full((len(pts), 3), np.nan) if is_clf else np.full(len(pts), np.nan)
    models = []
    for f in range(C.N_FOLDS):
        tr, va = np.where(folds != f)[0], np.where((folds == f) & eval_mask)[0]
        model = fit_component(name, X, pts, y, tr, event_weighting, params)
        oof[va] = predict_component(name, model, X.iloc[va])
        models.append(model)
        if fold_callback is not None:
            fold_callback(f, oof, eval_mask & (folds <= f))
    return (oof, models) if return_models else oof


# ---------------------------------------------------------------------------
# Probability calibration (cross-fitted)
# ---------------------------------------------------------------------------
def fit_calibrator(proba, y):
    """Multinomial logistic regression on log-probabilities (removes the class-weight bias)."""
    return LogisticRegression(max_iter=1000).fit(np.log(proba + EPS), y)


def apply_calibrator(cal, proba):
    return cal.predict_proba(np.log(proba + EPS))


def calibrate_oof(proba, y, folds):
    """Calibrated OOF probabilities: the calibrator for fold f is fitted on the OOF predictions
    of the OTHER folds, so fold f's labels are never used to calibrate fold f."""
    out = np.zeros_like(proba)
    for f in range(C.N_FOLDS):
        m = folds == f
        out[m] = apply_calibrator(fit_calibrator(proba[~m], y[~m]), proba[m])
    return out
