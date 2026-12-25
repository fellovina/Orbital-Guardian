"""Load the production model and real data for the explainability module.

Uses the project's own feature pipeline (src.features.build_features) - no new preprocessing.
Train and test are processed separately and never joined (event_id restarts between them).

  model             CatBoost multiclass classifier from models/final_model.joblib, wrapped so the
                    explainer can pass c_object_type as a numeric code (see CatBoostCategoricalAdapter)
  feature_names     ordered list from models/final_config.json
  background_df     training prediction points (time_to_tca >= 2 d, excluding final CDMs), features only
  test_features_df  one row per test event at its latest CDM (same rows as
                    outputs/test_predictions_event.csv), indexed by event_id
  test_cdms_df      raw test CDMs (allowed columns) for display-only history
  test_labels       None - final labels do not exist for test_data
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from explainability.explainer import CatBoostAdapter  # noqa: E402
from explainability.project_features import MISSING_CODE, OBJECT_TYPE_CODES, register_project_features  # noqa: E402

MODEL_PATH = ROOT / "models" / "final_model.joblib"
CONFIG_PATH = ROOT / "models" / "final_config.json"
TEST_EVENT_PREDICTIONS = ROOT / "outputs" / "test_predictions_event.csv"
CATEGORICAL = "c_object_type"
CODE_TO_TYPE = {v: k for k, v in OBJECT_TYPE_CODES.items()}
N_BACKGROUND = 1000


def encode_object_type(X: pd.DataFrame) -> pd.DataFrame:
    """String/category c_object_type -> fixed numeric code (explainer inputs must be numeric)."""
    out = X.copy()
    out[CATEGORICAL] = out[CATEGORICAL].astype(object).map(OBJECT_TYPE_CODES).fillna(MISSING_CODE).astype(float)
    return out


def to_catboost_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Numeric code -> the string category exactly as in training (src.models.prepare_X: NaN -> 'nan')."""
    out = X.copy()
    out[CATEGORICAL] = [CODE_TO_TYPE.get(int(c), "nan") for c in out[CATEGORICAL]]
    return out


class CatBoostCategoricalAdapter(CatBoostAdapter):
    """CatBoostAdapter for a model trained with a string categorical feature.

    The explainer validates inputs as floats, so c_object_type arrives as a numeric code; every call
    into CatBoost/SHAP converts it back to the training string category. SHAP, additivity and class
    mapping logic are inherited unchanged.
    """

    name = "catboost_categorical"

    def predict_scores(self, X):
        return np.asarray(self.model.predict_proba(to_catboost_frame(X)), dtype=float)

    def model_output(self, X):
        return super().model_output(to_catboost_frame(X))

    def _raw_shap_values(self, X):
        return super()._raw_shap_values(to_catboost_frame(X))


def load_model_and_data():
    """-> (model, feature_names, background_df, test_features_df, test_cdms_df, test_labels_df_or_None)"""
    from src import config as C
    from src.data import load_raw
    from src.models import load_training_points

    cfg = json.loads(CONFIG_PATH.read_text())
    model = joblib.load(MODEL_PATH)["classifier"]
    feature_names = list(cfg["features"])
    use_past_risk = cfg["use_past_risk"]
    register_project_features()

    # background: training prediction points (>= 2 d, final CDM excluded), features only
    _, X_train, names, _ = load_training_points(use_past_risk)
    assert names == feature_names, "training feature list differs from final_config.json"
    background = encode_object_type(X_train[feature_names].sample(
        min(N_BACKGROUND, len(X_train)), random_state=C.RANDOM_STATE)).reset_index(drop=True)

    # test: latest CDM per event (all test CDMs are >= 2 d before TCA)
    from src.features import build_features
    test = load_raw(C.TEST_CSV, with_target=use_past_risk)
    X_test, _ = build_features(test, use_past_risk)
    latest_idx = test.groupby("event_id").tail(1).index
    test_features = encode_object_type(X_test.loc[latest_idx, feature_names])
    test_features.index = pd.Index(test.loc[latest_idx, "event_id"].to_numpy(), name="event_id")
    assert (test.loc[latest_idx, "time_to_tca"] >= C.MIN_TTC_DAYS).all()

    test_cdms = test[[c for c in C.ALLOWED_COLS if c in test.columns]].copy()
    return model, feature_names, background, test_features, test_cdms, None


def build_explainer(model, feature_names, background):
    from explainability import CollisionRiskExplainer
    return CollisionRiskExplainer(
        model, background, feature_names,
        class_names=["Safe", "Elevated", "Critical"],     # model.classes_ = [0, 1, 2] in this order
        adapter=CatBoostCategoricalAdapter(model),
        probabilities_calibrated=False,                    # raw CatBoost scores (calibration is a separate step)
        allow_missing=True,                                # CatBoost handles NaN natively, as in training
    )


def critical_contributions(explanation: dict, registry=None, top_k: int = 5) -> list[dict]:
    """Top-k SHAP contributions toward the Critical class (for events flagged Critical by the threshold
    while another class has the highest raw score). Reads the explainer's own per-class SHAP values."""
    from explainability import DEFAULT_REGISTRY
    registry = registry or DEFAULT_REGISTRY
    by_feat = explanation["shap"]["contributions_by_class"]["Critical"]
    values = {f["feature"]: f["value"] for f in explanation["inputs"]["features"]}
    ranked = sorted(by_feat.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
    out = []
    for rank, (feat, shap_value) in enumerate(ranked, start=1):
        meta = registry.get(feat)
        out.append({"rank": rank, "feature": feat, "label": meta.label, "value": values.get(feat),
                     "unit": meta.unit, "shap_value": shap_value,
                     "direction": "toward Critical" if shap_value > 0 else "away from Critical"})
    return out
