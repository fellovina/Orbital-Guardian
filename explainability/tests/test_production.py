"""Production integration tests: real CatBoost model + real features (skipped if model files are missing)."""
import numpy as np
import pandas as pd
import pytest

from explainability.load_production import CONFIG_PATH, MODEL_PATH, TEST_EVENT_PREDICTIONS

pytestmark = pytest.mark.skipif(
    not (MODEL_PATH.exists() and CONFIG_PATH.exists() and TEST_EVENT_PREDICTIONS.exists()),
    reason="production model files not available",
)


@pytest.fixture(scope="module")
def production():
    from explainability.load_production import build_explainer, load_model_and_data
    model, names, background, test_features, test_cdms, labels = load_model_and_data()
    return model, names, test_features, test_cdms, labels, build_explainer(model, names, background)


def test_explain_three_test_encounters(production):
    from explainability import DEFAULT_REGISTRY
    from explainability.load_production import to_catboost_frame
    model, names, test_features, test_cdms, labels, explainer = production
    assert labels is None
    top_events = pd.read_csv(TEST_EVENT_PREDICTIONS).sort_values("prob_critical", ascending=False)
    event_ids = [int(e) for e in top_events["event_id"].iloc[[0, len(top_events) // 2, -1]]]
    for eid in event_ids:
        row = test_features.loc[eid]
        result = explainer.explain(row, event_id=eid, cdm_history=test_cdms[test_cdms.event_id == eid])
        assert result["shap"]["additivity"]["passed"]
        argmax = int(np.argmax(model.predict_proba(to_catboost_frame(row.to_frame().T))[0]))
        assert result["prediction"]["predicted_class"] == ["Safe", "Elevated", "Critical"][argmax]
        assert all(DEFAULT_REGISTRY.get(c["feature"]).registered for c in result["shap"]["top_features"])
        assert "[SYNTHETIC EXAMPLE]" not in result["narrative"]
        assert result["is_synthetic"] is False


def test_all_model_features_registered(production):
    from explainability import DEFAULT_REGISTRY
    _, names, *_ = production
    assert [n for n in names if not DEFAULT_REGISTRY.get(n).registered] == []
