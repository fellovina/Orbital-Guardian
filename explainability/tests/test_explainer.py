"""Unit tests for the explainability module (SYNTHETIC data only).

Run from the project root:  python -m pytest -q
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest
import shap
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from explainability import (
    ClassMappingError,
    CollisionRiskExplainer,
    DataLeakageError,
    FeatureMetadata,
    FeatureRegistry,
    FeatureValidationError,
    ModelCompatibilityError,
    assign_risk_tier,
    build_early_features,
    clear_explainer_cache,
    explain_prediction,
    get_explainer,
    to_json,
)
from explainability.feature_metadata import format_feature_value
from explainability.explainer import normalize_expected_value, normalize_shap_values, resolve_class_mapping
from explainability.synthetic_data import build_demo, generate_synthetic_cdms

TIERS = ["Safe", "Elevated", "Critical"]


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def demo():
    model, train, test = build_demo(n_train=300, n_test=40, seed=1)
    return model, train, test


@pytest.fixture(scope="module")
def explainer(demo):
    model, train, _ = demo
    return CollisionRiskExplainer(model, train.features, list(train.features.columns), max_background=50)


@pytest.fixture(scope="module")
def explanation(demo, explainer):
    _, _, test = demo
    eid = test.features.index[0]
    return explainer.explain(test.features.loc[eid], event_id=f"T-{eid}",
                             cdm_history=test.cdms[test.cdms.event_id == eid], is_synthetic=True)


def _toy_data(n=300, seed=0):
    """Two informative features with known direction plus one noise feature."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"miss_distance": rng.uniform(0, 10_000, n),
                      "latest_risk": rng.uniform(-10, -2, n),
                      "F10": rng.uniform(70, 200, n)})
    y = np.where((X.miss_distance < 1000) | (X.latest_risk >= -4), "Critical",
                 np.where(X.miss_distance <= 5000, "Elevated", "Safe"))
    return X, pd.Series(y)


# --------------------------------------------------------------------------- #
# Class mapping
# --------------------------------------------------------------------------- #


def test_string_class_mapping_matches_model_columns(demo, explainer, explanation):
    model, _, test = demo
    x = test.features.iloc[[0]]
    proba = model.predict_proba(x)[0]
    classes = list(model.classes_)  # alphabetical: Critical, Elevated, Safe - differs from TIERS order
    assert classes != TIERS
    for name in TIERS:
        assert explanation["prediction"]["class_scores"][name] == pytest.approx(proba[classes.index(name)])
    # SHAP values for each class equal the raw TreeExplainer column for that label.
    raw, _ = explainer.adapter.shap_values(x)
    for name in TIERS:
        col = classes.index(name)
        got = np.array([explanation["shap"]["contributions_by_class"][name][f] for f in explainer.feature_names])
        np.testing.assert_allclose(got, raw[0, :, col])
    assert explanation["prediction"]["predicted_class"] == model.predict(x)[0]


def test_integer_labels_map_by_index_and_explicit_mapping():
    X, y = _toy_data()
    y_int = y.map({"Safe": 0, "Elevated": 1, "Critical": 2})
    model = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y_int)
    ex = CollisionRiskExplainer(model, X, list(X.columns))
    assert ex.column_class_names == ["Safe", "Elevated", "Critical"]
    r = ex.explain(X.iloc[0])
    assert r["prediction"]["class_scores"]["Critical"] == pytest.approx(model.predict_proba(X.iloc[[0]])[0, 2])

    # Labels 1,2,3 are not indices -> must be explicit.
    model2 = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y_int + 1)
    with pytest.raises(ClassMappingError):
        CollisionRiskExplainer(model2, X, list(X.columns))
    ex2 = CollisionRiskExplainer(model2, X, list(X.columns), class_mapping={1: "Safe", 2: "Elevated", 3: "Critical"})
    assert ex2.column_class_names == ["Safe", "Elevated", "Critical"]


def test_class_mapping_errors():
    with pytest.raises(ClassMappingError):
        resolve_class_mapping(["Safe", "Elevated"], TIERS)
    with pytest.raises(ClassMappingError):
        resolve_class_mapping(["Safe", "Elevated", "High"], TIERS)
    with pytest.raises(ClassMappingError):
        resolve_class_mapping([0, 1, 2], ["Safe", "Safe", "Critical"])
    with pytest.raises(ClassMappingError):
        resolve_class_mapping([0, 1, 2], TIERS, {0: "Safe", 1: "Elevated"})


# --------------------------------------------------------------------------- #
# Top features, signs, additivity
# --------------------------------------------------------------------------- #


def test_top_features_are_largest_absolute_contributions(explainer, explanation):
    s = explanation["shap"]
    pred = explanation["prediction"]["predicted_class"]
    by_feature = s["contributions_by_class"][pred]
    expected = sorted(by_feature, key=lambda f: abs(by_feature[f]), reverse=True)[:5]
    assert [c["feature"] for c in s["top_features"]] == expected
    assert len(s["top_features"]) == 5
    assert [c["rank"] for c in s["top_features"]] == [1, 2, 3, 4, 5]


def test_positive_and_negative_directions(explanation):
    for c in explanation["shap"]["contributions"]:
        if c["shap_value"] > 0:
            assert c["direction"] == "toward"
        elif c["shap_value"] < 0:
            assert c["direction"] == "away"


def test_known_direction_on_toy_model():
    X, y = _toy_data()
    model = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y)
    ex = CollisionRiskExplainer(model, X, list(X.columns))
    r = ex.explain({"miss_distance": 200.0, "latest_risk": -9.0, "F10": 120.0})
    assert r["prediction"]["predicted_class"] == "Critical"
    md = next(c for c in r["shap"]["contributions"] if c["feature"] == "miss_distance")
    assert md["direction"] == "toward" and md["rank"] == 1
    # A far, low-risk encounter: small miss distance is absent, so it pushes AWAY from Critical.
    r2 = ex.explain({"miss_distance": 9000.0, "latest_risk": -9.0, "F10": 120.0})
    assert r2["prediction"]["predicted_class"] == "Safe"
    crit = r2["shap"]["contributions_by_class"]["Critical"]["miss_distance"]
    assert crit < 0


def test_additivity_in_probability_space(explanation):
    s = explanation["shap"]
    assert s["output_space"] == "probability"
    assert s["additivity"]["passed"]
    total = s["base_value"] + sum(c["shap_value"] for c in s["contributions"])
    assert total == pytest.approx(explanation["prediction"]["confidence_score"], abs=1e-6)


def test_log_odds_space_is_not_mixed_with_probabilities(demo):
    xgb = pytest.importorskip("xgboost")
    _, train, test = demo
    y = train.labels["final_tier"].map({"Safe": 0, "Elevated": 1, "Critical": 2})
    model = xgb.XGBClassifier(n_estimators=30, max_depth=3).fit(train.features, y)
    r = CollisionRiskExplainer(model, train.features, list(train.features.columns)).explain(test.features.iloc[0])
    s = r["shap"]
    assert s["output_space"] == "log_odds" and s["additivity"]["passed"]
    pred = r["prediction"]["predicted_class"]
    total = s["base_value"] + sum(c["shap_value"] for c in s["contributions"])
    assert total == pytest.approx(s["model_output_values"][pred], abs=1e-4)  # raw margin, not probability
    assert "log-odds" in r["narrative"]


def test_catboost_adapter(demo):
    cb = pytest.importorskip("catboost")
    _, train, test = demo
    model = cb.CatBoostClassifier(iterations=30, verbose=0, random_seed=0, allow_writing_files=False).fit(train.features, train.labels["final_tier"])
    r = CollisionRiskExplainer(model, train.features, list(train.features.columns)).explain(test.features.iloc[0])
    assert r["shap"]["output_space"] == "log_odds" and r["shap"]["additivity"]["passed"]
    assert r["shap"]["background_used_by_explainer"] is False


# --------------------------------------------------------------------------- #
# Feature validation
# --------------------------------------------------------------------------- #


def test_missing_and_extra_columns_raise(demo, explainer):
    _, _, test = demo
    row = test.features.iloc[0]
    with pytest.raises(FeatureValidationError, match="Missing"):
        explainer.explain(row.drop("latest_miss_distance"))
    with pytest.raises(FeatureValidationError, match="unexpected"):
        explainer.explain(pd.concat([row, pd.Series({"surprise_feature": 1.0})]))
    with pytest.raises(FeatureValidationError):
        explainer.explain(row.to_numpy()[:-1])  # wrong length array


def test_misordered_named_input_is_realigned(demo, explainer):
    _, _, test = demo
    row = test.features.iloc[0]
    a = explainer.explain(row)
    b = explainer.explain(row[row.index[::-1]])
    assert b["inputs"]["input_was_reordered"] is True
    assert a["shap"]["contributions_by_class"] == b["shap"]["contributions_by_class"]


def test_feature_names_order_must_match_model(demo):
    model, train, _ = demo
    names = list(train.features.columns)
    with pytest.raises(FeatureValidationError, match="different order"):
        CollisionRiskExplainer(model, train.features, names[::-1])
    with pytest.raises(FeatureValidationError):
        CollisionRiskExplainer(model, train.features, names[:-1])


def test_missing_values_and_non_numeric_rejected(demo, explainer):
    _, _, test = demo
    row = test.features.iloc[0].copy()
    row["latest_AP"] = np.nan
    with pytest.raises(FeatureValidationError, match="missing values"):
        explainer.explain(row)
    row = row.astype(object)
    row["latest_AP"] = "high"
    with pytest.raises(FeatureValidationError, match="non-numeric"):
        explainer.explain(row)


def test_multiple_rows_rejected(demo, explainer):
    _, _, test = demo
    with pytest.raises(FeatureValidationError, match="exactly one"):
        explainer.explain(test.features.iloc[:2])


# --------------------------------------------------------------------------- #
# SHAP output shapes
# --------------------------------------------------------------------------- #


def test_normalize_shap_layouts():
    n, f, c = 4, 3, 3
    target = np.arange(n * f * c, dtype=float).reshape(n, f, c)
    np.testing.assert_array_equal(normalize_shap_values(target, n, f, c, "probability"), target)
    as_list = [target[:, :, k] for k in range(c)]
    np.testing.assert_array_equal(normalize_shap_values(as_list, n, f, c, "probability"), target)
    np.testing.assert_array_equal(normalize_shap_values(np.transpose(target, (2, 0, 1)), n, f, c, "probability"), target)
    expl = shap.Explanation(values=target)
    np.testing.assert_array_equal(normalize_shap_values(expl, n, f, c, "probability"), target)
    # Binary single-output: class 0 is the negation of class 1.
    single = target[:, :, 0]
    out = normalize_shap_values(single, n, f, 2, "log_odds")
    np.testing.assert_array_equal(out[..., 1], single)
    np.testing.assert_array_equal(out[..., 0], -single)
    with pytest.raises(ModelCompatibilityError):
        normalize_shap_values(np.zeros((n, f + 1, c)), n, f, c, "probability")
    with pytest.raises(ModelCompatibilityError):
        normalize_shap_values(single, n, f, 3, "probability")  # 2-D output for a 3-class model


def test_normalize_expected_value():
    np.testing.assert_array_equal(normalize_expected_value([0.2, 0.3, 0.5], 3, "probability"), [0.2, 0.3, 0.5])
    np.testing.assert_allclose(normalize_expected_value(0.3, 2, "probability"), [0.7, 0.3])
    np.testing.assert_allclose(normalize_expected_value(0.3, 2, "log_odds"), [-0.3, 0.3])
    with pytest.raises(ModelCompatibilityError):
        normalize_expected_value([0.1, 0.9], 3, "probability")


# --------------------------------------------------------------------------- #
# Unsupported models
# --------------------------------------------------------------------------- #


def test_unsupported_models_raise():
    X, y = _toy_data()
    lr = LogisticRegression(max_iter=500).fit(X, y)
    with pytest.raises(ModelCompatibilityError, match="adapter='kernel'"):
        CollisionRiskExplainer(lr, X, list(X.columns))
    reg = RandomForestRegressor(n_estimators=5).fit(X, np.arange(len(X)))
    with pytest.raises(ModelCompatibilityError, match="predict_proba"):
        CollisionRiskExplainer(reg, X, list(X.columns))
    with pytest.raises(ModelCompatibilityError, match="fitted"):
        CollisionRiskExplainer(RandomForestClassifier(), X, list(X.columns))
    with pytest.raises(ModelCompatibilityError, match="Unknown adapter"):
        CollisionRiskExplainer(lr, X, list(X.columns), adapter="magic")


def test_kernel_adapter_is_opt_in_and_additive():
    X, y = _toy_data()
    lr = LogisticRegression(max_iter=2000).fit(X / X.std(), y)
    ex = CollisionRiskExplainer(lr, X / X.std(), list(X.columns), adapter="kernel")
    r = ex.explain((X / X.std()).iloc[0])
    assert r["model"]["adapter"] == "kernel" and r["shap"]["additivity"]["passed"]


# --------------------------------------------------------------------------- #
# No fabricated explanations
# --------------------------------------------------------------------------- #


def test_narrative_only_mentions_actual_top_features_and_values(explainer, explanation):
    text = explanation["narrative"].lower()
    top = {c["feature"] for c in explanation["shap"]["top_features"]}
    mentioned = []
    for item in explanation["inputs"]["features"]:
        meta = explainer.registry.get(item["feature"])
        phrase = f"{meta.label} ({format_feature_value(item['value'], meta)})".lower()
        if phrase in text:
            mentioned.append(item["feature"])
    assert mentioned, "narrative should cite at least one influential feature with its real value"
    assert set(mentioned) <= top, f"narrative cites non-influential features: {set(mentioned) - top}"
    assert explanation["prediction"]["predicted_class"] in explanation["narrative"]
    assert f"{explanation['prediction']['confidence_score']:.2f}" in text


def test_narrative_depends_on_actual_contributions():
    X, y = _toy_data()
    model = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y)
    ex = CollisionRiskExplainer(model, X, list(X.columns))
    near = ex.explain({"miss_distance": 200.0, "latest_risk": -9.0, "F10": 120.0})
    risky = ex.explain({"miss_distance": 9000.0, "latest_risk": -3.0, "F10": 120.0})
    assert "miss distance (200 m)" in near["narrative"]
    assert "risk estimate (-3 log10(Pc))" in risky["narrative"]
    assert near["narrative"] != risky["narrative"]


def test_narrative_has_required_caveats_and_no_forbidden_claims(explanation):
    text = explanation["narrative"].lower()
    assert "[synthetic example]" in text
    assert "not physical causation" in text
    assert "not a calibrated probability" in text
    assert "not a manoeuvre recommendation" in text
    assert "final cdm risk tier" in text
    for banned in ("will collide", "caused by", "proves", "should manoeuvre", "recommend a manoeuvre",
                   "collision is expected"):
        assert banned not in text


def test_unregistered_feature_gets_no_invented_unit():
    X, y = _toy_data()
    X = X.rename(columns={"F10": "teammate_custom_metric"})
    model = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    r = CollisionRiskExplainer(model, X, list(X.columns)).explain(X.iloc[0])
    feat = next(f for f in r["inputs"]["features"] if f["feature"] == "teammate_custom_metric")
    assert feat["unit"] is None
    assert "No description registered" in feat["description"]


def test_registry_extension_and_engineered_names():
    reg = FeatureRegistry()
    reg.register(FeatureMetadata("cov_ratio", "Covariance ratio", "Ratio defined by the ML team.", None, "uncertainty"))
    assert reg.get("cov_ratio").label == "Covariance ratio"
    assert reg.get("latest_miss_distance").unit == "m"
    assert reg.get("delta_risk").unit == "log10(Pc)"
    assert reg.get("delta_risk").placeholder_values == {}
    assert reg.get("latest_risk").placeholder_values  # -30 placeholder carried over
    assert reg.get("AP").unit is None  # not invented
    with pytest.raises(DataLeakageError):
        reg.register(FeatureMetadata("final_tier", "x", "y"))


def test_output_is_json_serialisable(explanation):
    parsed = json.loads(to_json(explanation))
    assert parsed["prediction"]["predicted_class"] in TIERS


# --------------------------------------------------------------------------- #
# Leakage prevention
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bad", ["final_tier", "final_risk_log10_pc", "final_miss_distance_m", "final_anything"])
def test_forbidden_outcome_features_rejected(demo, bad):
    model, train, test = demo
    names = list(train.features.columns)
    with pytest.raises(DataLeakageError):
        CollisionRiskExplainer(model, train.features, names + [bad])
    explainer_ = CollisionRiskExplainer(model, train.features, names, max_background=20)
    leaked = pd.concat([test.features.iloc[0], pd.Series({bad: 1.0})])
    with pytest.raises(DataLeakageError):
        explainer_.explain(leaked)
    bg = train.features.assign(**{bad: 0.0})
    with pytest.raises(DataLeakageError):
        CollisionRiskExplainer(model, bg, names)


def test_post_cutoff_feature_vector_rejected(demo, explainer):
    _, _, test = demo
    row = test.features.iloc[0].copy()
    row["latest_time_to_tca"] = 1.5
    with pytest.raises(DataLeakageError, match="cutoff"):
        explainer.explain(row)


def test_late_cdms_excluded_from_history(demo, explainer, explanation):
    _, _, test = demo
    tel = explanation["early_telemetry"]
    assert all(r["time_to_tca"] >= 2.0 for r in tel["records"])
    assert tel["n_excluded_late_cdms"] > 0
    assert all(t >= 2.0 for e in explanation["telemetry_evidence"] for t in e["time_to_tca_days"])
    assert not explanation["data_policy"]["final_labels_used"]


def test_feature_engineering_ignores_late_cdms():
    cdms = generate_synthetic_cdms(30, seed=3)
    base = build_early_features(cdms)
    tampered = cdms.copy()
    late = tampered["time_to_tca"] < 2.0
    tampered.loc[late, ["miss_distance", "risk"]] = [1.0, -1.0]
    pd.testing.assert_frame_equal(base, build_early_features(tampered))
    assert (base["latest_time_to_tca"] >= 2.0).all()


def test_risk_tier_precedence():
    assert assign_risk_tier(-3.0, 20_000) == "Critical"
    assert assign_risk_tier(-30.0, 500) == "Critical"
    assert assign_risk_tier(-5.0, 20_000) == "Elevated"
    assert assign_risk_tier(-30.0, 5_000) == "Elevated"
    assert assign_risk_tier(-30.0, 1_000) == "Elevated"
    assert assign_risk_tier(-6.0, 6_000) == "Elevated"
    assert assign_risk_tier(-30.0, 5_001) == "Safe"


# --------------------------------------------------------------------------- #
# Event identifiers
# --------------------------------------------------------------------------- #


def test_event_id_is_identifier_not_feature(demo, explainer):
    model, train, test = demo
    names = list(train.features.columns)
    with pytest.raises(DataLeakageError, match="identifier"):
        CollisionRiskExplainer(model, train.features, names + ["event_id"])
    row = test.features.iloc[0]
    with_id = pd.concat([pd.Series({"event_id": 4242}), row])
    r = explainer.explain(with_id)
    assert r["encounter_id"] == 4242
    assert "event_id" not in r["inputs"]["feature_order"]
    assert r["data_policy"]["identifier_columns_excluded"] == ["event_id"]
    assert r["shap"]["contributions_by_class"] == explainer.explain(row)["shap"]["contributions_by_class"]
    # A row taken from a mixed int/float frame arrives as float; the ID must stay an integer.
    upcast = test.features.reset_index().iloc[0]
    assert explainer.explain(upcast)["encounter_id"] == int(test.features.index[0])


def test_event_ids_restart_between_splits_and_are_not_columns(demo):
    _, train, test = demo
    assert set(train.features.index) & set(test.features.index)  # IDs overlap on purpose
    assert "event_id" not in train.features.columns and "event_id" not in test.features.columns


# --------------------------------------------------------------------------- #
# Functional API and caching
# --------------------------------------------------------------------------- #


def test_explain_prediction_caches_explainer(demo):
    model, train, test = demo
    clear_explainer_cache()
    names = list(train.features.columns)
    a = get_explainer(model, train.features, names, max_background=30)
    b = get_explainer(model, train.features, names, max_background=30)
    assert a is b
    r = explain_prediction(model, test.features.iloc[1], train.features, names, max_background=30)
    assert r["prediction"]["predicted_class"] in TIERS
    assert re.search(r"is predicted to finish as (Safe|Elevated|Critical)\.", r["narrative"])
    clear_explainer_cache()


def test_global_importance(explainer, demo):
    _, train, _ = demo
    g = explainer.global_importance(train.features, max_samples=40)
    assert g["n_samples"] == 40
    vals = [r["mean_abs_shap"] for r in g["overall"]]
    assert vals == sorted(vals, reverse=True)
    assert set(g["per_class"]) == set(TIERS)
