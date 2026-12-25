# Explainability module: Satellite Collision Risk-Tier Prediction

Airbus Autonomous SG 2026 Hackathon, Challenge #1 (Satellite Collision Avoidance).

This module explains why the team's ML model predicted a final risk tier (**Safe / Elevated /
Critical**) for a conjunction, using only CDMs received **at least 2 days before TCA**. The
explanations come from the model's own outputs and SHAP feature attributions. An LLM is not used
and no text is invented.

> **Status:** integrated with the **production model**. The demo (`explainability/demo_app.py`), the
> dashboard (`app4.py`, "Explain this event") and `tests/test_production.py` use the real CatBoost
> classifier and real features. `synthetic_data.py` and its tests are kept as a reference for the
> module's own unit tests only.

### Production integration (this repository)

| Item | Value |
|------|-------|
| Model | `models/final_model.joblib` → `["classifier"]`: `catboost.CatBoostClassifier` (multiclass), `classes_ = [0, 1, 2]` = Safe / Elevated / Critical (no `class_mapping` needed) |
| Feature names | `models/final_config.json` → `features` (59, ordered; equal to the model's `feature_names_`) |
| Feature pipeline | `src/features.py::build_features` (expanding-window features per CDM, using only CDMs 1..k) |
| Background | 1000 training prediction points (CDMs with `time_to_tca >= 2` d, final CDM excluded), from `data/raw/train_data.csv` |
| Encounters | latest CDM per test event from `data/raw/test_data.csv` (same rows as `outputs/test_predictions_event.csv`) |
| Labels | none for test data (`test_labels = None`); no "actual tier" toggle |
| Loader | `explainability/load_production.py::load_model_and_data()`; explainer via `build_explainer()` |
| Adapter | `CatBoostCategoricalAdapter` (subclass of `CatBoostAdapter`): `c_object_type` is passed to the explainer as a fixed numeric code (0=DEBRIS, 1=UNKNOWN, 2=PAYLOAD, 3=ROCKET BODY, 4=TBA, -1=missing) and converted back to the training string category before every CatBoost/SHAP call |
| Missing values | `allow_missing=True`: CatBoost handles NaN natively, exactly as in training |
| Calibration | `probabilities_calibrated=False`: the explainer reads raw CatBoost scores. The dashboard's P(Critical) comes from a separate calibration step (src/train.py) |
| Feature metadata | `explainability/project_features.py` registers all 48 engineered features |
| Decision rule | The dashboard tier is **not** argmax: Critical when calibrated P(Critical) >= 0.13 (`final_config.json` → `thresholds.T1`). When the tier is Critical but argmax differs, the dashboard shows the SHAP contributions for the Critical class and the note "Flagged Critical because P(Critical) ≥ 0.13 (recall-first threshold)." |

---

## 1. Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# only if the production model uses them:
pip install xgboost catboost
```

Python 3.11+ is required. Tested on Python 3.14 with the versions recorded in `requirements.txt`.

## 2. Run the demo and tests

```bash
streamlit run explainability/demo_app.py     # interactive dashboard (production model, real test data)
python -m pytest -q                          # 36 unit tests (XGBoost/CatBoost tests skip if not installed)
python explainability/examples/integrate_your_model.py   # command-line integration example
```

The dashboard has these sections. **A** is the prediction summary (encounter ID, tier, scores,
time to TCA of the latest permitted CDM, and the 48-hour rule). **B** is the SHAP waterfall.
**C** shows the top-k features, coloured and labelled toward/away. **D** is the input feature
table with units, plus the permitted CDM history and trend plot. **E** is the generated
explanation. **F** lists uncertainty and limitations. Other tabs show global importance and the
raw JSON output. You can optionally display the held-out actual tier, for evaluation only.

---

## 3. Integration contract: what the ML team must provide

| # | Item | Requirements |
|---|------|--------------|
| 1 | **Fitted classifier** | Must have `predict_proba` and `classes_`. Auto-supported: `sklearn` `RandomForestClassifier` / `ExtraTreesClassifier` / `DecisionTreeClassifier`, `xgboost.XGBClassifier`, `catboost.CatBoostClassifier`. Any other probabilistic classifier, including an sklearn `Pipeline` with preprocessing, works with `adapter="kernel"` (slower, model-agnostic). The module never refits it. |
| 2 | **`feature_names`** | The exact ordered list used in training. If the model recorded names (`feature_names_in_`, XGBoost booster names, CatBoost `feature_names_`), they must match exactly, **including order**. |
| 3 | **Background data** | A DataFrame of training-derived feature rows with exactly `feature_names` as columns (≈100–1000 rows is enough; it is subsampled to `max_background=100`). It must contain no labels and no `event_id`. |
| 4 | **Class labels** | Either string labels equal to `{"Safe","Elevated","Critical"}`, or integers `0,1,2` meaning `class_names[0..2]`. Anything else needs an explicit `class_mapping={label: tier}`. |
| 5 | **Encounter features** | One row: a `pd.Series`/`dict` matched by name (reordered automatically), or a 1-D array already in `feature_names` order. It must be built **with exactly the training preprocessing**, using only CDMs with `time_to_tca >= 2`. An `event_id` entry is allowed: it becomes the encounter ID and is excluded from the features. |
| 6 | *(optional)* **CDM history** | The raw CDM rows of the same encounter **from the same split**. Display only: CDMs under 2 days are dropped, and it never affects predictions or SHAP. |
| 7 | *(optional)* **Feature metadata** | `FeatureMetadata` entries for any new engineered feature (label, description, unit if known). |
| 8 | *(optional)* **Calibration flag** | Pass `probabilities_calibrated=True` only if `predict_proba` was actually calibrated. Otherwise scores are worded as "uncalibrated model scores". |
| 9 | **Missing values** | They are rejected by default. Impute upstream exactly as in training, or pass `allow_missing=True` if the model handles NaN natively. |

### Minimal integration

```python
import joblib, json, pandas as pd
from explainability import CollisionRiskExplainer, explain_prediction, FeatureMetadata, DEFAULT_REGISTRY

model = joblib.load("model.joblib")
feature_names = json.load(open("feature_names.json"))
background = pd.read_parquet("train_features.parquet")[feature_names]   # features only
test = pd.read_parquet("test_features.parquet")                          # may include event_id

# Optional: describe a new engineered feature
DEFAULT_REGISTRY.register(FeatureMetadata(
    "cov_growth_rate", "Covariance growth rate",
    "Change in combined radial sigma per day across early CDMs.", unit=None))

# Build once, reuse for many encounters (the SHAP explainer is cached)
explainer = CollisionRiskExplainer(model, background, feature_names,
                                   class_names=["Safe", "Elevated", "Critical"])
result = explainer.explain(test.iloc[0])          # dict, JSON-serialisable
print(result["narrative"])

# Or the one-call functional API (also caches the explainer internally)
result = explain_prediction(model, test.iloc[0], background, feature_names,
                            class_names=["Safe", "Elevated", "Critical"])
```

See `examples/integrate_your_model.py` for a runnable version with file arguments.

### Supporting a new model family

Subclass `ModelAdapter` and implement `model_output`, `fit_explainer` and `_raw_shap_values`.
Set `output_space` to `"probability"` or `"log_odds"`. Pass an instance with
`adapter=MyAdapter(model)`. Normalising SHAP output shapes, mapping classes and checking
additivity are inherited.

---

## 4. Output schema (abridged)

```text
{
  schema_version, encounter_id, is_synthetic,
  model:      {model_type, adapter, model_classes, class_mapping},
  prediction: {predicted_class, class_scores{tier: score}, confidence_score, runner_up_class,
               runner_up_score, score_margin, scores_calibrated, score_type, target},
  shap:       {explained_class, output_space, output_space_description, explainer,
               base_value, model_output_value, base_values{}, model_output_values{},
               contributions[ {feature,label,value,unit,shap_value,direction,rank} ],  # sorted by |SHAP|
               top_features[...], contributions_by_class{tier:{feature:shap}},
               additivity{checked,max_abs_error,tolerance,passed}},
  inputs:     {feature_order, input_was_reordered, features[{feature,label,value,unit,description}]},
  early_telemetry: {provided, n_permitted_cdms, n_excluded_late_cdms, latest_permitted_time_to_tca_days, records[]},
  telemetry_evidence: [ {feature, source_column, time_to_tca_days[], values[]} ],
  timing, data_policy, limitations[], warnings[], narrative
}
```

`CollisionRiskExplainer.global_importance(data, max_samples=200)` returns the mean |SHAP| per
feature, both overall and per class.

---

## 5. Technical decisions

* **The adapter declares its output space, and the two spaces are never mixed.**
  - sklearn Random Forest, Extra Trees and Decision Tree use `TreeExplainer` (interventional,
    with the background data). For these models the raw output *is* the probability, so SHAP
    values are in **probability points** and add up to `predict_proba`.
  - XGBoost and CatBoost SHAP values are in **raw log-odds (margin)** space. Additivity is
    checked against the raw margin (`output_margin=True` / `RawFormulaVal`), never against
    probabilities. Class scores always come separately from `predict_proba`. Charts and text
    state the units.
  - CatBoost uses `tree_path_dependent`, because SHAP's interventional mode does not support
    it. The background is still validated, and the output reports
    `background_used_by_explainer: false`.
* **Additivity is enforced.** If `base + ΣSHAP` differs from the model output beyond tolerance
  (1e-4 for probability, 1e-3 relative for log-odds), an `AdditivityError` is raised. You can
  downgrade it to a warning with `strict_additivity=False`.
* **SHAP version independence.** `normalize_shap_values` accepts all of these:
  - lists of per-class arrays (old SHAP)
  - `(n, f, c)` arrays (new SHAP)
  - `(c, n, f)` arrays
  - `Explanation` objects
  - binary single-output arrays

  Any other shape raises an error instead of being guessed.
* **Class mapping is explicit.** Columns follow `model.classes_`. String labels are mapped by
  name. Integer labels must be `0..k-1`; anything else needs `class_mapping`. Sklearn's
  alphabetical class order (Critical, Elevated, Safe) is handled and tested.
* **Unsupported models fail loudly.** For example, sklearn `GradientBoostingClassifier` is
  rejected because SHAP's TreeExplainer only supports it for binary tasks. The error points
  to `adapter="kernel"`.
* **Caching.** Each `CollisionRiskExplainer` builds its SHAP explainer once. `explain_prediction`
  keeps a small LRU cache keyed by object identity, and the cache holds strong references so a
  key can never be reused by a different object.
* **Deterministic text.** `explanation_formatter.generate_narrative` builds sentences only
  from the explanation dict:
  - the tier and scores come from `predict_proba`
  - the features are the top-ranked SHAP contributions
  - the values are the real inputs

  Fixed caveats are always added: the tier is not a collision, SHAP is not causation, scores
  are not calibrated probabilities, and this is not a manoeuvre recommendation.
* **Units are never invented.** Units follow the dataset documentation where known: days, m,
  m/s, log10(Pc), sfu. `AP` and unregistered features have `unit=None` and are shown as "not
  established". `risk = -30` is always flagged as a placeholder.

### Data-leakage safeguards (enforced in code and tested)

| Rule | Enforcement |
|------|-------------|
| Only CDMs with `time_to_tca >= 2` days | `telemetry.filter_early_cdms` runs before any feature engineering. The CDM history is filtered before display. A feature vector with `latest_time_to_tca`/`time_to_tca` < 2 raises `DataLeakageError`. |
| No `final_tier`, `final_risk_log10_pc`, `final_miss_distance_m` (or any `final_*`) | Rejected in `feature_names`, background data, event features and the feature registry. |
| `event_id` is an identifier | It is rejected as a feature. It is split off from event inputs and used only as the encounter ID. `build_early_features` returns it as the index, not a column. |
| `event_id` restarts between train/test | Splits are generated and processed separately and never joined. A test checks that the IDs overlap and are not columns. |
| Trends come only from early CDMs | `delta_*`, `min_*` and `latest_*` are computed after the cutoff filter. A test tampers with the late CDMs and confirms the features do not change. |
| Evaluation separate from explanation | Final labels live in a separate `labels` frame. The dashboard shows them only on request and labels them "evaluation only". |

---

## 6. Known limitations

* **Synthetic demo.** The data uses a simplified isotropic-Gaussian Pc approximation, and the
  temporary RF scores about 95% on synthetic held-out data. That number says nothing about real
  performance.
* **SHAP explains the model, not physics.** Correlated features (for example
  `latest_miss_distance` and `min_miss_distance`) share credit in ways that depend on the
  background distribution.
* **Interventional TreeSHAP assumes features are independent** when it perturbs them, so
  attributions for strongly correlated telemetry should be read together.
* **Kernel adapter.** It is sampling-based, slower, and summarises the background with k-means.
* **Log-odds models.** For XGBoost and CatBoost, a contribution in log-odds does not translate
  linearly into probability points.
* **Engineered feature names.** Descriptions for engineered features rely on naming conventions
  (`latest_`, `min_`, `max_`, `mean_`, `std_`, `first_`, `delta_`). Features that follow none of
  these must be registered, otherwise they are shown by raw name with no unit.
* **Single-CDM trends.** `delta_*` features are 0 when only one early CDM exists. A delta
  computed from a `-30` placeholder is a difference of sentinels, not a measured change.
* **Not a decision system.** Model outputs do not replace the satellite operator's professional
  judgement.

## 7. Layout

```text
explainability/
    __init__.py               public API
    explainer.py              adapters, validation, SHAP, explain_prediction, global importance
    feature_metadata.py       feature registry, units, leakage rules (forbidden/identifier columns)
    explanation_formatter.py  deterministic narrative, limitations, tables, JSON
    visualizations.py         Plotly waterfall / top-k / scores / global / telemetry trend
    telemetry.py              2-day cutoff, leak-free feature engineering, tier definition
    synthetic_data.py         SYNTHETIC data + TEMPORARY Random Forest
    exceptions.py             error hierarchy
    demo_app.py               Streamlit dashboard
    tests/test_explainer.py   unit tests
examples/integrate_your_model.py
requirements.txt
pytest.ini
```
