"""Core SHAP explainability logic (UI-independent).

Public entry points
-------------------
* :class:`CollisionRiskExplainer` - build once per (model, background) and reuse.
* :func:`explain_prediction`      - convenience function with an internal cache.

Model support is provided by adapters (:class:`ModelAdapter` subclasses). Each
adapter declares the *output space* its SHAP values live in:

* ``"probability"`` - contributions are in predicted-probability points and add
  up to ``predict_proba`` (scikit-learn Random Forest / Extra Trees / Decision
  Tree with TreeSHAP, and the model-agnostic Kernel adapter).
* ``"log_odds"`` - contributions are in raw margin (log-odds / softmax-logit)
  units and add up to the raw model score, NOT to the probability (XGBoost,
  CatBoost).

The two spaces are never mixed: additivity is checked in the adapter's own space,
and predicted class scores are always taken from ``predict_proba`` separately.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .exceptions import (
    AdditivityError,
    ClassMappingError,
    DataLeakageError,
    FeatureValidationError,
    ModelCompatibilityError,
)
from .explanation_formatter import LIMITATIONS, generate_narrative
from .feature_metadata import (
    DEFAULT_REGISTRY,
    EARLY_CUTOFF_DAYS,
    FORBIDDEN_FEATURES,
    IDENTIFIER_COLUMNS,
    FeatureRegistry,
    check_no_leakage,
    is_forbidden_feature,
)
from .telemetry import TIER_NAMES, assert_feature_vector_is_early, filter_early_cdms, summarize_early_history

SCHEMA_VERSION = "1.0"

OUTPUT_SPACE_DESCRIPTIONS = {
    "probability": (
        "SHAP values are in model-score (probability) points: base value + sum of "
        "contributions = the model's predict_proba score for the class."
    ),
    "log_odds": (
        "SHAP values are in raw margin (log-odds) units: base value + sum of contributions = "
        "the model's raw score for the class. They are not probability points; class scores "
        "come from predict_proba separately."
    ),
}

# --------------------------------------------------------------------------- #
# SHAP output normalisation (handles SHAP version differences)
# --------------------------------------------------------------------------- #


def normalize_shap_values(
    raw: Any,
    n_samples: int,
    n_features: int,
    n_classes: int,
    output_space: str,
) -> np.ndarray:
    """Return SHAP values with shape ``(n_samples, n_features, n_classes)``.

    Accepts every layout produced by SHAP versions in use:

    * ``shap.Explanation`` objects (``.values``);
    * a list of ``n_classes`` arrays of shape ``(n_samples, n_features)`` (SHAP < 0.45);
    * an array ``(n_samples, n_features, n_classes)`` (SHAP >= 0.45);
    * an array ``(n_classes, n_samples, n_features)``;
    * a single ``(n_samples, n_features)`` array for binary models that only
      explain the positive class - class 0 is then the negation of class 1
      (valid in both probability and log-odds space).

    Raises :class:`ModelCompatibilityError` for any other shape.
    """
    if hasattr(raw, "values") and not isinstance(raw, (np.ndarray, list)):
        raw = raw.values
    if isinstance(raw, list):
        arrs = [np.asarray(a, dtype=float) for a in raw]
        if len(arrs) != n_classes or any(a.shape != (n_samples, n_features) for a in arrs):
            raise ModelCompatibilityError(
                f"Unexpected SHAP list output: {len(arrs)} arrays with shapes "
                f"{[a.shape for a in arrs]}; expected {n_classes} x ({n_samples}, {n_features})."
            )
        return np.stack(arrs, axis=-1)

    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 3:
        if arr.shape == (n_samples, n_features, n_classes):
            return arr
        if arr.shape == (n_classes, n_samples, n_features):
            return np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2 and arr.shape == (n_samples, n_features):
        if n_classes == 2:
            return np.stack([-arr, arr], axis=-1)
        if n_classes == 1:
            return arr[..., None]
    if arr.ndim == 1 and n_samples == 1 and arr.shape == (n_features,) and n_classes == 2:
        return np.stack([-arr, arr], axis=-1)[None, ...]
    raise ModelCompatibilityError(
        f"Unexpected SHAP output shape {arr.shape} for {n_samples} sample(s), {n_features} "
        f"feature(s), {n_classes} class(es) in {output_space} space. Refusing to guess the layout."
    )


def normalize_expected_value(raw: Any, n_classes: int, output_space: str) -> np.ndarray:
    """Return base values as an array of shape ``(n_classes,)``."""
    arr = np.atleast_1d(np.asarray(raw, dtype=float)).ravel()
    if arr.size == n_classes:
        return arr
    if arr.size == 1 and n_classes == 2:
        v = float(arr[0])
        return np.array([1.0 - v, v]) if output_space == "probability" else np.array([-v, v])
    raise ModelCompatibilityError(
        f"Unexpected SHAP expected_value of size {arr.size} for {n_classes} classes."
    )


def _as_two_class(arr: np.ndarray, n_classes: int, output_space: str) -> np.ndarray:
    """Expand a 1-D binary model output to ``(n, 2)`` consistently with the SHAP layout."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1 and n_classes == 2:
        return np.column_stack([1.0 - arr, arr] if output_space == "probability" else [-arr, arr])
    return arr


# --------------------------------------------------------------------------- #
# Adapters
# --------------------------------------------------------------------------- #


class ModelAdapter(ABC):
    """Uniform interface between a trained classifier and SHAP.

    Subclass this to support another model family. An adapter must never refit
    the model; it only reads it.
    """

    name: str = "base"
    output_space: str = "probability"
    explainer_description: str = ""
    uses_background_for_shap: bool = True

    def __init__(self, model: Any):
        if not hasattr(model, "predict_proba"):
            raise ModelCompatibilityError(
                f"{type(model).__name__} has no predict_proba(); a probabilistic classifier is required."
            )
        if getattr(model, "classes_", None) is None:
            raise ModelCompatibilityError(
                f"{type(model).__name__} has no classes_ attribute; is the model fitted?"
            )
        self.model = model
        self._explainer: Any = None

    # -- model introspection ------------------------------------------------ #
    @property
    def classes_(self) -> np.ndarray:
        return np.asarray(self.model.classes_)

    def model_feature_names(self) -> list[str] | None:
        """Feature names recorded by the model at training time, if any."""
        names = getattr(self.model, "feature_names_in_", None)
        return [str(n) for n in names] if names is not None else None

    def n_features(self) -> int | None:
        n = getattr(self.model, "n_features_in_", None)
        return int(n) if n is not None else None

    # -- predictions -------------------------------------------------------- #
    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        """Class scores from ``predict_proba`` (columns follow ``classes_``)."""
        return np.asarray(self.model.predict_proba(X), dtype=float)

    @abstractmethod
    def model_output(self, X: pd.DataFrame) -> np.ndarray:
        """Model output in ``output_space`` with shape ``(n, n_classes)``."""

    # -- SHAP --------------------------------------------------------------- #
    @abstractmethod
    def fit_explainer(self, background: pd.DataFrame) -> None:
        """Create and store the SHAP explainer (called once)."""

    @abstractmethod
    def _raw_shap_values(self, X: pd.DataFrame) -> Any:
        """Call the underlying SHAP explainer."""

    def _raw_expected_value(self) -> Any:
        return self._explainer.expected_value

    def shap_values(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(values (n, f, c), base_values (c,))`` in ``output_space``."""
        if self._explainer is None:
            raise ModelCompatibilityError("fit_explainer() must be called before shap_values().")
        n_classes = len(self.classes_)
        values = normalize_shap_values(
            self._raw_shap_values(X), len(X), X.shape[1], n_classes, self.output_space
        )
        base = normalize_expected_value(self._raw_expected_value(), n_classes, self.output_space)
        return values, base


class SklearnTreeAdapter(ModelAdapter):
    """scikit-learn RandomForest / ExtraTrees / DecisionTree classifiers.

    TreeSHAP with interventional perturbation over the background data. The raw
    output of these models *is* the class probability, so SHAP values are in
    probability space and add up to ``predict_proba``.
    """

    name = "sklearn_tree"
    output_space = "probability"
    explainer_description = "shap.TreeExplainer (interventional, background data, probability output)"
    SUPPORTED = frozenset({"RandomForestClassifier", "ExtraTreesClassifier", "DecisionTreeClassifier"})

    def model_output(self, X):
        return self.predict_scores(X)

    def fit_explainer(self, background):
        import shap

        self._explainer = shap.TreeExplainer(
            self.model, data=background, feature_perturbation="interventional", model_output="raw"
        )

    def _raw_shap_values(self, X):
        return self._explainer.shap_values(X, check_additivity=False)


class XGBoostAdapter(ModelAdapter):
    """xgboost.XGBClassifier: TreeSHAP in raw margin (log-odds / softmax logit) space."""

    name = "xgboost"
    output_space = "log_odds"
    explainer_description = "shap.TreeExplainer (interventional, background data, raw margin output)"

    def model_feature_names(self):
        names = self.model.get_booster().feature_names
        return list(names) if names is not None else None

    def model_output(self, X):
        return _as_two_class(self.model.predict(X, output_margin=True), len(self.classes_), self.output_space)

    def fit_explainer(self, background):
        import shap

        self._explainer = shap.TreeExplainer(
            self.model, data=background, feature_perturbation="interventional", model_output="raw"
        )

    def _raw_shap_values(self, X):
        return self._explainer.shap_values(X, check_additivity=False)


class CatBoostAdapter(ModelAdapter):
    """catboost.CatBoostClassifier: TreeSHAP (tree-path-dependent) in raw log-odds space.

    SHAP's interventional mode does not support CatBoost, so the tree's own
    training-cover statistics act as the reference distribution; the supplied
    background is still validated and used for global importance sampling.
    """

    name = "catboost"
    output_space = "log_odds"
    explainer_description = "shap.TreeExplainer (tree_path_dependent, raw log-odds output)"
    uses_background_for_shap = False

    def model_feature_names(self):
        names = getattr(self.model, "feature_names_", None)
        if not names or all(str(n).isdigit() for n in names):
            return None  # trained on an unnamed array
        return [str(n) for n in names]

    def n_features(self):
        names = getattr(self.model, "feature_names_", None)
        return len(names) if names else None

    def model_output(self, X):
        return _as_two_class(
            self.model.predict(X, prediction_type="RawFormulaVal"), len(self.classes_), self.output_space
        )

    def fit_explainer(self, background):
        import shap

        self._explainer = shap.TreeExplainer(self.model, feature_perturbation="tree_path_dependent")

    def _raw_shap_values(self, X):
        return self._explainer.shap_values(X)


class KernelProbabilityAdapter(ModelAdapter):
    """Model-agnostic KernelSHAP on ``predict_proba`` (opt-in only: ``adapter="kernel"``).

    Works for any fitted classifier with ``predict_proba`` (including pipelines
    with preprocessing). Slower and sampling-based; contributions are in
    probability space. Use when no tree adapter fits.
    """

    name = "kernel"
    output_space = "probability"
    explainer_description = "shap.KernelExplainer (model-agnostic, k-means background summary, probability output)"

    def __init__(self, model, nsamples: int | str = "auto", background_summary_size: int = 25, random_state: int = 0):
        super().__init__(model)
        self.nsamples = nsamples
        self.background_summary_size = background_summary_size
        self.random_state = random_state
        self._columns: list[str] | None = None

    def model_output(self, X):
        return self.predict_scores(X)

    def fit_explainer(self, background):
        import shap

        self._columns = list(background.columns)
        k = min(self.background_summary_size, len(background))
        summary = shap.kmeans(background.to_numpy(dtype=float), k) if k < len(background) else background.to_numpy()

        def f(arr: np.ndarray) -> np.ndarray:
            return self.predict_scores(pd.DataFrame(arr, columns=self._columns))

        self._explainer = shap.KernelExplainer(f, summary)

    def _raw_shap_values(self, X):
        np.random.seed(self.random_state)  # KernelSHAP sampling uses the global RNG
        return self._explainer.shap_values(X.to_numpy(dtype=float), nsamples=self.nsamples, silent=True)


ADAPTERS: dict[str, type[ModelAdapter]] = {
    "sklearn_tree": SklearnTreeAdapter,
    "xgboost": XGBoostAdapter,
    "catboost": CatBoostAdapter,
    "kernel": KernelProbabilityAdapter,
}


def select_adapter(model: Any, adapter: str | ModelAdapter | None = None) -> ModelAdapter:
    """Pick the adapter for ``model``.

    ``adapter`` may be an adapter instance, a key of :data:`ADAPTERS`, or None for
    auto-detection. Unknown model types raise :class:`ModelCompatibilityError`
    instead of falling back silently.
    """
    if isinstance(adapter, ModelAdapter):
        return adapter
    if isinstance(adapter, str):
        if adapter not in ADAPTERS:
            raise ModelCompatibilityError(f"Unknown adapter '{adapter}'. Available: {sorted(ADAPTERS)}")
        return ADAPTERS[adapter](model)

    cls, module = type(model).__name__, type(model).__module__
    if not hasattr(model, "predict_proba"):
        raise ModelCompatibilityError(
            f"{module}.{cls} has no predict_proba(); a probabilistic classifier is required."
        )
    if module.startswith("sklearn"):
        if cls in SklearnTreeAdapter.SUPPORTED:
            return SklearnTreeAdapter(model)
    if module.startswith("xgboost") and cls == "XGBClassifier":
        return XGBoostAdapter(model)
    if module.startswith("catboost") and cls == "CatBoostClassifier":
        return CatBoostAdapter(model)
    raise ModelCompatibilityError(
        f"Model type {module}.{cls} is not supported by an exact tree adapter. Supported: "
        "sklearn RandomForest/ExtraTrees/DecisionTree classifiers, "
        "xgboost.XGBClassifier, catboost.CatBoostClassifier. For other probabilistic "
        "classifiers pass adapter='kernel' (model-agnostic KernelSHAP), or implement a ModelAdapter."
    )


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #


def _py(x: Any) -> Any:
    """Convert numpy scalars to JSON-friendly Python types."""
    if isinstance(x, np.generic):
        return x.item()
    return x


def _clean_identifier(v: Any) -> Any:
    """Undo pandas' float upcast of integer IDs when a row is taken from a mixed frame."""
    v = _py(v)
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def resolve_class_mapping(
    model_classes: Sequence[Any],
    class_names: Sequence[str],
    class_mapping: Mapping[Any, str] | None = None,
) -> list[str]:
    """Return the tier name for each model output column (order of ``model.classes_``).

    Rules
    -----
    * ``class_mapping`` given: must map every model label to a distinct name in ``class_names``.
    * String labels: must be exactly the set ``class_names``.
    * Integer labels: must be ``0..k-1`` and are read as indices into ``class_names``.
    """
    names = list(class_names)
    labels = [_py(c) for c in model_classes]
    if len(set(names)) != len(names):
        raise ClassMappingError(f"class_names contains duplicates: {names}")
    if len(labels) != len(names):
        raise ClassMappingError(
            f"Model has {len(labels)} classes {labels} but {len(names)} class_names {names} were given."
        )
    if class_mapping is not None:
        mapping = {_py(k): v for k, v in class_mapping.items()}
        missing = [lab for lab in labels if lab not in mapping]
        if missing:
            raise ClassMappingError(f"class_mapping has no entry for model label(s) {missing}.")
        mapped = [mapping[lab] for lab in labels]
        if sorted(mapped) != sorted(names):
            raise ClassMappingError(f"class_mapping values {mapped} do not match class_names {names}.")
        return mapped
    if all(isinstance(lab, str) for lab in labels):
        if set(labels) != set(names):
            raise ClassMappingError(
                f"Model string labels {labels} do not match class_names {names}; pass class_mapping."
            )
        return labels
    if all(isinstance(lab, (int, np.integer)) and not isinstance(lab, bool) for lab in labels):
        if sorted(labels) != list(range(len(names))):
            raise ClassMappingError(
                f"Integer model labels {labels} are not 0..{len(names) - 1}; pass an explicit class_mapping."
            )
        return [names[int(lab)] for lab in labels]
    raise ClassMappingError(f"Cannot interpret model labels {labels}; pass an explicit class_mapping.")


def validate_feature_names(feature_names: Sequence[str], adapter: ModelAdapter) -> list[str]:
    """Check the declared feature order against leakage rules and the model itself."""
    if isinstance(feature_names, str) or not hasattr(feature_names, "__iter__"):
        raise FeatureValidationError("feature_names must be a list of strings.")
    names = [str(n) for n in feature_names]
    if not names:
        raise FeatureValidationError("feature_names is empty.")
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise FeatureValidationError(f"feature_names contains duplicates: {dupes}")
    check_no_leakage(names, context="feature_names")

    model_names = adapter.model_feature_names()
    if model_names is not None and model_names != names:
        if set(model_names) == set(names):
            raise FeatureValidationError(
                "feature_names are in a different order from the model's training order. "
                f"Model order: {model_names}"
            )
        raise FeatureValidationError(
            "feature_names do not match the model's training features. "
            f"Missing: {sorted(set(model_names) - set(names))}; "
            f"unexpected: {sorted(set(names) - set(model_names))}"
        )
    n = adapter.n_features()
    if n is not None and n != len(names):
        raise FeatureValidationError(f"Model expects {n} features but {len(names)} feature_names were given.")
    return names


def coerce_features(
    data: Any,
    feature_names: Sequence[str],
    context: str,
    allow_missing: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Convert input to a float DataFrame with columns exactly ``feature_names``.

    Named inputs (DataFrame / Series / dict) are matched by name and reordered;
    unnamed arrays must already be in ``feature_names`` order. Identifier columns
    (``event_id``) are split off and returned in ``info["identifiers"]``; future-
    outcome columns raise :class:`DataLeakageError`.
    """
    names = list(feature_names)
    info: dict[str, Any] = {"reordered": False, "identifiers": {}, "named_input": True}

    if isinstance(data, Mapping):
        data = pd.Series(dict(data))
    if isinstance(data, pd.Series):
        data = data.to_frame().T
    if isinstance(data, pd.DataFrame):
        cols = [str(c) for c in data.columns]
        data = data.copy()
        data.columns = cols
        forbidden = [c for c in cols if is_forbidden_feature(c)]
        if forbidden:
            raise DataLeakageError(
                f"{context} contains future-outcome column(s) {forbidden}; they must not be passed "
                "to the explainer."
            )
        for idc in IDENTIFIER_COLUMNS & set(cols):
            info["identifiers"][idc] = [_clean_identifier(v) for v in data[idc].tolist()]
            data = data.drop(columns=idc)
            cols.remove(idc)
        missing = [n for n in names if n not in cols]
        extra = [c for c in cols if c not in names]
        if missing or extra:
            raise FeatureValidationError(
                f"{context} columns do not match feature_names. Missing: {missing}; unexpected: {extra}"
            )
        info["reordered"] = cols != names
        frame = data[names]
    else:
        arr = np.asarray(data)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != len(names):
            raise FeatureValidationError(
                f"{context} has shape {np.asarray(data).shape}; expected (n, {len(names)}) "
                "in feature_names order."
            )
        info["named_input"] = False
        frame = pd.DataFrame(arr, columns=names)

    try:
        frame = frame.apply(pd.to_numeric, errors="raise").astype(float)
    except (ValueError, TypeError) as exc:
        raise FeatureValidationError(f"{context} contains non-numeric values: {exc}") from exc
    values = frame.to_numpy()
    if np.isinf(values).any():
        bad = sorted(frame.columns[np.isinf(values).any(axis=0)])
        raise FeatureValidationError(f"{context} contains infinite values in {bad}.")
    if not allow_missing and np.isnan(values).any():
        bad = sorted(frame.columns[np.isnan(values).any(axis=0)])
        raise FeatureValidationError(
            f"{context} contains missing values in {bad}. Impute upstream exactly as in training, "
            "or set allow_missing=True if the model handles NaN natively."
        )
    return frame.reset_index(drop=True), info


# --------------------------------------------------------------------------- #
# Explainer
# --------------------------------------------------------------------------- #


class CollisionRiskExplainer:
    """SHAP explainer for a trained collision-risk tier classifier.

    Build once per (model, background data); the SHAP explainer is cached on the
    instance. The model is never refitted.

    Parameters
    ----------
    model:
        Fitted classifier with ``predict_proba`` and ``classes_``.
    background_data:
        Reference sample of training-derived feature rows (same feature schema,
        no outcome or identifier columns). Down-sampled to ``max_background``.
    feature_names:
        Exact ordered feature names used in training.
    class_names:
        Tier names. Integer model labels are read as indices into this list.
    class_mapping:
        Optional explicit ``{model_label: tier_name}`` mapping.
    adapter:
        ``None`` (auto), an :data:`ADAPTERS` key, or a :class:`ModelAdapter` instance.
    registry:
        :class:`FeatureRegistry` for labels/units.
    probabilities_calibrated:
        Set True only if the ML team has calibrated ``predict_proba``; changes
        the wording of confidence statements.
    allow_missing:
        Accept NaN inputs (only if the model handles NaN natively).
    additivity_tolerance:
        Max allowed |base + sum(SHAP) - model output|; defaults depend on output space.
    strict_additivity:
        Raise :class:`AdditivityError` on failure (default) instead of only warning.
    """

    def __init__(
        self,
        model: Any,
        background_data: Any,
        feature_names: Sequence[str],
        class_names: Sequence[str] = TIER_NAMES,
        class_mapping: Mapping[Any, str] | None = None,
        adapter: str | ModelAdapter | None = None,
        registry: FeatureRegistry | None = None,
        max_background: int = 100,
        probabilities_calibrated: bool = False,
        allow_missing: bool = False,
        additivity_tolerance: float | None = None,
        strict_additivity: bool = True,
        random_state: int = 0,
    ):
        self.model = model
        self.adapter = select_adapter(model, adapter)
        self.feature_names = validate_feature_names(feature_names, self.adapter)
        self.class_names = list(class_names)
        self.column_class_names = resolve_class_mapping(self.adapter.classes_, self.class_names, class_mapping)
        self.registry = registry or DEFAULT_REGISTRY
        self.probabilities_calibrated = probabilities_calibrated
        self.allow_missing = allow_missing
        self.strict_additivity = strict_additivity
        self.random_state = random_state
        self.additivity_tolerance = (
            additivity_tolerance
            if additivity_tolerance is not None
            else (1e-4 if self.adapter.output_space == "probability" else 1e-3)
        )

        background, _ = coerce_features(background_data, self.feature_names, "background_data", allow_missing)
        if len(background) == 0:
            raise FeatureValidationError("background_data is empty.")
        if len(background) > max_background:
            background = background.sample(max_background, random_state=random_state).reset_index(drop=True)
        self.background = background
        try:
            self.adapter.fit_explainer(background)
        except Exception as exc:  # SHAP raises several unrelated types for unsupported models
            raise ModelCompatibilityError(
                f"SHAP could not build an explainer for {type(model).__name__} with adapter "
                f"'{self.adapter.name}': {exc}"
            ) from exc

    # -- public ------------------------------------------------------------- #
    @property
    def output_space(self) -> str:
        return self.adapter.output_space

    def explain(
        self,
        event_features: Any,
        event_id: Any | None = None,
        cdm_history: pd.DataFrame | None = None,
        top_k: int = 5,
        is_synthetic: bool = False,
        include_narrative: bool = True,
    ) -> dict:
        """Explain one encounter. Returns a JSON-serialisable dictionary.

        ``cdm_history`` (optional) is display-only evidence; CDMs with
        ``time_to_tca < 2`` days are excluded and never influence the prediction.
        """
        x, info = coerce_features(event_features, self.feature_names, "event_features", self.allow_missing)
        if len(x) != 1:
            raise FeatureValidationError(f"event_features must describe exactly one encounter, got {len(x)} rows.")
        assert_feature_vector_is_early(x.iloc[0])

        if event_id is None:
            ids = info["identifiers"].get("event_id")
            event_id = ids[0] if ids else None
        warnings: list[str] = []

        # --- prediction (probability / score space) ---
        scores_raw = self.adapter.predict_scores(x)[0]
        if scores_raw.shape != (len(self.class_names),):
            raise ModelCompatibilityError(
                f"predict_proba returned shape {scores_raw.shape}; expected ({len(self.class_names)},)."
            )
        scores = {self.column_class_names[j]: float(scores_raw[j]) for j in range(len(scores_raw))}
        pred_col = int(np.argmax(scores_raw))
        pred_name = self.column_class_names[pred_col]
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        runner_up = ranked[1] if len(ranked) > 1 else (None, None)

        # --- SHAP (adapter output space) ---
        values, base = self.adapter.shap_values(x)
        values = values[0]  # (f, c)
        output = self.adapter.model_output(x)[0]
        additivity = self._check_additivity(base, values, output)
        if not additivity["passed"]:
            msg = (
                f"SHAP additivity check failed in {self.output_space} space "
                f"(max error {additivity['max_abs_error']:.3g} > tolerance {self.additivity_tolerance:.3g})."
            )
            if self.strict_additivity:
                raise AdditivityError(msg)
            warnings.append(msg)
        if self.output_space == "log_odds" and len(output) > 1:
            softmax = np.exp(output - output.max())
            softmax /= softmax.sum()
            if not np.allclose(softmax, scores_raw, atol=1e-3):
                warnings.append(
                    "predict_proba does not equal softmax of the raw scores; probabilities may be "
                    "post-processed. SHAP values explain the raw scores only."
                )

        row = x.iloc[0]
        contribs = []
        for i, fname in enumerate(self.feature_names):
            meta = self.registry.get(fname)
            sv = float(values[i, pred_col])
            contribs.append({
                "feature": fname,
                "label": meta.label,
                "value": float(row[fname]) if not math.isnan(row[fname]) else None,
                "unit": meta.unit,
                "shap_value": sv,
                "direction": "toward" if sv > 1e-12 else "away" if sv < -1e-12 else "neutral",
                "metadata_registered": meta.registered,
            })
        contribs.sort(key=lambda c: abs(c["shap_value"]), reverse=True)
        for rank, c in enumerate(contribs, start=1):
            c["rank"] = rank
        top = contribs[: max(0, top_k)]
        unregistered = [c["feature"] for c in top if not c["metadata_registered"]]
        if unregistered:
            warnings.append(f"No metadata registered for influential feature(s) {unregistered}; shown by raw name.")

        history = summarize_early_history(cdm_history)
        if history.get("provided") and history["n_excluded_late_cdms"]:
            warnings.append(
                f"{history['n_excluded_late_cdms']} CDM(s) with time_to_tca < {EARLY_CUTOFF_DAYS:g} days "
                "were excluded from the displayed telemetry."
            )
        warnings.extend(self._history_consistency(row, cdm_history))

        result = {
            "schema_version": SCHEMA_VERSION,
            "encounter_id": _py(event_id) if event_id is not None else None,
            "is_synthetic": bool(is_synthetic),
            "model": {
                "model_type": f"{type(self.model).__module__}.{type(self.model).__name__}",
                "adapter": self.adapter.name,
                "model_classes": [_py(c) for c in self.adapter.classes_],
                "class_mapping": {str(_py(c)): n for c, n in zip(self.adapter.classes_, self.column_class_names)},
            },
            "prediction": {
                "predicted_class": pred_name,
                "class_scores": {n: scores[n] for n in self.class_names},
                "confidence_score": float(scores_raw[pred_col]),
                "runner_up_class": runner_up[0],
                "runner_up_score": runner_up[1],
                "score_margin": float(scores_raw[pred_col] - runner_up[1]) if runner_up[1] is not None else None,
                "scores_calibrated": self.probabilities_calibrated,
                "score_type": (
                    "calibrated probability (as declared by the model team)"
                    if self.probabilities_calibrated
                    else "uncalibrated model score from predict_proba"
                ),
                "target": "final CDM risk tier (not whether a collision occurs)",
            },
            "shap": {
                "explained_class": pred_name,
                "output_space": self.output_space,
                "output_space_description": OUTPUT_SPACE_DESCRIPTIONS[self.output_space],
                "explainer": self.adapter.explainer_description,
                "background_size": int(len(self.background)),
                "background_used_by_explainer": self.adapter.uses_background_for_shap,
                "base_value": float(base[pred_col]),
                "model_output_value": float(output[pred_col]),
                "base_values": {self.column_class_names[j]: float(base[j]) for j in range(len(base))},
                "model_output_values": {self.column_class_names[j]: float(output[j]) for j in range(len(output))},
                "contributions": contribs,
                "top_features": top,
                "contributions_by_class": {
                    self.column_class_names[j]: {f: float(values[i, j]) for i, f in enumerate(self.feature_names)}
                    for j in range(values.shape[1])
                },
                "additivity": additivity,
            },
            "inputs": {
                "feature_order": list(self.feature_names),
                "input_was_reordered": info["reordered"],
                "features": [
                    {
                        "feature": f,
                        "label": self.registry.get(f).label,
                        "value": float(row[f]) if not math.isnan(row[f]) else None,
                        "unit": self.registry.get(f).unit,
                        "description": self.registry.get(f).description,
                    }
                    for f in self.feature_names
                ],
            },
            "early_telemetry": history,
            "telemetry_evidence": self._telemetry_evidence(top, cdm_history),
            "timing": self._timing(row, history),
            "data_policy": {
                "early_cutoff_days": EARLY_CUTOFF_DAYS,
                "forbidden_outcome_features": sorted(FORBIDDEN_FEATURES) + ["final_*"],
                "identifier_columns_excluded": sorted(info["identifiers"]),
                "final_labels_used": False,
            },
            "limitations": list(LIMITATIONS),
            "warnings": warnings,
        }
        if include_narrative:
            result["narrative"] = generate_narrative(result, self.registry)
        return result

    def global_importance(self, data: Any, max_samples: int = 200) -> dict:
        """Mean |SHAP| per feature over a limited sample of training-derived rows.

        ``data`` must contain only the model's features (identifier columns are
        dropped; outcome columns raise).
        """
        X, _ = coerce_features(data, self.feature_names, "global_importance data", self.allow_missing)
        if len(X) > max_samples:
            X = X.sample(max_samples, random_state=self.random_state).reset_index(drop=True)
        values, _ = self.adapter.shap_values(X)
        mean_abs = np.abs(values).mean(axis=0)  # (f, c)
        per_class = {
            self.column_class_names[j]: self._ranked_importance(mean_abs[:, j]) for j in range(mean_abs.shape[1])
        }
        return {
            "n_samples": int(len(X)),
            "output_space": self.output_space,
            "output_space_description": OUTPUT_SPACE_DESCRIPTIONS[self.output_space],
            "overall": self._ranked_importance(mean_abs.mean(axis=1)),
            "per_class": {n: per_class[n] for n in self.class_names},
            "note": "Mean absolute SHAP value: average magnitude of influence on the model, not causal effect.",
        }

    # -- internals ---------------------------------------------------------- #
    def _ranked_importance(self, vec: np.ndarray) -> list[dict]:
        order = np.argsort(-vec)
        return [
            {"feature": self.feature_names[i], "label": self.registry.get(self.feature_names[i]).label,
             "mean_abs_shap": float(vec[i])}
            for i in order
        ]

    def _check_additivity(self, base: np.ndarray, values: np.ndarray, output: np.ndarray) -> dict:
        recon = base + values.sum(axis=0)
        if recon.shape != output.shape:
            raise ModelCompatibilityError(f"Model output shape {output.shape} does not match SHAP classes {recon.shape}.")
        err = float(np.max(np.abs(recon - output)))
        tol = self.additivity_tolerance * max(1.0, float(np.max(np.abs(output))))
        return {"checked": True, "output_space": self.output_space, "max_abs_error": err,
                "tolerance": tol, "passed": bool(err <= tol)}

    @staticmethod
    def _timing(row: pd.Series, history: dict) -> dict:
        if history.get("provided") and history.get("latest_permitted_time_to_tca_days") is not None:
            return {"latest_permitted_time_to_tca_days": history["latest_permitted_time_to_tca_days"],
                    "source": "cdm_history"}
        for name in ("latest_time_to_tca", "time_to_tca"):
            if name in row.index and pd.notna(row[name]):
                return {"latest_permitted_time_to_tca_days": float(row[name]), "source": f"feature:{name}"}
        return {"latest_permitted_time_to_tca_days": None, "source": "not available"}

    def _history_consistency(self, row: pd.Series, cdm_history: pd.DataFrame | None) -> list[str]:
        """Flag disagreements between ``latest_<col>`` features and the supplied history."""
        if cdm_history is None:
            return []
        early = filter_early_cdms(cdm_history)
        if early.empty:
            return ["No permitted CDMs (time_to_tca >= 2 days) in the supplied history."]
        last = early.sort_values("time_to_tca").iloc[0]
        out = []
        for f in self.feature_names:
            if f.startswith("latest_") and f[7:] in last.index and pd.notna(last[f[7:]]):
                if not math.isclose(float(row[f]), float(last[f[7:]]), rel_tol=1e-6, abs_tol=1e-9):
                    out.append(
                        f"Feature '{f}' ({float(row[f]):g}) differs from the latest permitted CDM in the "
                        f"supplied history ({float(last[f[7:]]):g}); check that both describe the same encounter."
                    )
        return out

    def _telemetry_evidence(self, top: list[dict], cdm_history: pd.DataFrame | None) -> list[dict]:
        """For influential features derived from a CDM column, return that column's early series."""
        if cdm_history is None:
            return []
        early = filter_early_cdms(cdm_history).sort_values("time_to_tca", ascending=False)
        evidence = []
        for c in top:
            base = c["feature"]
            for prefix in ("latest_", "first_", "min_", "max_", "mean_", "std_", "delta_"):
                if base.startswith(prefix):
                    base = base[len(prefix):]
                    break
            if base in early.columns and base != "time_to_tca":
                evidence.append({
                    "feature": c["feature"],
                    "source_column": base,
                    "time_to_tca_days": [float(v) for v in early["time_to_tca"]],
                    "values": [None if pd.isna(v) else float(v) for v in early[base]],
                })
        return evidence


# --------------------------------------------------------------------------- #
# Functional API with caching
# --------------------------------------------------------------------------- #

_CACHE_SIZE = 4
_explainer_cache: "OrderedDict[tuple, tuple[Any, Any, CollisionRiskExplainer]]" = OrderedDict()


def get_explainer(
    model: Any,
    background_data: Any,
    feature_names: Sequence[str],
    class_names: Sequence[str] = TIER_NAMES,
    **kwargs: Any,
) -> CollisionRiskExplainer:
    """Return a cached :class:`CollisionRiskExplainer` for this model/background pair.

    The cache holds strong references to the model and background objects, so a
    key built from ``id()`` cannot be reused by a different object while cached.
    If you mutate the background data in place, call :func:`clear_explainer_cache`.
    """
    key = (id(model), id(background_data), tuple(feature_names), tuple(class_names),
           tuple(sorted((k, repr(v)) for k, v in kwargs.items())))
    hit = _explainer_cache.get(key)
    if hit is not None and hit[0] is model and hit[1] is background_data:
        _explainer_cache.move_to_end(key)
        return hit[2]
    explainer = CollisionRiskExplainer(model, background_data, feature_names, class_names, **kwargs)
    _explainer_cache[key] = (model, background_data, explainer)
    while len(_explainer_cache) > _CACHE_SIZE:
        _explainer_cache.popitem(last=False)
    return explainer


def clear_explainer_cache() -> None:
    _explainer_cache.clear()


def explain_prediction(
    model: Any,
    event_features: Any,
    background_data: Any,
    feature_names: Sequence[str],
    class_names: Sequence[str] = TIER_NAMES,
    *,
    event_id: Any | None = None,
    cdm_history: pd.DataFrame | None = None,
    top_k: int = 5,
    is_synthetic: bool = False,
    **explainer_kwargs: Any,
) -> dict:
    """Explain one encounter's predicted final risk tier.

    Parameters
    ----------
    model:
        Trained classifier (not refitted).
    event_features:
        One encounter's processed features: Series/dict (matched by name) or a
        1-D array in ``feature_names`` order. An ``event_id`` entry is used as
        the encounter ID and excluded from the features.
    background_data:
        Training-derived reference rows with exactly ``feature_names`` columns.
    feature_names:
        Exact ordered training feature names.
    class_names:
        Tier names (default Safe, Elevated, Critical).
    event_id, cdm_history, top_k, is_synthetic:
        See :meth:`CollisionRiskExplainer.explain`.
    **explainer_kwargs:
        Forwarded to :class:`CollisionRiskExplainer` (e.g. ``class_mapping``,
        ``adapter``, ``registry``, ``probabilities_calibrated``).

    Returns
    -------
    dict
        JSON-serialisable explanation (see README for the schema).
    """
    explainer = get_explainer(model, background_data, feature_names, class_names, **explainer_kwargs)
    return explainer.explain(event_features, event_id=event_id, cdm_history=cdm_history,
                             top_k=top_k, is_synthetic=is_synthetic)