"""Explainable-AI module for satellite collision risk-tier predictions.

Typical use::

    from explainability import explain_prediction
    result = explain_prediction(model, event_features, background_data, feature_names)
    print(result["narrative"])
"""

from .exceptions import (
    AdditivityError,
    ClassMappingError,
    DataLeakageError,
    ExplainabilityError,
    FeatureValidationError,
    ModelCompatibilityError,
)
from .explainer import (
    ADAPTERS,
    CatBoostAdapter,
    CollisionRiskExplainer,
    KernelProbabilityAdapter,
    ModelAdapter,
    SklearnTreeAdapter,
    XGBoostAdapter,
    clear_explainer_cache,
    explain_prediction,
    get_explainer,
    select_adapter,
)
from .explanation_formatter import LIMITATIONS, feature_table, generate_narrative, to_json
from .feature_metadata import (
    DEFAULT_REGISTRY,
    EARLY_CUTOFF_DAYS,
    FORBIDDEN_FEATURES,
    FeatureMetadata,
    FeatureRegistry,
    check_no_leakage,
)
from .telemetry import (
    TIER_NAMES,
    assign_risk_tier,
    build_early_features,
    filter_early_cdms,
    final_labels_for_evaluation,
)

__all__ = [
    "ADAPTERS", "AdditivityError", "CatBoostAdapter", "ClassMappingError", "CollisionRiskExplainer",
    "DEFAULT_REGISTRY", "DataLeakageError", "EARLY_CUTOFF_DAYS", "ExplainabilityError", "FORBIDDEN_FEATURES",
    "FeatureMetadata", "FeatureRegistry", "FeatureValidationError", "KernelProbabilityAdapter", "LIMITATIONS",
    "ModelAdapter", "ModelCompatibilityError", "SklearnTreeAdapter",
    "TIER_NAMES", "XGBoostAdapter", "assign_risk_tier", "build_early_features", "check_no_leakage",
    "clear_explainer_cache", "explain_prediction", "feature_table", "filter_early_cdms",
    "final_labels_for_evaluation", "generate_narrative", "get_explainer", "select_adapter", "to_json",
]
