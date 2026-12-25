"""Exception hierarchy for the explainability module.

Every failure that could otherwise lead to a silently wrong explanation raises
one of these, so the caller (UI, API, notebook) can decide how to surface it.
"""

from __future__ import annotations


class ExplainabilityError(Exception):
    """Base class for all explainability errors."""


class ModelCompatibilityError(ExplainabilityError):
    """The model type or its outputs cannot be explained reliably."""


class FeatureValidationError(ExplainabilityError):
    """Feature names, order, dimensions or values are invalid."""


class ClassMappingError(ExplainabilityError):
    """Model class labels cannot be mapped unambiguously to tier names."""


class DataLeakageError(ExplainabilityError):
    """Inputs contain future-outcome information or post-cutoff telemetry."""


class AdditivityError(ExplainabilityError):
    """SHAP values do not add up to the model output in the stated output space."""