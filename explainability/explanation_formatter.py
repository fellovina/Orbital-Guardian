"""Deterministic, evidence-based natural-language explanations.

Every statement is derived from fields of the explanation dictionary produced by
:mod:`explainability.explainer`: the predicted tier and scores come from
``predict_proba``, feature mentions come from the ranked SHAP contributions, and
values come from the actual input vector. No external LLM is used and nothing
is generated that is not present in the input.
"""

from __future__ import annotations

import json
from typing import Any

from .feature_metadata import DEFAULT_REGISTRY, FeatureRegistry, _lower_first, format_feature_value

#: Shown in the dashboard and embedded in every explanation.
LIMITATIONS: tuple[str, ...] = (
    "The prediction concerns the final CDM risk classification of the encounter, not whether a "
    "collision will actually occur.",
    "Model estimates may be wrong, particularly for encounters unlike those in the training data.",
    "Class scores are model outputs; unless the model team has calibrated them they should not be "
    "read as true probabilities.",
    "SHAP values describe how the model used each feature, not physical causation.",
    "Only CDMs received at least 48 hours (2 days) before TCA are used; later developments are not reflected.",
    "Risk values of -30 (log10 Pc) are placeholders for near-zero probability, not measured values.",
    "Model outputs do not replace the professional judgement of satellite operators and are not "
    "manoeuvre recommendations.",
)

CLOSE_MARGIN = 0.15


def _with_article(label: str) -> str:
    return f"the {_lower_first(label)}"


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" and {items[-1]}"


def _describe(c: dict, registry: FeatureRegistry) -> str:
    meta = registry.get(c["feature"])
    return f"{_with_article(meta.label)} ({format_feature_value(c['value'], meta)})"


def generate_narrative(
    explanation: dict,
    registry: FeatureRegistry | None = None,
    max_features: int = 3,
) -> str:
    """Build the operator-facing paragraph from an explanation dictionary."""
    registry = registry or DEFAULT_REGISTRY
    pred = explanation["prediction"]
    shap_info = explanation["shap"]
    tier = pred["predicted_class"]
    enc = explanation.get("encounter_id")
    parts: list[str] = []

    prefix = "[SYNTHETIC EXAMPLE] " if explanation.get("is_synthetic") else ""
    subject = f"Encounter {enc}" if enc is not None else "This encounter"
    parts.append(f"{prefix}{subject} is predicted to finish as {tier}.")

    # Confidence (scores from predict_proba, never from SHAP).
    kind = "calibrated probability" if pred["scores_calibrated"] else "uncalibrated model score, not a calibrated probability"
    conf = f"The model gives {tier} a score of {pred['confidence_score']:.2f} ({kind})"
    if pred.get("runner_up_class") is not None:
        conf += f", versus {pred['runner_up_score']:.2f} for {pred['runner_up_class']}"
    parts.append(conf + ".")
    if pred.get("score_margin") is not None and pred["score_margin"] < CLOSE_MARGIN:
        parts.append("The top two classes are close, so this classification is uncertain.")
    elif pred["confidence_score"] < 0.5:
        parts.append("No class received a majority score, so this classification is uncertain.")

    top = shap_info["top_features"]
    toward = [c for c in top if c["direction"] == "toward"][:max_features]
    away = [c for c in top if c["direction"] == "away"][:max_features]
    if toward:
        noun = "contribution" if len(toward) == 1 else "contributions"
        verb = "was" if len(toward) == 1 else "were"
        parts.append(
            f"The strongest model {noun} toward this classification {verb} "
            f"{_join([_describe(c, registry) for c in toward])}."
        )
    else:
        parts.append(
            f"None of the most influential features pushed toward {tier}; the classification mainly "
            "reflects the model's baseline for this class over the reference data."
        )
    if away:
        parts.append(f"Pulling away from {tier}: {_join([_describe(c, registry) for c in away])}.")

    base, out = shap_info["base_value"], shap_info["model_output_value"]
    if shap_info["output_space"] == "probability":
        parts.append(
            f"Relative to the average {tier} score over the reference data ({base:.2f}), the feature "
            f"contributions add up to this encounter's score of {out:.2f}."
        )
    else:
        parts.append(
            f"Contributions are measured in raw log-odds units, moving the {tier} raw score from a "
            f"reference baseline of {base:.2f} to {out:.2f}."
        )

    tel = explanation.get("early_telemetry", {})
    t_latest = explanation.get("timing", {}).get("latest_permitted_time_to_tca_days")
    if tel.get("provided"):
        n = tel["n_permitted_cdms"]
        when = f" (latest {t_latest:.1f} days before TCA)" if t_latest is not None else ""
        parts.append(
            f"Supporting telemetry comes from the {n} CDM{'s' if n != 1 else ''} received at least "
            f"48 hours before TCA{when}."
        )
    elif t_latest is not None:
        parts.append(
            f"The inputs describe telemetry up to {t_latest:.1f} days before TCA; only CDMs at least "
            "48 hours before TCA are used."
        )

    for c in top:
        meta = registry.get(c["feature"])
        if c["value"] is not None and any(abs(c["value"] - s) < 1e-9 for s in meta.placeholder_values):
            parts.append(
                f"Note: {_with_article(meta.label)} is at the {c['value']:g} placeholder, which indicates "
                "negligible probability rather than a measured value."
            )

    if not shap_info["additivity"]["passed"]:
        parts.append("Warning: the SHAP values failed their consistency check and should not be relied on.")

    parts.append(
        "These contributions describe the model's reasoning, not physical causation, and the "
        "prediction concerns the final CDM risk tier, not a guarantee that the encounter will or will "
        "not result in a collision. This is not a manoeuvre recommendation; operators should apply "
        "their own professional judgement."
    )
    return " ".join(parts)


def feature_table(explanation: dict, registry: FeatureRegistry | None = None) -> list[dict]:
    """Rows for the input telemetry table: label, formatted value, unit, SHAP for predicted class."""
    registry = registry or DEFAULT_REGISTRY
    shap_by_feature = {c["feature"]: c for c in explanation["shap"]["contributions"]}
    rows = []
    for f in explanation["inputs"]["features"]:
        meta = registry.get(f["feature"])
        c = shap_by_feature[f["feature"]]
        rows.append({
            "Feature": meta.label,
            "Model column": f["feature"],
            "Value": format_feature_value(f["value"], meta),
            "Unit": meta.unit if meta.unit else "not established",
            f"SHAP toward {explanation['prediction']['predicted_class']}": round(c["shap_value"], 5),
            "Rank": c["rank"],
        })
    return sorted(rows, key=lambda r: r["Rank"])


def to_json(explanation: dict, indent: int | None = 2) -> str:
    """Serialise an explanation dictionary to JSON."""
    return json.dumps(explanation, indent=indent, default=_json_default)


def _json_default(o: Any) -> Any:
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serialisable")