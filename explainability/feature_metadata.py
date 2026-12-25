"""Feature metadata registry and data-leakage guards.

The registry turns raw feature names into operator-readable labels, descriptions
and units. It never invents a unit: if a feature's unit is not established it is
stored as ``None`` and displayed as such.

Engineered features are resolved from naming conventions (``latest_<base>``,
``min_<base>``, ``delta_<base>`` ...) built on top of registered base telemetry
fields. Teammates can register any additional feature with
:meth:`FeatureRegistry.register`.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field, replace
from typing import Iterable, Mapping

from .exceptions import DataLeakageError

# --------------------------------------------------------------------------- #
# Leakage policy (organisers' rules)
# --------------------------------------------------------------------------- #

#: Only CDMs with ``time_to_tca >= EARLY_CUTOFF_DAYS`` may be used.
EARLY_CUTOFF_DAYS: float = 2.0

#: Future-outcome columns that must never be model inputs.
FORBIDDEN_FEATURES: frozenset[str] = frozenset(
    {"final_tier", "final_risk_log10_pc", "final_miss_distance_m"}
)

#: Conservative pattern: any column starting with ``final_`` is treated as an outcome.
FORBIDDEN_PATTERNS: tuple[re.Pattern[str], ...] = (re.compile(r"^final_", re.IGNORECASE),)

#: Identifier columns: allowed to travel alongside data, never as predictive features.
IDENTIFIER_COLUMNS: frozenset[str] = frozenset({"event_id"})

#: Sentinel used by the dataset for near-zero probability (risk = log10(Pc)).
RISK_PLACEHOLDER: float = -30.0


def is_forbidden_feature(name: str) -> bool:
    """Return True if ``name`` is a known or pattern-matched future-outcome column."""
    return name in FORBIDDEN_FEATURES or any(p.search(name) for p in FORBIDDEN_PATTERNS)


def check_no_leakage(columns: Iterable[str], context: str = "input") -> None:
    """Raise :class:`DataLeakageError` if forbidden or identifier columns are present.

    Parameters
    ----------
    columns:
        Column / feature names to check.
    context:
        Short description used in the error message (e.g. ``"feature_names"``).
    """
    columns = list(columns)
    forbidden = sorted(c for c in columns if is_forbidden_feature(c))
    if forbidden:
        raise DataLeakageError(
            f"{context} contains future-outcome column(s) {forbidden}. Final labels "
            "(final_tier, final_risk_log10_pc, final_miss_distance_m, final_*) must never "
            "be model inputs or explanation inputs."
        )
    identifiers = sorted(c for c in columns if c in IDENTIFIER_COLUMNS)
    if identifiers:
        raise DataLeakageError(
            f"{context} contains identifier column(s) {identifiers}. event_id is an "
            "identifier (and restarts between train and test), not a predictive feature."
        )


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FeatureMetadata:
    """Human-readable description of one model feature.

    Attributes
    ----------
    name:
        Exact feature name as used by the model.
    label:
        Short operator-facing label.
    description:
        One or two sentences describing what the feature measures.
    unit:
        Physical unit, or ``None`` when it is not established. Never guessed.
    category:
        Grouping used for display (e.g. ``"geometry"``, ``"uncertainty"``).
    registered:
        False when the registry had no information and produced a generic fallback.
    placeholder_values:
        Sentinel values with special meaning (e.g. ``-30`` for near-zero risk).
    """

    name: str
    label: str
    description: str
    unit: str | None = None
    category: str = "other"
    registered: bool = True
    placeholder_values: Mapping[float, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["placeholder_values"] = {str(k): v for k, v in self.placeholder_values.items()}
        return d


_RISK_PLACEHOLDER_NOTE = {RISK_PLACEHOLDER: "placeholder for near-zero probability, not a measured value"}

#: Base telemetry fields (per-CDM columns). Units follow the hackathon dataset
#: documentation; ``None`` where not established.
DEFAULT_BASE_FEATURES: tuple[FeatureMetadata, ...] = (
    FeatureMetadata(
        "time_to_tca", "Time to TCA",
        "Time remaining between the CDM creation and the Time of Closest Approach.",
        "days", "timing",
    ),
    FeatureMetadata(
        "miss_distance", "Miss distance",
        "Estimated distance between the two objects at closest approach, as reported in the CDM.",
        "m", "geometry",
    ),
    FeatureMetadata(
        "relative_speed", "Relative speed",
        "Estimated relative speed of the two objects at closest approach.",
        "m/s", "geometry",
    ),
    FeatureMetadata(
        "relative_position_r", "Relative position (radial)",
        "Radial (R) component of the relative position at TCA in the target's RTN frame.",
        "m", "geometry",
    ),
    FeatureMetadata(
        "relative_position_t", "Relative position (along-track)",
        "Transverse / along-track (T) component of the relative position at TCA in the RTN frame.",
        "m", "geometry",
    ),
    FeatureMetadata(
        "relative_position_n", "Relative position (cross-track)",
        "Normal / cross-track (N) component of the relative position at TCA in the RTN frame.",
        "m", "geometry",
    ),
    FeatureMetadata(
        "c_sigma_r", "Chaser radial position uncertainty",
        "Standard deviation of the chaser (secondary object) position in the radial direction.",
        "m", "uncertainty",
    ),
    FeatureMetadata(
        "t_sigma_r", "Target radial position uncertainty",
        "Standard deviation of the target (protected satellite) position in the radial direction.",
        "m", "uncertainty",
    ),
    FeatureMetadata(
        "risk", "CDM risk estimate",
        "Collision-probability estimate reported in an individual early CDM, as log10(Pc). "
        "This is the risk stated in that message, not the predicted final risk.",
        "log10(Pc)", "risk", placeholder_values=_RISK_PLACEHOLDER_NOTE,
    ),
    FeatureMetadata(
        "max_risk_estimate", "Maximum risk estimate",
        "Upper-bound collision-probability estimate obtained by scaling the combined covariance, "
        "as log10(Pc), reported in an early CDM.",
        "log10(Pc)", "risk", placeholder_values=_RISK_PLACEHOLDER_NOTE,
    ),
    FeatureMetadata(
        "F10", "F10.7 solar radio flux",
        "10.7 cm solar radio flux, a proxy for solar activity that affects atmospheric drag.",
        "sfu (10^-22 W m^-2 Hz^-1)", "space_weather",
    ),
    FeatureMetadata(
        "AP", "Ap geomagnetic index",
        "Geomagnetic activity index; higher values indicate a more disturbed geomagnetic field. "
        "Unit as used in the dataset is not established here.",
        None, "space_weather",
    ),
)

#: Explicit engineered features that are not simple prefix aggregates.
DEFAULT_ENGINEERED_FEATURES: tuple[FeatureMetadata, ...] = (
    FeatureMetadata(
        "n_early_cdms", "Number of early CDMs",
        "Count of CDMs received at least 2 days before TCA for this encounter.",
        "count", "history",
    ),
)

#: Prefix -> (label template, description template, keeps base unit?)
_PREFIX_RULES: dict[str, tuple[str, str, bool]] = {
    "latest_": (
        "Latest early {label}",
        "{label} from the most recent CDM received at least 2 days before TCA. {desc}",
        True,
    ),
    "first_": (
        "First early {label}",
        "{label} from the earliest available CDM (all CDMs at least 2 days before TCA). {desc}",
        True,
    ),
    "min_": (
        "Minimum early {label}",
        "Minimum {label_lc} across CDMs received at least 2 days before TCA. {desc}",
        True,
    ),
    "max_": (
        "Maximum early {label}",
        "Maximum {label_lc} across CDMs received at least 2 days before TCA. {desc}",
        True,
    ),
    "mean_": (
        "Mean early {label}",
        "Mean {label_lc} across CDMs received at least 2 days before TCA. {desc}",
        True,
    ),
    "std_": (
        "Variability of early {label}",
        "Standard deviation of {label_lc} across CDMs received at least 2 days before TCA. {desc}",
        True,
    ),
    "delta_": (
        "Change in early {label}",
        "Latest minus first {label_lc} across CDMs received at least 2 days before TCA "
        "(0 when only one early CDM exists). {desc}",
        True,
    ),
}


def _lower_first(label: str) -> str:
    """Lower-case the first letter unless it starts an acronym (e.g. 'CDM', 'F10.7')."""
    if len(label) > 1 and (label[1].isupper() or label[1].isdigit()):
        return label
    return label[:1].lower() + label[1:]


class FeatureRegistry:
    """Configurable lookup of :class:`FeatureMetadata` by feature name."""

    def __init__(self, entries: Iterable[FeatureMetadata] | None = None, *, include_defaults: bool = True):
        self._entries: dict[str, FeatureMetadata] = {}
        if include_defaults:
            for m in (*DEFAULT_BASE_FEATURES, *DEFAULT_ENGINEERED_FEATURES):
                self._entries[m.name] = m
        for m in entries or ():
            self.register(m)

    # -- mutation ----------------------------------------------------------- #
    def register(self, metadata: FeatureMetadata, *, overwrite: bool = True) -> None:
        """Register or replace metadata for a feature.

        Raises :class:`DataLeakageError` if the feature is a forbidden outcome column.
        """
        check_no_leakage([metadata.name], context="Feature registry entry")
        if not overwrite and metadata.name in self._entries:
            raise ValueError(f"Feature '{metadata.name}' is already registered.")
        self._entries[metadata.name] = replace(metadata, registered=True)

    def register_many(self, entries: Iterable[FeatureMetadata]) -> None:
        for m in entries:
            self.register(m)

    # -- lookup ------------------------------------------------------------- #
    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def get(self, name: str) -> FeatureMetadata:
        """Return metadata for ``name``; derive engineered metadata or a generic fallback."""
        if name in self._entries:
            return self._entries[name]
        for prefix, (label_t, desc_t, keep_unit) in _PREFIX_RULES.items():
            if name.startswith(prefix):
                base = self._entries.get(name[len(prefix):])
                if base is None:
                    continue
                lc = _lower_first(base.label)
                # A change/spread of a log quantity is not itself on the placeholder scale.
                keeps_sentinel = prefix not in ("delta_", "std_")
                return FeatureMetadata(
                    name=name,
                    label=label_t.format(label=lc),
                    description=desc_t.format(label=base.label, label_lc=lc, desc=base.description),
                    unit=base.unit if keep_unit else None,
                    category=base.category,
                    registered=True,
                    placeholder_values=dict(base.placeholder_values) if keeps_sentinel else {},
                )
        return FeatureMetadata(
            name=name,
            label=name,
            description="No description registered for this feature. Ask the ML team to register metadata.",
            unit=None,
            category="unregistered",
            registered=False,
        )

    def describe(self, names: Iterable[str]) -> list[FeatureMetadata]:
        return [self.get(n) for n in names]


#: Shared default registry. Prefer creating your own instance if you register custom features.
DEFAULT_REGISTRY = FeatureRegistry()


def format_feature_value(
    value: float | int | None, meta: FeatureMetadata, precision: int = 4, short: bool = False
) -> str:
    """Format a feature value with its unit; flag placeholder sentinels explicitly.

    ``short=True`` abbreviates the placeholder note for chart labels.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "missing"
    value = float(value)
    for sentinel, note in meta.placeholder_values.items():
        if math.isclose(value, float(sentinel)):
            return f"{value:g} (placeholder)" if short else f"{value:g} ({note})"
    if meta.unit == "count":
        return f"{int(round(value))}"
    text = f"{value:,.{precision}g}" if abs(value) < 1e6 else f"{value:.3e}"
    return f"{text} {meta.unit}" if meta.unit else text