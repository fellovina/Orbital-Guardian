"""Feature metadata for the production model's engineered features (src/features.py).

Registers every model feature that the default registry does not know. Units follow the code in
src/features.py and the dataset documentation (time_to_tca in days, miss_distance and sigmas in m,
max_risk_estimate in log10(Pc)). Dimensionless ratios, flags, counts and the categorical code have
unit=None. Expanding-window statistics keep the unit of their base quantity (the same convention
as the module's own min_/max_/mean_/std_/delta_ rules); slopes are "<unit> per day".

All expanding statistics are computed per prediction point from CDMs 1..k only (CDMs with
time_to_tca >= that point's time_to_tca, and >= 2 days for every point used here).
"""
from __future__ import annotations

from explainability.feature_metadata import DEFAULT_REGISTRY, FeatureMetadata

#: c_object_type is a string category in training; the explainer needs numbers, so it is passed as
#: this fixed code (same order as src.features.OBJECT_TYPES; -1 = missing/unknown category).
OBJECT_TYPE_CODES = {"DEBRIS": 0, "UNKNOWN": 1, "PAYLOAD": 2, "ROCKET BODY": 3, "TBA": 4}
MISSING_CODE = -1

_SINGLE = [
    FeatureMetadata("c_sigma_r_sentinel", "Chaser radial sigma was a sentinel",
                    "1 if the chaser's radial position uncertainty had the sentinel value (~6.378e7 m) and was "
                    "set to missing, else 0.", None, "data quality"),
    FeatureMetadata("t_sigma_r_sentinel", "Target radial sigma was a sentinel",
                    "1 if the target's radial position uncertainty had the sentinel value (~6.378e7 m) and was "
                    "set to missing, else 0.", None, "data quality"),
    FeatureMetadata("c_sigma_r_missing", "Chaser radial sigma unavailable",
                    "1 if the chaser's radial position uncertainty is missing or was a sentinel, else 0.",
                    None, "data quality"),
    FeatureMetadata("c_object_type", "Chaser object type (code)",
                    "Type of the secondary object, encoded 0=DEBRIS, 1=UNKNOWN, 2=PAYLOAD, 3=ROCKET BODY, "
                    "4=TBA, -1=missing.", None, "object"),
    FeatureMetadata("log_md", "Miss distance (log10)", "log10 of the latest miss distance in metres.",
                    "log10(m)", "geometry"),
    FeatureMetadata("sigma_comb", "Combined radial uncertainty",
                    "sqrt(t_sigma_r^2 + c_sigma_r^2) of the latest CDM (sentinels treated as missing).",
                    "m", "uncertainty"),
    FeatureMetadata("log_sigma_comb", "Combined radial uncertainty (log10)",
                    "log10 of the combined radial uncertainty in metres.", "log10(m)", "uncertainty"),
    FeatureMetadata("md_over_sigma", "Miss distance / combined uncertainty",
                    "Latest miss distance divided by the combined radial uncertainty (dimensionless).",
                    None, "geometry"),
    FeatureMetadata("pos_r_norm", "Radial share of miss vector",
                    "Radial relative position divided by miss distance (dimensionless).", None, "geometry"),
    FeatureMetadata("pos_t_norm", "Along-track share of miss vector",
                    "Along-track relative position divided by miss distance (dimensionless).", None, "geometry"),
    FeatureMetadata("pos_n_norm", "Cross-track share of miss vector",
                    "Cross-track relative position divided by miss distance (dimensionless).", None, "geometry"),
    FeatureMetadata("log_pc_2d", "Simple 2D-Gaussian Pc (log10)",
                    "log10 of an isotropic 2D-Gaussian collision probability from miss distance and combined "
                    "sigma (hard-body radius 10 m), floored at -30. An approximation, not the CDM's Pc.",
                    "log10(Pc)", "risk"),
    FeatureMetadata("log_md_over_1km", "Miss distance vs 1 km (log10 ratio)",
                    "log10(miss distance / 1000 m); negative means inside the 1 km Critical boundary.",
                    None, "geometry"),
    FeatureMetadata("log_md_over_5km", "Miss distance vs 5 km (log10 ratio)",
                    "log10(miss distance / 5000 m); negative means inside the 5 km Elevated boundary.",
                    None, "geometry"),
    FeatureMetadata("n_cdms_seen", "CDMs received so far",
                    "Number of CDMs of this event received up to the prediction point.", None, "history"),
    FeatureMetadata("time_since_first", "Time since first CDM",
                    "time_to_tca of the first CDM minus time_to_tca of the latest CDM.", "days", "history"),
]

_BASES = {   # base feature -> (label, unit, category)
    "log_md": ("miss distance (log10)", "log10(m)", "geometry"),
    "max_risk_estimate": ("maximum risk estimate", "log10(Pc)", "risk"),
    "log_sigma_comb": ("combined radial uncertainty (log10)", "log10(m)", "uncertainty"),
    "log_pc_2d": ("2D-Gaussian Pc (log10)", "log10(Pc)", "risk"),
}
_STATS = {   # suffix -> (label template, description template, unit template)
    "delta": ("Change in {l} vs previous CDM", "Latest minus previous CDM value of the {l}.", "{u}"),
    "change_total": ("Change in {l} since first CDM", "Latest minus first CDM value of the {l}.", "{u}"),
    "min": ("Minimum {l} so far", "Minimum {l} across CDMs received so far.", "{u}"),
    "max": ("Maximum {l} so far", "Maximum {l} across CDMs received so far.", "{u}"),
    "mean": ("Mean {l} so far", "Mean {l} across CDMs received so far.", "{u}"),
    "std": ("Variability of {l} so far", "Standard deviation of the {l} across CDMs received so far.", "{u}"),
    "slope": ("Trend of {l}", "Least-squares slope of the {l} against time_to_tca over CDMs received so far "
              "(positive = value was higher further from TCA).", "{u} per day"),
    "at_tca": ("{l} extrapolated to TCA", "Linear extrapolation of the {l} trend to time_to_tca = 0.", "{u}"),
}

PROJECT_FEATURES: tuple[FeatureMetadata, ...] = tuple(_SINGLE) + tuple(
    FeatureMetadata(f"{base}_{suffix}", lt.format(l=label).capitalize(), dt.format(l=label),
                    ut.format(u=unit), category)
    for base, (label, unit, category) in _BASES.items()
    for suffix, (lt, dt, ut) in _STATS.items()
)


def register_project_features(registry=DEFAULT_REGISTRY) -> None:
    registry.register_many(PROJECT_FEATURES)
