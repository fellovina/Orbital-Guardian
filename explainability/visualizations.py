"""Plotly figures built from explanation dictionaries (no SHAP or model calls here).

Colour use: contributions are a diverging quantity, so "toward the predicted
tier" and "away from it" use the two poles of a red/blue diverging pair, and
every bar also carries a text label so direction never depends on colour alone.
Tier colours use the reserved status palette and are always paired with the
tier name.
"""

from __future__ import annotations

import plotly.graph_objects as go

from .feature_metadata import DEFAULT_REGISTRY, EARLY_CUTOFF_DAYS, FeatureRegistry, format_feature_value

TOWARD_COLOR = "#e34948"  # diverging warm pole
AWAY_COLOR = "#2a78d6"    # diverging cool pole
NEUTRAL_COLOR = "#898781"
SERIES_COLOR = "#2a78d6"
TIER_COLORS = {"Safe": "#0ca30c", "Elevated": "#fab219", "Critical": "#d03b3b"}
GRID = "#e1e0d9"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"


def _base_layout(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=INK)),
        height=height,
        margin=dict(l=10, r=110, t=70, b=40),
        plot_bgcolor="#fcfcfb",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', color=INK_SECONDARY, size=13),
        hoverlabel=dict(bgcolor="white", font_size=13),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#c3c2b7", zerolinewidth=1)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return fig


def _axis_title(explanation: dict) -> str:
    tier = explanation["prediction"]["predicted_class"]
    if explanation["shap"]["output_space"] == "probability":
        return f"Contribution to {tier} model score (probability points)"
    return f"Contribution to {tier} raw score (log-odds units)"


def _feature_label(c: dict, registry: FeatureRegistry) -> str:
    meta = registry.get(c["feature"])
    return f"{meta.label} = {format_feature_value(c['value'], meta, short=True)}"


def waterfall_figure(explanation: dict, max_display: int = 10, registry: FeatureRegistry | None = None) -> go.Figure:
    """SHAP waterfall for the predicted class: base value -> contributions -> model output."""
    registry = registry or DEFAULT_REGISTRY
    s = explanation["shap"]
    tier = explanation["prediction"]["predicted_class"]
    contribs = s["contributions"]
    shown = contribs[: max(1, max_display - 1)] if len(contribs) > max_display else contribs
    rest = contribs[len(shown):]

    labels = [f"Baseline ({tier}, reference data)"]
    measures = ["absolute"]
    values = [s["base_value"]]
    hover = [f"Average {tier} output over the reference data"]
    for c in shown:
        labels.append(_feature_label(c, registry))
        measures.append("relative")
        values.append(c["shap_value"])
        hover.append(f"{c['direction']} {tier}: {c['shap_value']:+.4f}")
    if rest:
        total_rest = sum(c["shap_value"] for c in rest)
        labels.append(f"{len(rest)} other features (combined)")
        measures.append("relative")
        values.append(total_rest)
        hover.append(f"combined: {total_rest:+.4f}")
    labels.append(f"Model output for {tier}")
    measures.append("total")
    values.append(s["model_output_value"])
    hover.append("Baseline + all contributions")

    text = [f"{values[0]:.3f}"] + [f"{v:+.3f}" for v in values[1:-1]] + [f"{values[-1]:.3f}"]
    fig = go.Figure(go.Waterfall(
        orientation="h",
        y=labels,
        x=values,
        measure=measures,
        text=text,
        textposition="outside",
        cliponaxis=False,
        customdata=hover,
        hovertemplate="%{y}<br>%{customdata}<extra></extra>",
        increasing=dict(marker=dict(color=TOWARD_COLOR)),
        decreasing=dict(marker=dict(color=AWAY_COLOR)),
        totals=dict(marker=dict(color=NEUTRAL_COLOR)),
        connector=dict(line=dict(color=GRID, width=1)),
    ))
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_xaxes(title_text=_axis_title(explanation))
    return _base_layout(
        fig, f"How each feature moved the {tier} output (red = toward, blue = away)", 120 + 38 * len(labels)
    )


def top_features_bar(explanation: dict, k: int = 5, registry: FeatureRegistry | None = None) -> go.Figure:
    """The k most influential features for the predicted class, signed and labelled."""
    registry = registry or DEFAULT_REGISTRY
    tier = explanation["prediction"]["predicted_class"]
    top = explanation["shap"]["contributions"][:k]
    fig = go.Figure()
    for direction, color, name in (("toward", TOWARD_COLOR, f"Pushes toward {tier}"),
                                   ("away", AWAY_COLOR, f"Pushes away from {tier}")):
        rows = [c for c in top if c["direction"] == direction]
        fig.add_trace(go.Bar(
            orientation="h",
            name=name,
            y=[_feature_label(c, registry) for c in rows],
            x=[c["shap_value"] for c in rows],
            marker=dict(color=color, line=dict(color="#fcfcfb", width=2)),
            text=[f"{c['shap_value']:+.3f} ({'toward' if c['shap_value'] > 0 else 'away'})" for c in rows],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>SHAP %{x:+.4f}<extra>" + name + "</extra>",
        ))
    order = [_feature_label(c, registry) for c in top]
    fig.update_yaxes(categoryorder="array", categoryarray=order[::-1], automargin=True)
    # Pad the axis so outside labels on either side never overlap the category labels.
    m = max((abs(c["shap_value"]) for c in top), default=1.0) or 1.0
    lo = -1.7 * m if any(c["shap_value"] < 0 for c in top) else 0.0
    fig.update_xaxes(title_text=_axis_title(explanation), range=[lo, 1.5 * m])
    fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.0, yanchor="bottom"), bargap=0.35)
    return _base_layout(fig, f"Top {len(top)} influential features for this encounter", 140 + 50 * len(top))


def class_scores_bar(explanation: dict) -> go.Figure:
    """Model scores per tier (from predict_proba)."""
    pred = explanation["prediction"]
    names = list(pred["class_scores"])
    scores = [pred["class_scores"][n] for n in names]
    fig = go.Figure(go.Bar(
        x=names,
        y=scores,
        marker=dict(color=[TIER_COLORS.get(n, SERIES_COLOR) for n in names], line=dict(color="#fcfcfb", width=2)),
        text=[f"{n}: {v:.2f}" for n, v in zip(names, scores)],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{x}: %{y:.3f}<extra></extra>",
    ))
    label = "Calibrated probability" if pred["scores_calibrated"] else "Model score (uncalibrated)"
    fig.update_yaxes(range=[0, 1.15], title_text=label, gridcolor=GRID)
    _base_layout(fig, "Predicted final-tier scores", 320)
    fig.update_xaxes(showgrid=False)
    return fig


def global_importance_bar(global_result: dict, top_n: int = 10, class_name: str | None = None) -> go.Figure:
    """Mean |SHAP| ranking, overall or for one class."""
    rows = (global_result["per_class"][class_name] if class_name else global_result["overall"])[:top_n]
    fig = go.Figure(go.Bar(
        orientation="h",
        y=[r["label"] for r in rows],
        x=[r["mean_abs_shap"] for r in rows],
        marker=dict(color=SERIES_COLOR, line=dict(color="#fcfcfb", width=2)),
        hovertemplate="%{y}<br>mean |SHAP| %{x:.4f}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", automargin=True)
    unit = "probability points" if global_result["output_space"] == "probability" else "log-odds units"
    fig.update_xaxes(title_text=f"Mean |SHAP| ({unit})")
    scope = f"class {class_name}" if class_name else "averaged over classes"
    return _base_layout(
        fig, f"Global feature importance ({scope}, n = {global_result['n_samples']})", 120 + 32 * len(rows)
    )


def telemetry_trend(explanation: dict, column: str, registry: FeatureRegistry | None = None) -> go.Figure | None:
    """Permitted early-CDM values of ``column`` versus days before TCA. None if unavailable."""
    registry = registry or DEFAULT_REGISTRY
    tel = explanation.get("early_telemetry", {})
    if not tel.get("provided") or column not in tel.get("columns", []):
        return None
    recs = [r for r in tel["records"] if r.get(column) is not None]
    if not recs:
        return None
    meta = registry.get(column)
    fig = go.Figure(go.Scatter(
        x=[r["time_to_tca"] for r in recs],
        y=[r[column] for r in recs],
        mode="lines+markers",
        line=dict(color=SERIES_COLOR, width=2),
        marker=dict(size=9, color=SERIES_COLOR, line=dict(color="#fcfcfb", width=2)),
        hovertemplate="%{x:.2f} days before TCA<br>%{y:,.4g}<extra></extra>",
        name=meta.label,
    ))
    fig.add_vline(x=EARLY_CUTOFF_DAYS, line=dict(color=NEUTRAL_COLOR, dash="dash", width=1),
                  annotation_text="48 h cutoff", annotation_position="top")
    fig.update_xaxes(autorange="reversed", title_text="Days before TCA (permitted CDMs only)")
    fig.update_yaxes(title_text=f"{meta.label}" + (f" ({meta.unit})" if meta.unit else ""), gridcolor=GRID)
    return _base_layout(fig, f"Early telemetry: {meta.label}", 320)