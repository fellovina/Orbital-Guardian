"""Streamlit demo of the explainability module on the production model and real test data.

Run from the project root:

    streamlit run explainability/demo_app.py

The UI only renders results; all explanation logic lives in explainer.py,
explanation_formatter.py and visualizations.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `streamlit run explainability/demo_app.py` without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from explainability import CollisionRiskExplainer, feature_table, to_json  # noqa: E402
from explainability.feature_metadata import EARLY_CUTOFF_DAYS  # noqa: E402
from explainability.load_production import (  # noqa: E402
    TEST_EVENT_PREDICTIONS, build_explainer, critical_contributions, load_model_and_data)
from explainability.telemetry import filter_early_cdms  # noqa: E402
from explainability.visualizations import (  # noqa: E402
    class_scores_bar,
    global_importance_bar,
    telemetry_trend,
    top_features_bar,
    waterfall_figure,
)

TIER_ICONS = {"Safe": "🟢", "Elevated": "🟠", "Critical": "🔴"}

st.set_page_config(page_title="Collision Risk Explainability", layout="wide")


@st.cache_resource(show_spinner="Loading production model, real features and SHAP explainer...")
def load_demo():
    model, feature_names, background, test_features, test_cdms, _ = load_model_and_data()
    explainer = build_explainer(model, feature_names, background)
    global_imp = explainer.global_importance(background, max_samples=200)
    # dashboard tier = recall-first threshold rule from src.predict (not argmax)
    predicted = pd.read_csv(TEST_EVENT_PREDICTIONS).set_index("event_id")["predicted_tier"]
    return explainer, test_features, test_cdms, global_imp, predicted


def encounter_label(eid: int) -> str:
    return f"TEST-{eid}"


explainer, test_features, test_cdms, global_imp, predicted = load_demo()

st.title("Satellite collision risk: prediction explainability")
st.caption("Production CatBoost model, real test encounters at each event's latest CDM (>= 2 days before TCA). "
           "Displayed tiers use the recall-first rule: Critical when calibrated P(Critical) >= 0.13.")

# --- sidebar ----------------------------------------------------------------
with st.sidebar:
    st.header("Encounter selection")
    tiers = st.multiselect("Filter by predicted tier", ["Safe", "Elevated", "Critical"],
                           default=["Safe", "Elevated", "Critical"])
    ids = [i for i in test_features.index if predicted[i] in tiers] or list(test_features.index)
    eid = st.selectbox("Test encounter", ids,
                       format_func=lambda i: f"{encounter_label(i)} (predicted {predicted[i]})")
    top_k = st.slider("Features in importance chart", 3, 10, 5)
    waterfall_n = st.slider("Rows in waterfall", 5, len(explainer.feature_names) + 1, 10)

history = test_cdms[test_cdms["event_id"] == eid]
explanation = explainer.explain(
    test_features.loc[eid],
    event_id=encounter_label(eid),
    cdm_history=history,
    top_k=top_k,
    is_synthetic=False,
)
pred = explanation["prediction"]
tier = pred["predicted_class"]

tab_local, tab_global, tab_json = st.tabs(["Encounter explanation", "Global model behaviour", "JSON output"])

with tab_local:
    # A. Prediction summary --------------------------------------------------
    st.subheader("A. Prediction summary")
    t_latest = explanation["timing"]["latest_permitted_time_to_tca_days"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Encounter ID", explanation["encounter_id"])
    c2.metric("Predicted final risk tier", f"{TIER_ICONS.get(tier, '')} {tier}")
    c3.metric("Model score for predicted tier", f"{pred['confidence_score']:.2f}",
              help=pred["score_type"])
    c4.metric("Latest permitted CDM: time to TCA", f"{t_latest:.2f} days" if t_latest is not None else "n/a")
    st.info(
        f"Only CDMs received at least {EARLY_CUTOFF_DAYS * 24:.0f} hours ({EARLY_CUTOFF_DAYS:g} days) before TCA "
        "are used. The prediction is the encounter's **final CDM risk tier**, not whether a collision occurs. "
        f"Scores are {pred['score_type']}s."
    )
    if predicted[eid] == "Critical" and tier != "Critical":
        st.warning("Flagged Critical because P(Critical) ≥ 0.13 (recall-first threshold).")
        st.caption("Top contributions toward the Critical class (raw log-odds SHAP):")
        st.dataframe(pd.DataFrame(critical_contributions(explanation)), hide_index=True, width="stretch")
    left, right = st.columns([1, 2])
    left.plotly_chart(class_scores_bar(explanation), width="stretch")

    # E. Natural-language explanation (placed next to the scores for readability)
    with right:
        st.subheader("E. Explanation")
        st.write(explanation["narrative"])
        for w in explanation["warnings"]:
            st.caption(f"⚠️ {w}")

    # B. Waterfall -------------------------------------------------------------
    st.subheader("B. SHAP waterfall")
    st.caption(explanation["shap"]["output_space_description"])
    st.plotly_chart(waterfall_figure(explanation, max_display=waterfall_n), width="stretch")

    # C. Top features ----------------------------------------------------------
    st.subheader(f"C. Top {top_k} influential features")
    st.plotly_chart(top_features_bar(explanation, k=top_k), width="stretch")

    # D. Input telemetry -------------------------------------------------------
    st.subheader("D. Model input features")
    st.dataframe(pd.DataFrame(feature_table(explanation)), hide_index=True, width="stretch")

    with st.expander("Early CDM telemetry behind the features (permitted CDMs only)"):
        tel = explanation["early_telemetry"]
        st.write(f"{tel['n_permitted_cdms']} permitted CDM(s); {tel['n_excluded_late_cdms']} later CDM(s) "
                 f"excluded by the {EARLY_CUTOFF_DAYS:g}-day cutoff and not shown.")
        st.dataframe(filter_early_cdms(history).drop(columns=["event_id"]).sort_values(
            "time_to_tca", ascending=False), hide_index=True, width="stretch")
        evidence_cols = [e["source_column"] for e in explanation["telemetry_evidence"]]
        options = [c for c in dict.fromkeys(evidence_cols + ["miss_distance", "risk"]) if c in history.columns]
        col = st.selectbox("Plot telemetry column", options)
        fig = telemetry_trend(explanation, col)
        if fig is not None:
            st.plotly_chart(fig, width="stretch")

    # F. Limitations -----------------------------------------------------------
    st.subheader("F. Uncertainty and limitations")
    st.markdown("\n".join(f"- {item}" for item in explanation["limitations"]))

with tab_global:
    st.subheader("Global feature importance (mean |SHAP|)")
    st.caption(f"{global_imp['note']} Computed on {global_imp['n_samples']} training-derived prediction points.")
    scope = st.radio("Scope", ["All classes", "Safe", "Elevated", "Critical"], horizontal=True)
    st.plotly_chart(
        global_importance_bar(global_imp, top_n=10, class_name=None if scope == "All classes" else scope),
        width="stretch",
    )

with tab_json:
    st.caption("Structured output returned by explain_prediction() for integration with other services.")
    payload = to_json(explanation)
    st.download_button("Download JSON", payload, file_name=f"{explanation['encounter_id']}_explanation.json",
                       mime="application/json")
    st.json(explanation, expanded=False)
