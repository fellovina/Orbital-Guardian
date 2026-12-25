from functools import partial
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Orbital Guardian", page_icon="🛰️", layout="wide")


def change_page(page):
    st.session_state.page = page


def show_critical_events():
    st.session_state.risk_filter = "Critical"
    st.session_state.mission_filter = "All"


def show_all_events():
    st.session_state.risk_filter = "All"
    st.session_state.mission_filter = "All"


ROOT = Path(__file__).resolve().parent
EVENT_PREDICTIONS = ROOT / "outputs" / "test_predictions_event.csv"
ROW_PREDICTIONS = ROOT / "outputs" / "test_predictions_row.csv"
TEST_DATA = ROOT / "data" / "raw" / "test_data.csv"


def require_files(*paths):
    """Show a clear error and stop instead of crashing when an input file is missing."""
    missing = [str(path.relative_to(ROOT)) for path in paths if not path.exists()]
    if missing:
        st.error("Missing file(s): " + ", ".join(missing) +
                 ". Run `python -m src.train` and `python -m src.predict` first (raw data must be in data/raw/).")
        st.stop()


@st.cache_data
def load_predictions():
    """Latest-CDM model prediction per test event + mission_id and latest miss distance from the raw test data."""
    pred = pd.read_csv(EVENT_PREDICTIONS)
    raw = pd.read_csv(TEST_DATA, usecols=["event_id", "mission_id", "time_to_tca", "miss_distance"])
    missions = raw.groupby("event_id")["mission_id"].first()
    latest = raw.sort_values(["event_id", "time_to_tca"]).groupby("event_id").first()  # smallest time_to_tca
    df = pd.DataFrame({
        "event_id": pred["event_id"].astype("int64"),
        "mission_id": pred["event_id"].map(missions).astype("int64"),
        "risk_level": pred["predicted_tier"].astype(str).str.strip().str.title(),
        "prob_critical": pred["prob_critical"],
        "predicted_pc": pred["predicted_pc"],
        "latest_miss_distance_m": pred["event_id"].map(latest["miss_distance"]),
        "hours_before_tca": pred["time_to_tca"] * 24,
    })
    df["tier_order"] = df.risk_level.map({"Critical": 0, "Elevated": 1, "Safe": 2})
    return df.sort_values(["tier_order", "prob_critical", "event_id"],
                          ascending=[True, False, True]).reset_index(drop=True)


@st.cache_data
def load_row_predictions():
    return pd.read_csv(ROW_PREDICTIONS, usecols=["event_id", "time_to_tca", "prob_critical"])


def row_selected(widget_key, ids):
    """on_select callback: remember which event the user clicked; the dialog opens on this rerun."""
    rows = st.session_state[widget_key].selection.rows
    if rows:
        chosen = ids.iloc[rows[0]]
        st.session_state.explain_candidate = {"event_id": int(chosen.event_id), "mission_id": int(chosen.mission_id)}
        st.session_state.table_nonce = st.session_state.get("table_nonce", 0) + 1   # clear the row selection


def display_predictions(df, key=None):
    result = df[["mission_id", "event_id", "risk_level", "prob_critical", "predicted_pc",
                 "latest_miss_distance_m", "hours_before_tca"]].copy()
    result["prob_critical"] = result["prob_critical"].map(lambda value: f"{value:.3f}")
    result["predicted_pc"] = result["predicted_pc"].map(lambda value: f"{value:.3e}")
    result = result.rename(columns={
        "risk_level": "Risk level (predicted)", "prob_critical": "P(Critical)",
        "predicted_pc": "Predicted Pc", "latest_miss_distance_m": "Latest miss distance (m)",
        "hours_before_tca": "Hours before TCA (latest CDM)"})
    if key is None:
        st.dataframe(result, hide_index=True, width="stretch")
        return
    # rows are clickable; the nonce gives a fresh widget (cleared selection) after each dialog
    widget_key = f"{key}_{st.session_state.get('table_nonce', 0)}"
    ids = df[["event_id", "mission_id"]].reset_index(drop=True)
    st.dataframe(result, hide_index=True, width="stretch", key=widget_key, selection_mode="single-row",
                 on_select=partial(row_selected, widget_key, ids))


def accept_explanation():
    st.session_state.explain_target = st.session_state.pop("explain_candidate")
    st.session_state.page = "Explain"


def decline_explanation():
    st.session_state.pop("explain_candidate", None)


@st.dialog("Open explanation?", on_dismiss=decline_explanation)
def confirm_explanation(target):
    st.write(f"Do you want to see the explanation for event **{target['event_id']}** "
             f"(satellite_mission **{target['mission_id']}**)?")
    yes, no = st.columns(2)
    # callbacks update the state; st.rerun() then redraws the whole app (closing the dialog)
    if yes.button("Yes, show explanation", type="primary", width="stretch", on_click=accept_explanation):
        st.rerun()
    if no.button("No", width="stretch", on_click=decline_explanation):
        st.rerun()


def go_home():
    """Return to the home page and forget the event being explained."""
    st.session_state.page = "Home"
    st.session_state.pop("explain_target", None)


@st.cache_resource(show_spinner="Loading model and SHAP explainer...")
def load_explainability():
    from explainability.load_production import build_explainer, load_model_and_data
    model, feature_names, background, test_features, test_cdms, _ = load_model_and_data()
    return build_explainer(model, feature_names, background), test_features, test_cdms


def contribution_table(rows):
    return pd.DataFrame([{
        "Rank": r["rank"], "Feature": r["label"],
        "Value": f"{r['value']:.4g}" if isinstance(r["value"], float) else r["value"],
        "Unit": r["unit"] or "—", "SHAP (log-odds)": round(r["shap_value"], 3), "Direction": r["direction"],
    } for r in rows])


def explanation_page(target):
    """Explainability page for one (satellite_mission, event_id)."""
    st.title("🔍 Event explanation")
    st.button("← Back to Home", on_click=go_home)
    st.caption(f"satellite_mission {target['mission_id']} · event {target['event_id']}")
    require_files(EVENT_PREDICTIONS, TEST_DATA)
    event_row = load_predictions().set_index("event_id").loc[target["event_id"]]
    try:
        explainer, test_features, test_cdms = load_explainability()
        explanation = explainer.explain(test_features.loc[target["event_id"]], event_id=target["event_id"],
                                        cdm_history=test_cdms[test_cdms.event_id == target["event_id"]])
    except Exception as exc:  # keep the app usable if the optional module cannot run
        st.warning(f"Explainability is unavailable: {exc}")
        return
    from explainability.load_production import critical_contributions
    from explainability.visualizations import waterfall_figure

    argmax_tier = explanation["prediction"]["predicted_class"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Risk level (predicted)", event_row.risk_level)
    m2.metric("P(Critical)", f"{event_row.prob_critical:.3f}")
    m3.metric("Hours before TCA (latest CDM)", f"{event_row.hours_before_tca:.1f}")
    m4.metric("Highest raw model score", argmax_tier)
    if event_row.risk_level == "Critical" and argmax_tier != "Critical":
        st.warning("Flagged Critical because P(Critical) ≥ 0.13 (recall-first threshold).")
        st.subheader("Top 5 features pushing toward Critical")
        st.dataframe(contribution_table(critical_contributions(explanation)), hide_index=True, width="stretch")
    else:
        st.subheader(f"Top 5 features for the model's {argmax_tier} score")
        st.dataframe(contribution_table(explanation["shap"]["top_features"]), hide_index=True, width="stretch")
    st.subheader("Explanation")
    st.write(explanation["narrative"])
    st.caption(f"The narrative describes the model's highest raw score ({argmax_tier}); its scores are uncalibrated "
               "CatBoost scores. P(Critical) above is the calibrated probability used for the tier.")
    st.subheader("SHAP waterfall")
    st.caption(explanation["shap"]["output_space_description"])
    st.plotly_chart(waterfall_figure(explanation, max_display=10), width="stretch")
    if ROW_PREDICTIONS.exists():
        st.subheader("Forecast evolution")
        history = load_row_predictions()
        history = history[history.event_id == target["event_id"]].sort_values("time_to_tca", ascending=False)
        st.caption("P(Critical) predicted at each CDM, using only CDMs received up to that point "
                   "(x-axis = days to TCA; the chart reads right-to-left as TCA approaches).")
        st.line_chart(history, x="time_to_tca", y="prob_critical", x_label="Days to TCA", y_label="P(Critical)")
    st.button("← Back to Home", on_click=go_home, key="back_home_bottom")


def sort_cases(df):
    return df.sort_values(["tier_order", "prob_critical", "event_id"], ascending=[True, False, True])


if "page" not in st.session_state:
    st.session_state.page = "Home"

if st.session_state.page == "Explain":
    if "explain_target" not in st.session_state:
        go_home()
        st.rerun()
    explanation_page(st.session_state.explain_target)
    st.stop()

if st.session_state.page != "Home":
    st.title("🌍 Visualiser" if st.session_state.page == "Visualiser" else "🚀 Simulator")
    st.info("🚧 Under development — this page is still in progress and will be available in a future version.")
    st.button("← Back to Home", on_click=change_page, args=("Home",))
    st.stop()

st.title("🛰️ Orbital Guardian")
st.caption("Model prediction dashboard — predicted risk tier, then highest P(Critical)")
a, b = st.columns(2)
a.button("🌍 Open Visualiser", on_click=change_page, args=("Visualiser",))
b.button("🚀 Open Simulator", on_click=change_page, args=("Simulator",))

require_files(EVENT_PREDICTIONS, TEST_DATA)
all_events = load_predictions()
st.caption("Source: outputs/test_predictions_event.csv (mission_id from data/raw/test_data.csv)")
st.info("Predictions from our model (CatBoost tier classifier, LightGBM risk regressor) at each event's "
        "latest CDM (≥ 2 days before TCA). Critical is flagged when P(Critical) ≥ 0.13 to prioritise recall.")

critical_cases = sort_cases(all_events[all_events.risk_level == "Critical"])
st.subheader("⚠️ Critical-event warnings")
if critical_cases.empty:
    st.success("No critical events in the model predictions.")
else:
    st.error(f"{len(critical_cases):,} critical events require review. These are model predictions "
             "(P(Critical) ≥ 0.13, recall-first threshold).")
    st.caption("Shows critical events across all missions in the encounter table below, highest P(Critical) first.")
    st.button("🚨 Show critical events", on_click=show_critical_events, type="primary")
    with st.expander("Preview critical events", expanded=True):
        display_predictions(critical_cases.head(5), key="preview")
        if len(critical_cases) > 5:
            st.caption("Preview shows the first 5 critical events. Use the button above to show every critical case below.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("satellite_missions in file", all_events.mission_id.nunique())
c2.metric("Critical", int((all_events.risk_level == "Critical").sum()))
c3.metric("Elevated", int((all_events.risk_level == "Elevated").sum()))
c4.metric("Safe", int((all_events.risk_level == "Safe").sum()))

f1, f2 = st.columns(2)
selected_mission = f1.selectbox("satellite_mission", ["All"] + sorted(all_events.mission_id.unique().tolist()), key="mission_filter")
selected_risk = f2.selectbox("Risk level", ["All", "Critical", "Elevated", "Safe"], key="risk_filter")
cases = all_events.copy()
if selected_mission != "All":
    cases = cases[cases.mission_id == selected_mission]
if selected_risk != "All":
    cases = cases[cases.risk_level == selected_risk]
cases = sort_cases(cases)

st.subheader(f"Encounter cases ({len(cases):,})")
if selected_risk == "Critical":
    st.warning("Critical events are shown below. Use Show all events to restore the full table.")
    st.button("Show all events", on_click=show_all_events)
st.caption("Critical → Elevated → Safe; highest P(Critical) first within each tier. Filters apply below.")
display_predictions(cases, key="main")
if cases.empty:
    st.info("No cases match these filters.")
st.subheader("satellite_missions represented in this file")
for mission_id, mission_cases in cases.groupby("mission_id", sort=True):
    # Counts use all events for the mission; the expanded list respects filters.
    counts = all_events[all_events.mission_id == mission_id].risk_level.value_counts()
    label = (f"satellite_mission {mission_id} | 🔴 Critical: {counts.get('Critical', 0)} | "
             f"🟡 Elevated: {counts.get('Elevated', 0)} | 🟢 Safe: {counts.get('Safe', 0)}")
    with st.expander(label):
        st.caption("Counts cover the whole mission; cases below respect the selected filters.")
        display_predictions(sort_cases(mission_cases), key=f"mission_{mission_id}")

st.caption("💡 Click a row in any table to open the model explanation for that event.")
if "explain_candidate" in st.session_state:
    confirm_explanation(st.session_state.explain_candidate)
