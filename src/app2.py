from io import BytesIO
from pathlib import Path
import hashlib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Orbital Guardian", page_icon="🛰️", layout="wide")


def change_page(page):
    st.session_state.page = page


def read_events(content, filename):
    # The supplied workbook has explanatory text above its row-3 headers.
    if filename.lower().endswith(".csv"):
        df = pd.read_csv(BytesIO(content), encoding="utf-8-sig")
        if "event_id" not in df.columns:
            df = pd.read_csv(BytesIO(content), encoding="utf-8-sig", header=2)
    else:
        df = pd.read_excel(BytesIO(content), sheet_name="train_event_labels", header=2)
    df.columns = df.columns.astype(str).str.strip()
    required = ["event_id", "mission_id", "final_tier", "final_time_to_tca_days",
                "final_risk_log10_pc", "final_miss_distance_m"]
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    df = df.dropna(how="all").copy()
    for name in ["event_id", "mission_id", "final_time_to_tca_days",
                 "final_risk_log10_pc", "final_miss_distance_m"]:
        df[name] = pd.to_numeric(df[name], errors="raise")
    if df[required].isna().any().any():
        raise ValueError("Required fields contain blank values.")
    for name in ["event_id", "mission_id"]:
        if (df[name] % 1 != 0).any():
            raise ValueError(name + " must contain whole-number IDs.")
        df[name] = df[name].astype("int64")
    if df.event_id.duplicated().any():
        raise ValueError("Expected one row per event; duplicate event IDs found.")
    df = df.rename(columns={"final_tier": "risk_level"})
    df["risk_level"] = df["risk_level"].astype(str).str.strip().str.title()
    if not df.risk_level.isin(["Critical", "Elevated", "Safe"]).all():
        raise ValueError("Unrecognised final_tier value.")
    df["final_pc"] = 10.0 ** df["final_risk_log10_pc"]
    df["final_message_hours_before_tca"] = df["final_time_to_tca_days"] * 24
    df["tier_order"] = df.risk_level.map({"Critical": 0, "Elevated": 1, "Safe": 2})
    return df.sort_values(["tier_order", "final_miss_distance_m", "event_id"]).reset_index(drop=True)


def display_cases(df):
    result = df[["event_id", "mission_id", "risk_level", "final_pc",
                 "final_miss_distance_m", "final_message_hours_before_tca"]].copy()
    result["final_pc"] = result["final_pc"].map(lambda value: f"{value:.3e}")
    result = result.rename(columns={
        "risk_level": "Risk level (historical)", "final_pc": "Final Pc (historical)",
        "final_miss_distance_m": "Final miss distance (m)",
        "final_message_hours_before_tca": "Final message lead time (hours)"})
    st.dataframe(result, hide_index=True, width="stretch")


ROOT = Path(__file__).resolve().parent
EVENT_PREDICTIONS = ROOT / "outputs" / "test_predictions_event.csv"
ROW_PREDICTIONS = ROOT / "outputs" / "test_predictions_row.csv"
TEST_DATA = ROOT / "data" / "raw" / "test_data.csv"
SOURCE_MODEL = "Model predictions (test set)"
SOURCE_HISTORICAL = "Historical labels (upload)"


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


def display_predictions(df):
    result = df[["event_id", "mission_id", "risk_level", "prob_critical", "predicted_pc",
                 "latest_miss_distance_m", "hours_before_tca"]].copy()
    result["prob_critical"] = result["prob_critical"].map(lambda value: f"{value:.3f}")
    result["predicted_pc"] = result["predicted_pc"].map(lambda value: f"{value:.3e}")
    result = result.rename(columns={
        "risk_level": "Risk level (predicted)", "prob_critical": "P(Critical)",
        "predicted_pc": "Predicted Pc", "latest_miss_distance_m": "Latest miss distance (m)",
        "hours_before_tca": "Hours before TCA (latest CDM)"})
    st.dataframe(result, hide_index=True, width="stretch")


def sort_cases(df, source):
    if source == SOURCE_MODEL:
        return df.sort_values(["tier_order", "prob_critical", "event_id"], ascending=[True, False, True])
    return df.sort_values(["tier_order", "final_miss_distance_m", "event_id"])


if "page" not in st.session_state:
    st.session_state.page = "Home"

if st.session_state.page != "Home":
    st.title("🌍 Visualiser" if st.session_state.page == "Visualiser" else "🚀 Simulator")
    st.button("← Back to Home", on_click=change_page, args=("Home",))
    st.stop()

st.title("🛰️ Orbital Guardian")
source = st.radio("Data source", [SOURCE_MODEL, SOURCE_HISTORICAL], index=0, horizontal=True)
if source == SOURCE_MODEL:
    st.caption("Model prediction dashboard — predicted risk tier, then highest P(Critical)")
else:
    st.caption("Historical encounter dashboard — risk tier, then shortest final miss distance")
a, b = st.columns(2)
a.button("🌍 Open Visualiser", on_click=change_page, args=("Visualiser",))
b.button("🚀 Open Simulator", on_click=change_page, args=("Simulator",))

if source == SOURCE_MODEL:
    require_files(EVENT_PREDICTIONS, TEST_DATA)
    all_events = load_predictions()
    show_cases = display_predictions
    st.caption("Source: outputs/test_predictions_event.csv (mission_id from data/raw/test_data.csv)")
    st.info("Predictions from our model (CatBoost tier classifier, LightGBM risk regressor) at each event's "
            "latest CDM (≥ 2 days before TCA). Critical is flagged when P(Critical) ≥ 0.13 to prioritise recall.")
else:
    uploaded = st.file_uploader("Upload the event-label table (Excel or CSV)", type=["xlsx", "csv"], key="event_file")
    if uploaded is not None:
        content = uploaded.getvalue()
        digest = hashlib.sha256(content).hexdigest()
        if digest != st.session_state.get("file_digest"):
            try:
                events = read_events(content, uploaded.name)
            except Exception as exc:
                st.error(f"Cannot read this event table: {exc}")
                st.stop()
            st.session_state.events = events
            st.session_state.file_digest = digest
            st.session_state.source_name = uploaded.name

    if "events" not in st.session_state:
        st.info("Upload your Excel or CSV event-label table to display encounter cases.")
        st.stop()

    all_events = st.session_state.events
    show_cases = display_cases
    st.caption(f"Source: {st.session_state.source_name}")
    st.info("final_tier is a historical label, not a model prediction. Final message lead time is not a live countdown.")


c1, c2, c3, c4 = st.columns(4)
c1.metric("Satellites in file", all_events.mission_id.nunique())
c2.metric("Critical", int((all_events.risk_level == "Critical").sum()))
c3.metric("Elevated", int((all_events.risk_level == "Elevated").sum()))
c4.metric("Safe", int((all_events.risk_level == "Safe").sum()))

f1, f2 = st.columns(2)
selected_satellite = f1.selectbox("Satellite", ["All"] + sorted(all_events.mission_id.unique().tolist()))
selected_risk = f2.selectbox("Risk level", ["All", "Critical", "Elevated", "Safe"])
cases = all_events.copy()
if selected_satellite != "All":
    cases = cases[cases.mission_id == selected_satellite]
if selected_risk != "All":
    cases = cases[cases.risk_level == selected_risk]
cases = sort_cases(cases, source)

st.subheader(f"Encounter cases ({len(cases):,})")
if source == SOURCE_MODEL:
    st.caption("Critical → Elevated → Safe; highest P(Critical) first within each tier. Filters apply below.")
else:
    st.caption("Critical → Elevated → Safe; shortest final miss distance first within each tier. Filters apply below.")
show_cases(cases)
if cases.empty:
    st.info("No cases match these filters.")
st.subheader("Satellites represented in this file")
for mission_id, satellite_cases in cases.groupby("mission_id", sort=True):
    # Counts use all events for the satellite; the expanded list respects filters.
    counts = all_events[all_events.mission_id == mission_id].risk_level.value_counts()
    label = (f"Satellite {mission_id} | 🔴 Critical: {counts.get('Critical', 0)} | "
             f"🟡 Elevated: {counts.get('Elevated', 0)} | 🟢 Safe: {counts.get('Safe', 0)}")
    with st.expander(label):
        st.caption("Counts cover the whole satellite; cases below respect the selected filters.")
        show_cases(sort_cases(satellite_cases, source))

if source == SOURCE_MODEL:
    st.subheader("Forecast evolution for one event")
    if not ROW_PREDICTIONS.exists():
        st.error("Missing file: outputs/test_predictions_row.csv. Run `python -m src.predict` first.")
    else:
        event_options = cases.event_id.tolist() or all_events.event_id.tolist()
        chosen_event = st.selectbox("Event", event_options,
                                    help="Events in the current filter, most dangerous first.")
        history = load_row_predictions()
        history = history[history.event_id == chosen_event].sort_values("time_to_tca", ascending=False)
        st.caption("P(Critical) predicted at each CDM, using only CDMs received up to that point. "
                   "x-axis = days to TCA (the chart reads right-to-left as TCA approaches).")
        st.line_chart(history, x="time_to_tca", y="prob_critical",
                      x_label="Days to TCA", y_label="P(Critical)")
