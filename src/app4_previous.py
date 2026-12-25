from io import BytesIO
import hashlib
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
    st.dataframe(result, hide_index=True, use_container_width=True)


if "page" not in st.session_state:
    st.session_state.page = "Home"

if st.session_state.page != "Home":
    st.title("🌍 Visualiser" if st.session_state.page == "Visualiser" else "🚀 Simulator")
    st.button("← Back to Home", on_click=change_page, args=("Home",))
    st.stop()

st.title("🛰️ Orbital Guardian")
st.caption("Historical encounter dashboard — risk tier, then shortest final miss distance")
a, b = st.columns(2)
a.button("🌍 Open Visualiser", on_click=change_page, args=("Visualiser",))
b.button("🚀 Open Simulator", on_click=change_page, args=("Simulator",))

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
st.caption(f"Source: {st.session_state.source_name}")
st.info("final_tier is a historical label, not a model prediction. Final message lead time is not a live countdown.")

critical_cases = all_events[all_events.risk_level == "Critical"].sort_values(
    ["final_miss_distance_m", "event_id"]
)
st.subheader("⚠️ Critical-event warnings")
if critical_cases.empty:
    st.success("No critical events in the uploaded table.")
else:
    st.error(f"{len(critical_cases):,} critical events require review. These are historical labels from the uploaded table.")
    st.button("🚨 Show critical events", on_click=show_critical_events, type="primary")
    st.caption("Shows critical events across all missions in the encounter table below, shortest final miss distance first.")
    with st.expander("Preview critical events", expanded=True):
        display_cases(critical_cases.head(5))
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
cases = cases.sort_values(["tier_order", "final_miss_distance_m", "event_id"])

if selected_risk == "Critical":
    st.warning("Critical events are shown below. Use Show all events to restore the full table.")
    st.button("Show all events", on_click=show_all_events)
st.subheader(f"Encounter cases ({len(cases):,})")
st.caption("Critical → Elevated → Safe; shortest final miss distance first within each tier. Filters apply below.")
display_cases(cases)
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
        display_cases(mission_cases.sort_values(["tier_order", "final_miss_distance_m", "event_id"]))
