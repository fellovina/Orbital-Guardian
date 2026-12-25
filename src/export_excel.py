"""Simple spreadsheet of the test predictions: outputs/risk_predictions_simple.xlsx.

Reads the existing prediction CSVs and the final model config (no retraining). mission_id and
the latest miss_distance are joined from the raw test data for display only; mission_id is
not a model feature.

critical_trigger (Critical rows only):
  "model"    prob_critical >= T1 (the threshold the final model actually uses)
  "distance" latest miss_distance < 1000 m (the official Critical distance boundary)
  "both"     both conditions hold

Run: python -m src.export_excel   (after src.predict)
"""
import json

import pandas as pd
from openpyxl.styles import Font, PatternFill

from src import config as C
from src.train import CONFIG_PATH

OUT_PATH = C.OUTPUTS_DIR / "risk_predictions_simple.xlsx"
COLUMNS = ["mission_id", "event_id", "time_to_tca_days", "risk_level", "critical_trigger",
           "prob_critical", "collision_probability_pc"]
TIER_FILL = {"Critical": "FFC7CE", "Elevated": "FFEB9C", "Safe": "C6EFCE"}   # light red / amber / green
NUMBER_FORMATS = {"prob_critical": "0.000", "collision_probability_pc": "0.00E+00"}


def note_text(t1):
    return (f"Critical is flagged when prob_critical >= {t1:.2f}. The low threshold is intentional to maximize "
            "recall (missing a dangerous event is worse than a false alarm). A latest-miss-distance threshold was "
            "also tested but did not improve cross-validated F2, so it is not used; critical_trigger 'both' means "
            f"the latest miss distance is also below the official {C.CRITICAL_MD:.0f} m Critical boundary.")


def simplify(pred, raw, t1):
    """Map prediction columns to the simple layout."""
    info = pred[["event_id", "time_to_tca"]].merge(raw, on=["event_id", "time_to_tca"], how="left",
                                                   validate="one_to_one")
    assert info["mission_id"].notna().all() and info["miss_distance"].notna().all(), "join with raw test data failed"
    by_model = pred["prob_critical"].to_numpy() >= t1
    by_distance = info["miss_distance"].to_numpy() < C.CRITICAL_MD
    trigger = pd.Series("", index=pred.index)
    trigger[by_model & by_distance] = "both"
    trigger[by_model & ~by_distance] = "model"
    trigger[~by_model & by_distance] = "distance"
    trigger[pred["predicted_tier"] != "Critical"] = ""
    out = pd.DataFrame({
        "mission_id": info["mission_id"].to_numpy(),
        "event_id": pred["event_id"],
        "time_to_tca_days": pred["time_to_tca"],
        "risk_level": pred["predicted_tier"],
        "critical_trigger": trigger,
        "prob_critical": pred["prob_critical"],
        "collision_probability_pc": pred["predicted_pc"],
    })
    return out[COLUMNS]


def format_sheet(ws, df, header_row):
    ws.freeze_panes = ws.cell(row=header_row + 1, column=1)
    last = ws.cell(row=header_row + len(df), column=len(df.columns)).coordinate
    ws.auto_filter.ref = f"A{header_row}:{last}"
    for cell in ws[header_row]:
        cell.font = Font(bold=True)
    fills = {t: PatternFill("solid", start_color=c, end_color=c) for t, c in TIER_FILL.items()}
    for j, col in enumerate(df.columns, start=1):
        letter = ws.cell(row=header_row, column=j).column_letter
        ws.column_dimensions[letter].width = max(12, len(col) + 3)
        for (cell,) in ws.iter_rows(min_row=header_row + 1, min_col=j, max_col=j):
            if col in NUMBER_FORMATS:
                cell.number_format = NUMBER_FORMATS[col]
            if col == "risk_level":
                cell.fill = fills[cell.value]


def main():
    t1 = json.loads(CONFIG_PATH.read_text())["thresholds"]["T1"]
    raw = pd.read_csv(C.TEST_CSV, usecols=["event_id", "time_to_tca", "mission_id", "miss_distance"])
    assert (raw.groupby("event_id")["mission_id"].nunique() == 1).all(), "event with several mission_ids"

    events = pd.read_csv(C.OUTPUTS_DIR / "test_predictions_event.csv")
    rows = pd.read_csv(C.OUTPUTS_DIR / "test_predictions_row.csv")
    ev = simplify(events, raw, t1).sort_values("prob_critical", ascending=False, kind="stable")
    rw = simplify(rows, raw, t1)

    assert len(ev) == 2167 and len(rw) == 24484, (len(ev), len(rw))
    assert ev["mission_id"].notna().all() and rw["mission_id"].notna().all(), "empty mission_id"

    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as xw:
        # sheet 1: note in row 1, header in row 2
        ev.to_excel(xw, sheet_name="Events (latest CDM)", index=False, startrow=1)
        ws = xw.sheets["Events (latest CDM)"]
        ws["A1"] = note_text(t1)
        ws["A1"].font = Font(italic=True)
        format_sheet(ws, ev, header_row=2)
        rw.to_excel(xw, sheet_name="All CDMs", index=False)
        format_sheet(xw.sheets["All CDMs"], rw, header_row=1)
    crit = ev[ev.risk_level == "Critical"]
    print(f"Wrote {OUT_PATH}: {len(ev)} events, {len(rw)} rows; Critical events by trigger: "
          f"{crit.critical_trigger.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
