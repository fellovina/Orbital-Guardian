"""Phase 1 - short data audit. Writes outputs/audit.md.

Run: python -m src.audit
"""
import numpy as np
import pandas as pd

from src import config as C
from src.data import final_cdm, load_raw, risk_tier
from src.report import md_table


def tier_names(codes):
    return pd.Series(codes).map(dict(enumerate(C.TIERS)))


def main():
    train = load_raw(C.TRAIN_CSV)
    test = load_raw(C.TEST_CSV)
    out = ["# Data audit (Phase 1)", ""]

    # ---- 1. Size --------------------------------------------------------
    out += ["## 1. Size", ""]
    size = pd.DataFrame({
        "rows": [len(train), len(test)],
        "events": [train.event_id.nunique(), test.event_id.nunique()],
        "min time_to_tca": [train.time_to_tca.min(), test.time_to_tca.min()],
        "max time_to_tca": [train.time_to_tca.max(), test.time_to_tca.max()],
        "rows with time_to_tca < 2": [(train.time_to_tca < 2).sum(), (test.time_to_tca < 2).sum()],
        "rows with time_to_tca < 0": [(train.time_to_tca < 0).sum(), (test.time_to_tca < 0).sum()],
    }, index=["train", "test"])
    out += [md_table(size), ""]

    cdms = pd.DataFrame({
        "train": train.groupby("event_id").size().describe(),
        "test": test.groupby("event_id").size().describe(),
    }).T
    out += ["CDMs per event:", "", md_table(cdms), ""]

    # ---- 2. Training framing: events / prediction points ------------------
    fin = final_cdm(train)
    ge2 = train[train.time_to_tca >= C.MIN_TTC_DAYS]
    n_events = train.event_id.nunique()
    n_with_ge2 = ge2.event_id.nunique()
    # prediction points = CDMs with ttc >= 2, excluding the final CDM of the event itself
    is_final = train.index.isin(train.groupby("event_id").tail(1).index)
    points = train[(train.time_to_tca >= C.MIN_TTC_DAYS) & ~is_final]
    n_events_with_points = points.event_id.nunique()
    final_ge2 = (fin.time_to_tca >= C.MIN_TTC_DAYS).sum()
    out += ["## 2. Training framing", "",
            f"- Events in train: **{n_events}**",
            f"- Events with NO CDM at time_to_tca >= 2 (dropped): **{n_events - n_with_ge2}**",
            f"- Events whose FINAL CDM is already at time_to_tca >= 2 (target is 'early'): **{final_ge2}**",
            f"- Events with >= 1 prediction point (CDM >= 2 d, excluding the final CDM): **{n_events_with_points}** "
            f"(-> {n_with_ge2 - n_events_with_points} more events dropped because their only CDM >= 2 d is the final one)",
            f"- Total prediction points: **{len(points)}** (mean {len(points) / max(n_events_with_points, 1):.1f} per event)",
            ""]
    fin_ttc = fin.time_to_tca.describe(percentiles=[.05, .25, .5, .75, .95])
    out += ["time_to_tca of the final CDM (train):", "", md_table(fin_ttc.to_frame("final ttc").T), ""]

    bucket_rows = []
    for lo, hi in C.HORIZON_BUCKETS:
        m = (points.time_to_tca >= lo) & (points.time_to_tca < hi)
        bucket_rows.append({"bucket": f"[{lo}-{hi}d]", "points": int(m.sum()),
                            "events": points.loc[m, "event_id"].nunique()})
    out += ["Prediction points per horizon bucket:", "", md_table(pd.DataFrame(bucket_rows), index=False), ""]

    # ---- 3. Target distribution ------------------------------------------
    r = fin.risk
    out += ["## 3. Target: final-CDM risk (log10 Pc)", "",
            f"- Final risk == -30 floor: **{(r <= C.RISK_FLOOR).sum()}** events ({(r <= C.RISK_FLOOR).mean():.1%})",
            f"- Final risk >= -6 (high-risk): **{(r >= -6).sum()}** ({(r >= -6).mean():.2%})",
            f"- Final risk >= -4: **{(r >= -4).sum()}** ({(r >= -4).mean():.2%})", ""]
    bins = [-np.inf, -30, -10, -8, -6, -5, -4, -3, 0]
    labels = ["== -30", "(-30,-10]", "(-10,-8]", "(-8,-6]", "(-6,-5]", "(-5,-4]", "(-4,-3]", "> -3"]
    hist = pd.cut(r, bins=bins, labels=labels, right=True).value_counts().reindex(labels)
    out += [md_table(hist.to_frame("events")), ""]
    out += ["Note: bins are right-closed, so `(-6,-5]` excludes exactly -6 and `(-5,-4]` contains -4.", ""]

    # ---- 4. Final tier ---------------------------------------------------
    tier = risk_tier(fin.risk, fin.miss_distance)
    via_risk = fin.risk.values >= C.CRITICAL_RISK
    via_md = fin.miss_distance.values < C.CRITICAL_MD
    tier_counts = tier_names(tier).value_counts().reindex(C.TIERS)
    out += ["## 4. Final-tier distribution (train, all events)", "",
            md_table(pd.DataFrame({"events": tier_counts, "share": tier_counts / len(tier)})), "",
            "Why events are Critical:", "",
            f"- via risk >= -4 only: **{(via_risk & ~via_md).sum()}**",
            f"- via miss_distance < 1000 m only: **{(~via_risk & via_md).sum()}**",
            f"- via both: **{(via_risk & via_md).sum()}**", ""]
    ev_ok = fin.index.isin(points.event_id.unique())
    tc2 = tier_names(tier[ev_ok]).value_counts().reindex(C.TIERS)
    out += [f"Final tier for the {ev_ok.sum()} events kept for modelling:", "",
            md_table(pd.DataFrame({"events": tc2, "share": tc2 / ev_ok.sum()})), ""]

    # Distribution-shift check: tier of the latest available CDM (>= 2 d), train vs test
    lat_tr = ge2.groupby("event_id").tail(1)
    lat_te = test.groupby("event_id").tail(1)
    shift = pd.DataFrame({
        "train latest>=2d": tier_names(risk_tier(lat_tr.risk, lat_tr.miss_distance)).value_counts(normalize=True),
        "test latest": tier_names(risk_tier(lat_te.risk, lat_te.miss_distance)).value_counts(normalize=True),
    }).reindex(C.TIERS)
    out += ["Tier of the latest available CDM (>= 2 d) - train vs test (shift check):", "", md_table(shift), ""]

    # ---- 5. Missingness ---------------------------------------------------
    miss = pd.DataFrame({"train NaN": train.isna().sum(), "train %": train.isna().mean() * 100,
                         "test NaN": test.isna().sum(), "test %": test.isna().mean() * 100})
    miss = miss[miss[["train NaN", "test NaN"]].sum(axis=1) > 0]
    out += ["## 5. Missing values", "", md_table(miss), ""]
    fa = train[train.F10.isna()]
    out += [f"- F10 and AP missing together in the same rows: "
            f"**{(train.F10.isna() == train.AP.isna()).all()}**; affects {fa.event_id.nunique()} events "
            f"(all CDMs of the event missing in {(fa.groupby('event_id').size() == train[train.event_id.isin(fa.event_id)].groupby('event_id').size()).sum()} of them)",
            ""]
    out += ["c_object_type values:", "",
            md_table(pd.DataFrame({"train": train.c_object_type.value_counts(), "test": test.c_object_type.value_counts()})), ""]

    # ---- 6. Outliers -------------------------------------------------------
    out += ["## 6. Outliers", ""]
    rows = []
    for col in ["c_sigma_r", "t_sigma_r"]:
        s = train[col]
        sent = s >= C.SIGMA_SENTINEL
        clean = s[~sent]
        rows.append({"column": col, f"n >= {C.SIGMA_SENTINEL:.0e}": int(sent.sum()),
                     "distinct sentinel values": s[sent].round(-2).nunique(),
                     "events affected": train.loc[sent, "event_id"].nunique(),
                     "p50 (clean)": clean.median(), "p99 (clean)": clean.quantile(.99),
                     "max (clean)": clean.max(), "test n sentinel": int((test[col] >= C.SIGMA_SENTINEL).sum())})
    out += [md_table(pd.DataFrame(rows), index=False), "",
            "Sentinel value ~6.378e7 m (= 10 x Earth radius) is physically meaningless for a position "
            "uncertainty -> will be set to NaN with an indicator flag in feature engineering.", ""]
    num = ["miss_distance", "relative_speed", "max_risk_estimate", "F10", "AP"]
    out += ["Other numeric columns (train):", "",
            md_table(train[num].describe(percentiles=[.01, .5, .99]).T), ""]
    out += ["max_risk_estimate where risk == -30 (train rows):", "",
            md_table(train.loc[train.risk <= C.RISK_FLOOR, "max_risk_estimate"].describe().to_frame().T), ""]

    # ---- 7. Test conditions ------------------------------------------------
    out += ["## 7. Test conditions", "",
            f"- Smallest time_to_tca in test: **{test.time_to_tca.min():.3f}** (all >= 2: {(test.time_to_tca >= 2).all()})",
            f"- Test contains a `risk` column for its (>= 2 d) CDMs; the final-CDM target is NOT in test.",
            ""]

    path = C.OUTPUTS_DIR / "audit.md"
    path.write_text("\n".join(out))
    print("\n".join(out))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
