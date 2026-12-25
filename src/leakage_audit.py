"""Leakage audit of the rolling features. Writes outputs/leakage_audit.md.

1. Point-by-point audit: for 3 random events, recompute key features at every prediction point
   with a naive reference implementation that explicitly slices CDMs with
   time_to_tca >= the point's time_to_tca, and compare with src.features.build_features.
2. Final-CDM test: overwrite the FINAL CDM's risk and miss_distance of every event with random
   values; features at all prediction points must stay identical. Plus name-based check.
3. Shuffle test: permute the CDM contents within each event (time_to_tca kept in order);
   order-dependent features must change. Unsorted input must be rejected.
4. Truncation test (src.check_leakage): delete all CDMs after a point; features must not change.

Run: python -m src.leakage_audit
"""
import numpy as np
import pandas as pd

from src import config as C
from src.check_leakage import check as truncation_check
from src.data import TARGET_COLUMNS, add_event_targets, load_raw, select_points
from src.features import build_features
from src.report import md_table

N_AUDIT_EVENTS = 3
MIN_POINTS = 6   # audit events with enough points to make trends meaningful


def reference_features(event_rows, k, use_past_risk):
    """Naive recomputation for prediction point at position k of one event (rows sorted by
    decreasing time_to_tca). Uses ONLY rows whose time_to_tca >= that of row k."""
    t_k = event_rows["time_to_tca"].iat[k]
    hist = event_rows[event_rows["time_to_tca"] >= t_k]          # explicit time filter
    series = {"log_md": np.log10(hist["miss_distance"]), "max_risk_estimate": hist["max_risk_estimate"]}
    if use_past_risk:
        series["risk_clip"] = hist[C.TARGET_COL].clip(lower=C.RISK_CLIP)
    ref = {"n_cdms_seen": len(hist),
           "time_since_first": hist["time_to_tca"].max() - t_k,
           "ttc_used_min": hist["time_to_tca"].min(),
           "ttc_used_max": hist["time_to_tca"].max()}
    for name, x in series.items():
        t = hist["time_to_tca"].to_numpy()
        x = x.to_numpy()
        ref[name] = x[-1]
        ref[f"{name}_delta"] = x[-1] - x[-2] if len(x) >= 2 else np.nan
        ref[f"{name}_min"], ref[f"{name}_max"], ref[f"{name}_mean"] = x.min(), x.max(), x.mean()
        ref[f"{name}_std"] = x.std(ddof=1) if len(x) >= 2 else np.nan
        ref[f"{name}_slope"] = np.polyfit(t, x, 1)[0] if len(x) >= 2 else np.nan
    return ref


def point_audit(train, pts, use_past_risk, rng):
    X, _ = build_features(train, use_past_risk)
    counts = pts.groupby("event_id").size()
    events = rng.choice(counts[counts >= MIN_POINTS].index.to_numpy(), N_AUDIT_EVENTS, replace=False)
    tables, all_ok = [], True
    for ev in events:
        ev_rows = train[train["event_id"] == ev]
        point_idx = pts.loc[pts["event_id"] == ev, "row_index"].to_numpy()
        rows = []
        for idx in point_idx:
            k = ev_rows.index.get_loc(idx)
            ref = reference_features(ev_rows, k, use_past_risk)
            compared = [c for c in ref if not c.startswith("ttc_used")]
            ok = all(np.isclose(X.at[idx, c], ref[c], rtol=1e-7, atol=1e-9, equal_nan=True) for c in compared)
            all_ok &= ok
            rows.append({"time_to_tca": ev_rows.at[idx, "time_to_tca"],
                         "ttc_used_max": ref["ttc_used_max"], "ttc_used_min": ref["ttc_used_min"],
                         "n_cdms_seen": X.at[idx, "n_cdms_seen"],
                         "log_md": X.at[idx, "log_md"], "log_md_min": X.at[idx, "log_md_min"],
                         "log_md_mean": X.at[idx, "log_md_mean"], "log_md_slope": X.at[idx, "log_md_slope"],
                         "mre_slope": X.at[idx, "max_risk_estimate_slope"],
                         "n_features_checked": len(compared), "match_reference": ok})
        tables.append((ev, len(ev_rows), pd.DataFrame(rows)))
    return tables, all_ok


def final_cdm_test(train, pts, use_past_risk, rng):
    X, names = build_features(train, use_past_risk)
    name_hits = sorted(set(names) & (set(TARGET_COLUMNS) | {C.TARGET_COL}))
    perturbed = train.copy()
    fin = perturbed["is_final"]
    perturbed.loc[fin, "miss_distance"] = rng.uniform(10, 60000, fin.sum())
    perturbed.loc[fin, C.TARGET_COL] = rng.uniform(-30, -1, fin.sum())
    Xp, _ = build_features(perturbed, use_past_risk)
    idx = pts["row_index"].to_numpy()
    num = [n for n in names if n != "c_object_type"]
    same = np.isclose(X.loc[idx, num].to_numpy(float), Xp.loc[idx, num].to_numpy(float), equal_nan=True)
    # sanity: the perturbation does change features of the final rows themselves
    changed_final = (~np.isclose(X.loc[fin, "log_md"], Xp.loc[fin, "log_md"])).mean()
    return name_hits, bool(same.all()), changed_final


def shuffle_test(train, pts, use_past_risk, rng):
    X, names = build_features(train, use_past_risk)
    shuffled = train.copy()
    content = [c for c in C.ALLOWED_COLS + [C.TARGET_COL] if c not in ("event_id", "time_to_tca")]
    perm = shuffled.groupby("event_id", group_keys=False).apply(
        lambda g: pd.Series(rng.permutation(g.index.to_numpy()), index=g.index), include_groups=False)
    shuffled[content] = train.loc[perm.to_numpy(), content].set_axis(shuffled.index)  # keeps dtypes
    Xs, _ = build_features(shuffled, use_past_risk)
    idx = pts["row_index"].to_numpy()
    check = ["log_md", "log_md_delta", "log_md_mean", "log_md_slope", "max_risk_estimate_slope", "log_md_change_total"]
    changed = {c: float((~np.isclose(X.loc[idx, c], Xs.loc[idx, c], equal_nan=True)).mean()) for c in check}
    # unsorted input must be rejected by the guard in build_features
    unsorted = train.sample(frac=1.0, random_state=C.RANDOM_STATE)
    try:
        build_features(unsorted, use_past_risk)
        rejected = False
    except AssertionError:
        rejected = True
    return changed, rejected


def main():
    train = add_event_targets(load_raw(C.TRAIN_CSV))
    pts = select_points(train.assign(row_index=train.index))
    md = ["# Leakage audit", ""]
    all_pass = True
    for use_past_risk in [False, True]:
        mode = "past_risk_ON" if use_past_risk else "past_risk_OFF"
        rng = np.random.default_rng(C.RANDOM_STATE)
        md += [f"## Mode: {mode}", ""]

        tables, ok1 = point_audit(train, pts, use_past_risk, rng)
        md += ["### 1. Point-by-point audit (3 random events)", "",
               "Each feature row is compared with a naive reference that explicitly keeps only CDMs with "
               "time_to_tca >= the point's time_to_tca (`ttc_used_min` must equal `time_to_tca`). "
               f"Checked features: n_cdms_seen, time_since_first, and latest/delta/min/max/mean/std/slope of "
               f"log_md, max_risk_estimate{', risk_clip' if use_past_risk else ''}.", ""]
        for ev, n_cdm, t in tables:
            ok_window = bool(np.allclose(t["ttc_used_min"], t["time_to_tca"]))
            ok1 &= ok_window
            md += [f"Event {ev} ({n_cdm} CDMs, {len(t)} prediction points):", "", md_table(t, index=False, floatfmt=".4g"), ""]
        md += [f"**Result: {'PASS' if ok1 else 'FAIL'}**", ""]

        hits, ok2, changed_final = final_cdm_test(train, pts, use_past_risk, rng)
        ok2 &= not hits
        md += ["### 2. Final CDM never used", "",
               f"- Target/final columns among feature names: {hits or 'none'}",
               "- Final CDM's risk and miss_distance overwritten with random values for every event: "
               f"features at all {len(pts)} prediction points identical = **{ok2}**",
               f"- Sanity: the overwrite does change features on the final rows themselves ({changed_final:.1%} changed)",
               f"**Result: {'PASS' if ok2 else 'FAIL'}**", ""]

        changed, rejected = shuffle_test(train, pts, use_past_risk, rng)
        ok3 = rejected and changed["log_md_slope"] > 0.5 and changed["log_md_mean"] > 0.5
        md += ["### 3. Shuffle test", "",
               "CDM contents permuted within each event (time_to_tca kept in decreasing order). "
               "Share of prediction points whose feature changed:", "",
               md_table(pd.Series(changed, name="share_changed").to_frame(), floatfmt=".3f"), "",
               f"- Unsorted input rejected by build_features: **{rejected}**",
               f"**Result: {'PASS' if ok3 else 'FAIL'}**", ""]

        n_trunc, bad = truncation_check(train, use_past_risk, rng)
        ok4 = not bad
        md += ["### 4. Truncation test", "",
               f"All CDMs after {n_trunc} random points deleted; features at those points identical: **{ok4}**",
               f"**Result: {'PASS' if ok4 else 'FAIL'}**", ""]
        all_pass &= ok1 and ok2 and ok3 and ok4
        print(f"{mode}: point-audit={ok1} final-CDM={ok2} shuffle={ok3} truncation={ok4}")

    md += [f"## Overall: {'PASS' if all_pass else 'FAIL'}", ""]
    (C.OUTPUTS_DIR / "leakage_audit.md").write_text("\n".join(md))
    print("\n".join(md))
    assert all_pass, "leakage audit failed"


if __name__ == "__main__":
    main()
