"""Phase 3 - feature engineering (one function, reused for train and test).

Every row k of an event gets features computed ONLY from CDMs 1..k of that event, i.e. CDMs
with time_to_tca >= time_to_tca of row k. Rows are sorted by decreasing time_to_tca, so all
expanding statistics are built from groupby(event_id) cumulative operations, which by
construction only look backwards in time. src.check_leakage verifies this empirically.

Run: python -m src.features   (builds features for train/test, prints a summary, writes outputs/features.md)
"""
import numpy as np
import pandas as pd

from src import config as C
from src.data import TARGET_COLUMNS

OBJECT_TYPES = ["DEBRIS", "UNKNOWN", "PAYLOAD", "ROCKET BODY", "TBA"]   # fixed, not fitted on data
HARD_BODY_RADIUS = 10.0   # meters; only shifts log10(Pc) by a constant, irrelevant for tree models


# ---------------------------------------------------------------------------
# Per-row (single CDM) features
# ---------------------------------------------------------------------------
def clean_sigmas(df):
    """Replace sigma sentinels (~6.378e7 m) by NaN and keep an indicator flag."""
    out = df.copy()
    for col in ["c_sigma_r", "t_sigma_r"]:
        sentinel = out[col] >= C.SIGMA_SENTINEL
        out[f"{col}_sentinel"] = sentinel.astype(int)
        out[col] = out[col].mask(sentinel)
    out["c_sigma_r_missing"] = out["c_sigma_r"].isna().astype(int)  # NaN or sentinel
    return out


def log10_pc_2d(miss_distance, sigma, radius=HARD_BODY_RADIUS):
    """Simple 2D-Gaussian collision probability (isotropic covariance with std `sigma` in the
    encounter plane, small hard-body radius approximation), returned as log10(Pc):
        Pc ~= R^2 / (2 sigma^2) * exp(-d^2 / (2 sigma^2))
    Computed in log space to avoid underflow; floored at -30 like the `risk` column."""
    log_pc = np.log10(radius ** 2 / (2 * sigma ** 2)) - (miss_distance ** 2 / (2 * sigma ** 2)) / np.log(10)
    return np.maximum(log_pc, C.RISK_FLOOR)


def row_features(df, use_past_risk):
    f = pd.DataFrame(index=df.index)
    md = df["miss_distance"]
    # latest-CDM values of the allowed columns (cleaned)
    for col in ["time_to_tca", "miss_distance", "relative_speed", "relative_position_r",
                "relative_position_t", "relative_position_n", "c_sigma_r", "t_sigma_r",
                "max_risk_estimate", "F10", "AP",
                "c_sigma_r_sentinel", "t_sigma_r_sentinel", "c_sigma_r_missing"]:
        f[col] = df[col]
    f["c_object_type"] = pd.Categorical(df["c_object_type"], categories=OBJECT_TYPES)
    # physics features
    f["log_md"] = np.log10(md)
    f["sigma_comb"] = np.sqrt(df["t_sigma_r"] ** 2 + df["c_sigma_r"] ** 2)
    f["log_sigma_comb"] = np.log10(f["sigma_comb"])
    f["md_over_sigma"] = md / f["sigma_comb"]
    for ax in ["r", "t", "n"]:
        f[f"pos_{ax}_norm"] = df[f"relative_position_{ax}"] / md
    f["log_pc_2d"] = log10_pc_2d(md, f["sigma_comb"])
    # md margins to the tier boundaries (log ratio, sign = side of boundary)
    f["log_md_over_1km"] = f["log_md"] - np.log10(C.CRITICAL_MD)
    f["log_md_over_5km"] = f["log_md"] - np.log10(C.ELEVATED_MD)
    if use_past_risk:
        f["risk_clip"] = df[C.TARGET_COL].clip(lower=C.RISK_CLIP)
        f["risk_is_floor"] = (df[C.TARGET_COL] <= C.RISK_FLOOR).astype(int)
    return f


# ---------------------------------------------------------------------------
# Expanding-window (CDMs 1..k) features
# ---------------------------------------------------------------------------
def expanding_stats(x, t, groups, name):
    """Expanding statistics of series x over CDMs seen so far (per event). NaNs are skipped.

    Uses cumulative sums so the linear-fit slope/intercept vs time_to_tca are exact OLS
    estimates over CDMs 1..k."""
    valid = x.notna()
    xv, tv = x.where(valid, 0.0), t.where(valid, 0.0)
    g = lambda s: s.groupby(groups).cumsum()
    n, sx, st = g(valid.astype(float)), g(xv), g(tv)
    sxx, stt, stx = g(xv * xv), g(tv * tv), g(tv * xv)

    out = pd.DataFrame(index=x.index)
    out[f"{name}_delta"] = x - x.groupby(groups).shift(1)
    # first non-NaN value seen so far = value at the first valid position, carried forward
    first = x.where(n.eq(1) & valid).groupby(groups).ffill()
    out[f"{name}_change_total"] = x - first
    out[f"{name}_min"] = x.groupby(groups).cummin().groupby(groups).ffill()
    out[f"{name}_max"] = x.groupby(groups).cummax().groupby(groups).ffill()
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = sx / n
        var = (sxx - sx * sx / n) / (n - 1)
        out[f"{name}_mean"] = mean
        out[f"{name}_std"] = np.sqrt(var.clip(lower=0)).where(n >= 2)
        denom = n * stt - st * st
        slope = ((n * stx - st * sx) / denom).where((n >= 2) & (denom.abs() > 1e-12))
        out[f"{name}_slope"] = slope                           # d(x) / d(time_to_tca)
        out[f"{name}_at_tca"] = mean - slope * (st / n)        # linear extrapolation to ttc = 0
    return out


def build_features(df, use_past_risk=C.USE_PAST_RISK):
    """Feature matrix for EVERY row of df (each row = a potential prediction point).

    df must contain the allowed columns (+ `risk` if use_past_risk), sorted by event_id and
    decreasing time_to_tca (as returned by src.data.load_raw). Returns (X, feature_names)
    with X aligned to df.index."""
    assert (df.groupby("event_id")["time_to_tca"].diff().dropna() < 0).all(), \
        "rows must be sorted by decreasing time_to_tca within each event"
    allowed = C.ALLOWED_COLS + ([C.TARGET_COL] if use_past_risk else [])
    base = clean_sigmas(df[allowed])          # only allowed columns enter feature engineering
    groups = base["event_id"]

    X = row_features(base, use_past_risk)
    # horizon features
    X["n_cdms_seen"] = base.groupby("event_id").cumcount() + 1
    X["time_since_first"] = base.groupby("event_id")["time_to_tca"].transform("first") - base["time_to_tca"]

    tracked = ["log_md", "max_risk_estimate", "log_sigma_comb", "log_pc_2d"] + (["risk_clip"] if use_past_risk else [])
    t = base["time_to_tca"]
    parts = [X] + [expanding_stats(X[col], t, groups, col) for col in tracked]
    if use_past_risk:
        floor_share = X["risk_is_floor"].groupby(groups).cumsum() / X["n_cdms_seen"]
        parts.append(floor_share.rename("risk_floor_share"))
    X = pd.concat(parts, axis=1)

    names = list(X.columns)
    leaked = set(names) & (set(TARGET_COLUMNS) | {C.TARGET_COL})
    assert not leaked, f"target columns used as features: {leaked}"
    if not use_past_risk:
        assert not any("risk_clip" in n or "risk_floor" in n or "risk_is" in n for n in names)
    return X, names


def main():
    from src.data import load_raw
    from src.report import md_table
    train, test = load_raw(C.TRAIN_CSV), load_raw(C.TEST_CSV)
    md = ["# Features (Phase 3)", ""]
    for use_past_risk in [False, True]:
        Xtr, names = build_features(train, use_past_risk)
        Xte, names_te = build_features(test, use_past_risk)
        assert names == names_te
        mode = "past_risk_ON" if use_past_risk else "past_risk_OFF"
        print(f"{mode}: {len(names)} features | train {Xtr.shape} | test {Xte.shape}")
        num = Xtr.select_dtypes("number")
        inf_cols = num.columns[np.isinf(num).any()].tolist()
        assert not inf_cols, f"infinite values in {inf_cols}"
        nan = pd.DataFrame({"train NaN %": Xtr.isna().mean() * 100, "test NaN %": Xte.isna().mean() * 100})
        md += [f"## {mode}: {len(names)} features", "", ", ".join(f"`{n}`" for n in names), "",
               "Features with NaNs (left as NaN for LightGBM/CatBoost):", "",
               md_table(nan[nan.sum(axis=1) > 0]), ""]
    (C.OUTPUTS_DIR / "features.md").write_text("\n".join(md))
    print(f"Wrote {C.OUTPUTS_DIR / 'features.md'}")


if __name__ == "__main__":
    main()
