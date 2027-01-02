"""Post-release diagnostics for matched-expiry NDF prints, never executable quotes."""

import numpy as np
import pandas as pd

WAITS = (0, 5, 10, 15, 30)


def event_prices(tape):
    """Use the last occupied second of each left-closed, right-open 5-minute bin."""
    if tape.empty or not tape.series.isin(["CPI", "NFP", "FOMC"]).all():
        raise ValueError("Expected CPI, NFP or FOMC prints")
    if (
        not np.isfinite(tape[["secs", "median"]]).all().all()
        or (tape["median"] <= 0).any()
    ):
        raise ValueError("Invalid price or timestamp")
    rows = []
    for (date, kind), g in tape.sort_values("secs").groupby(["date", "series"]):
        secs = g.secs.to_numpy()
        px = g["median"].to_numpy()
        if (
            g.expiry.nunique() != 1
            or g.timeUTC.nunique() != 1
            or g.secs.duplicated().any()
        ):
            raise ValueError(
                "Need one expiry, release time and median per occupied second"
            )
        expiry = g.expiry.iloc[0]
        if not 26 <= (pd.Timestamp(expiry) - pd.Timestamp(date)).days <= 41:
            raise ValueError("Expected approximately one month to expiry")
        row = {"date": date, "series": kind, "expiry": expiry, "utc": g.timeUTC.iloc[0]}
        for end in range(-5, 121, 5):
            i = secs.searchsorted(60 * end) - 1
            row[f"p{end}"] = px[i] if i >= 0 and secs[i] >= 60 * (end - 5) else np.nan
        # A latency assumption changes the entry price, never the terminal instant.
        for wait in WAITS:
            i = secs.searchsorted(wait)
            valid = i < len(px) and secs[i] < wait + 30
            row[f"first_{wait}"] = secs[i] if valid else np.nan
            row[f"remaining_{wait}"] = (
                1e4 * (row["p5"] / px[i] - 1) if valid else np.nan
            )
        for start, end in [(0, 5), (5, 30), (0, 30), (30, 60)]:
            row[f"r_{start}_{end}"] = 1e4 * (row[f"p{end}"] / row[f"p{start}"] - 1)
        rows.append(row)
    return pd.DataFrame(rows)


def reaction_tables(prices, releases):
    m = prices[prices.series.isin(["CPI", "NFP"])].merge(
        releases[["date", "series", "utc", "shock"]],
        how="left",
        on=["date", "series", "utc"],
        validate="one_to_one",
    )
    common = m.dropna(subset=["shock", "r_0_5", *[f"remaining_{s}" for s in WAITS]])
    delay = []
    for s in (None, *WAITS):
        r = common.r_0_5 if s is None else common[f"remaining_{s}"]
        delay.append(
            {
                "wait_seconds": s,
                "n": len(common),
                "median_print_seconds": np.nan
                if s is None
                else common[f"first_{s}"].median(),
                "shock_r": common.shock.corr(r),
            }
        )
    fed = prices[prices.series == "FOMC"].dropna(subset=["r_0_30", "r_30_60"])
    rows = []
    for sample, frame, windows in [
        ("macro", m, ["r_0_5", "r_5_30"]),
        ("FOMC", fed, ["r_0_30", "r_30_60"]),
    ]:
        for key in windows:
            values = frame[key].dropna()
            paired = frame.dropna(subset=[key, "shock"]) if sample == "macro" else None
            rows.append(
                {
                    "sample": sample,
                    "window": key,
                    "n": len(values),
                    "median_abs_bp": values.abs().median(),
                    "shock_n": len(paired) if paired is not None else 0,
                    "shock_r": paired.shock.corr(paired[key])
                    if paired is not None
                    else np.nan,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(delay)


def clock_test(prices, year=2026):
    """Fit 5-minute absolute and squared return scales using the preceding year."""
    m = prices[prices.series.isin(["CPI", "NFP"])]
    bins = []
    for start in range(-5, 120, 5):
        returns = 1e4 * (m[f"p{start + 5}"] / m[f"p{start}"] - 1)
        bins.append(
            m[["date", "series"]].assign(
                start=start, abs_bp=returns.abs(), sq_bp=returns**2
            )
        )
    panel = pd.concat(bins, ignore_index=True).dropna()
    panel["year"] = pd.to_datetime(panel.date).dt.year
    panel["quarter"] = pd.to_datetime(panel.date).dt.to_period("Q")
    panel["constant"] = 1
    panel["split"] = panel.start.eq(0)
    train = panel[(panel.year == year - 1) & (panel.start >= 0)]
    test = panel[(panel.year == year) & (panel.start >= 0)].copy()
    if train.empty or test.empty:
        raise ValueError("Need adjacent training and evaluation years")
    metrics = []
    for key in ["constant", "split", "start"]:
        grouped = train.groupby(key)
        magnitude = test[key].map(grouped.abs_bp.median())
        variance = test[key].map(grouped.sq_bp.mean())
        if variance.isna().any() or (variance <= 0).any():
            raise ValueError("Missing or degenerate training bin")
        test["mae_bp"] = (test.abs_bp - magnitude).abs()
        test["qlike"] = np.log(variance) + test.sq_bp / variance
        losses = test.groupby(["date", "series"])[["mae_bp", "qlike"]].mean()
        metrics.append(
            dict(model=key, n=len(test), events=len(losses), **losses.mean().to_dict())
        )
    profile = (
        panel.groupby(["quarter", "start"])
        .abs_bp.agg(["count", "median"])
        .reset_index()
    )
    return profile, pd.DataFrame(metrics)
