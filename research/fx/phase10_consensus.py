"""Phase 10. Research snapshots of ZQ and macro consensus at the prior close.

Dates in these extracts are ISO New York dates. Survey vintage availability is
unverified. Keep release shocks and realized returns outside the feature table.
"""

import numpy as np
import pandas as pd


def implied_move(close, meeting, cutoff, calendar):
    """Invert one meeting-month close. Unpublished days use the last public EFFR."""
    t = pd.Timestamp(meeting)
    if not (t.replace(day=1) <= pd.Timestamp(cutoff) < t) or t.is_month_end:
        raise ValueError("Need a prior close in the same month and post-meeting days")
    cal = calendar.sort_values("date")
    days = pd.date_range(t.replace(day=1), t).strftime("%Y-%m-%d").tolist()
    if cal.date.tolist() != days or not cal.meeting.eq(meeting).all():
        raise ValueError("Expected one calendar row per day through the meeting")
    anchor = cal.last_published_rate_pct.iloc[0]
    last = cal.last_published_rate_date.iloc[0]
    if not (
        last < cutoff
        and cal.last_published_rate_date.eq(last).all()
        and cal.last_published_rate_pct.eq(anchor).all()
    ):
        raise ValueError("Invalid EFFR vintage")
    known = cal.date <= last
    if (
        not cal.loc[known, "status"].eq("observed_or_carry").all()
        or not cal.loc[~known, "status"].eq("assumed_flat").all()
    ):
        raise ValueError("Unexpected availability of a daily rate")
    rates = cal.effective_pct_or_assumed.where(known, anchor)
    if not np.isfinite([close, anchor, *rates]).all():
        raise ValueError("Missing price or rate")
    d = t.days_in_month
    post = (d * (100 - close) - rates.sum()) / (d - t.day)
    return post, (post - anchor) * 100


def macro_events(survey, releases):
    """Separate forecast levels from standardized release errors, in matched units."""
    units = {"CPIAUCNS": "%", "CPILFENS": "%", "PAYEMS": "K", "UNRATE": "%"}
    data = survey.sort_values(["indicator", "date"]).copy()
    if not data.indicator.map(units).eq(data.unit).all():
        raise ValueError("Invalid forecast units")
    data["error"] = data.actual - data.forecast
    by_indicator = data.groupby("indicator")

    def normalize(x, center):
        hist = x.shift().rolling(36)
        return (
            (x - (hist.mean() if center else 0)) / hist.std().replace(0, np.nan)
        ).clip(-3, 3)

    data["score"] = by_indicator.forecast.transform(normalize, center=True)
    data["shock"] = by_indicator.error.transform(normalize, center=False)
    wide = data.pivot(index="date", columns="indicator", values=["score", "shock"])
    pairs = []
    for kind, a, b, sign in [
        ("CPI", "CPIAUCNS", "CPILFENS", 1),
        ("NFP", "PAYEMS", "UNRATE", -1),
    ]:
        pair = (wide.xs(a, level=1, axis=1) + sign * wide.xs(b, level=1, axis=1)) / 2
        pairs.append(pair.assign(series=kind).reset_index())
    # Use the release ledger's clock instead of the archived vendor timestamp.
    events = releases.loc[
        releases.series.isin(["CPI", "NFP"]), ["local_date", "series", "utc"]
    ]
    matched = events.rename(columns={"local_date": "date"}).merge(
        pd.concat(pairs), on=["series", "date"], how="left", validate="one_to_one"
    )
    if matched.isna().any().any():
        raise ValueError("Incomplete macro release or insufficient forecast history")
    return matched.sort_values("date")


def prior_close(meetings, calendar, macro):
    """One row per scheduled quarter-end meeting. No same-day releases."""
    rows = []
    schedule = meetings[meetings.quarter_sample].sort_values("date")
    for m in schedule.itertuples(index=False):
        if (
            pd.notna(m.individual_close)
            and pd.notna(m.continuous_close)
            and not np.isclose(
                m.individual_close, m.continuous_close, atol=1e-7, rtol=0
            )
        ):
            raise ValueError("Monthly and continuous prices disagree")
        price = (
            m.individual_close if pd.notna(m.individual_close) else m.continuous_close
        )
        post, move = implied_move(
            price, m.date, m.asof, calendar[calendar.meeting == m.date]
        )
        rows.append(
            {
                "event": m.date,
                "asof_date": m.asof,
                "close": price,
                "post_effr_pct": post,
                "futures_bp": move,
            }
        )
    panel = pd.DataFrame(rows)
    if panel.empty or pd.to_datetime(panel.event).dt.to_period("Q").duplicated().any():
        raise ValueError("Need a unique quarterly event schedule")
    for kind in ["CPI", "NFP"]:
        reports = macro.loc[macro.series.eq(kind), ["date", "score"]].sort_values(
            "date"
        )
        idx = reports.date.searchsorted(panel.asof_date, side="right") - 1
        if (idx < 0).any():
            raise ValueError("Missing previous macro release")
        panel[[f"{kind}_date", f"{kind}_score"]] = reports.iloc[idx].reset_index(
            drop=True
        )
    panel["survey"] = (panel.CPI_score + panel.NFP_score) / 2
    return panel


def _unique_index(frame, key):
    if frame[key].isna().any() or not frame[key].is_unique:
        raise ValueError(f"Expected distinct {key} dates")
    return frame.set_index(key)


def outcomes(features, meetings, spot):
    """FOMC day New York noon is before the statement. H.10 labels arrive later."""
    h = _unique_index(spot.dropna(subset=["KRW"]).sort_values("obs"), "obs")
    if h.published_day.isna().any() or (h.published_day < h.index).any():
        raise ValueError("Invalid H.10 publication date")
    a = _unique_index(meetings, "date")
    out = []
    for d in features.event:
        j = h.index.get_loc(d)
        if j + 63 >= len(h):
            raise ValueError("Missing 63-observation evaluation horizon")
        row = {"event": d, "policy_bp": a.at[d, "actual_move_bp"]}
        for k in (1, 5, 20, 63):
            row[f"fx_{k}d_bp"] = 1e4 * (h.KRW.iloc[j + k] / h.KRW.iloc[j] - 1)
            row[f"fx_{k}d_known"] = max(
                h.published_day.iloc[j], h.published_day.iloc[j + k]
            )
        out.append(row)
    panel = pd.DataFrame(out)
    panel["surprise_bp"] = panel.policy_bp - features.futures_bp.to_numpy()
    return panel


def fit(x, y):
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank < x.shape[1]:
        raise ValueError("Insufficient history or rank-deficient training inputs")
    return beta


def walk_forward(features, labels, warmup=12):
    """Project S on [1,F] anew in each fold. Fit the loading on past errors only."""
    if not 3 <= warmup < len(features):
        raise ValueError("Need warmup and at least one test event")
    if features.event.duplicated().any() or not features.event.is_monotonic_increasing:
        raise ValueError("Meetings must be distinct and chronological")
    if not (features.asof_date < features.event).all():
        raise ValueError("Forecast cutoff must precede the event")
    target = _unique_index(labels, "event").loc[features.event]
    f, s = features[["futures_bp", "survey"]].to_numpy(float).T
    policy, fx = target[["policy_bp", "fx_1d_bp"]].to_numpy(float).T
    if not np.isfinite([f, s, policy, fx]).all():
        raise ValueError("Non-finite feature or outcome")
    X = np.column_stack((np.ones(len(f)), f))
    forecasts = []
    for i in range(warmup, len(f)):
        cutoff = features.asof_date.iloc[i]
        if not (
            target.index[i - 1] < cutoff
            and target.fx_1d_known.iloc[:i].notna().all()
            and target.fx_1d_known.iloc[:i].lt(cutoff).all()
        ):
            raise ValueError("Training outcome unavailable by forecast cutoff")
        x = X[:i]
        projection = fit(x, s[:i])
        u = s[:i] - x @ projection
        now = s[i] - X[i] @ projection
        gamma = fit(u[:, None], policy[:i] - f[:i])[0]
        row = {
            "event": features.event.iloc[i],
            "train_n": i,
            "survey_fitted": X[i] @ projection,
            "survey_resid": now,
            "resid_loading_bp": gamma,
            "correction_bp": gamma * now,
            "adjusted_bp": f[i] + gamma * now,
        }
        for key, y in [("rate", policy), ("fx", fx)]:
            row[key + "_ols_bp"] = X[i] @ fit(x, y[:i])
            row[key + "_plus_bp"] = np.r_[X[i], now] @ fit(
                np.column_stack((x, u)), y[:i]
            )
        forecasts.append(row)
    return features.merge(
        pd.DataFrame(forecasts), on="event", how="left", validate="one_to_one"
    )


def evaluate(forecasts, labels):
    panel = forecasts.merge(labels, on="event", validate="one_to_one")
    test = panel.dropna(subset=["train_n"])
    losses = []
    for target, models in [
        ("policy_bp", ["futures_bp", "adjusted_bp", "rate_ols_bp", "rate_plus_bp"]),
        ("fx_1d_bp", ["zero", "fx_ols_bp", "fx_plus_bp"]),
    ]:
        for name in models:
            error = test[target] - (0 if name == "zero" else test[name])
            losses.append(
                {
                    "target": target,
                    "model": name,
                    "n": len(test),
                    "mae_bp": error.abs().mean(),
                    "rmse_bp": np.sqrt((error**2).mean()),
                }
            )
    # Full-sample diagnostic only, never used for forecasting.
    x = np.column_stack((np.ones(len(panel)), panel.futures_bp))
    u = panel.survey - x @ fit(x, panel.survey)
    associations = []
    for target in ["policy_bp", "fx_1d_bp", "fx_5d_bp", "fx_20d_bp", "fx_63d_bp"]:
        y = panel[target]
        e = y - x @ fit(x, y)
        r = y.corr(panel.futures_bp)
        partial = u.corr(e)
        associations.append(
            {
                "target": target,
                "n": len(y),
                "futures_r": r,
                "survey_r": y.corr(panel.survey),
                "partial_r": partial,
                "incremental_r2": (1 - r * r) * partial**2,
                "action_r": y.corr(panel.policy_bp),
            }
        )
    return pd.DataFrame(losses), pd.DataFrame(associations)
