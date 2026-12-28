"""Independent USD/KRW mean and variance scoring. New York local clock, returns in bp."""
from __future__ import annotations

import numpy as np
import pandas as pd
from .krw_forecast import FEATURES, linear


def error_audit(sample):
    a = sample.copy()
    if not np.allclose(a.actual-a.base, a.residual):
        raise ValueError("Inconsistent errors")
    a["error_sq"] = a.residual**2
    a["share_pct"] = 100*a.error_sq/a.error_sq.sum()
    a["excess_vs_zero"] = a.error_sq-a.actual**2
    a["days"] = (a.end-a.index).dt.days
    a["correct_sign"] = (a.actual*a.base > 0).astype(float).where(a.actual.ne(0))
    return a


def mark_releases(sample, dates, hour, minute=0):
    """Retrospective flags relative to the *start*, not a predictor of the next quote."""
    release = pd.DatetimeIndex(dates) + pd.Timedelta(hours=hour, minutes=minute)
    if not release.is_monotonic_increasing or not release.is_unique:
        raise ValueError("Order releases first")
    start = sample.index + pd.Timedelta(hours=12)
    end = sample.end + pd.Timedelta(hours=12)
    if not (end > start).all():
        raise ValueError("Invalid target interval")
    return release.searchsorted(end, side="right") > release.searchsorted(start, side="right")


def event_flags(sample, cpi, jobs, fomc):
    # A 10am emergency decision belongs to the *preceding* return.
    regular = pd.DatetimeIndex(fomc).difference(pd.to_datetime(["2020-03-03", "2020-03-15"]))
    a = sample.copy()
    a["inside_fomc"] = mark_releases(a, regular, 14)
    for day, hour in [("2020-03-03", 10), ("2020-03-15", 17)]:
        if pd.Timestamp(day) in fomc:
            a["inside_fomc"] |= mark_releases(a, [day], hour)
    for key, dates in (("cpi", cpi), ("jobs", jobs)):
        a["inside_"+key] = mark_releases(a, dates, 8, 30)
        a["morning_"+key] = a.index.isin(pd.to_datetime(dates))
    return a


def variance(daily, first=2019, window=252, half_life=20):
    """Zero-mean second moments. Only already published outcomes enter either forecast."""
    if (not daily.index.is_unique or not daily.index.is_monotonic_increasing or
            not daily.available.is_monotonic_increasing or not (daily.available > daily.end).all()
            or not (daily.end > daily.index).all() or not np.isfinite(daily.actual).all()):
        raise ValueError("Check target data and publication dates")
    test = daily.loc[str(first):]
    stop = daily.available.searchsorted(test.index, side="right")
    if not len(stop) or stop.min() < window:
        raise ValueError("Insufficient published data")
    y2 = daily.actual**2
    # A length-252 equal-weight forecast and normalized exponential weights.
    a = pd.DataFrame(index=test.index)
    a["last_published"] = daily.available.iloc[stop-1].to_numpy()
    a["rolling_var"] = y2.rolling(window).mean().to_numpy()[stop-1]
    a["ewma"] = y2.ewm(halflife=half_life, adjust=True).mean().to_numpy()[stop-1]
    if (a[["rolling_var", "ewma"]] <= 0).any().any():
        raise ValueError("Nonpositive variance")
    a["realized_sq"] = y2.reindex(test.index)
    return a


def meeting_overlay(history, baseline, regular_meetings, prior=20):
    """Exploratory calendar overlay, never uses post-release text or a future target.

    This uses the final list of ordinary announcement dates (reconstructed calendar).
    Emergency announcements must be omitted. No schedule feature depends on end dates.
    """
    scheduled = pd.DatetimeIndex(regular_meetings)
    if scheduled.isin(pd.to_datetime(["2020-03-03", "2020-03-15"])).any():
        raise ValueError("Do not treat emergencies as scheduled")
    was_meeting = history.index.isin(scheduled)
    var = baseline.ewma.copy()
    # At each historical meeting, scale the squared return by its own prior forecast.
    y2 = history.actual**2
    ew = y2.ewm(halflife=20, adjust=True).mean()
    days = history.index[was_meeting]
    pos = history.available.searchsorted(days, side="right")
    eligible = days[pos >= 20]
    ratios = y2.loc[eligible] / ew.to_numpy()[pos[pos >= 20]-1]
    for t in var.index[var.index.isin(scheduled)]:
        old = ratios[history.available.loc[eligible] <= t]
        var.loc[t] *= (old.sum()+prior)/(len(old)+prior)
    return var


def interval(values, block=20, seed=20261228):
    v = np.asarray(values)
    n = len(v)
    rng = np.random.default_rng(seed)
    j = rng.integers(n, size=(3000, (n+block-1)//block))
    take = (j[:,:,None]+np.arange(block)).reshape(len(j),-1)[:,:n] % n
    return np.quantile(v[take].mean(axis=1), [.025, .975])


def variance_scores(predictions):
    y = predictions.realized_sq
    rows = []
    for model in ("rolling_var", "ewma", "meeting_ewma"):
        v = predictions[model]
        loss = np.log(v) + y/v
        diff = loss - (np.log(predictions.rolling_var) + y/predictions.rolling_var)
        lo, hi = interval(diff)
        ew = predictions.ewma
        difference_ew = loss - (np.log(ew) + y/ew)
        ew_lo, ew_hi = interval(difference_ew)
        rows.append(dict(model=model, n=len(y), qlike=loss.mean(),
                         delta=diff.mean(), lower=lo, upper=hi, mean_forecast=v.mean(),
                         vs_ewma=difference_ew.mean(), ewma_lo=ew_lo, ewma_hi=ew_hi,
                         mean_realized=y.mean(), mse_sq=((y-v)**2).mean()))
    return pd.DataFrame(rows)


def explain_mean(hist, sample, window=252):
    """Centered OLS attribution plus re-estimated controls without the flow inputs."""
    x = hist[FEATURES].to_numpy(float)
    y = hist.actual.to_numpy()
    end = hist.available.searchsorted(sample.index, side="right")
    if not hist.index.is_unique or not hist.available.is_monotonic_increasing or end.min() < window:
        raise ValueError("Not enough ordered history for attribution")
    omit = {"no_flow": ["flow"], "no_flag": ["no_print"], "neither": ["flow","no_print"]}
    masks = {key: ~np.isin(FEATURES, cols) for key, cols in omit.items()}
    records = []
    for t, n in zip(sample.index, end):
        row = x[hist.index.get_loc(t)]
        z, r = x[n-window:n], y[n-window:n]
        centered = z - z.mean(axis=0)
        slopes = np.linalg.lstsq(centered, r-r.mean(), rcond=None)[0]
        effects = dict(zip(FEATURES, (row-z.mean(axis=0))*slopes))
        if not np.isclose(r.mean()+sum(effects.values()), sample.at[t,"base"], atol=1e-6):
            raise ValueError("OLS decomposition does not reproduce the original forecast")
        reduced = {k: linear(z[:, mask], r, row[mask], 0.) for k, mask in masks.items()}
        records.append(dict(intercept=r.mean(), **effects, **reduced))
    return pd.DataFrame(records, index=sample.index)
