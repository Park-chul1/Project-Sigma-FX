"""Point-in-time *proxy* for next New York noon returns. All returns in bp.

The current vintage is fixed. Each H.10 week is admitted on the following
Wednesday for both features and fitting labels. No same-noon FX observations
are available to the predictor. Timing convention is documented in docs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .estimation import _solve_ridge_qr
from .krw import inputs, paired_interval


FEATURES = ["usd_week", "asia_week", "risk", "rate_gap", "flow", "no_print"]
MODEL_NAMES = ["zero", "base", "calendar", "decision"]


def h10_ready(dates):
    return pd.DatetimeIndex(dates).to_period("W-FRI").end_time.normalize() + pd.Timedelta(days=5)


def design(panel):
    x = inputs(panel)
    p = x.index
    fx = ["EUR", "GBP", "CAD", "CHF", "CNY", "TWD", "SGD"]
    if x[fx + ["spot"]].isna().any().any():
        raise ValueError("Incomplete panel. Align quotes first.")
    # Input FX returns already use the local currency per USD convention.
    since = h10_ready(p)
    currency = ((1 + x[fx]/1e4).groupby(since).prod()-1)*1e4
    weeks = pd.DataFrame({
        "usd_week": currency[fx[:4]].mean(axis=1),
        "asia_week": currency[fx[4:]].mean(axis=1),
        "fx_available": currency.index,
    }).iloc[1:]  # discard initial partial week
    a = weeks.reindex(p, method="ffill")
    a[["risk", "rate_gap", "flow"]] = x[["risk", "rate_gap", "flow"]]
    no_print = x.flow.isna() & x.flow_asof.eq(x.flow_asof.shift()) & x.flow_asof.notna()
    a["no_print"] = no_print.astype(int)
    a.loc[no_print, "flow"] = 0.
    # Build labels on the original quote calendar BEFORE dropping incomplete rows.
    a["end"] = p.to_series().shift(-1)
    a["available"] = h10_ready(a.end)
    a["actual"] = (x.spot.shift(-1)/x.spot - 1)*1e4
    return a.dropna()


def linear(x, y, row, penalty):
    """Fit a free intercept and standardize on training data only."""
    sd = x.std(axis=0)
    live = sd > 1e-10
    if not live.any():
        return float(y.mean())
    mu = x[:, live].mean(axis=0)
    z = (x[:, live] - mu) / sd[live]
    beta = _solve_ridge_qr(z, y-y.mean(), penalty)
    return float(y.mean() + (row[live]-mu) / sd[live] @ beta)


def roll(a, window=252):
    if not (a.index.is_unique and a.index.is_monotonic_increasing and
            a.available.is_monotonic_increasing and (a.available > a.end).all() and
            (a.end > a.index).all() and (a.fx_available <= a.index).all()):
        raise ValueError("Invalid data availability or dates")
    counts = a.available.searchsorted(a.index, side="right")
    x = a[FEATURES].to_numpy(float)
    y = a.actual.to_numpy(float)
    if (window < 10 or not len(counts) or counts[-1] < window or
            not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Check training window and features")
    chosen = np.flatnonzero(counts >= window)
    out = a.iloc[chosen].copy()
    out["last_train_end"] = a.end.iloc[counts[chosen]-1].to_numpy()
    out["last_train_available"] = a.available.iloc[counts[chosen]-1].to_numpy()
    out["base"] = [linear(x[n-window:n], y[n-window:n], x[i], 0.)
                   for i, n in zip(chosen, counts[chosen])]
    out["zero"] = 0.
    out["residual"] = out.actual - out.base
    return out


def join_events(daily, quotes, policy, dates):
    """Same next-session convention applies to all releases, even emergency meetings."""
    dates = pd.DatetimeIndex(dates)
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Events must be unique and ordered")
    starts = quotes[quotes.searchsorted(dates, side="right")]
    if not starts.is_unique or not starts.isin(daily.index).all():
        raise ValueError("Missing or colliding event sessions. Do not shift past missing features.")
    # This sparse series records only changes, typically the next day. It is
    # used as a proxy for the already announced change only through that session.
    s = policy.dropna()
    if not s.index.is_monotonic_increasing or not s.index.is_unique:
        raise ValueError("Invalid policy series")
    before = s.index.searchsorted(dates, side="left")-1
    after = s.index.searchsorted(starts, side="right")-1
    if (before < 0).any() or starts[-1] > policy.index[-1]:
        raise ValueError("Missing policy data around meeting")
    moves = (s.to_numpy()[after] - s.to_numpy()[before])*100
    a = daily.copy()
    a["release"] = pd.NaT
    a.loc[starts, "release"] = dates
    a["rate_bp"] = np.nan
    a.loc[starts, "rate_bp"] = moves
    a["event"] = a.release.notna()
    a["urgent"] = a.release.isin(pd.to_datetime(["2020-03-03", "2020-03-15"]))
    return a


def correct(a, first=2019, penalty=10.):
    """M2 and M3 learn only from released, previously generated M1 errors."""
    scored = a.loc[str(first):].copy()
    scored["calendar"] = scored["base"]
    scored["decision"] = scored["base"]
    scored["n_prior"] = 0
    history = a.loc[a.event]
    for t in scored.index[scored.event]:
        prev = history.loc[history.available <= t]
        if len(prev) < 2:
            raise ValueError("Missing residual history")
        y = prev.residual.to_numpy(float)
        scored.loc[t, "n_prior"] = len(prev)
        scored.loc[t, "calendar"] += y.mean()
        scored.loc[t, "decision"] += linear(
            prev[["rate_bp"]].to_numpy(), y, np.array([scored.at[t, "rate_bp"]]), penalty)
    return scored


def metrics(a):
    """Intervals are paired, conditional on realized forecast paths."""
    event = a.loc[a.event]
    groups = {"all": a, "event": event, "other": a.loc[~a.event],
              "hold": event.loc[event.rate_bp == 0], "regular": event.loc[~event.urgent],
              "fresh_flow": event.loc[event.no_print == 0]}
    groups.update({str(year): rows for year, rows in a.groupby(a.index.year)})
    out = []
    for group, sub in groups.items():
        if sub.empty:
            continue
        for model in MODEL_NAMES:
            err = (sub.actual - sub[model]).to_numpy()
            ref = "zero" if model in ("zero", "base") else "base"
            base = (sub.actual-sub[ref]).to_numpy()
            lo, hi = paired_interval(base, err, block=4 if group in
                                     ("event", "hold", "regular", "fresh_flow") else 20)
            out.append(dict(group=group, model=model, n=len(sub),
                            rmse=np.sqrt(np.mean(err**2)), mae=np.mean(abs(err)),
                            vs=ref, r2_vs=1-err@err/(base@base),
                            rmse_delta_lo=lo, rmse_delta_hi=hi))
    return pd.DataFrame(out)
