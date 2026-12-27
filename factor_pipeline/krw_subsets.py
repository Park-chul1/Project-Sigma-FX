"""Exact subset search for historical USD/KRW attribution on one matched calendar."""
from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd

from .krw import estimate, inputs, models, paired_interval


MARKETS = ("cnh", "us2", "brent")
CANDIDATES = (*MARKETS, "mom20", "carry")
SUBSETS = tuple(s for k in range(len(CANDIDATES) + 1) for s in combinations(CANDIDATES, k))


def label(subset):
    return "+".join(subset) or "base"


def cnh_changes(changes, dates):
    """Compound published changes, including Sundays, between H.10 endpoints.

    Inputs are daily changes in bp relative to the preceding published quote.
    A missing endpoint invalidates both adjoining intervals. Never fill quotes.
    """
    valid = changes.dropna()
    if valid.empty or not np.isfinite(valid).all() or (valid <= -10000).any():
        raise ValueError("Invalid CNH change")
    log_path = np.log1p(valid / 1e4).cumsum()
    return np.expm1(log_path.reindex(dates).diff()) * 1e4


def prepare(panel, external, clock="same"):
    """Transform before dropping dates so missing quotes never create multi-day returns."""
    data = inputs(panel)
    if not isinstance(external.index, pd.DatetimeIndex) or not (
        external.index.is_unique and external.index.is_monotonic_increasing
    ):
        raise ValueError("External dates must be unique and ordered")
    quotes = external.reindex(data.index)
    if ("usd_cnh" in quotes) == ("usd_cnh_change_bp" in quotes):
        raise ValueError("Provide exactly one CNH input, prices or changes")
    prices = [k for k in ("usd_cnh", "brent") if k in quotes]
    if (quotes[prices] <= 0).any().any():
        raise ValueError("Expected positive FX and oil prices")
    if "usd_cnh" in quotes:
        data["cnh"] = quotes.usd_cnh.pct_change(fill_method=None) * 1e4
    else:
        data["cnh"] = cnh_changes(external.usd_cnh_change_bp, data.index)
    data["us2"] = quotes.dgs2.diff() * 100
    data["brent"] = quotes.brent.pct_change(fill_method=None) * 1e4
    if clock in {"matched-same", "matched-prior"}:
        # Only the three market series change clocks. Both runs keep identical windows.
        same = data[list(MARKETS)]
        prior = same.shift()
        both = same.notna().all(axis=1) & prior.notna().all(axis=1)
        data[list(MARKETS)] = (same if clock == "matched-same" else prior).where(both, axis=0)
    elif clock != "same":
        raise ValueError("Unknown market clock")
    data["mom20"] = data.spot.shift().pct_change(20, fill_method=None) * 100
    # Sparse effective-date policy levels, including decisions on non-H.10 days.
    rates = external[["fed_mid", "bok_base"]].ffill().reindex(data.index, method="ffill")
    data["carry"] = (rates.fed_mid - rates.bok_base).shift()
    return data


def match(data):
    # Preserve the project's original two-clock eligibility rule, even for the base.
    required = [*models(data)["six_seoul"], "flow", "KRW", *CANDIDATES]
    frame = data.dropna(subset=required)
    if not np.isfinite(frame[required].to_numpy()).all():
        raise ValueError("Non-finite model inputs")
    return frame


def rolling_errors(frame, window=126, subsets=SUBSETS):
    """Fit prior-window QR models. A flat carry has no slope distinct from the intercept."""
    if len(frame) <= window:
        raise ValueError("Insufficient matched history")
    base = models(frame)["six_seoul"]
    history = frame.carry.shift().rolling(window)
    flat = (history.max() == history.min()).iloc[window:]
    # Split only at carry regime changes, retaining each run's full training history.
    cuts = np.flatnonzero(np.diff(flat.to_numpy())) + 1
    bounds = np.r_[0, cuts, len(flat)]
    errors = {}
    for subset in subsets:
        keys = base + list(subset)
        if "carry" not in subset or not flat.any():
            err = estimate(frame, keys, window).error_bp
        else:
            pieces = []
            for i, j in zip(bounds[:-1], bounds[1:]):
                use = [k for k in keys if k != "carry"] if flat.iloc[i] else keys
                pieces.append(estimate(frame.iloc[i:j + window], use, window).error_bp)
            err = pd.concat(pieces)
        if not err.index.equals(flat.index) or not np.isfinite(err).all():
            raise ArithmeticError("Subset lost matched dates")
        errors[label(subset)] = err
    return pd.DataFrame(errors), flat


def score(y, errors):
    """The reference for R² is the mean KRW return in the scored period."""
    if (errors.empty or not errors.index.equals(y.index)
            or not np.isfinite(errors.to_numpy()).all() or not np.isfinite(y).all()):
        raise ValueError("Need complete, aligned returns and errors")
    sst = ((y - y.mean()) ** 2).sum()
    if not np.isfinite(sst) or sst <= 0:
        raise ValueError("Cannot score a constant or missing target")
    sse = (errors ** 2).sum()
    table = pd.DataFrame({
        "n": len(y), "r2": 1 - sse / sst,
        "rmse_bp": np.sqrt(sse / len(y)), "mae_bp": errors.abs().mean(),
    })
    table.index.name = "subset"
    table["delta_r2_pp"] = 100 * (table.r2 - table.loc["base", "r2"])
    table["delta_rmse_bp"] = table.rmse_bp - table.loc["base", "rmse_bp"]
    return table


def contributions(r2):
    """Exact order-averaged marginal R² in percentage points, conditional on the six."""
    p = len(CANDIDATES)
    rows = []
    for key in CANDIDATES:
        others = tuple(k for k in CANDIDATES if k != key)
        gain = 0.0
        for s in SUBSETS:
            if key in s:
                continue
            plus = tuple(k for k in CANDIDATES if k in s or k == key)
            gain += (r2[label(plus)] - r2[label(s)]) / (p * comb(p - 1, len(s)))
        rows.append({
            "factor": key, "shapley_pp": gain * 100,
            "add_one_pp": (r2[key] - r2["base"]) * 100,
            "drop_one_pp": (r2[label(CANDIDATES)] - r2[label(others)]) * 100,
        })
    return pd.DataFrame(rows).set_index("factor")


def study(data, start="2021-01-01", test_start="2025-01-01", end="2025-12-31", window=126):
    """Select once by pooled pre-test RMSE. Continue rolling refits in the test period."""
    start, split, end = map(pd.Timestamp, (start, test_start, end))
    if not start < split <= end:
        raise ValueError("Invalid selection/test dates")
    frame = match(data.loc[:end])
    n_prior = frame.index.searchsorted(start)
    if n_prior < window:
        raise ValueError("Need a full common training window before the selection period")
    frame = frame.iloc[n_prior - window:]
    errors, flat = rolling_errors(frame, window)
    y = frame.loc[errors.index, "KRW"]
    pre = errors.index < split
    selection = score(y[pre], errors.loc[pre])
    # Exact ties favor fewer additions, then fixed combination order.
    winner = min(SUBSETS, key=lambda s: selection.loc[label(s), "rmse_bp"])
    chosen = label(winner)
    test = score(y[~pre], errors.loc[~pre])
    lo, hi = paired_interval(errors.loc[~pre, "base"].to_numpy(), errors.loc[~pre, chosen].to_numpy())
    scores = selection.add_prefix("selection_").join(test.add_prefix("test_"))
    scores["added"] = [len(s) for s in SUBSETS]
    scores["selected"] = scores.index == chosen
    scores = scores.sort_values("selection_rmse_bp", kind="stable")
    years = {year: score(y.loc[g.index], g) for year, g in errors.groupby(errors.index.year)}
    annual = pd.concat(years, names=["year"])
    effects = pd.concat({k: contributions(v.r2) for k, v in
                         (("selection", selection), ("test", test))}, names=["period"])
    daily = pd.DataFrame({"KRW": y, "base_error_bp": errors.base,
                          "selected_error_bp": errors[chosen], "carry_flat": flat,
                          "train_end": frame.index[window - 1:-1], "is_test": ~pre})
    info = {
        "baseline": models(frame)["six_seoul"], "candidates": list(CANDIDATES),
        "window": window, "selected": chosen, "criterion": "minimum pooled selection RMSE",
        "selection_dates": [str(t.date()) for t in (y[pre].index[0], y[pre].index[-1])],
        "test_dates": [str(t.date()) for t in (y[~pre].index[0], y[~pre].index[-1])],
        "carry_flat_days": {"selection": int(flat[pre].sum()), "test": int(flat[~pre].sum())},
        "test_delta_rmse_bp_ci95": [float(z) for z in (lo, hi)] if np.isfinite(lo) else None,
        "bootstrap": {"draws": 2000, "block": 20, "seed": 20261212},
    }
    return scores, annual, effects, daily, info
