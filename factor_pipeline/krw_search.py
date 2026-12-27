"""Exhaustive rolling least squares and annual, expanding-history model selection."""
from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd

from .krw import paired_interval
from .krw_subsets import CANDIDATES, match


CORE = ("dollar", "asia", "risk", "rate_gap", "chips", "seoul_flow")
FACTORS = CORE + CANDIDATES
WINDOWS = (63, 126, 252)
SETS = tuple(s for n in range(len(FACTORS) + 1) for s in combinations(FACTORS, n))
NAMES = tuple("+".join(s) or "intercept" for s in SETS)
INDEX = {s: i for i, s in enumerate(SETS)}
BASE = INDEX[CORE]
SIZES = np.array([len(s) for s in SETS])


def all_errors(frame, window, first):
    """Return one error column per subset. Window at t excludes t.

    Householder QR reduces each centered, standardized [X, y] to a small
    triangle. Orthogonal transformations preserve the residual norm for every
    subset, so each subsequent QR only sees at most 12 rows. No normal equations.
    """
    if window <= len(FACTORS) + 1 or not window <= first < len(frame):
        raise ValueError("Need complete prior training windows")
    values = frame[[*FACTORS, "KRW"]].iloc[first - window:].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Expected finite matched observations")
    hist = np.lib.stride_tricks.sliding_window_view(values, window, axis=0)[:-1].swapaxes(1, 2)
    mean = hist.mean(axis=1)
    z = hist - mean[:, None, :]
    today = values[window:] - mean
    scale = z[:, :, :-1].std(axis=1)
    # Carry changes infrequently. If constant it is absorbed by the intercept,
    # even on the first day of a rate change. All other columns must be usable.
    flat = np.ptp(hist[:, :, FACTORS.index("carry")], axis=1) == 0
    scale[flat, FACTORS.index("carry")] = 1.0
    if np.any(scale < 1e-12):
        raise ValueError("Unexpected constant market factor")
    z[:, :, :-1] /= scale[:, None, :]
    today[:, :-1] /= scale
    triangle = np.linalg.qr(z, mode="r")
    errors = np.empty((len(today), len(SETS)))
    errors[:, 0] = today[:, -1]  # prior-window mean
    nonflat = np.flatnonzero(~flat)
    for i, subset in enumerate(SETS[1:], 1):
        rows = slice(None)
        if "carry" in subset and flat.any():
            smaller = INDEX[tuple(k for k in subset if k != "carry")]
            errors[flat, i] = errors[flat, smaller]
            if not nonflat.size:
                continue
            rows = nonflat
        cols = [FACTORS.index(k) for k in subset]
        block = np.take(triangle[rows], cols + [len(FACTORS)], axis=2)
        r = np.linalg.qr(block, mode="r")
        a = r[:, :-1, :-1]
        if np.any(np.abs(a.diagonal(axis1=1, axis2=2)) < 1e-10):
            raise ValueError(f"Rank deficient design in {NAMES[i]}")
        slopes = np.linalg.solve(a, r[:, :-1, -1:])[:, :, 0]
        fitted = np.einsum("ij,ij->i", today[rows][:, cols], slopes)
        errors[rows, i] = today[rows, -1] - fitted
    if not np.isfinite(errors).all():
        raise ArithmeticError("Nonfinite rolling errors")
    return errors, flat


def metrics(y, errors):
    """Score all columns on the same observations. R² uses the period mean."""
    sst = np.sum((y - y.mean()) ** 2)
    if not np.isfinite(sst) or sst <= 0:
        raise ValueError("Need a nonconstant target")
    sse = np.einsum("ij,ij->j", errors, errors)
    return {"rmse_bp": np.sqrt(sse / len(y)), "mae_bp": np.abs(errors).mean(axis=0),
            "r2": 1 - sse / sst}


def select(past, windows):
    """Minimize historical pooled squared error, preferring fewer factors on ties."""
    if len(past) == 0:
        raise ValueError("No prior scores for annual selection")
    sse = np.einsum("twm,twm->wm", past, past)
    # SETS is ordered by size, then by the declared factor order.
    choices = [(i, int(row.argmin())) for i, row in enumerate(sse)]
    joint = min(choices, key=lambda am: (sse[am], SIZES[am[1]], windows[am[0]]))
    return choices, joint, np.sqrt(sse / len(past))


def factor_effects(r2):
    """Exact R² attribution over the full 11-factor lattice, in percentage points."""
    total = len(FACTORS)
    for key in FACTORS:
        # The weight is the probability that exactly subset s precedes key.
        gain = 0.0
        for j, s in enumerate(SETS):
            if key in s:
                continue
            plus = tuple(k for k in FACTORS if k in s or k == key)
            gain += (r2[INDEX[plus]] - r2[j]) / (total * comb(total - 1, len(s)))
        smaller = tuple(k for k in FACTORS if k != key)
        yield {"factor": key, "shapley_pp": gain * 100,
               "drop_one_pp": 100 * (r2[-1] - r2[INDEX[smaller]]),
               "standalone_r2": r2[INDEX[(key,)]]}


def search(data, start_year=2021, end_year=2025, windows=WINDOWS):
    """Select once per year using only prior errors. Current-year ranks are descriptive."""
    if start_year > end_year or 126 not in windows or len(set(windows)) != len(windows):
        raise ValueError("Supply ordered years and unique windows including the 126-day reference")
    frame = match(data.loc[:str(end_year)])
    first = max(windows)
    dates = frame.index[first:]
    if len(dates) == 0 or dates[0].year >= start_year:
        raise ValueError("Need scored history before the first evaluation year")
    y = frame.KRW.to_numpy()[first:]
    cube = np.empty((len(y), len(windows), len(SETS)))
    flat = {}
    for j, w in enumerate(windows):
        cube[:, j, :], flat[w] = all_errors(frame, w, first)

    yearly = []
    effects = []
    policies = []
    history = []
    paths = []
    periods = list(range(start_year, end_year + 1))
    ref = windows.index(126)
    # Rank by the year's own outcomes only for retrospective diagnostics.
    for year in periods + ["pooled"]:
        mask = dates.year == year if year != "pooled" else dates.year >= start_year
        if mask.sum() < 2:
            raise ValueError(f"Insufficient observations for {year}")
        if year != "pooled":
            cutoff = int(np.flatnonzero(mask)[0])
            individual, joint, prior_rmse = select(cube[:cutoff], windows)
            choices = {f"select_{windows[j]}": (j, m) for j, m in individual}
            choices["select_joint"] = joint
            daily = pd.DataFrame({"KRW": y[mask], "train_end": frame.index[first - 1:-1][mask]},
                                 index=dates[mask])
            for j, w in enumerate(windows):
                for prefix, m in (("six", BASE), ("two", INDEX[CORE[:2]]),
                                  ("all", len(SETS)-1), ("mean", 0)):
                    choices[f"{prefix}_{w}"] = (j, m)
            for policy, (j, m) in choices.items():
                daily[policy] = cube[mask, j, m]
                history.append({"year": year, "policy": policy, "window": windows[j],
                                "subset": NAMES[m], "size": SIZES[m], "prior_n": cutoff,
                                "prior_start": dates[0], "prior_end": dates[cutoff - 1],
                                "prior_rmse_bp": prior_rmse[j, m]})
            paths.append(daily)
        for j, w in enumerate(windows):
            scores = metrics(y[mask], cube[mask, j, :])
            ranks = scores["rmse_bp"].argsort(kind="stable").argsort() + 1
            yearly.append(pd.DataFrame({
                "year": year, "window": w, "rank": ranks, "n": mask.sum(),
                "subset": NAMES, "size": SIZES, **scores,
                "delta_vs_six_pp": 100 * (scores["r2"] - scores["r2"][BASE]),
                "carry_flat_days": int(flat[w][mask].sum()),
            }).sort_values("rank"))
            effects.extend({"year": year, "window": w, **f} for f in factor_effects(scores["r2"]))

    daily = pd.concat(paths)
    daily.index.name = "date"
    for year in periods + ["pooled"]:
        block = daily if year == "pooled" else daily.loc[str(year)]
        cols = list(daily.columns[2:])
        result = metrics(block.KRW.to_numpy(), block[cols].to_numpy())
        base = block[f"six_{windows[ref]}"].to_numpy()
        for i, col in enumerate(cols):
            row = {"year": year, "policy": col, "n": len(block),
                   **{k: v[i] for k, v in result.items()}}
            row["delta_rmse_bp"] = row["rmse_bp"] - result["rmse_bp"][cols.index("six_126")]
            row["delta_r2_pp"] = 100 * (row["r2"] - result["r2"][cols.index("six_126")])
            if year == "pooled" and col.startswith("select_"):
                lo, hi = paired_interval(base, block[col].to_numpy())
                row.update(ci_low_bp=lo, ci_high_bp=hi)
            policies.append(row)
    rankings = pd.concat(yearly, ignore_index=True)
    performance = pd.DataFrame(policies).merge(pd.DataFrame(history), on=["year", "policy"],
                                                how="left", validate="one_to_one")
    return rankings, performance, pd.DataFrame(effects), daily
