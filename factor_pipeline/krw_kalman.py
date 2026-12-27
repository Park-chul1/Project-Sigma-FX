"""Time-varying USD/KRW exposures. All scores use pre-update coefficients."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .krw import estimate, inputs, paired_interval
from .krw_search import CORE

RATIOS = (0.0, 0.00001, 0.0001, 0.001, 0.01)


def design(x, n):
    """Estimate a fixed scale and remove Asia's dollar loading using only the first n rows."""
    block = np.array(x, dtype=float, copy=True)
    past = block[..., :n, :]
    u = past[..., 0] - past[..., 0].mean(axis=-1, keepdims=True)
    ss = (u * u).sum(axis=-1, keepdims=True)
    if np.any(ss < 1e-12):
        raise ValueError("Constant dollar basket")
    gamma = (u * past[..., 1]).sum(axis=-1, keepdims=True) / ss
    block[..., 1] -= gamma * block[..., 0]
    sd = past.std(axis=-2, keepdims=True)
    if np.any(sd < 1e-12):
        raise ValueError("Constant factor")
    z = (block - past.mean(axis=-2, keepdims=True)) / sd
    return np.concatenate([np.ones_like(z[..., :1]), z], axis=-1)


def update(beta, p, x, y, q):
    """Random-walk state, R=1. Broadcast over initialization dates and Q/R choices."""
    p = p + q
    px = (p @ x[..., None])[..., 0]
    gain = px / (1 + (x * px).sum(axis=-1, keepdims=True))
    err = y - (x * beta).sum(axis=-1)
    beta = beta + gain * err[..., None]
    p = p - gain[..., None] * px[..., None, :]
    return beta, (p + p.swapaxes(-1, -2)) / 2, err


def paths(frame, keys=CORE, window=126, ratios=RATIOS, restart=False):
    """Run independent filters, carrying yesterday's state or restarting over trailing windows."""
    if not ratios or min(ratios) < 0 or not np.isfinite(ratios).all() or len(set(ratios)) != len(ratios):
        raise ValueError("Need distinct finite nonnegative Q/R ratios")
    if len(frame) <= window or window <= len(keys) + 1 or tuple(keys[:2]) != CORE[:2]:
        raise ValueError("Need two leading FX baskets and a full training window")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Expected unique chronological observations")
    raw = frame[[*keys, "KRW"]].to_numpy(dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("Incomplete factors or target")
    k = len(keys) + 1
    eye = np.eye(k)
    q = np.asarray(ratios)[:, None, None] * eye
    if restart:
        blocks = np.lib.stride_tricks.sliding_window_view(raw, window+1, axis=0).swapaxes(1, 2)
        x = design(blocks[..., :-1], window)
        b = np.zeros((len(blocks), len(ratios), k))
        p = 1e5 * eye
        for t in range(window):
            b, p, _ = update(b, p, x[:, t, None, :], blocks[:, t, -1, None], q)
        errors = blocks[:, -1, -1, None] - (x[:, -1, None, :] * b).sum(-1)
    else:
        # Changing the units here each day would also change the meaning of yesterday's state.
        x = design(raw[:, :-1], window)
        b = np.zeros((len(ratios), k))
        p = 1e5 * eye
        errors = np.empty((len(raw)-window, len(ratios)))
        for t in range(len(raw)):
            b, p, err = update(b, p, x[t], raw[t, -1], q)
            if t >= window:
                errors[t-window] = err
    if not np.isfinite(errors).all():
        raise ArithmeticError("Nonfinite filter errors")
    return pd.DataFrame(errors, index=frame.index[window:], columns=list(ratios))


def choose(errors, first, last):
    """Freeze a noise ratio for a calendar year using cumulative previous daily errors."""
    picks, out = [], []
    for year in range(first, last + 1):
        past = errors.loc[errors.index.year < year]
        this = errors.loc[errors.index.year == year]
        if past.empty or this.empty:
            raise ValueError(f"No history or evaluation rows for {year}")
        rmse = past.pow(2).mean().pow(.5)
        best = rmse.idxmin()
        picks.append(dict(year=year, through=past.index[-1], prior_n=len(past), ratio=best,
                          prior_rmse=rmse[best]))
        out.append(this[best])
    return pd.concat(out), pd.DataFrame(picks)


def metrics(y, e):
    sst = ((y - y.mean())**2).sum()
    if len(y) < 2 or sst <= 0 or not y.index.equals(e.index) or e.isna().any():
        raise ValueError("Invalid matched evaluation")
    return dict(n=len(y), sd_bp=y.std(ddof=0), rmse_bp=np.sqrt(e.pow(2).mean()),
                mae_bp=e.abs().mean(), r2=1-e.pow(2).sum()/sst,
                sse=e.pow(2).sum(), sst=sst, corr_fitted=y.corr(y-e))


def run(panel, first=2016, last=2025, eligible=None):
    if last < first:
        raise ValueError("Invalid evaluation period")
    frame = inputs(panel.loc[:str(last)])
    # Shift on H.10 observation dates before applying either eligibility calendar.
    frame["dollar_lag"] = frame.dollar.shift()
    frame["asia_lag"] = frame.asia.shift()
    full = frame.dropna(subset=[*CORE, "KRW", "flow", "dollar_lag", "asia_lag"]).copy()
    if eligible is not None:
        full = full.loc[eligible]
    idx = full.index[full.index.year >= first]
    if idx.empty or full.index.get_loc(idx[0]) < 252:
        raise ValueError("Need 252 matched training rows")
    daily = full.loc[idx, ["KRW"]].copy()
    daily["train_end"] = full.index.to_series().shift().loc[idx]

    def ols(keys=CORE, w=126):
        return estimate(full, list(keys), w).error_bp.loc[idx]

    for w in (63, 126, 252):
        daily[f"ols_{w}"] = ols(w=w)
    daily["baskets"] = ols(CORE[:2])
    for k in CORE:
        daily["omit_"+k] = ols([v for v in CORE if v != k])
    lag = CORE + ("dollar_lag",)
    daily["ols_lag"] = ols(lag)
    daily["ols_lag_asia"] = ols(CORE + ("asia_lag",))
    picks = []
    for label, keys, restart in [("continuous", CORE, False), ("reset", CORE, True),
                                  ("continuous_lag", lag, False)]:
        errors = paths(full, keys, restart=restart)
        chosen, history = choose(errors, first, last)
        picks.append(history.assign(model=label))
        daily[label] = chosen
        for q in RATIOS:
            daily[f"{label}_{q}"] = errors.loc[idx, q]
    if daily.isna().any().any() or (daily.train_end >= daily.index).any():
        raise ValueError("Invalid dates or gaps")

    rows, details = [], []
    def summarize(period, part):
        y = part.KRW
        ref = part.ols_126
        base = metrics(y, ref)
        for k in part.columns[2:]:
            item = metrics(y, part[k])
            entry = dict(period=period, model=k, **item,
                         delta_rmse_bp=item["rmse_bp"]-base["rmse_bp"],
                         delta_r2_pp=100*(item["r2"]-base["r2"]))
            if period in ("pooled", "2016-20", "2021-25", "2023") and k in (
                    "continuous", "reset", "ols_lag", "continuous_lag"):
                entry["lo"], entry["hi"] = paired_interval(ref.to_numpy(), part[k].to_numpy())
            rows.append(entry)
        raw = full.loc[part.index]
        details.append(dict(period=period, **{k:y.corr(raw[k]) for k in [*CORE,"dollar_lag","asia_lag"]},
                            top5_sse=ref.abs().nlargest(5).pow(2).sum()/base["sse"],
                            top10_sse=ref.abs().nlargest(10).pow(2).sum()/base["sse"]))
    summarize("pooled",daily)
    for y, block in daily.groupby(daily.index.year):
        summarize(str(y),block)
    for lo, hi in ((2016, 2020), (2021, 2025), (2022, 2023), (2024, 2025)):
        if first <= lo and last >= hi:
            summarize(f"{lo}-{str(hi)[-2:]}", daily.loc[str(lo):str(hi)])
    if first < 2022 and last >= 2024:
        summarize("ex 2022-23", daily.loc[~daily.index.year.isin([2022, 2023])])
    if first <= 2023 <= last:
        d = daily.loc["2023"]
        for q, part in d.groupby(d.index.quarter):
            summarize(f"2023Q{q}",part)
        for m, part in d.groupby(d.index.month):
            summarize(f"2023-{m:02}",part)
        summarize("2023 ex Q2",d.loc[d.index.quarter != 2])
    return dict(metrics=pd.DataFrame(rows), choices=pd.concat(picks), diagnostic=pd.DataFrame(details),
                errors=daily.rename_axis("date").reset_index())
