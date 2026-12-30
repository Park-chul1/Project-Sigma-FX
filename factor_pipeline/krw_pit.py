"""Phase 8 event walk-forward. No API dependencies or future label access."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import re

import numpy as np
import pandas as pd

from factor_pipeline.krw_validation import paired, holm
from research.fx.astra_pit import ARMS, FACTORS, payload
from research.fx.text_benchmark import keyword_factors


def token_vectors(packets):
    """Unit-length term counts by source. No vocabulary threshold or sample IDF."""
    rows = []
    for packet in packets:
        row = Counter((field, word) for field in ("previous", "current", "cpi", "empsit")
                      for word in re.findall(r"[a-z]+|\d+(?:\.\d+)?", packet[field].lower()))
        rows.append(row)
    x = pd.DataFrame(rows, dtype=float).fillna(0).to_numpy()
    return x / np.maximum(1, np.linalg.norm(x, axis=1, keepdims=True))


def numeric(packets):
    keys = sorted(packets[0]["market"])
    if any(sorted(p["market"]) != keys for p in packets):
        raise ValueError("Inconsistent features")
    return np.asarray([[p["market"][k] for k in keys] for p in packets], dtype=float)


def adjust(z, y, now, text=None):
    """Fixed ridge on standardized columns plus optional linear text kernel."""
    good = np.isfinite(z)
    mean = np.where(good, z, 0).sum(0)/np.maximum(good.sum(0), 1)
    a = np.where(good, z-mean, 0)
    sd = a.std(0)
    sd[sd < 1e-8] = 1
    x = np.clip(a/sd, -5, 5)
    t = np.clip(np.where(np.isfinite(now), now-mean, 0)/sd, -5, 5)
    k, cross = x@x.T, t@x.T
    if text is not None:
        docs, new = text
        centered = docs-docs.mean(0)
        k += 25*centered@centered.T
        cross += 25*(new-docs.mean(0))@centered.T
    return cross@np.linalg.solve(k+75*np.eye(len(z)), y)


def encode(bp, rms):
    return np.column_stack([bp/rms, 0.5*np.sign(bp), np.minimum((bp/rms)**2, 12)-1])


def decode(delta, rms):
    return (float(delta[0]*rms), float(np.clip(.5+delta[1], .02, .98)),
            float(np.clip(1+delta[2], .25, 6)*rms**2))


def walk(records, outcomes, responses=None):
    packet = [payload(x, "archive_high") for x in records]
    market = numeric(packet)
    text = token_vectors(packet)
    keywords = np.asarray([keyword_factors(x["short"]) for x in records], dtype=float)
    extended = numeric([payload(x, "extended_high") for x in records])
    designs = {"market": market, "keywords": np.c_[market, keywords],
               "same_inputs": market, "extended_inputs": extended}
    with_docs = {"same_inputs", "extended_inputs"}
    days = [r["event"] for r in records]
    if sorted(set(days)) != days or set(days) != set(outcomes) or not np.isfinite(market).all():
        raise ValueError("Invalid event calendar or features")
    y = np.array([outcomes[d]["actual_bp"] for d in days])
    available = [datetime.fromisoformat(outcomes[d]["label_ready"]) for d in days]
    rms = np.array([p["market"]["ewma_rms_bp"] for p in packet])
    if not np.isfinite(y).all() or np.any(rms <= 0):
        raise ValueError("Invalid target or risk")
    encoded = encode(y, rms)
    f, val = {}, {}
    if responses is not None:
        for arm in ARMS:
            val[arm] = [responses[d][arm].get("values", {}) for d in days]
            keys = ("inflation", "labor") if arm.startswith("narrow") else FACTORS
            f[arm] = np.array([[row.get(k) for k in keys] for row in val[arm]], dtype=float)
    errors = np.full_like(encoded, np.nan)
    result = []
    for i, rec in enumerate(records):
        cutoff = datetime.fromisoformat(rec["cutoff"])
        if available[i] <= cutoff or not rec["event"] < outcomes[days[i]]["start"] < outcomes[days[i]]["end"]:
            raise ValueError("Outcome overlaps decision")
        past = np.array([j for j in range(i) if available[j] <= cutoff], dtype=int)
        if len(past) < 12:
            if days[i] >= "2019":
                raise ValueError("Insufficient training history")
            continue
        docs = (text[past], text[i])
        pred = {"reference": (0., .5, rms[i]**2)}
        for name, design in designs.items():
            delta = adjust(design[past], encoded[past], design[i],
                           docs if name in with_docs else None)
            pred[name] = decode(delta, rms[i])
            if name == "same_inputs":
                errors[i] = encoded[i]-delta
                base_delta = delta
        if days[i] < "2019":
            continue
        fallback = set()
        for arm, x in f.items():
            control = "extended_inputs" if arm == "extended_high" else "same_inputs"
            good = np.isfinite(x[i]).all()
            if not good:
                fallback.add(arm)
            z = np.c_[designs[control], x]
            pred[arm] = (decode(adjust(z[past], encoded[past], z[i], docs), rms[i])
                         if good else pred[control])
            if arm.startswith("narrow"):
                continue
            v = val[arm][i]
            pred[arm+"_direct"] = ((v["mean_bp"], v["p_up"], v["rms_bp"]**2)
                                   if good else pred["reference"])
            if arm.startswith("archive"):
                history = past[np.isfinite(errors[past]).all(axis=1)]
                pred[arm+"_residual"] = (decode(base_delta+adjust(x[history], errors[history], x[i]), rms[i])
                                        if good else pred[control])
            pred[arm+"_only"] = (decode(adjust(x[past], encoded[past], x[i]), rms[i])
                                 if good else pred["reference"])
        for name, (r, p, var) in pred.items():
            result.append(dict(event=days[i], model=name, n_train=len(past), actual_bp=y[i],
                               fallback=any(name.startswith(arm) for arm in fallback),
                               mean_bp=r, p_up=p, var_bp2=var, mse=(y[i]-r)**2, mae=abs(y[i]-r),
                               brier=(p-(y[i]>0))**2 if y[i]!=0 else np.nan,
                               qlike=np.log(var)+y[i]**2/var))
    return pd.DataFrame(result)


def evaluate(rows):
    scores, comparisons = [], []
    contrasts = [("same_inputs", "reference"), ("same_inputs", "market"),
                 ("extended_inputs", "same_inputs")]
    if "archive_high" in set(rows.model):
        contrasts += [("archive_high", "same_inputs"), ("archive_high", "archive_low"),
                      ("narrow_high", "narrow_low"), ("archive_high_direct", "archive_low_direct"),
                      ("archive_high_direct", "reference"), ("archive_high_residual", "same_inputs"),
                      ("extended_high", "extended_inputs"), ("archive_high", "narrow_high")]
    for period, group in (("2019-25", rows[rows.event < "2026"]), ("2026", rows[rows.event >= "2026"])):
        for model, a in group.groupby("model"):
            scores.append(dict(period=period, model=model, n=len(a), n_direction=a.brier.count(),
                               fallback=a.fallback.sum(), rmse=np.sqrt(a.mse.mean()), mae=a.mae.mean(),
                               brier=a.brier.mean(), qlike=a.qlike.mean()))
        if period == "2026":  # eight observations, report descriptively
            continue
        for loss in ("mse", "brier", "qlike"):
            tab = group.pivot(index="event", columns="model", values=loss)
            for candidate, control in contrasts:
                a = tab[[candidate, control]].dropna()
                x = paired(a[candidate]-a[control], block=4).iloc[0].to_dict()
                comparisons.append(dict(loss=loss, model=candidate, control=control, n=len(a), **x))
    tests = pd.DataFrame(comparisons)
    tests["holm"] = holm(tests.p)
    return pd.DataFrame(scores), tests


def calibration(rows, responses):
    """Descriptive direct-output checks. Report coverage, no imputed tail forecasts."""
    records = []
    for arm in ARMS:
        if arm.startswith("narrow"):
            continue
        a = rows[rows.model.eq(arm+"_direct") & ~rows.fallback].copy()
        a["p_tail"] = [responses[d][arm]["values"]["p_tail"] for d in a.event]
        for name, sub in (("2019-25", a[a.event < "2026"]), ("2026", a[a.event >= "2026"])):
            nz = sub[sub.actual_bp.ne(0)]
            tail = sub.actual_bp.abs().ge(100).astype(float)
            records.append(dict(period=name, model=arm, n_valid=len(sub),
                                mean_p_up=nz.p_up.mean(), frequency_up=nz.actual_bp.gt(0).mean(),
                                mean_p_tail=sub.p_tail.mean(), frequency_tail=tail.mean(),
                                tail_brier=((tail-sub.p_tail)**2).mean()))
    return pd.DataFrame(records)
