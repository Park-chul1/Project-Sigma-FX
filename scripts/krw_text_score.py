"""Use cached study responses or an offline keyword control for event correction."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factor_pipeline.krw_forecast import linear
from factor_pipeline.krw import paired_interval
from research.fx.text_benchmark import AXES, keyword_factors, parse
from scripts.krw_text_eval import cases


def cached_labels(pairs, cache, model):
    by_id = {p["id"]: p for p in pairs}
    labels = {}
    for path in cache.glob("*.json"):
        v = json.loads(path.read_text(encoding="utf8"))
        key = v["id"]
        if v["model"] != model or v["trial"] != 0 or key not in by_id:
            continue
        if key in labels:
            raise ValueError("Duplicate first draw")
        if v.get("valid") is False:
            labels[key] = (None, None)
            continue
        try:
            labels[key] = parse(v["output"], by_id[key])
        except ValueError:
            labels[key] = (None, None)
    if labels.keys() != by_id.keys():
        raise ValueError("Require a complete study pass, including invalid outputs")
    return labels


def predict(events, labels):
    """No majority voting or model choice on FX errors. Trial zero only."""
    a = events.copy()
    a[list(AXES)] = np.array([labels[i] for i in a.id], dtype=float)
    if not a.index.is_monotonic_increasing or not (a.available > a.index).all():
        raise ValueError("Check event timing")
    out = a.loc["2019":].copy()
    # Eventwise fallback to decision-only forecast when evidence is missing.
    for name, cols in (("inflation_only", ["inflation"]), ("labor_only", ["labor"]),
                       ("combined", list(AXES))):
        out[name] = out.decision
        keys = ["rate_bp"] + cols
        for t in out.index:
            past = a.loc[a.available <= t]
            today = a.loc[t, keys].to_numpy(float)
            if past[cols].notna().sum().min() >= 10 and np.isfinite(today).all():
                # Retain exactly the M3 calendar. An absent historical text signal
                # has zero exposure after train-only centering, not a neutral label.
                train = past[keys].fillna(past[keys].mean())
                pred = linear(train.to_numpy(float), past.residual.to_numpy(), today, 10.)
                out.at[t, name] = out.at[t, "base"] + pred
    return out


def compare(x):
    rows = []
    for sample, a in (("events", x), ("holds", x.loc[x.rate_bp.eq(0)]),
                      ("regular", x.loc[~x.urgent])):
        for model in ("inflation_only", "labor_only", "combined"):
            err = (a.actual - a[model]).to_numpy()
            ref = (a.actual - a.decision).to_numpy()
            lo, hi = paired_interval(ref, err, block=4)
            rows.append(dict(sample=sample, model=model, n=len(a),
                             complete_pairs=int(a[list(AXES)].notna().all(axis=1).sum()),
                             rmse=np.sqrt(np.mean(err**2)), mae=np.abs(err).mean(),
                             vs_decision=1-err@err/(ref@ref),
                             vs_zero=1-err@err/(a.actual @ a.actual),
                             delta_rmse_lo=lo, delta_rmse_hi=hi))
    return pd.DataFrame(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--model", default="keyword")
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    pairs, _ = cases(args.data, "study")
    if args.model == "keyword":
        labels = {x["id"]: keyword_factors(x) for x in pairs}
    elif args.cache:
        labels = cached_labels(pairs, args.cache, args.model)
    else:
        cli.error("--cache is required for model responses")
    events = pd.read_csv(args.data/"events.csv", index_col="date", parse_dates=["date","available"])
    out = predict(events, labels)
    report = compare(out)
    args.out.mkdir(parents=True, exist_ok=False)
    out.to_csv(args.out/"forecast.csv")
    report.to_csv(args.out/"metrics.csv", index=False)
    print(report.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
