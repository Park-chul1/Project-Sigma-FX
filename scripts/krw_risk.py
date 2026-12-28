"""Split signed returns and variance forecasts, then attribute large squared errors offline."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factor_pipeline.krw_risk import (
    error_audit, event_flags, meeting_overlay, variance, variance_scores, interval, explain_mean)
from research.fx.us_releases import CPI, JOBS


def run(folder, out):
    hist = pd.read_csv(folder/"daily.csv", index_col="date",
                       parse_dates=["date", "end", "available", "release"])
    sample = hist.loc["2019":"2025"]
    if len(sample) != 1747 or sample.event.sum() != 57:
        raise ValueError("Expected the 2019–2025 event study")
    meetings = pd.DatetimeIndex(hist.release.dropna())
    a = event_flags(error_audit(sample), CPI, JOBS, meetings)
    v = variance(hist.loc[:"2025"])
    regular = hist.loc[hist.event & ~hist.urgent, "release"]
    v["meeting_ewma"] = meeting_overlay(hist, v, regular)
    risk = variance_scores(v)
    effects = explain_mean(hist, sample)
    models = pd.concat([sample[["zero","base"]],effects[["no_flow","no_flag","neither"]]],axis=1)
    errors = models.rsub(sample.actual, axis=0)
    controls = pd.DataFrame({"rmse":np.sqrt((errors**2).mean()), "mae":errors.abs().mean(),
                             "mse_vs_zero":(errors**2).mean()-(sample.actual**2).mean()})
    masks = {"all": np.ones(len(a), bool), "FOMC_in": a.inside_fomc, "FOMC_after": a.event,
             "other_Fed": ~(a.inside_fomc | a.event), "one_day": a.days == 1,
             "four_days": a.days == 4, "CPI_in": a.inside_cpi, "CPI_morning": a.morning_cpi,
             "jobs_in": a.inside_jobs, "jobs_morning": a.morning_jobs}
    top = a.error_sq.nlargest(10)
    rows = []
    for name, m in masks.items():
        b = a.loc[m]
        rows.append(dict(group=name, n=len(b), rmse=np.sqrt(b.error_sq.mean()),
                         mae=b.residual.abs().mean(), share=b.share_pct.sum(),
                         sign_n=b.correct_sign.count(), hit=b.correct_sign.mean(),
                         top10=b.index.isin(top.index).sum()))
    win = a.correct_sign.dropna()
    extra = win-(a.actual.loc[win.index]>0).astype(float)
    hit_ci = interval(extra)
    signed = pd.DataFrame(rows)
    # Descriptive check on fixed start weekdays, no feature selection on these flags.
    contrasts = []
    for label in ["inside_fomc", "morning_cpi", "inside_cpi", "morning_jobs", "inside_jobs"]:
        yes = a[label]
        for weekday in range(5):
            w = a.index.dayofweek == weekday
            if not (yes & w).any():
                continue
            b, c = a.loc[w & yes], a.loc[w & ~yes]
            contrasts.append(dict(tag=label, weekday=weekday, n=len(b), controls=len(c),
                                  event_mae=b.residual.abs().mean(), other_mae=c.residual.abs().mean()))
    out.mkdir(parents=True, exist_ok=False)
    audit = a[["end","actual","base","residual","error_sq","share_pct","excess_vs_zero","days",
               "correct_sign","inside_fomc","event","inside_cpi","morning_cpi",
               "inside_jobs","morning_jobs"]].copy()
    audit["share_of_zero_loss"] = a.actual**2 / (a.actual**2).sum()
    audit.rename(columns={"event":"after_fomc"}).sort_values("error_sq",ascending=False).to_csv(
        out/"errors_ranked.csv")
    audit.join(effects).sort_values("excess_vs_zero",ascending=False).to_csv(out/"excess_loss.csv")
    controls.to_csv(out/"flow_checks.csv", index_label="model")
    a[["end","actual","base","residual","correct_sign"]].to_csv(out/"returns.csv")
    signed.to_csv(out/"return_metrics.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out/"weekday_controls.csv", index=False)
    v.to_csv(out/"variance.csv")
    risk.to_csv(out/"variance_metrics.csv", index=False)
    pd.DataFrame([dict(nonzero=len(win), correct=int(win.sum()), up=int((a.actual>0).sum()),
                       hit=win.mean(), always_up=(a.actual>0).sum()/len(win),
                       gap=extra.mean(), low=hit_ci[0], high=hit_ci[1])]).to_csv(
        out/"direction_metrics.csv",index=False)
    print(signed.round(4).to_string(index=False))
    print(risk.round(6).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.out)
