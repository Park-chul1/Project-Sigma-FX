"""Independent no-Korean-input branch. Run after freezing the candidate list."""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factor_pipeline.krw_validation import CLASSES, panel, annual, forecast, score, losses


def diagnostic(a):
    output = []
    for kind, candidates in CLASSES.items():
        models = candidates+["selected_"+kind]
        block = a.loc[a.actual.ne(0)] if kind=="direction" else a
        loss = losses(block,kind,models)
        days = abs(block.actual)
        for group, mask in [("all",np.ones(len(block),bool)),
                            ("omit10",~block.index.isin(days.nlargest(10).index)),
                            ("no2020",block.index.year!=2020),
                            ("meeting",block.meeting.eq(1)),("other",block.meeting.eq(0)),
                            ("wed_nonmeeting",(block.index.weekday==2)&block.meeting.eq(0)),
                            ("no_friday",block.friday.eq(0))]:
            sample = loss[mask]
            if len(sample)==0:
                continue
            for i, model in enumerate(models):
                output.append(dict(task=kind,model=model,group=group,n=len(sample),
                                   loss=sample[:,i].mean(),delta=(sample[:,i]-sample[:,0]).mean()))
    return pd.DataFrame(output)


def trading(a):
    estimates = []
    y = a.actual.to_numpy()
    for key in CLASSES["return"][1:]+["selected_return","logit252","logit756","logit_cal"]:
        signal = a[key].to_numpy()-(.5 if key.startswith("logit") else 0.)
        for limit in ([0.,.05] if key.startswith("logit") else [0.,5.]):
            pos = np.sign(signal)*(abs(signal)>limit)
            changes = np.abs(np.diff(np.r_[0.,pos,0.]))
            pnl = pos*y
            for cost in (0.,1.,3.,5.):
                net = pnl - cost*changes[:-1]
                net[-1] -= cost*changes[-1]
                estimates.append(dict(model=key,threshold=limit,cost_bp=cost,
                                      exposure=np.mean(abs(pos)),turnover=changes.sum(),
                                      avg_bp=net.mean(),annual_sharpe=net.mean()/net.std()*np.sqrt(252)
                                      if net.std()>0 else None))
    return pd.DataFrame(estimates)


def evaluate(a,out,tag):
    a.to_csv(out/(tag+"_forecasts.csv"))
    for block in [10,20,40]:
        results = score(a,block)
        results.to_csv(out/f"{tag}_{block}.csv",index=False)
    diagnostic(a).to_csv(out/(tag+"_stress.csv"),index=False)
    trading(a).to_csv(out/(tag+"_costs.csv"),index=False)
    by_year=[]
    for y,sub in a.groupby(a.index.year):
        piece = score(sub,20)
        piece["year"] = y
        by_year.append(piece)
    pd.concat(by_year).to_csv(out/(tag+"_annual.csv"),index=False)
    c = pd.DataFrame(index=a.index)
    for kind, group in CLASSES.items():
        models = group+["selected_"+kind]
        ls = losses(a,kind,models)
        c[models] = np.nancumsum(ls[:,[0]]-ls,axis=0)
    c.to_csv(out/(tag+"_cumulative.csv"))
    # Matched-weekday diagnostic, not an additional candidate.
    wed = a[a.index.weekday==2]
    summary = []
    for k,part in [("meeting",a.loc[a.meeting.eq(1)]),("other",a.loc[a.meeting.eq(0)]),
                   ("wed_meet",wed.loc[wed.meeting.eq(1)]),("wed_other",wed.loc[wed.meeting.eq(0)])]:
        summary.append(dict(group=k,n=len(part),abs_bp=part.actual.abs().mean(),
                            rms_bp=np.sqrt(part.actual.pow(2).mean()),
                            up_rate=part.actual.loc[part.actual.ne(0)].gt(0).mean()))
    pd.DataFrame(summary).to_csv(out/(tag+"_calendar.csv"),index=False)


def run(old,new,out,base):
    out.mkdir(parents=True,exist_ok=False)
    dev = panel(old,new)
    forecasts, selectors = annual(forecast(dev))
    ref = pd.read_csv(base/"evaluation.csv",index_col="date",parse_dates=True)
    assert forecasts.index.equals(ref.index)
    np.testing.assert_allclose(forecasts.actual,ref.actual,atol=1e-8)
    assert forecasts.loc[forecasts.meeting.eq(0),"fed"].equals(
        forecasts.loc[forecasts.meeting.eq(0),"ew20"])
    evaluate(forecasts,out,"history")
    lagged,_ = annual(forecast(panel(old,new,lag=2)))
    score(lagged).to_csv(out/"lag2.csv",index=False)
    # Run precisely the same rules without entering 2026 in model selection.
    all_data = panel(old,new,through="2026-12-04")
    full,selected = annual(forecast(all_data))
    pd.testing.assert_frame_equal(forecasts,full.loc[forecasts.index],check_exact=False,rtol=1e-10)
    pd.testing.assert_frame_equal(selectors,selected.iloc[:len(selectors)])
    future = full.loc["2026":]
    if not len(future) or future.end.max()>pd.Timestamp("2026-12-04"):
        raise ValueError("Check holdout data")
    evaluate(future,out,"check")
    selected.to_csv(out/"selected.csv",index=False)
    for tag in ("history","check"):
        main = pd.read_csv(out/(tag+"_20.csv"))
        print(tag,main.n.max())
        print(main[["model","loss","delta","holm","years_better"]].round(5).to_string(index=False))
    info = {name+"/"+source:hashlib.sha256((d/source).read_bytes()).hexdigest()
            for name,d in [("history",old),("new",new)] for source in ("h10.csv","us.csv")}
    info["protocol"] = hashlib.sha256(Path("docs/forecast/protocol.md").read_bytes()).hexdigest()
    (out/"inputs.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--old",type=Path,default=Path("data/fx/decade-2014-25/raw"))
    cli.add_argument("--new",type=Path,default=Path("data/fx/raw/20261212"))
    cli.add_argument("--base",type=Path,default=Path("reports/krw/residual-study-v1"))
    cli.add_argument("--out",type=Path,required=True)
    run(**vars(cli.parse_args()))
