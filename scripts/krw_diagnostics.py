"""Post-hoc risk diagnostics. These diagnostics do not feed any forecast."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factor_pipeline.krw_validation import paired, holm, SEED


def matched(a):
    # Match to the same weekday and month, never compare Thursday with Wednesday.
    groups = []
    for t in a.index[a.meeting.eq(1)]:
        controls = a.index[(a.index.to_period("M")==t.to_period("M")) &
                           (a.index.weekday==t.weekday()) & a.meeting.eq(0)]
        if len(controls)<2:
            continue
        groups.append(a.loc[[t,*controls],"actual"].to_numpy())
    rng=np.random.default_rng(SEED)
    output=[]
    for name,f in (("absolute",np.abs),("signed",np.asarray)):
        values = [f(g) for g in groups]
        observed = np.array([z[0]-z[1:].mean() for z in values])
        null = np.zeros(19999)
        for z in values:
            # Under the placebo, any date of the same weekday within the month
            # could be the announcement. Preserve within-month magnitudes.
            sample = rng.choice(z,len(null))
            null += sample-(z.sum()-sample)/(len(z)-1)
        p=(1+(abs(null)>=abs(observed.sum())-1e-9).sum())/(len(null)+1)
        boot=paired(observed,block=min(4,len(groups)//2),reps=9999).iloc[0]
        output.append(dict(test="matched_"+name,n=len(groups),high=np.mean([x[0] for x in values]),
            low=np.mean([x[1:].mean() for x in values]),delta=observed.mean(),lo=boot.lo,
            hi=boot.hi,p=p,omit_largest=np.delete(observed,np.argmax(abs(observed))).mean()))
    return output


def bins(a,model):
    """Contemporaneous risk rank from 252 preceding predictions. Never rank on outcomes."""
    hi=a[model].gt(a[model].rolling(252).quantile(.75).shift())
    lo=a[model].lt(a[model].rolling(252).quantile(.25).shift())
    return hi,lo


def sort_test(a,hi,lo,model,block=20):
    y=a.actual.abs().to_numpy()
    i,j=hi.to_numpy(),lo.to_numpy()
    n=len(a)
    if min(i.sum(),j.sum())<20:
        return dict(test="sorted_"+model,n=len(a),n_high=i.sum(),n_low=j.sum(),
                    status="insufficient tail observations",p=np.nan)
    delta=y[i].mean()-y[j].mean()
    rng=np.random.default_rng(SEED)
    draws=[]
    for _ in range(100):
        r=rng.integers(n,size=(100,(n+block-1)//block))
        ix=(r[:,:,None]+np.arange(block)).reshape(100,-1)[:,:n]%n
        h,l=i[ix],j[ix]
        obs=y[ix]
        valid=h.any(1)&l.any(1)
        d=(obs*h).sum(1)/np.maximum(1,h.sum(1))-(obs*l).sum(1)/np.maximum(1,l.sum(1))
        draws.extend(d[valid])
    lower,upper=np.quantile(draws,[.025,.975])
    return dict(test="sorted_"+model,n=len(a),n_high=i.sum(),n_low=j.sum(),
        high=y[i].mean(),low=y[j].mean(),delta=delta,lo=lower,hi=upper,
        p=(1+(abs(np.asarray(draws)-delta)>=abs(delta)).sum())/(1+len(draws)),
        valid_draws=len(draws),tail_high=(y[i]>=100).mean(),tail_low=(y[j]>=100).mean())


def run(root):
    results=[]
    both=pd.concat([pd.read_csv(root/(p+"_forecasts.csv"),index_col="date",parse_dates=True)
                    for p in ("history","check")])
    for tag,part in (("history",both.loc[:"2025"]),("check",both.loc["2026":])):
        rows=matched(part)
        for m in ("ew20","blend"):
            hi,lo=bins(both,m)
            sample=part.loc[part.index.isin(both.index[252:])]
            rows.append(sort_test(sample,hi.loc[sample.index],lo.loc[sample.index],m))
        for row in rows:
            row["sample"]=tag
        results.extend(rows)
    table=pd.DataFrame(results)
    table["holm_8"]=holm(table.p.fillna(1.))
    table.to_csv(root/"diagnostics.csv",index=False)
    print(table.round(4).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",required=True,type=Path)
    run(cli.parse_args().root)
