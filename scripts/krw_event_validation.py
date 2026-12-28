"""Reproduce the event study from compact blind labels. No remote calls or raw quotes in Git."""
from __future__ import annotations
import argparse
import json
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factor_pipeline.krw_validation import paired, holm
from research.fx.text_benchmark import keyword_factors
from scripts.krw_text_eval import cases
from scripts.krw_openai_batch import risk, MODELS, MODELS_FX
from scripts.krw_text_score import predict


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(data,root,path):
    """Publish decisions only. Exclude API IDs, source excerpts, account info and prices."""
    first = {"astra":root/"astra_both", "sol":root,"terra":root/"reliability/terra/first"}
    doc = dict(rubric_sha256=digest(data/"rubric.txt"), pairs_sha256=digest(data/"pairs.jsonl"),models={})
    for model,folder in first.items():
        extra = root/"reliability"/model
        runs = {}
        for name in ("checks","study"):
            f = folder/("sol_"+name if model=="sol" else name)/"cache"
            runs[name] = [json.loads(p.read_text()) for p in sorted(f.glob("*.json"))]
        for name in ("second","third","recent"):
            runs[name] = json.loads((extra/(name+".json")).read_text())
        rows = []
        labels = {}
        for name, records in runs.items():
            labels[name] = {}
            for r in records:
                if r["model"]!=MODELS[model][0] or r["id"] in labels[name]:
                    raise ValueError("Wrong model or duplicate")
                labels[name][r["id"]] = r["labels"] if r["valid"] else "invalid"
                rows.append(r)
        usage = {k:sum(r["usage"][k] for r in rows) for k in ("input_tokens","output_tokens")}
        usage["cached"] = sum(r["usage"]["input_tokens_details"]["cached_tokens"] for r in rows)
        doc["models"][model] = dict(model=MODELS[model][0],usage=usage,
             uncached_usd=sum(r["uncached_micro_usd"] for r in rows)/1e6,labels=labels)
    with path.open("x") as f:
        json.dump(doc,f,indent=1,sort_keys=True)
        f.write("\n")


def measurements(data,path):
    doc = json.loads(path.read_text())
    if doc["rubric_sha256"]!=digest(data/"rubric.txt") or doc["pairs_sha256"]!=digest(data/"pairs.jsonl"):
        raise ValueError("Mismatch between the blind pairs and the supplied results")
    if set(doc["models"])!=set(MODELS_FX):
        raise ValueError("Missing model or unexpected comparator")
    reference = {s:cases(data,s) for s in ("checks","study","development","recent_text_only")}
    quality,library = [],{}
    for model,record in doc["models"].items():
        if record["model"]!=MODELS[model][0]:
            raise ValueError("Unexpected model version")
        lab = record["labels"]
        for split,rows in lab.items():
            k = {"second":"development","third":"development","recent":"recent_text_only"}.get(split,split)
            if rows.keys()!={r["id"] for r in reference[k][0]}:
                raise ValueError("Unexpected ID")
            for values in rows.values():
                if values!="invalid" and (len(values)!=2 or any(x not in (-1,0,1,None) for x in values)):
                    raise ValueError("Invalid label")
        if set(lab)!={"checks","study","second","third","recent"}:
            raise ValueError("Incomplete study")
        study = lab["study"]
        library[model] = {i:([None,None] if v=="invalid" else v) for i,v in study.items()}
        exact = sum(v==list(reference["checks"][1][i]) for i,v in lab["checks"].items())
        repeats = sum(study[i]!="invalid" and study[i]==lab["second"][i]==lab["third"][i]
                      for i in lab["second"])
        quality.append(dict(model=model,controls=exact,valid=sum(v!="invalid" for v in study.values()),
                 both=sum(None not in v for v in library[model].values()),repeat_exact=repeats,
                 recent_labor_same=sum(v!="invalid" and v[1]==0 for v in lab["recent"].values()),
                 cost=record["uncached_usd"],**record["usage"]))
    library["keywords"] = {p["id"]:keyword_factors(p) for p in reference["study"][0]}
    return library,pd.DataFrame(quality)


def placebo(events,daily,labels,reps=999,seed=20261228):
    """Block-permuted label pairs. Re-estimate the entire correction path on each draw.

    The permutation is a timing diagnostic, never a live predictor. Vectorized Ridge
    reproduces the full-sample implementation for draw zero before any inference.
    """
    rng = np.random.default_rng(seed)
    groups = [np.arange(i,min(i+4,len(events))) for i in range(0,len(events),4)]
    idx = np.stack([np.arange(len(events))]+[np.concatenate([groups[k] for k in
                       rng.permutation(len(groups))]) for _ in range(reps)])
    x = np.array([labels[i] for i in events.id],float)[idx]
    y = events.residual.to_numpy()
    rates = events.rate_bp.to_numpy()
    n = daily.available.searchsorted(events.index,side="right")
    past_ew = daily.actual.pow(2).ewm(halflife=20).mean().to_numpy()[np.maximum(0,n-1)]
    ratio = events.actual.to_numpy()**2 / past_ew
    changed = np.nansum(abs(x),axis=2)>0
    good = np.isfinite(x).all(axis=2)
    returns,variances = [],[]
    for t in np.flatnonzero(events.index.year>=2019):
        past = np.asarray(events.available<=events.index[t])
        train = np.concatenate([np.broadcast_to(rates[past][None,:,None],
            (len(idx),past.sum(),1)),x[:,past]],axis=2)
        current = np.column_stack([np.full(len(idx),rates[t]),x[:,t]])
        mu = np.nanmean(train,axis=1)
        z = np.nan_to_num(train-mu[:,None,:])
        sd = z.std(axis=1)
        sd[sd<1e-10]=1.
        z /= sd[:,None,:]
        yt = y[past]
        zt = z.transpose(0,2,1)
        beta = np.linalg.solve(zt@z+10*np.eye(3),(zt@(yt-yt.mean()))[:,:,None])[:,:,0]
        pred = events.base.iloc[t]+yt.mean()+np.sum((current-mu)/sd*beta,axis=1)
        valid = good[:,t] & (np.isfinite(train).sum(1).min(1)>=10)
        returns.append(np.where(valid,pred,events.decision.iloc[t]))
        # Identical shrinkage rule to risk(), with joint change as the treatment.
        mask = past & (n>=20) & ((rates!=0)==(rates[t]!=0))
        level = (20+ratio[mask].sum())/(20+mask.sum())
        match = good[:,mask] & (changed[:,mask]==changed[:,[t]])
        multiplier = (20*level+match@ratio[mask])/(20+match.sum(1))
        variances.append(past_ew[t]*np.where(good[:,t],multiplier,level))
    return np.vstack(returns),np.vstack(variances)


def run(data,path,out):
    library,quality = measurements(data,path)
    events=pd.read_csv(data/"events.csv",index_col="date",parse_dates=["date","available"])
    daily=pd.read_csv(data/"daily.csv",index_col="date",parse_dates=["date","available","end"])
    test=events.loc["2019":]
    out.mkdir(exist_ok=False,parents=True)
    quality.to_csv(out/"quality.csv",index=False)
    returns=test[["zero","base","calendar","decision"]].copy()
    variance=pd.DataFrame(index=test.index)
    nullrows=[]
    reliability={}
    for name,lab in library.items():
        means=predict(events,lab)
        var=risk(events,daily,lab)
        reliability[name]=means[["inflation","labor"]].to_numpy()
        for k in ["inflation_only","labor_only","combined"]:
            returns[name+"_"+k]=means[k]
        variance[["ewma","decision_var"]]=var[["ewma","decision_var"]]
        variance[name]=var.text_var
        shifts,scales=placebo(events,daily,lab)
        np.testing.assert_allclose(shifts[:,0],means.combined,atol=1e-8)
        np.testing.assert_allclose(scales[:,0],var.text_var)
        y=test.actual.to_numpy()[:,None]
        for task,values in [("return",((shifts-y)**2).mean(0)),
                            ("variance",(np.log(scales)+y*y/scales).mean(0))]:
            nullrows.append(dict(model=name,task=task,actual=values[0],
                         median=np.median(values[1:]),p=(values<=values[0]).mean()))
    null=pd.DataFrame(nullrows)
    null["holm"]=holm(null.p)
    null.to_csv(out/"placebo.csv",index=False)
    agreement=[]
    for i,x in enumerate(reliability):
        for j,y in enumerate(reliability):
            if i>=j:
                continue
            u,v=reliability[x],reliability[y]
            mask=np.isfinite(u+v).all(axis=1)
            agreement.append(dict(first=x,second=y,complete=mask.sum(),same=(
                (u[mask]==v[mask]).all(axis=1)).sum()))
    pd.DataFrame(agreement).to_csv(out/"agreement.csv",index=False)
    output=[]
    for task,pred,ref in [("return",returns,"decision"),("variance",variance,"decision_var")]:
        y=test.actual
        if task=="return":
            loss=pred.sub(y,axis=0)**2
        else:
            loss=np.log(pred)+pred.rdiv(y*y,axis=0)
        pred.to_csv(out/(task+"_predictions.csv"))
        (-loss.sub(loss[ref],axis=0)).cumsum().to_csv(out/(task+"_cumulative.csv"))
        samples={"all":test.index,"holds":test.index[test.rate_bp==0],
                 "regular":test.index[~test.urgent]}
        samples.update({str(year):a.index for year,a in test.groupby(test.index.year)})
        for group,days in samples.items():
            sub=loss.loc[days]
            delta=sub.sub(sub[ref],axis=0)
            table=paired(delta,block=4)
            table["sample"],table["task"],table["model"],table["n"]=group,task,pred.columns,len(days)
            table["loss"]=sub.mean().to_numpy()
            if task=="return":
                table["rmse"]=np.sqrt(table.loss)
                table["mae"]=pred.loc[days].sub(y.loc[days],axis=0).abs().mean().to_numpy()
                table["incremental_r2"]=1-table.loss/sub.decision.mean()
                table["vs_zero"]=1-table.loss/sub.zero.mean()
                active=y.loc[days].ne(0)
                table["hit"]=(pred.loc[days].mul(y.loc[days],axis=0).loc[active]>0).mean().to_numpy()
                table.loc[table.model.eq("zero"),"hit"]=np.nan
            output.append(table)
    table=pd.concat(output,ignore_index=True)
    use=(table["sample"]=="all") & ~table.model.isin(["decision","decision_var"])
    table.loc[use,"holm"]=holm(table.loc[use,"p"])
    table.to_csv(out/"events.csv",index=False)
    print(quality.to_string(index=False))
    print(null.round(5).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=Path("reports/krw/residual-study-v1"))
    cli.add_argument("--labels",type=Path,default=Path("docs/forecast/labels.json"))
    cli.add_argument("--export-from",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    if args.export_from:
        export(args.data,args.export_from,args.labels)
    run(args.data,args.labels,args.out)
