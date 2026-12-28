"""Rolling USD/KRW mean, sign and variance. No network, no look-ahead fit."""
from __future__ import annotations
import numpy as np
import pandas as pd

from .krw_forecast import h10_ready, linear
from research.fx.fomc import DATES

CLASSES = {"return": ["zero", "mean252", "ols252", "ridge252", "ridge756", "shrink", "ar5"],
           "direction": ["half", "frequency", "logit252", "logit756", "logit_cal"],
           "variance": ["ew20", "ew5", "ew60", "rolling", "garch", "fed", "har",
                        "har_us", "har_cal", "full", "blend"]}
FEATURES = ["trend5", "trend20", "us", "asia", "dvix", "yield3", "equity", "vix"]
SIGMA = ["rv5","rv20","rv60"]
CAL = ["meeting","friday","thursday"]
VIX = ["vix","dvix","eq_abs"]
SEED = 20261228


def panel(folder, newer, through="2025-12-31", lag=1):
    """Read historical vintages separately, retaining earlier rows on overlap."""
    def read(file, keys):
        parts = []
        for root in (folder,newer):
            x = pd.read_csv(root/file,na_values=["."],index_col="date",parse_dates=True)
            if not x.index.is_monotonic_increasing or not x.index.is_unique:
                raise ValueError("Need ordered unique source dates")
            parts.append(x.loc[:through,keys])
        last = parts[0].index.max()
        return pd.concat([parts[0],parts[1].loc[parts[1].index>last]])
    fx = read("h10.csv", ["DEXKOUS","DEXUSEU","DEXUSUK","DEXCAUS","DEXSZUS",
                         "DEXCHUS","DEXTAUS","DEXSIUS"])
    close = read("us.csv", ["DGS3","VIXCLS","NASDAQSOX"]).ffill().dropna()
    spot = fx.pop("DEXKOUS").dropna()
    fx[["DEXUSEU","DEXUSUK"]] = 1/fx[["DEXUSEU","DEXUSUK"]]
    weekly = fx.groupby(h10_ready(fx.index)).last().pct_change(fill_method=None)*1e4
    a = pd.DataFrame(index=spot.index)
    a["end"] = spot.index.to_series().shift(-1)
    a["actual"] = spot.pct_change(fill_method=None).shift(-1)*1e4
    a["available"] = h10_ready(a.end)
    a = a.iloc[:-1].copy()
    a["us"] = weekly.iloc[:,:4].mean(axis=1).reindex(a.index,method="ffill")
    a["asia"] = weekly.iloc[:,4:].mean(axis=1).reindex(a.index,method="ffill")
    if lag < 1:
        raise ValueError("Require a prior US close")
    z = np.log(close.VIXCLS)
    us = pd.DataFrame(dict(vix=z, dvix=z.diff(), yield3=close.DGS3.diff(),
                           equity=np.log(close.NASDAQSOX).diff(), asof=close.index))
    # Date strictly less than t. No same-day quote used for the forecast.
    asof = us.index.searchsorted(a.index,side="left")-lag
    a[us.columns] = us.iloc[asof.clip(min=0)].set_axis(a.index)
    a.loc[asof<0,"asof"] = pd.NaT
    a["eq_abs"] = a.equity.abs()
    ri = a.actual
    n = a.available.searchsorted(a.index,side="right")
    def published(s):
        out = s.to_numpy()[np.maximum(n-1,0)].copy()
        out[n<1] = np.nan
        return out
    a["last_label"] = a.available.iloc[np.maximum(n-1,0)].to_numpy()
    for k in (5,20,60):
        a[f"ew{k}"] = published(ri.pow(2).ewm(halflife=k,adjust=True).mean())
        a[f"rv{k}"] = published(np.log(ri.pow(2).rolling(k).mean().clip(lower=1)))
        a[f"trend{k}"] = published(ri.rolling(k).sum())
    a["rolling"] = published(ri.pow(2).rolling(252).mean())
    # Fixed GARCH recursion, anchored to the preceding 252 published returns.
    # Propagate towards the historical second moment over the publication gap.
    g = a["rolling"].to_numpy().copy()
    vals, y2 = ri.pow(2).rolling(252).mean().to_numpy(), ri.to_numpy()**2
    state = np.full(len(ri),np.nan)
    state[251] = vals[251]
    for j in range(252,len(ri)):
        state[j] = .02*vals[j-1] + .06*y2[j]+.92*state[j-1]
    a["garch"] = g + .98**(np.arange(len(ri))-n)*(published(pd.Series(state))-g)
    regular = pd.to_datetime([d for d in DATES if d not in ("2020-03-03","2020-03-15")])
    a["meeting"] = a.index.isin(regular).astype(int)
    a["friday"] = (a.index.weekday==4).astype(int)
    a["thursday"] = (a.index.weekday==3).astype(int)
    ratio = (ri**2/a.ew20).where(a.meeting.eq(1) & (n>=20))
    multiplier = published((20+ratio.fillna(0).cumsum())/(20+ratio.notna().cumsum()))
    a["fed"] = a.ew20 * np.where(a.meeting.eq(1),multiplier,1.)
    b = a.dropna().copy()
    if (not (b["asof"] < b.index).all() or not (b.available>b.end).all() or
            not (b.last_label<=b.index).all() or not b.available.is_monotonic_increasing
            or not (b.end>b.index).all() or not b.index.equals(a.loc[b.index[0]:].index)):
        raise ValueError("Check date integrity")
    return b


def glm(train,y,row,kind,penalty=75.):
    """Ridge logistic or gamma log-link QLIKE fit, free intercept."""
    if kind == "direction":
        keep = y != 0
        train, y = train[keep], (y[keep]>0).astype(float)
    elif kind == "variance":
        y = y**2
    else:
        raise ValueError("Unknown loss")
    mu, sd = train.mean(0), train.std(0)
    sd = np.where(sd>1e-9,sd,1)
    x = np.column_stack([np.ones(len(y)),np.clip((train-mu)/sd,-6,6)])
    current = np.r_[1,np.clip((row-mu)/sd,-6,6)]
    reg = np.full(x.shape[1],penalty)
    reg[0] = 0
    beta = np.zeros(len(reg))
    beta[0] = np.log(max(y.mean(),1.)) if kind=="variance" else 0.
    for _ in range(14):
        eta = x @ beta
        if kind == "variance":
            w = y*np.exp(np.clip(-eta,-30,30))
            diff = w-1
        else:
            p = 1/(1+np.exp(-np.clip(eta,-30,30)))
            w, diff = p*(1-p), y-p
        h = (x.T*w) @ x + np.diag(reg)
        step = np.linalg.solve(h, x.T @ diff - reg*beta)
        beta += step / max(1,np.max(abs(step)))
        if np.max(abs(step)) < 1e-8:
            break
    score = current @ beta
    if kind == "variance":
        return float(np.exp(np.clip(score,0,18)))
    return float(1/(1+np.exp(-np.clip(score,-30,30))))


def forecast(a, start="2019-01-01"):
    y = a.actual.to_numpy()
    n = a.available.searchsorted(a.index,side="right")
    if not a.available.is_monotonic_increasing or not (a.available>a.index).all():
        raise ValueError("Invalid label timing")
    designs = {"base":FEATURES,"logit_cal":FEATURES+CAL,
               "har":SIGMA, "har_us":SIGMA+VIX, "har_cal":SIGMA+CAL, "full":SIGMA+VIX+CAL}
    x = {k:a[v].to_numpy(float) for k,v in designs.items()}
    records = []
    for i in np.flatnonzero(a.index>=pd.Timestamp(start)):
        end = n[i]
        if end < 756:
            raise ValueError("Not enough published data")
        d = dict(zero=0., half=.5)
        for k in (252,756):
            tr = slice(end-k,end)
            z, ret, now = x["base"][tr],y[tr],x["base"][i]
            if k==252:
                d.update(mean252=ret.mean(),ols252=linear(z,ret,now,0.),
                         frequency=(1+(ret>0).sum())/(2+(ret!=0).sum()),
                         ar5=linear(z[:,:1],ret,now[:1],100.))
            d[f"ridge{k}"] = linear(z,ret,now,k)
            d[f"logit{k}"] = glm(z,ret,now,"direction")
        for name in ("logit_cal","har","har_us","har_cal","full"):
            kind = "direction" if name=="logit_cal" else "variance"
            d[name] = glm(x[name][tr],ret,x[name][i],kind)
        d["shrink"] = d["ridge756"]*.25
        d["blend"] = .5*(a.ew20.iloc[i]+d["full"])
        records.append(d)
    out = a.loc[start:].join(pd.DataFrame(records,index=a.loc[start:].index))
    out["last_fit"] = a.available.iloc[n[a.index>=pd.Timestamp(start)]-1].to_numpy()
    return out


def losses(a,kind,cols):
    y, pred = a.actual.to_numpy()[:,None], a[cols].to_numpy()
    if not np.isfinite(pred).all():
        raise ValueError("Missing forecast")
    if kind=="return":
        return (y-pred)**2
    if kind=="direction":
        return np.where(y==0,np.nan,((y>0)-pred)**2)
    if kind!="variance" or (pred<=0).any():
        raise ValueError("Invalid variance forecast")
    return np.log(pred)+y*y/pred


def annual(a):
    out = a.copy()
    log = []
    for year in sorted(set(a.index.year)):
        mask = a.index.year==year
        train = a.loc[a.available<pd.Timestamp(year,1,1)]
        for kind, cols in CLASSES.items():
            best = cols[0] if not len(train) else cols[np.nanargmin(np.nanmean(losses(train,kind,cols),0))]
            out.loc[mask,"selected_"+kind] = a.loc[mask,best]
            log.append(dict(year=year,task=kind,n=len(train),selected=best))
    return out,pd.DataFrame(log)


def holm(p):
    p = np.array(p)
    order = p.argsort()
    adjusted = np.empty_like(p,dtype=float)
    adjusted[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adjusted


def paired(diffs,block=20,reps=4999,seed=SEED):
    """Circular block intervals, centered two-sided tests on paired loss differences."""
    d = np.asarray(diffs,dtype=float)
    if d.ndim==1:
        d = d[:,None]
    if not np.isfinite(d).all() or len(d)<block:
        raise ValueError("Invalid paired observations")
    n = len(d)
    rng = np.random.default_rng(seed)
    # Partial sums for whole blocks plus a truncated final block.
    s = np.vstack([np.zeros((1,d.shape[1])),np.cumsum(np.vstack((d,d[:block])),axis=0)])
    r = rng.integers(0,n,size=(reps,n//block+1))
    draws = ((s[r[:,:-1]+block]-s[r[:,:-1]]).sum(axis=1)
             + s[r[:,-1]+n%block]-s[r[:,-1]])/n
    delta = d.mean(axis=0)
    p = (1+(abs(draws-delta)>=abs(delta)-1e-12).sum(axis=0))/(1+reps)
    return pd.DataFrame(dict(delta=delta,lo=np.quantile(draws,.025,axis=0),
                             hi=np.quantile(draws,.975,axis=0),p=p))


def score(a,block=20):
    tables = []
    for kind, candidates in CLASSES.items():
        cols = candidates+["selected_"+kind]
        keep = a.actual.ne(0) if kind=="direction" else np.ones(len(a),bool)
        sub = a.loc[keep]
        loss = losses(sub,kind,cols)
        table = paired(loss-loss[:,[0]],block)
        table["kind"],table["model"],table["n"] = kind,cols,len(loss)
        table["loss"] = loss.mean(axis=0)
        table["years_better"] = ((pd.DataFrame(loss-loss[:,[0]],index=sub.index)
                                  .groupby(sub.index.year).mean())<0).sum().to_numpy()
        table["reference"] = cols[0]
        pred = sub[cols].to_numpy()
        y = sub.actual.to_numpy()[:,None]
        if kind == "return":
            table["rmse"] = np.sqrt(table.loss)
            table["mae"] = np.abs(y-pred).mean(axis=0)
            table["oos_r2"] = 1-table.loss/table.loss.iloc[0]
        elif kind == "direction":
            table["hit"] = ((pred>=.5)==(y>0)).mean(axis=0)
            table.loc[table.model.eq("half"),"hit"] = np.nan
            table["logloss"] = -np.log(np.where(y>0,pred,1-pred)).mean(axis=0)
        else:
            table["rmse_abs"] = np.sqrt(np.mean((np.sqrt(pred)-np.abs(y))**2,axis=0))
            table["mse_sq"] = np.mean((y**2-pred)**2,axis=0)
        tables.append(table)
    res = pd.concat(tables,ignore_index=True)
    candidate = res.model.ne(res.reference)
    res.loc[candidate,"holm"] = holm(res.loc[candidate,"p"])
    return res
