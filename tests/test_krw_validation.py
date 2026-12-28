"""Chronology and statistical controls. All inputs are synthetic or aggregate tags."""
import numpy as np
import pandas as pd
import pytest

from factor_pipeline.krw_validation import (annual, forecast, panel, glm, CLASSES,
                                            holm, paired, losses)
from scripts.krw_openai_batch import risk
from scripts.krw_event_validation import placebo
from scripts.krw_text_score import predict
from scripts.krw_diagnostics import matched, bins


@pytest.fixture
def sources(tmp_path):
    rng=np.random.default_rng(532)
    index=pd.bdate_range("2014-01-01","2019-05-22",name="date")
    keys="DEXKOUS DEXUSEU DEXUSUK DEXCAUS DEXSZUS DEXCHUS DEXTAUS DEXSIUS".split()
    cols="DGS3 VIXCLS NASDAQSOX".split()
    for file,names in [("h10.csv",keys),("us.csv",cols)]:
        table=pd.DataFrame(np.exp(rng.normal(0,.003,(len(index),len(names))).cumsum(0)),
                           index=index,columns=names)
        table.to_csv(tmp_path/file)
    return tmp_path


def test_lookahead_and_meetings(sources):
    a=panel(sources,sources)
    t=pd.Timestamp("2019-04-05")
    assert a.at[t,"last_label"]<=t and a.at[t,"asof"]<t
    assert a.loc[a.meeting.eq(0),"fed"].equals(a.loc[a.meeting.eq(0),"ew20"])
    assert (a.loc[a.meeting.eq(1),"fed"]!=a.loc[a.meeting.eq(1),"ew20"]).any()
    before=forecast(a.loc[:t],str(t))
    for file in ("h10.csv","us.csv"):
        x=pd.read_csv(sources/file,index_col="date",parse_dates=True)
        x.loc[t:] *= 1.5
        x.to_csv(sources/file)
    after=forecast(panel(sources,sources).loc[:t],str(t))
    assert before.actual.iloc[0]!=after.actual.iloc[0] or not np.isclose(
        a.actual.loc[:t].iloc[-2],panel(sources,sources).actual.loc[:t].iloc[-2])
    for cols in CLASSES.values():
        np.testing.assert_allclose(before[cols],after[cols])
    with pytest.raises(ValueError):
        panel(sources,sources,lag=0)


def test_annual_selector_excludes_unreleased_observations():
    idx=pd.to_datetime(["2019-12-12","2019-12-30","2020-01-02"])
    x=pd.DataFrame(dict(actual=[1.,100.,1.],available=pd.to_datetime(
        ["2019-12-18","2020-01-08","2020-01-08"])),index=idx)
    for k,cols in CLASSES.items():
        for c in cols:
            x[c]=1. if k=="variance" else .5
    x["zero"]=0.
    x["mean252"]=[1.,-1000.,7.]
    f,log=annual(x)
    assert log.n.max()==1
    assert f["selected_return"].tolist()==[0.,0.,7.]


def test_probabilities_and_variance_domains():
    rng=np.random.default_rng(43)
    x=rng.normal(size=(200,3))
    y=x[:,0]*3
    assert glm(x,y,np.array([2,0,0]),"direction")>.5
    assert glm(x,y,np.zeros(3),"variance")>0
    sample=pd.DataFrame(dict(actual=[0.,2.,-3.],p=[.4,.5,.7]))
    np.testing.assert_allclose(losses(sample,"direction",["p"]).ravel(),
                               [np.nan,.25,.49],equal_nan=True)
    sample.p=0
    with pytest.raises(ValueError):
        losses(sample,"variance",["p"])


def test_multiple_testing_and_paired_loss():
    np.testing.assert_allclose(holm([.3,.01,.02]),[.3,.03,.04])
    assert paired(np.zeros(80),20).p.iloc[0]==1
    diff=np.arange(65)-20
    a=paired(diff,8)
    b=paired(-diff,8)
    np.testing.assert_allclose([a.delta.iloc[0],a.lo.iloc[0]],[-b.delta.iloc[0],-b.hi.iloc[0]])


def test_shuffled_path_includes_unshuffled_correct_fit():
    rng=np.random.default_rng(6433)
    idx=pd.bdate_range("2015-01-01","2020-01-31")
    daily=pd.DataFrame(dict(actual=rng.normal(size=len(idx))*42,
                  end=idx+pd.Timedelta(days=1),available=idx+pd.Timedelta(days=8)),index=idx)
    e=daily.iloc[2::29].copy()
    e["rate_bp"]=rng.choice([-25.,0.,25.],len(e))
    e["id"]=[str(i) for i in range(len(e))]
    e["base"]=rng.normal(size=len(e))
    e["decision"]=e.base+1
    e["residual"]=e.actual-e.base
    lab={i:rng.choice([-1,0,1],2).tolist() for i in e.id}
    lab[e.id.iloc[-1]]=[None,1]
    r,v=placebo(e,daily,lab,reps=7)
    direct=risk(e,daily,lab)
    np.testing.assert_allclose(predict(e,lab).combined,r[:,0])
    np.testing.assert_allclose(direct.text_var,v[:,0])
    assert direct.iloc[-1].decision_var==direct.iloc[-1].text_var
    affected=daily.available>direct.index[2]
    daily.loc[affected,"actual"]*=25
    e.actual=daily.actual.reindex(e.index)
    np.testing.assert_allclose(risk(e,daily,lab).text_var.iloc[:3],direct.text_var.iloc[:3])


def test_ranks_are_trailing_and_match_is_within_month():
    a=pd.DataFrame(index=pd.bdate_range("2020-01-01","2021-12-31"))
    a["var"]=np.arange(len(a))
    a["meeting"]=((a.index.weekday==2)&(a.index.day<=7)).astype(int)
    a["actual"]=1.+10*a.meeting
    high,low=bins(a,"var")
    assert not high.iloc[:252].any() and high.iloc[252:].all() and not low.any()
    assert matched(a)[0]["delta"]==10.
