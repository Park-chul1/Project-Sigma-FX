"""Offline audit of event timestamps, next-noon variance and error attribution."""
import numpy as np
import pandas as pd
import pytest

from factor_pipeline.krw_forecast import FEATURES, h10_ready, roll
from factor_pipeline.krw_risk import (
    error_audit, event_flags, explain_mean, meeting_overlay, variance, variance_scores)
from research.fx.us_releases import CPI, JOBS


def sample():
    rng = np.random.default_rng(57)
    t = pd.bdate_range("2016-01-01", "2019-04-05", name="date")
    a = pd.DataFrame(rng.normal(size=(len(t), len(FEATURES))), columns=FEATURES, index=t)
    a["end"] = t + pd.offsets.BDay()
    a["available"] = h10_ready(a.end)
    a["actual"] = rng.normal(size=len(t))*40
    a["fx_available"] = t-pd.Timedelta(days=6)
    return a


def test_next_noon_event_clock():
    idx = pd.to_datetime(["2020-03-02","2020-03-03","2020-03-13","2022-11-09",
                          "2022-11-10","2023-03-22","2023-03-23"])
    a = pd.DataFrame({"end": pd.to_datetime(["2020-03-03","2020-03-04","2020-03-16",
        "2022-11-10","2022-11-14","2023-03-23","2023-03-24"])}, index=idx)
    x = event_flags(a,CPI,JOBS,pd.to_datetime(["2020-03-03","2020-03-15","2023-03-22"]))
    assert np.flatnonzero(x.inside_fomc).tolist() == [0,2,5]
    assert np.flatnonzero(x.inside_cpi).tolist() == [3]
    assert np.flatnonzero(x.morning_cpi).tolist() == [4]
    assert len(set(CPI)) == len(set(JOBS)) == 83


def test_variance_uses_published_history_even_after_return_is_known_to_researcher():
    a = sample()
    x = variance(a)
    t = x.index[25]
    old = a.loc[a.available<=t].actual**2
    assert x.at[t,"rolling_var"] == pytest.approx(old.tail(252).mean())
    w = .5**(np.arange(len(old)-1,-1,-1)/20)
    assert x.at[t,"ewma"] == pytest.approx(np.average(old,weights=w))
    dates = a.index[::5].union([t])
    v = meeting_overlay(a,x,dates)
    assert v.loc[~x.index.isin(dates)].equals(x.loc[~x.index.isin(dates),"ewma"])
    a.loc[a.available>t, "actual"] += 3333.
    y = variance(a)
    u = meeting_overlay(a,y,dates)
    pd.testing.assert_series_equal(v.loc[:t],u.loc[:t])
    with pytest.raises(ValueError):
        meeting_overlay(a, y, pd.to_datetime(["2020-03-03"]))


def test_variance_does_not_depend_on_direction_or_base_model():
    a = sample()
    x = variance(a)
    a["base"] = 999
    a.actual *= -1
    pd.testing.assert_frame_equal(x,variance(a))
    x["meeting_ewma"] = x.ewma
    m = variance_scores(x)
    assert abs(m.iloc[0].delta)<1e-12
    assert m.iloc[-1].vs_ewma == pytest.approx(0)


def test_forecast_decomposition_and_two_loss_rankings():
    a = sample()
    model = roll(a)
    check = model.tail(26)
    z = explain_mean(a,check)
    assert np.allclose(z[["intercept"]+FEATURES].sum(axis=1),check.base)
    out = error_audit(check)
    assert out.share_pct.sum() == pytest.approx(100)
    assert np.allclose(out.excess_vs_zero, out.base**2 - 2*out.actual*out.base)
    out.loc[out.index[0], "actual"] = 0
    out["residual"] = out.actual-out.base
    assert np.isnan(error_audit(out).correct_sign.iloc[0])
