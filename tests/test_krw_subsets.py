"""Synthetic checks for sample alignment, fit timing, model choice and attribution."""
import numpy as np
import pandas as pd
import pytest

from factor_pipeline.krw import models
from factor_pipeline.krw_subsets import (
    CANDIDATES, SUBSETS, contributions, label, match, prepare, rolling_errors, study,
)


def example():
    rng = np.random.default_rng(444)
    idx = pd.bdate_range("2020-03-01", periods=170, name="date")
    cols = "EUR GBP CAD CHF CNY TWD SGD risk rate_gap chips flow seoul_flow".split()
    panel = pd.DataFrame(rng.normal(size=(len(idx), len(cols))), index=idx, columns=cols)
    panel["us_rate"] = panel.rate_gap
    ex = pd.DataFrame(index=idx)
    ex["usd_cnh"] = 7 + rng.normal(0, .02, len(idx))
    ex["dgs2"] = rng.normal(3, .1, len(idx))
    ex["brent"] = rng.uniform(60, 75, len(idx))
    ex.loc[idx[[0, 80, 120]], "fed_mid"] = [2., 2.5, 3.]
    ex.loc[idx[0], "bok_base"] = 1.
    panel["KRW"] = ex.usd_cnh.pct_change(fill_method=None).fillna(0) * 5000 + panel.EUR
    panel["spot"] = 1300 * (1 + panel.KRW / 10000).cumprod()
    panel["prior"] = panel.spot.shift().fillna(1300)
    return panel, ex


def test_missing_market_endpoints_and_both_clocks():
    p, x = example()
    x.loc[x.index[58], "brent"] = np.nan
    d = prepare(p, x)
    assert d.brent.iloc[58:60].isna().all()
    assert d.carry.iloc[80] == 1 and d.carry.iloc[81] == 1.5
    assert d.mom20.iloc[60] == pytest.approx((d.spot.iloc[59] / d.spot.iloc[39] - 1) * 100)
    same = match(prepare(p, x, "matched-same"))
    prior = match(prepare(p, x, "matched-prior"))
    assert same.index.equals(prior.index)
    assert same.index.intersection(p.index[58:61]).empty
    assert prior.loc[p.index[61], "cnh"] == d.cnh.iloc[60]
    assert prior.mom20.equals(same.mom20)
    with pytest.raises(ValueError, match="External dates"):
        prepare(p, pd.concat([x, x.tail(1)]))


def test_constant_carry_uses_intercept_and_switches_on_past_information_only():
    p, x = example()
    frame = match(prepare(p, x))
    errors, flat = rolling_errors(frame, 30, ((), ("carry",)))
    assert flat.loc[p.index[81]] and not flat.loc[p.index[82]]
    assert flat.any() and (~flat).any()
    np.testing.assert_allclose(errors.base[flat], errors.carry[flat], atol=1e-10)
    # Independent raw-coordinate least squares includes an intercept.
    for t in (81, 82, 103, 114, 122, 169):
        date = p.index[t]
        cols = models(frame)["six_seoul"] + ([] if flat.loc[date] else ["carry"])
        past = frame.loc[frame.index < date].tail(30)
        matrix = np.column_stack((np.ones(30), past[cols]))
        beta = np.linalg.lstsq(matrix, past.KRW, rcond=None)[0]
        fitted = np.r_[1., frame.loc[date, cols].to_numpy()] @ beta
        assert errors.loc[date, "carry"] == pytest.approx(frame.KRW.loc[date] - fitted)


def test_holdout_cannot_affect_selection_and_all_scores_match():
    p, x = example()
    d = prepare(p, x)
    args = (p.index[55], p.index[125], p.index[-1], 30)
    table, annual, effects, daily, info = study(d, *args)
    assert len(table) == len(SUBSETS) == 32 and table.index.is_unique
    assert table.selected.sum() == 1 and "cnh" in info["selected"]
    assert table.selection_n.eq(70).all() and table.test_n.eq(45).all()
    assert len(annual) == 32 and (daily.train_end < daily.index).all()
    for period in ("selection", "test"):
        assert effects.loc[period].shapley_pp.sum() == pytest.approx(
            table.loc[label(CANDIDATES), period + "_delta_r2_pp"])
    p.loc[args[1]:, "KRW"] *= -3
    p["spot"] = 1300 * (1 + p.KRW / 10000).cumprod()
    p["prior"] = p.spot.shift().fillna(1300)
    other, _, _, changed, result = study(prepare(p, x), *args)
    pd.testing.assert_frame_equal(table.filter(like="selection_"), other.filter(like="selection_"))
    assert info["selected"] == result["selected"]
    assert not np.allclose(table.test_r2, other.test_r2)
    for z in (daily, changed):
        z["fit"] = z.KRW - z.selected_error_bp
    assert daily.loc[args[1], "fit"] == pytest.approx(changed.loc[args[1], "fit"])
    with pytest.raises(ValueError, match="training window"):
        study(d, p.index[35], *args[1:])


def test_shapley_splits_interaction_equally():
    value = pd.Series({label(s): .4 + .01 * ("cnh" in s)
                       + .06 * ({"cnh", "us2"} <= set(s)) for s in SUBSETS})
    eff = contributions(value)
    np.testing.assert_allclose(eff.shapley_pp, [4, 3, 0, 0, 0], atol=1e-10)
    assert eff.loc["cnh", "add_one_pp"] == pytest.approx(1)
    assert eff.loc["cnh", "drop_one_pp"] == pytest.approx(7)
