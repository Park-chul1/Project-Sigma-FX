"""Synthetic fixtures. No price archives, model responses or network required."""

import numpy as np
import pandas as pd
import pytest

from research.fx import phase10_consensus as rates
from research.fx import phase10_ndf as ndf


def rate_calendar():
    return pd.DataFrame(
        {
            "meeting": "2021-06-10",
            "date": pd.date_range("2021-06-01", periods=10).strftime("%Y-%m-%d"),
            "effective_pct_or_assumed": [1.0] * 8 + [9.0, 9.0],
            "last_published_rate_date": "2021-06-08",
            "last_published_rate_pct": 1.0,
            "status": ["observed_or_carry"] * 8 + ["assumed_flat"] * 2,
        }
    )


def test_price_inversion_and_calendar_guards():
    # 10 days at 1%, 20 days at 1.30%, with unpublished days held flat.
    cal = rate_calendar()
    args = (98.8, "2021-06-10", "2021-06-09")
    assert rates.implied_move(*args, cal) == pytest.approx((1.3, 30.0))
    with pytest.raises(ValueError, match="calendar"):
        rates.implied_move(*args, cal.iloc[1:])
    with pytest.raises(ValueError, match="vintage"):
        rates.implied_move(*args, cal.assign(last_published_rate_date="2021-06-09"))
    with pytest.raises(ValueError, match="prior close"):
        rates.implied_move(98.8, "2021-06-30", "2021-06-29", cal)


def test_excludes_same_day_reports_and_outcomes():
    meetings = pd.DataFrame(
        [
            {
                "date": "2021-06-10",
                "asof": "2021-06-09",
                "quarter_sample": True,
                "individual_close": 98.8,
                "continuous_close": np.nan,
                "actual_move_bp": 42,
            }
        ]
    )
    macro = pd.DataFrame(
        {
            "series": ["CPI", "CPI", "NFP"],
            "score": [0.5, 3.0, -1.0],
            "date": ["2021-06-09", "2021-06-10", "2021-06-04"],
            "shock": [1, 2, 3],
        }
    )
    result = rates.prior_close(meetings, rate_calendar(), macro)
    assert result.survey.iloc[0] == pytest.approx(-0.25)
    assert not {"actual_move_bp", "shock"} & set(result)
    with pytest.raises(ValueError, match="disagree"):
        rates.prior_close(meetings.assign(continuous_close=98), rate_calendar(), macro)


def test_release_normalization_uses_previous_36_only():
    dates = pd.date_range("2010-01-01", periods=37, freq="MS").strftime("%Y-%m-%d")
    x = np.arange(37, dtype=float)
    raw = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": dates,
                    "indicator": ind,
                    "unit": unit,
                    "forecast": x * sign,
                    "actual": x * sign + x % 2,
                }
            )
            for ind, unit, sign in [
                ("CPIAUCNS", "%", 1),
                ("CPILFENS", "%", 1),
                ("PAYEMS", "K", 1),
                ("UNRATE", "%", -1),
            ]
        ]
    )
    ev = pd.DataFrame(
        {
            "series": ["CPI", "NFP"],
            "local_date": dates[-1],
            "utc": "2013-01-01T13:30:00Z",
        }
    )
    result = rates.macro_events(raw, ev)
    expected = (36 - x[:36].mean()) / x[:36].std(ddof=1)
    np.testing.assert_allclose(result.score, expected)
    raw.loc[raw.date.eq(dates[-1]) & raw.indicator.eq("UNRATE"), "actual"] += 10
    revised = rates.macro_events(raw, ev)
    np.testing.assert_allclose(revised.score, result.score)
    assert revised.set_index("series").at["NFP", "shock"] == pytest.approx(-1.5)


def small_panel():
    dates = pd.date_range("2018-01-10", periods=8, freq="90D")
    f = pd.DataFrame(
        {
            "event": dates.strftime("%Y-%m-%d"),
            "asof_date": (dates - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            "futures_bp": [3, 23, 30, -1, -22, 4, 18, 11],
            "survey": [1, 2, 3, -1, 1, 0, 3, 0],
        }
    )
    y = pd.DataFrame(
        {
            "event": f.event,
            "policy_bp": [0, 25, 25, 0, -25, 0, 25, 0],
            "fx_1d_known": (dates + pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
            "fx_1d_bp": [11, 29, 18, 20, -30, 21, 60, -21],
        }
    )
    return f, y


def test_fold_local_projection_and_outcome_isolation():
    f, y = small_panel()
    a = rates.walk_forward(f, y, warmup=4)
    assert a.survey_resid.iloc[:4].isna().all()
    x = np.column_stack([np.ones(len(f)), f.futures_bp, f.survey])
    for i in range(4, len(f)):
        # Reparameterizing unrestricted OLS cannot change its forecast.
        for col, model in [("policy_bp", "rate_plus_bp"), ("fx_1d_bp", "fx_plus_bp")]:
            expected = x[i] @ np.linalg.lstsq(x[:i], y[col][:i], rcond=None)[0]
            assert a.loc[i, model] == pytest.approx(expected)
        revised = y.copy()
        revised.loc[i:, ["fx_1d_bp", "policy_bp"]] += 3000
        future = f.copy()
        future.loc[i + 1 :, "survey"] += 17
        b = rates.walk_forward(future, revised, warmup=4)
        pd.testing.assert_frame_equal(a.iloc[: i + 1], b.iloc[: i + 1])
    y.loc[0, "fx_1d_known"] = f.asof_date[4]
    with pytest.raises(ValueError, match="unavailable"):
        rates.walk_forward(f, y, warmup=4)


def test_print_boundaries_and_expiry():
    t = pd.DataFrame(
        {
            "date": "2025-01-01",
            "series": "CPI",
            "expiry": "2025-02-01",
            "timeUTC": "2025-01-01T13:30:00Z",
            "secs": [-301, -1, 0, 14, 15, 299, 300],
            "median": [990, 1000, 1001, 1004, 1005, 1006, 1010],
        }
    )
    row = ndf.event_prices(t).iloc[0]
    assert (row.p0, row.p5, row.p10) == (1000, 1006, 1010)
    assert np.isnan(row.p15)
    assert row.first_15 == 15
    assert row.remaining_15 == pytest.approx((1006 / 1005 - 1) * 1e4)
    assert np.isnan(row.remaining_30)
    t.loc[1, "expiry"] = "2025-02-02"
    with pytest.raises(ValueError, match="expiry"):
        ndf.event_prices(t)


def test_clock_uses_prior_year_and_excludes_fomc():
    dates = ["2025-01-06", "2026-01-12", "2026-01-13"]
    rows = []
    for i, d in enumerate(dates):
        row = {"date": d, "series": "CPI" if i < 2 else "FOMC", "p-5": 100, "p0": 100}
        for k in range(5, 121, 5):
            row[f"p{k}"] = row[f"p{k - 5}"] * (1.01 if k == 5 else 1.001)
        rows.append(row)
    prices = pd.DataFrame(rows)
    prices.loc[1, "p120"] *= 1.02
    _, score = ndf.clock_test(prices)
    assert score.n.eq(24).all()
    assert score.set_index("model").loc["split", "mae_bp"] == pytest.approx(200.2 / 24)


def test_label_horizons_have_separate_publication_dates():
    dates = pd.date_range("2018-02-01", periods=64)
    spot = pd.DataFrame(
        {
            "obs": dates.strftime("%Y-%m-%d"),
            "KRW": 1000 + np.arange(64),
            "published_day": (dates + pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
        }
    )
    f = pd.DataFrame({"event": [spot.obs[0]], "futures_bp": [21]})
    m = pd.DataFrame({"date": f.event, "actual_move_bp": [25]})
    y = rates.outcomes(f, m, spot).iloc[0]
    assert y.surprise_bp == 4
    assert y.fx_1d_bp == pytest.approx(10)
    assert y.fx_1d_known == spot.published_day[1]
    assert y.fx_63d_known == spot.published_day[63]
    with pytest.raises(ValueError, match="publication"):
        rates.outcomes(f, m, spot.assign(published_day="1900-01-01"))
