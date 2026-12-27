"""Filter timing, state continuity, grid selection and the historical FX clock."""
import numpy as np
import pandas as pd
import pytest

from factor_pipeline.krw_kalman import CORE, choose, design, paths
from factor_pipeline.krw_subsets import cnh_changes
from scripts.krw_robust import kalman_batch


def sample():
    rng = np.random.default_rng(1935)
    idx = pd.bdate_range("2020-01-01", periods=110, name="date")
    return pd.DataFrame(rng.normal(size=(len(idx), 7)), index=idx, columns=[*CORE, "KRW"])


@pytest.mark.parametrize("restart", [False, True])
def test_predictions_use_prior_betas_and_match_legacy_recursion(restart):
    a = sample()
    q = (0., .00001, .0001, .001)
    w = 35
    result = paths(a, window=w, ratios=q, restart=restart)
    x = a[list(CORE)].to_numpy()
    for i in (w, w+1, 50, 80, 96):
        start = i-w if restart else 0
        z = design(x[start:i+1], w)
        b = kalman_batch(z[:-1], a.KRW.iloc[start:i].to_numpy(), q)
        np.testing.assert_allclose(result.loc[a.index[i]], a.KRW.iloc[i] - b @ z[-1], atol=1e-8)
    changed = a.copy()
    changed.loc[a.index[61]:, "KRW"] += 123
    changed.loc[a.index[62]:, "asia"] *= -200
    other = paths(changed, window=w, ratios=q, restart=restart)
    pd.testing.assert_frame_equal(result.loc[:a.index[60]], other.loc[:a.index[60]])
    np.testing.assert_allclose(other.loc[a.index[61]] - result.loc[a.index[61]], 123)


def test_zero_process_noise_matches_expanding_least_squares_with_initial_prior():
    a = sample()
    z = design(a[list(CORE)], 40)
    res = paths(a, window=40, ratios=(0.,))
    for i in [40, 60, 100]:
        # P0 = 1e5 I and b0 = 0 give the same fit as these extra regularization rows.
        design_aug = np.vstack([z[:i], np.sqrt(1e-5)*np.eye(7)])
        target = np.r_[a.KRW.iloc[:i], np.zeros(7)]
        b = np.linalg.lstsq(design_aug, target, rcond=None)[0]
        assert res.loc[a.index[i], 0.] == pytest.approx(a.KRW.iloc[i]-z[i]@b, abs=1e-8)


def test_choose_does_not_use_selection_year_losses():
    dates = pd.to_datetime(['2019-12-30','2020-01-02','2020-12-30','2021-01-04'])
    frame = pd.DataFrame({0.:[0, 4, 4, 0], 1e-5:[1, 0, 0, 40]}, index=dates)
    errors, choices = choose(frame, 2020, 2021)
    assert choices.ratio.tolist() == [0., 1e-5]
    assert choices.prior_n.tolist() == [1, 3]
    assert errors.tolist() == [4, 4, 40]
    with pytest.raises(ValueError, match="No history"):
        choose(frame, 2019, 2021)


def test_cnh_holidays_and_missing_endpoints():
    idx = pd.to_datetime(['2015-01-02','2015-01-04','2015-01-05','2015-01-07','2015-01-08'])
    changes = pd.Series([12, 20, -10, 30, 40], index=idx)
    s = cnh_changes(changes, pd.bdate_range('2015-01-02', periods=5))
    # Sunday + Monday, followed by a missing Tuesday. Wednesday cannot bridge the gap.
    np.testing.assert_allclose(s, [np.nan, 9.98, np.nan, np.nan, 40], atol=1e-9)
