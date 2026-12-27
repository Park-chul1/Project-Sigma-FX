import numpy as np
import pandas as pd
import pytest

from factor_pipeline.krw_search import (
    FACTORS, INDEX, NAMES, SETS, all_errors, factor_effects, search, select,
)


def sample(index):
    rng = np.random.default_rng(557)
    cols = [*FACTORS, "flow", "KRW"]
    return pd.DataFrame(rng.normal(size=(len(index), len(cols))), columns=cols, index=index)


def test_every_subset_matches_direct_least_squares_and_flat_carry():
    assert len(set(SETS)) == len(set(NAMES)) == 2048
    x = sample(pd.bdate_range("2020-01-01", periods=42))
    x.loc[x.index[:38], "carry"] = 2.5
    errors, flat = all_errors(x, 30, 35)
    assert flat.tolist() == [True] * 4 + [False] * 3
    values = x.loc[:, FACTORS].to_numpy()
    for t in (38, 40):
        # First test day has a carry shock that cannot be learned in the training window.
        for j, subset in enumerate(SETS):
            cols = [FACTORS.index(k) for k in subset if k != "carry" or t > 38]
            design = np.column_stack((np.ones(len(x)), values[:, cols]))
            coef = np.linalg.lstsq(design[t-30:t], x.KRW.iloc[t-30:t], rcond=None)[0]
            assert errors[t-35, j] == pytest.approx(x.KRW.iloc[t] - design[t] @ coef, abs=1e-10)
    changed = x.copy()
    changed.loc[x.index[38], "KRW"] += 99
    np.testing.assert_allclose(all_errors(changed, 30, 35)[0][3] - errors[3], 99)


def test_ties_and_no_history():
    prior = np.ones((3, 2, 2048))
    prior[:, 0, 2:] = 0
    prior[:, 1, 1:] = 0
    per_window, joint, _ = select(prior, (126, 63))
    assert per_window == [(0, 2), (1, 1)]
    assert joint == (1, 1)
    prior[:, 0, 0] = 0
    assert select(prior, (126, 63))[1] == (0, 0)
    with pytest.raises(ValueError, match="prior scores"):
        select(prior[:0], (126, 63))


def test_shapley_sums_to_full_minus_mean_and_splits_interactions():
    r2 = np.array([0.1 + 0.2 * ("asia" in s) - 0.06 * ({"asia", "risk"} <= set(s))
                   for s in SETS])
    e = pd.DataFrame(factor_effects(r2)).set_index("factor")
    assert e.shapley_pp.sum() == pytest.approx(100 * (r2[-1] - r2[0]))
    assert e.loc["asia", "shapley_pp"] == pytest.approx(17)
    assert e.loc["risk", "shapley_pp"] == pytest.approx(-3)
    assert e.loc["risk", "drop_one_pp"] == pytest.approx(-6)


def test_yearly_choice_never_sees_current_year_and_dates_match():
    idx = pd.bdate_range(end="2020-12-31", periods=151).append(
        [pd.bdate_range(f"{yr}-01-04", periods=9) for yr in (2021, 2022)])
    x = sample(idx)
    x.loc[idx[2], "flow"] = np.nan
    ranks, wf, _, days = search(x, 2021, 2022, windows=(63, 126))
    assert (ranks.groupby(["year", "window"]).size() == 2048).all()
    assert (days.train_end < days.index).all()
    def choices(table):
        rows = table[table.policy == "select_joint"].set_index("year")
        return rows.loc[[2021, 2022], ["window", "subset", "prior_rmse_bp", "prior_n"]]
    assert choices(wf).prior_n.tolist() == [24, 33]
    x.loc["2022", "KRW"] *= -50
    _, other, _, altered = search(x, 2021, 2022, windows=(63, 126))
    pd.testing.assert_frame_equal(choices(wf), choices(other))
    pd.testing.assert_frame_equal(days.loc["2021"], altered.loc["2021"])
    assert not days.loc["2022"].equals(altered.loc["2022"])
