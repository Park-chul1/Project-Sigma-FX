import copy
import json

import pandas as pd
import pytest

from research.fx.phase9_factors import (
    bok_target_bp,
    combine,
    make_packet,
    novelty,
    prior_z,
    reported_value,
    standardized_surprise,
    target_bounds_bp,
    validate,
)
from scripts.krw_phase9_annotations import aggregate


def example():
    e = {
        "series": "CPI",
        "event_id": "CPI_2019-05-01",
        "previous_document": "CPI_2019-04-01",
        "previous_date": "2019-04-01",
        "local_date": "2019-05-01",
        "text_present": 1,
        "DXY": "FORBIDDEN",
        "source": "FORBIDDEN",
        "action_bp": "FORBIDDEN",
    }
    d = {
        e["previous_document"]: "Pressure was weak.",
        e["event_id"]: "Pressure rose broadly.",
    }
    h, p = make_packet(e, d)
    ratings = {
        a: {
            "previous": None,
            "current": None,
            "change": None,
            "previous_quote": "",
            "current_quote": "",
        }
        for a in p["axes"]
    }
    ratings["inflation_pressure"] = {
        "previous": -1,
        "current": 1,
        "change": 1,
        "previous_quote": "was weak",
        "current_quote": "rose broadly",
    }
    return e, d, h, p, ratings


def test_only_text_and_rubric_enter_prompt():
    e, d, h, p, _ = example()
    assert "FORBIDDEN" not in json.dumps(p) and "2019" not in json.dumps(p)
    assert h == make_packet(e, d)[0]
    with pytest.raises(ValueError):
        make_packet({**e, "previous_date": e["local_date"]}, d)
    with pytest.raises(ValueError):
        make_packet({**e, "series": "NFP"}, d)


@pytest.mark.parametrize(
    "field,value",
    [
        ("current_quote", "not here"),
        ("change", -1),
        ("previous", None),
        ("change", True),
        ("current", 0.5),
    ],
)
def test_quote_direction_and_type(field, value):
    _, _, _, p, r = example()
    r["inflation_pressure"][field] = value
    with pytest.raises(ValueError):
        validate(p, r)


def test_abstention_disagreement_and_coverage():
    _, _, h, p, r = example()
    other = copy.deepcopy(r)
    other["inflation_pressure"].update(current=-1, change=0)
    a = combine(p, [r, other])
    assert a["inflation_pressure"]["current"]["disagreement"] == 1
    assert a["inflation_pressure"]["change"]["score"] == 0.5
    assert a["inflation_breadth"]["change"]["score"] is None
    rec = {"packet_id": h, "rater": "a", "scores": r}
    records = aggregate({h: ("sample", p)}, [rec])
    row = records.query("measure=='novelty'").iloc[0]
    assert row.n_valid == 1 and row.n_total == 3 and row.score == 1
    with pytest.raises(ValueError):
        aggregate({h: ("sample", p)}, [rec, rec])
    with pytest.raises(ValueError):
        aggregate({}, [rec])


def test_numeric_mask_is_not_textual_novelty():
    assert novelty("CPI was 9.2 percent", "CPI was 0.4 percent") == 0
    assert novelty("there are words", "something completely different") == 1
    assert novelty("a", "b") is None


def test_temporal_standardization():
    a = pd.Series([1.0, 2.0, 5.0, 0.0])
    z = prior_z(a, 2)
    assert z.iloc[:2].isna().all()
    assert z.iloc[2] == pytest.approx((5 - 1.5) / (0.5**0.5))
    a.iloc[3] = 100
    assert prior_z(a, 2).iloc[2] == z.iloc[2]
    assert prior_z(pd.Series([1.0, 1.0, 3.0]), 2).isna().all()


def test_market_benchmark_asof():
    now = "2025-03-01T08:30-05:00"
    prev = "2025-02-01T08:30-05:00"
    earlier = "2025-01-01T08:30-05:00"
    h = [(prev, 1.0), (earlier, -1.0)]
    assert standardized_surprise(4.0, None, now, prev, h, 2) is None
    assert standardized_surprise(4.0, 3.0, now, prev, h, 2) == pytest.approx(1 / 2**0.5)
    assert standardized_surprise(4.0, 3.0, now, prev, h) is None
    with pytest.raises(ValueError):
        standardized_surprise(4.0, 3.0, now, now, h, 2)
    with pytest.raises(ValueError):
        standardized_surprise(4.0, 3.0, now, prev, h + [(now, 1.0)], 2)


def test_controls_and_misordered_korean_pdf():
    assert target_bounds_bp("at 3-1/4 to 3‑1/2 percent.") == (325, 350)
    assert bok_target_bp("2.75% 상향 조정 2.50%") == (250, 275)
    assert bok_target_bp("0.75%에서 0.50%로 하향 조정") == (75, 50)
    assert (
        reported_value("NFP", "Nonfarm payroll employment fell by 20.5 million")[1]
        == -20500000
    )
    assert (
        reported_value("NFP", "Nonfarm payroll employment changed little (-33,000)")[1]
        == -33000
    )
    assert (
        reported_value("PCE", "The PCE price index decreased less than 0.1 percent")[1]
        is None
    )
    assert (
        reported_value(
            "CPI", "Over the last 12 months, the all items index fell 0.1 percent"
        )[1]
        == -0.1
    )
