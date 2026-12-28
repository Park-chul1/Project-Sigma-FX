"""Offline regression tests for availability, the forecast target and text isolation."""
import json

import numpy as np
import pandas as pd
import pytest

from factor_pipeline.krw_forecast import FEATURES, correct, design, join_events, roll
from research.fx.fomc import excerpts, pairs, parse_page, validate, url
from research.fx.text_benchmark import checks, parse, summary
from scripts.krw_text_eval import request_one
from scripts.krw_text_score import predict


def panel():
    idx = pd.bdate_range("2019-01-01", periods=380, name="date")
    rng = np.random.default_rng(104)
    x = pd.DataFrame(rng.normal(size=(len(idx), 10)), index=idx,
                     columns="EUR GBP CAD CHF CNY TWD SGD risk rate_gap flow".split())
    x["flow_asof"] = idx - pd.Timedelta(days=1)
    x["spot"] = 1300 + rng.normal(size=len(x))
    x["prior"] = x.spot.shift()
    return x


def test_lagged_forecast_independent_of_unpublished_market_data():
    raw = panel()
    a = roll(design(raw), window=35)
    t = a.loc["2019-06-11"].name  # Tue
    raw.loc["2019-06-03":, ["spot", "EUR", "CNY"]] += 88
    b = roll(design(raw), window=35)
    pd.testing.assert_frame_equal(a.loc[:t, FEATURES+["base"]], b.loc[:t, FEATURES+["base"]])
    assert a.loc[t, "actual"] != b.loc[t, "actual"]
    assert a.loc["2019-06-12", "usd_week"] != b.loc["2019-06-12", "usd_week"]
    assert (a.last_train_available <= a.index).all()
    assert (a.available > a.end).all()


def test_qr_matches_independent_ols_and_does_not_skip_target_quotes():
    a = panel()
    a.loc[a.index[80], "risk"] = np.nan
    x = design(a)
    assert x.loc[a.index[79], "end"] == a.index[80]
    out = roll(x, window=35)
    t = out.index[-1]
    train = x.loc[x.available <= t].tail(35)
    z = train[FEATURES].assign(intercept=1)
    b = np.linalg.lstsq(z, train.actual, rcond=None)[0]
    assert out.at[t, "base"] == pytest.approx(np.r_[x.loc[t,FEATURES].to_numpy(float), 1] @ b)


def test_flow_flag_only_for_no_new_print():
    raw = panel()
    raw.loc[raw.index[70:72], "flow"] = np.nan
    raw.loc[raw.index[70], "flow_asof"] = raw.flow_asof.iloc[69]
    x = design(raw)
    assert x.loc[raw.index[70], "flow"] == 0
    assert x.loc[raw.index[70], "no_print"] == 1
    assert raw.index[71] not in x.index


def test_event_timing_asof_and_missing_text_fallback():
    raw = panel()
    a = roll(design(raw), window=35)
    release = raw.index[60:365:12]
    policy = pd.Series(np.nan, index=raw.index)
    policy.iloc[0] = .125
    policy.iloc[61] = .375
    x = join_events(a, raw.index, policy, release)
    x.loc[x.event, "id"] = [str(i) for i in range(len(release))]
    assert x.loc[x.event].index[0] == raw.index[61]
    assert x.loc[x.event, "rate_bp"].tolist() == [25]+[0]*(len(release)-1)
    o = correct(x, first=2020)
    assert (o.loc[~o.event, "base"] == o.loc[~o.event, "decision"]).all()
    t = o.loc[o.event].index[0]
    assert o.at[t,"n_prior"] == (x.event & (x.available <= t)).sum()
    changed = x.copy()
    changed.loc[changed.available > t, "residual"] += 9000
    z = correct(changed, first=2020)
    assert o.at[t, "decision"] == z.at[t, "decision"]
    ev = x.loc[x.event].copy()
    ev["decision"] = o.decision
    res = predict(ev, {i: (None, None) for i in ev.id})
    pd.testing.assert_series_equal(res.combined, res.decision, check_names=False)


def test_corpus_scrub_and_evidence():
    day = "2024-05-01"
    html = ("<p>For release at 2:00 p.m. EDT</p><p>Inflation eased in May 2024. "
            "Job gains remained strong.</p><p>The Committee decided to maintain the target range. "
            + "Policy. "*55 + "</p><p>Voting for the action were A and B.</p>")
    row = parse_page(day, html)
    validate(day, row)
    assert row["url"] == url(day)
    s = excerpts(row["paragraphs"])
    assert "range" not in s and "2024" not in s and "May" not in s
    assert "Job gains" in s and "Inflation" in s
    row.update(excerpt=s, sha256="ab")
    _, sample = next(pairs([row, dict(row, date="2024-06-12", sha256="bc")]))
    assert set(sample) == {"previous", "current", "id"}
    item = dict(change=0, previous="Job gains", current="Job gains")
    obj = dict(labor=item, inflation=dict(item, previous="Inflation", current="Inflation"))
    assert parse(json.dumps(obj), sample) == (0, 0)
    for bad in [dict(item, current="fabricated"), dict(item, change=True), dict(item, change=2)]:
        with pytest.raises(ValueError):
            parse(json.dumps(dict(obj, labor=bad)), sample)
    assert len(list(checks())) == 12


@pytest.mark.parametrize("provider", ["astra", "sol", "fable", "qwen"])
def test_api_payloads_do_not_send_dates_or_market_data(provider, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    class Response:
        def __enter__(self):
            return self
        def __exit__(self,*args):
            return False
        def read(self):
            return json.dumps(dict(output=[dict(type="message",content=[dict(type="output_text",text="ok")])],
                                   content=[dict(type="text",text="ok")],message=dict(content="ok"))).encode()
    def intercepted(req, timeout):
        assert b"2031-02-15" not in req.data and b"95001" not in req.data
        assert b"Inflation rose" in req.data
        return Response()
    monkeypatch.setattr("scripts.krw_text_eval.urlopen", intercepted)
    value, _, _ = request_one(provider, "localtest", dict(id="2031-02-15", residual=95001,
                                                        previous="Inflation rose", current="No news"))
    assert value == "ok"


def test_summary_rejects_failed_responses_in_repeat_scores():
    rows = [dict(id=1, labels=[0,0], valid=True), dict(id=1, labels=[0,0], valid=False)]
    r = summary(rows, {1:(0,0)})
    assert r["exact_repeat_agreement"] == 0 and r["exact_pair_accuracy"] == .5
