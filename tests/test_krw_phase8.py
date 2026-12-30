"""No provider calls, secrets or private market data required."""
import json
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from research.fx import pit_fomc as pit
from research.fx.astra_pit import ARMS, extract, ingest, plan, request
from factor_pipeline.krw_pit import walk, evaluate


def sample(day="2025-06-18"):
    return dict(event=day, cutoff=pit.stamp(day, "23:59:59").isoformat(),
                sources=[dict(available_at=pit.stamp(day, "14:01").isoformat())],
                short=dict(previous="Inflation high.", current="Inflation eased."),
                full=dict(previous="Inflation high.", current="Inflation eased.",
                          cpi="Prices rose.", empsit="Employment grew.", market={"ewma_rms_bp": 50.}),
                proxy={"VIX_level": 17.}, actual_bp=987654321)


def test_effort_is_only_treatment_and_no_future_fields():
    r = sample()
    for kind in ("narrow", "archive"):
        low, high = (request(r, kind+"_"+v) for v in ("low", "high"))
        assert low["custom_id"] != high["custom_id"]
        assert high["body"]["reasoning"] == {"effort":"high"}
        assert dict(low["body"], reasoning={"effort":"high"}) == high["body"]
        assert not any(v in json.dumps(high) for v in ("987654321", r["event"], "VIX_level", "tools"))
    assert "VIX_level" in request(r, "extended_high")["body"]["input"]
    r["sources"][0]["available_at"] = pit.stamp("2025-06-19","00:00").isoformat()
    with pytest.raises(ValueError):
        request(r, "archive_high")


def test_reject_duplicates_or_excess_cost():
    with pytest.raises(ValueError):
        plan([sample(), sample()])
    with pytest.raises(ValueError):
        plan([sample(d.date().isoformat()) for d in pd.date_range("2021", periods=200)])


def test_weekly_corrected_release_and_no_future(tmp_path):
    path = tmp_path/"h10-20200106.html"
    def row(cells):
        return "<tr>"+"".join("<td>"+c+"</td>" for c in cells)+"</tr>"
    path.write_text("<div>Release Date: January 30, 2020</div>"+
                    row(["COUNTRY","CURRENCY","Dec. 30","Dec. 31","Jan. 1","Jan. 2","Jan. 3"])+
                    "".join(row([key, "unit","2","3","ND","4","5"]) for key in pit.COUNTRIES))
    parsed = list(pit.weekly(path))
    assert parsed[0]["available"] == pit.stamp("2020-01-30","23:59")
    assert parsed[2]["obs"] == "2020-01-02" and parsed[2]["EUR"] == .25
    assert pit.stamp("2025-06-18","14:00").utcoffset() == timedelta(hours=-4)
    assert pit.stamp("2025-01-18","14:00").utcoffset() == timedelta(hours=-5)


def test_market_asof_is_immune_to_future_quote_or_revision():
    ix = pd.bdate_range("2020-01-01", periods=260)
    frame = pd.DataFrame({k:np.arange(260)+10. for k in pit.COUNTRIES.values()},
                         index=ix.strftime("%Y-%m-%d"))
    frame["available"] = [pit.stamp(d, "17:00") for d in frame.index]
    t = pit.stamp(frame.index[-2], "23:59")
    original, _ = pit.observable(frame, t)
    frame.iloc[-1,0] = 800
    late = frame.iloc[[-4]].copy()
    late["KRW"], late["available"] = 900, pit.stamp(frame.index[-1],"17:01")
    assert original == pit.observable(pd.concat([frame, late]).sort_index(), t)[0]


def test_response_checks_evidence_and_request_binding():
    r = sample()
    y = dict(mean_bp=1, p_up=.51, rms_bp=50, p_tail=.05, guidance=0, usd_pressure=.1,
             krw_risk=.2, novelty=.3, uncertainty=.4, fed_span="Inflation eased", macro_span="Prices rose")
    assert extract(json.dumps(y),"archive_high",r["full"])["p_up"] == .51
    for issue in ({"p_up":2}, {"fed_span":"not present"}, {"rms_bp":5}):
        with pytest.raises(ValueError):
            extract(json.dumps(y | issue),"archive_high",r["full"])
    with pytest.raises(ValueError):
        ingest([r], [])
    wrong = dict(custom_id=request(r,"archive_high")["custom_id"],
                 response=dict(status_code=200,body=dict(model="another")))
    with pytest.raises(ValueError):
        ingest([r], [json.dumps(wrong)])


def test_walk_forward_does_not_fit_unpublished_labels():
    days = pd.date_range("2014-01-01", "2026-12-01", freq="2MS")
    records, outcomes = [], {}
    for i,d in enumerate(days):
        key = d.date().isoformat()
        records.append(sample(key))
        outcomes[key] = dict(start=str((d+pd.Timedelta(1,"D")).date()),
                             end=str((d+pd.Timedelta(2,"D")).date()),
                             label_ready=pit.stamp(str((d+pd.Timedelta(90,"D")).date()), "17:00").isoformat(),
                             actual_bp=i%5-2.)
    a = walk(records, outcomes)
    outcomes[records[-2]["event"]]["actual_bp"] = 999.
    out = {d:{arm:dict(valid=False) for arm in ARMS} for d in outcomes}
    b = walk(records, outcomes, out)
    assert a.iloc[-1].mean_bp == b[b.model=="extended_inputs"].iloc[-1].mean_bp
    assert np.array_equal(b[b.model=="archive_high"].mean_bp, b[b.model=="same_inputs"].mean_bp)
    assert b[b.model=="archive_high"].fallback.all()
    assert len(evaluate(b)[1]) == 33


def test_complete_paired_batch_out_of_order():
    record = sample()
    lines = []
    for arm in ARMS:
        if arm.startswith("narrow"):
            answer = {k:{"change":None, "previous":"", "current":""} for k in ("inflation","labor")}
        else:
            answer = dict(mean_bp=-5, p_up=.48, rms_bp=40, p_tail=.1, guidance=0, usd_pressure=-.1,
                          krw_risk=.1, novelty=.3, uncertainty=.4, fed_span="Inflation", macro_span="Prices rose")
        req = request(record, arm)
        body = dict(model=req["body"]["model"], status="completed", reasoning=req["body"]["reasoning"],
                    usage=dict(input_tokens=100,output_tokens=200),
                    output=[dict(type="message", content=[dict(type="output_text", text=json.dumps(answer))])])
        lines.append(json.dumps(dict(custom_id=req["custom_id"], response=dict(status_code=200,body=body))))
    result, cost = ingest([record], reversed(lines))
    assert all(entry["valid"] for entry in result[record["event"]].values())
    assert cost == pytest.approx(.022)
    with pytest.raises(ValueError):
        ingest([record], lines+lines[:1])


def test_influence_diagnostics_use_only_matched_forecasts():
    from scripts.krw_phase8_review import compare, PAIRS
    outcomes, records = {}, []
    for i, day in enumerate(("2019-01-01", "2019-03-01", "2020-02-01", "2020-04-01")):
        outcomes[day] = dict(start=day, end=str((pd.Timestamp(day)+pd.Timedelta(days=1+(i==3))).date()))
        for model in set(x for pair in PAIRS for x in pair):
            value = 1. if model=="archive_high" and i==0 else 2.
            records.append(dict(model=model, event=day, actual_bp=1, fallback=i==2 and model=="archive_high",
                                mse=value, brier=0, qlike=0))
    results = compare(pd.DataFrame(records), outcomes)
    a = results.query("model=='archive_high' and control=='same_inputs' and loss=='mse'").set_index("subset")
    assert a.loc["all","wins"] == 1 and a.loc["all","max_leave_one_out"] == 0.
    assert a.loc["both_valid","n"] == a.loc["one_day","n"] == 3
    assert a.loc["all","delta"] == -.25


def test_source_ledger_scope_and_cutoff():
    from scripts.krw_phase8_review import source_ledger
    stamp = "2019-01-01T15:30:00-05:00"
    files = ["2019-01-01.html", "h10-20181231.html", "DGS2.csv"]
    manifest = [dict(file=f, source="url", sha256="example") for f in files]
    docs = [dict(file=f, available_at=stamp, current_vintage=f.endswith("csv")) for f in files]
    rows = [dict(event="2019-01-01", cutoff=stamp, sources=docs)]
    assert source_ledger(rows, manifest).scope.tolist() == ["all_arms", "archive_and_extended", "extended_only"]
    with pytest.raises(ValueError):
        source_ledger(rows, manifest[:-1])
    docs[1]["available_at"] = "2019-01-01T15:31:00-05:00"
    with pytest.raises(ValueError):
        source_ledger(rows, manifest)


def test_factor_table_keeps_failed_rows_separate_from_actuals():
    from scripts.krw_phase8_review import factor_table
    rows = {"2020-03-03": {"archive_low": dict(valid=True, values=dict(mean_bp=5)),
                          "archive_high": dict(valid=False, error="incomplete")}}
    df = factor_table(rows).set_index("arm")
    assert np.isnan(df.loc["archive_high", "mean_bp"])
    assert df.loc["archive_low", "mean_bp"] == 5 and "actual_bp" not in df


def test_later_meetings_are_descriptive_only():
    from scripts.krw_phase8_review import recent_scores
    events = pd.DataFrame([dict(event=d, model="reference", fallback=False, mse=x*x,
                                mae=x, brier=np.nan, qlike=0)
                           for d, x in [("2026-05-18", 9.), ("2026-06-17", 2.)]])
    scores = recent_scores(events).iloc[0]
    assert scores.n == 1 and scores.rmse == 2 and scores.n_direction == 0


def test_risk_controls_ignore_unpublished_and_separate_decisions():
    from scripts.krw_phase8_review import policy_action, event_risk_controls
    assert policy_action("The Committee decided today to lower the target range") == -1
    assert policy_action("The Committee decided to maintain the target range. It may raise rates.") == 0
    with pytest.raises(ValueError):
        policy_action("There is a chance of a rate cut.")
    inputs, labels = [], {}
    for day, action, ready in [("2018-09-01", "keep", "2018-09-05"),
                               ("2018-12-10", "raise", "2019-02-10"),
                               ("2019-01-10", "raise", "2019-01-15")]:
        current = f"Committee decided to {action} the target range"
        inputs.append(dict(event=day, cutoff=day+"T18:00:00-05:00",
                           full=dict(current=current, market=dict(ewma_rms_bp=10))))
        labels[day] = dict(label_ready=ready+"T17:00:00-05:00", actual_bp=20.)
    check = event_risk_controls(inputs, labels).set_index("model")
    assert check.loc["decision_ewma", "var_bp2"] == 100
    assert check.loc["meeting_ewma", "var_bp2"] == pytest.approx(100*24/21)
