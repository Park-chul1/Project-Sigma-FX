"""Exercise the offline batch interface without making or simulating paid requests."""
import json

import pytest

from research.fx.text_benchmark import checks
from scripts.krw_openai_batch import build, cost_micro, read_output


def fixture_row(pair, provider="sol"):
    # A format-only fixture. No quality scores are computed from these test strings.
    field = dict(previous="", current="", change=None)
    text = json.dumps(dict(inflation=field,labor=field))
    sent = build(pair,provider)
    return dict(custom_id=sent["custom_id"],error=None,response=dict(
        status_code=200,body=dict(status="completed", model=sent["body"]["model"],
        usage=dict(input_tokens=800,output_tokens=250),output=[
            {"type":"message","content":[dict(type="output_text",text=text)]}])))


def test_anonymity_and_stable_id():
    pair = next(checks())[0]
    req = build(dict(pair,actual=87878,release="2034-02-23"),"sol")
    assert req == build(pair,"sol")
    assert req["body"]["store"] is False
    assert set(json.loads(req["body"]["input"])) == {"previous","current"}
    assert "2034-02-23" not in json.dumps(req)
    assert req["custom_id"] != build(pair,"astra")["custom_id"]
    assert req["custom_id"] != build(dict(pair, current="other"),"sol")["custom_id"]
    assert cost_micro("sol",1_000_000,1_000_000)==6_000_000
    assert cost_micro("astra",1_000_000,1_000_000)==24_000_000


@pytest.mark.parametrize("fault",["missing","duplicate","wrong_model","error","valid","truncated"])
def test_results_are_bound_to_the_exact_study(tmp_path, fault):
    pairs = [p for p,_ in checks()]
    records = [fixture_row(pair) for pair in reversed(pairs)]
    if fault=="missing":
        records.pop()
    if fault=="duplicate":
        records.append(records[0])
    if fault=="wrong_model":
        records[0]["response"]["body"]["model"]="another"
    if fault=="error":
        records[0]["error"]={"code":"rejected"}
    if fault=="truncated":
        records[0]["response"]["body"]["status"]="incomplete"
    path = tmp_path/"results.jsonl"
    path.write_text("\n".join(map(json.dumps,records)))
    if fault in ("valid","truncated"):
        result = read_output(path,"sol",pairs)
        assert result[0]["id"]==pairs[-1]["id"]
        assert result[0]["uncached_micro_usd"]==2050
        assert result[0]["valid"] == (fault=="valid")
        assert all(r["valid"] for r in result[1:])
    else:
        with pytest.raises(ValueError):
            read_output(path,"sol",pairs)
