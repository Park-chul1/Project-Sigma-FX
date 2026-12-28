"""Prepare and ingest blind OpenAI Batch JSONL. Offline: no key, uploads or purchases."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.fx.text_benchmark import AXES, parse, summary
from factor_pipeline.krw_risk import interval, variance
from scripts.krw_text_eval import MODELS as BASE_MODELS, RUBRIC, cases
from scripts.krw_text_score import predict, compare

MODELS = {**BASE_MODELS, "terra": ("gpt-6.1-terra", 1, 7.5)}
MODELS_FX = ("sol", "astra", "terra")
LIMIT = 1536  # includes internal reasoning
BUDGET = 9_000_000  # planning threshold in microdollars, not a provider balance check
AXIS = {
    "type": "object", "additionalProperties": False,
    "properties": {"change": {"type": ["integer", "null"], "enum": [-1, 0, 1, None]},
                   "previous": {"type": "string"}, "current": {"type": "string"}},
    "required": ["change", "previous", "current"],
}
SCHEMA = {"type": "object", "properties": {key: AXIS for key in AXES},
          "additionalProperties": False, "required": list(AXES)}


def build(pair, provider):
    if provider not in MODELS_FX:
        raise ValueError("Choose an OpenAI batch model")
    prompt = json.dumps({key: pair[key] for key in ("previous", "current")}, ensure_ascii=False)
    body = dict(model=MODELS[provider][0], input=prompt, instructions=RUBRIC, store=False,
                max_output_tokens=LIMIT, reasoning={"effort": "low"},
                text={"format": dict(type="json_schema", name="fomc_comparison",
                                     strict=True, schema=SCHEMA)})
    # Bind the response ID to the model, exact masking, rubric, schema and token cap.
    digest = hashlib.sha256(json.dumps([pair["id"],body],sort_keys=True).encode()).hexdigest()
    return dict(custom_id="fx-"+digest[:28], method="POST", url="/v1/responses", body=body)


def cost_micro(provider, n_in, n_out):
    _, ip, op = MODELS[provider]
    return (n_in*ip + n_out*op)/2  # uncached short-context Batch rates


def plan(data):
    rows, _ = cases(data, "study")
    if len(rows) != 97 or len({x["id"] for x in rows}) != 97:
        raise ValueError("Expected 97 distinct statement pairs")
    return [(model, split) for model in ("sol","astra") for split in ("checks","study")]


def make(data, out):
    files = {}
    total = 0
    for model, split in plan(data):
        rows, _ = cases(data, split)
        reqs = [build(pair, model) for pair in rows]
        payload = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in reqs).encode()
        # Conservative planning allowance: all serialized bytes plus 512 per request
        # counted as input tokens; reserve the entire output cap. Not a token count.
        allowed = cost_micro(model, len(payload)+512*len(rows), len(rows)*LIMIT)
        total += allowed
        files[f"fomc_{model}_{split}.jsonl"] = (payload, dict(
            model=MODELS[model][0], count=len(rows), reserve_usd=allowed/1e6,
            sha256=hashlib.sha256(payload).hexdigest()))
    if total > BUDGET:
        raise ValueError("Budget reserve exceeded. No files created.")
    out.mkdir(parents=True, exist_ok=False)
    for name, (payload, _) in files.items():
        (out/name).write_bytes(payload)
    info = dict(reserve_usd=total/1e6, files={k:v[1] for k,v in files.items()})
    (out/"plan.json").write_text(json.dumps(info,indent=2)+"\n")
    return info


def read_output(path, provider, rows):
    expected = {build(row,provider)["custom_id"]:row for row in rows}
    results = []
    model = MODELS[provider][0]
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        msg = json.loads(line)
        row = expected.pop(msg.get("custom_id"),None)
        if row is None:
            raise ValueError("Unexpected or duplicate response ID")
        resp = msg.get("response") or {}
        body = resp.get("body") or {}
        if msg.get("error") or resp.get("status_code") != 200:
            raise ValueError("Batch request error: "+row["id"])
        if not (body.get("model") == model or body.get("model","").startswith(model+"-")):
            raise ValueError("Unexpected model")
        usage = body["usage"]
        charge = cost_micro(provider,usage["input_tokens"],usage["output_tokens"])
        raw = "".join(block["text"] for part in body.get("output",[])
                      if part["type"]=="message" for block in part["content"]
                      if block["type"]=="output_text")
        result = dict(id=row["id"], model=model, version=body["model"], trial=0,
                      usage=usage, uncached_micro_usd=charge, valid=False, output=raw,
                      labels=[None,None])
        try:
            if body.get("status") != "completed":
                raise ValueError("Response not complete")
            result.update(labels=parse(raw,row),valid=True)
        except ValueError as e:
            result["error"] = str(e)
        results.append(result)
    if expected:
        raise ValueError(f"Missing {len(expected)} responses. Do not rerun successful calls.")
    return results


def risk(events, daily, labels, prior=20):
    """Post-release, zero-mean conditional second moment. Inputs are in bp."""
    if (not events.index.is_unique or not events.index.is_monotonic_increasing
            or not events.available.equals(daily.loc[events.index, "available"])
            or not np.allclose(events.actual, daily.loc[events.index,"actual"])
            or events.rate_bp.isna().any() or prior <= 0):
        raise ValueError("Inconsistent event data")
    # The same publication-aware EWMA as in the non-text forecast. Historical
    # calibration only starts once at least 20 outcomes have been published.
    result = variance(daily).loc[events.loc["2019":].index, ["ewma", "realized_sq"]].copy()
    stops = daily.available.searchsorted(events.index, side="right")
    a = events.loc[stops >= 20, ["available", "actual", "rate_bp", "id"]].copy()
    ew = daily.actual.pow(2).ewm(halflife=20, adjust=True).mean()
    a["ratio"] = a.actual.pow(2) / ew.to_numpy()[stops[stops >= 20]-1]
    a["moved"] = a.rate_bp.ne(0)
    a["changed"] = [None if None in labels[i] else any(labels[i]) for i in a.id]
    for t in result.index:
        past = a.loc[(a.available <= t) & a.moved.eq(a.at[t, "moved"])]
        control = (prior + past.ratio.sum()) / (prior + len(past))
        changed = a.at[t, "changed"]
        adjustment = control
        if pd.notna(changed):
            match = past.loc[past.changed.eq(changed), "ratio"]
            adjustment = (prior * control + match.sum()) / (prior + len(match))
        result.at[t, "decision_var"] = result.at[t, "ewma"] * control
        result.at[t, "text_var"] = result.at[t, "ewma"] * adjustment
    for name in ("ewma","decision_var","text_var"):
        result["qlike_"+name] = np.log(result[name]) + result.realized_sq / result[name]
    return result


def risk_metrics(v):
    diff = v.qlike_text_var - v.qlike_decision_var
    lo, hi = interval(diff, block=4)
    return dict(qlike_ewma=v.qlike_ewma.mean(), qlike_decision=v.qlike_decision_var.mean(),
                qlike_text=v.qlike_text_var.mean(), delta_qlike=diff.mean(),
                delta_qlike_95=[float(lo),float(hi)])


def ingest(data, out, provider, split, path):
    rows, gold = cases(data, split)
    records = read_output(path,provider,rows)
    report = summary(records,gold)
    report["uncached_usd"] = sum(r["uncached_micro_usd"] for r in records)/1e6
    out.mkdir(parents=True, exist_ok=False)
    cache = out/"cache"
    cache.mkdir()
    for r in records:
        (cache/(r["id"]+".json")).write_text(json.dumps(r,ensure_ascii=False),encoding="utf8")
    if split == "study":
        if not report["valid"]:
            raise ValueError("No valid outputs. Do not label fallback forecasts as LLM results.")
        events = pd.read_csv(data/"events.csv", index_col="date",parse_dates=["date","available"])
        labels = {r["id"]:r["labels"] for r in records}
        scores = predict(events,labels)
        scores.to_csv(out/"forecast.csv")
        compare(scores).to_csv(out/"metrics.csv",index=False)
        nonzero = scores.actual.ne(0)
        report["hit_rate_nonzero"] = float(
            (scores.actual[nonzero]*scores.combined[nonzero] > 0).mean())
        report["event_pairs_with_both_labels"] = int(scores[list(AXES)].notna().all(axis=1).sum())
        daily = pd.read_csv(data/"daily.csv", index_col="date",
                            parse_dates=["date","available","end"])
        vol = risk(events,daily,labels)
        vol.to_csv(out/"volatility.csv")
        report.update(risk_metrics(vol))
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


def ingest_both(data, out, provider, path):
    """One batch may contain the controls and study if the model is identical."""
    import tempfile
    sets = {s: cases(data,s)[0] for s in ("checks","study")}
    rows = sets["checks"] + sets["study"]
    read_output(path,provider,rows)  # reject any duplicate, missing or foreign ID upfront
    raw = {r["custom_id"]:r for r in map(json.loads, filter(str.strip,path.read_text().splitlines()))}
    out.mkdir(parents=True,exist_ok=False)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for split, pairs in sets.items():
            part = Path(tmp)/"subset.jsonl"
            part.write_text("".join(json.dumps(raw[build(p,provider)["custom_id"]])+"\n"
                                   for p in pairs))
            results[split] = ingest(data,out/split,provider,split,part)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("reports/krw/residual-study-v1"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--results", type=Path)
    cli.add_argument("--provider", choices=MODELS_FX)
    cli.add_argument("--split",choices=["checks","study","both"])
    a = cli.parse_args()
    if a.results:
        if not a.provider or not a.split:
            cli.error("Specify --provider and --split for a results file")
        if a.split == "both":
            result = ingest_both(a.data,a.out,a.provider,a.results)
        else:
            result = ingest(a.data,a.out,a.provider,a.split,a.results)
    else:
        result = make(a.data,a.out)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
