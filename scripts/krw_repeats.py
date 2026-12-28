"""Offline add-on to the first two models. No secrets or API calls."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.krw_openai_batch import build, cases, cost_micro, ingest_both, read_output, LIMIT, MODELS_FX


def groups(data, model):
    # Keep the first-draw IDs unchanged. Suffixes never enter the model input.
    if model == "terra":
        yield "first", cases(data,"checks")[0]+cases(data,"study")[0]
    dev = cases(data,"development")[0]
    yield "second", dev
    yield "third", dev
    yield "recent", cases(data,"recent_text_only")[0]


def requests(data, model):
    for group, pairs in groups(data,model):
        for pair in pairs:
            req = build(pair,model)
            req["custom_id"] += "-"+group
            yield req


def prepare(data,out):
    total = 0
    payloads = {}
    for model in MODELS_FX:
        lines = list(requests(data,model))
        payload = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in lines).encode()
        amt = cost_micro(model,len(payload)+512*len(lines),len(lines)*LIMIT)/1e6
        total += amt
        payloads[model] = payload
        print(model,len(lines),amt)
    if total > 15:
        raise ValueError("Supplement reserve exceeded")
    out.mkdir(exist_ok=False,parents=True)
    for model,payload in payloads.items():
        (out/("fx_"+model+"_audit.jsonl")).write_bytes(payload)


def ingest(data,out,model,path):
    received = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        uid = r["custom_id"]
        if uid in received:
            raise ValueError("Duplicate ID")
        received[uid] = r
    if set(received) != {r["custom_id"] for r in requests(data,model)}:
        raise ValueError("Wrong response set")
    out.mkdir(exist_ok=False,parents=True)
    with TemporaryDirectory() as tmp:
        for group, pairs in groups(data,model):
            raw = []
            for pair in pairs:
                uid = build(pair,model)["custom_id"]
                raw.append(dict(received[uid+"-"+group],custom_id=uid))
            p = Path(tmp)/"part.jsonl"
            p.write_text("".join(json.dumps(r)+"\n" for r in raw))
            if group == "first":
                print(ingest_both(data,out/group,model,p))
            else:
                records = read_output(p,model,pairs)
                for record in records:
                    record["trial"] = {"recent":0,"second":1,"third":2}[group]
                (out/(group+".json")).write_text(json.dumps(records,indent=2))
                print(model, group, sum(r["valid"] for r in records),
                      sum(r["uncached_micro_usd"] for r in records)/1e6)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=Path("reports/krw/residual-study-v1"))
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--provider",choices=MODELS_FX)
    cli.add_argument("--results",type=Path)
    a = cli.parse_args()
    if a.results and a.provider:
        ingest(a.data,a.out,a.provider,a.results)
    elif a.results or a.provider:
        cli.error("Supply provider and results together")
    else:
        prepare(a.data,a.out)
