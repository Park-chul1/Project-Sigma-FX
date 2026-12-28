"""Dry-run by default. Send only the fixed rubric and two public excerpts with --execute."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.request import Request, urlopen

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.fx.fomc import RUBRIC
from research.fx.text_benchmark import checks, parse, summary

# Standard US dollars per million tokens, short prompts. For planning only.
MODELS = {"astra": ("gpt-6.3-astra", 8, 40), "sol": ("gpt-6.2-sol", 2, 10),
          "fable": ("claude-fable-5-2", 8, 40), "qwen": ("qwen3.5:4b", 0, 0)}


def request_one(provider, model, pair):
    user = json.dumps({k: pair[k] for k in ("previous", "current")}, ensure_ascii=False)
    headers = {"Content-Type": "application/json"}
    if provider in ("astra", "sol"):
        endpoint = "https://api.openai.com/v1/responses"
        headers["Authorization"] = "Bearer "+os.environ["OPENAI_API_KEY"]
        payload = dict(model=model, instructions=RUBRIC, input=user, store=False,
                       max_output_tokens=4096)
    elif provider == "fable":
        endpoint = "https://api.anthropic.com/v1/messages"
        headers.update({"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                        "anthropic-version": "2023-06-01"})
        payload = dict(model=model, system=RUBRIC, messages=[dict(role="user", content=user)],
                       max_tokens=4096)
    elif provider == "qwen":
        endpoint = "http://127.0.0.1:11434/api/chat"
        payload = dict(model=model, stream=False, format="json", think=False,
                       messages=[dict(role="system", content=RUBRIC), dict(role="user", content=user)])
    else:
        raise ValueError("Unknown provider")
    req = Request(endpoint, data=json.dumps(payload).encode(), headers=headers)
    with urlopen(req, timeout=240) as response:
        v = json.load(response)
    if provider == "qwen":
        return v["message"]["content"], v.get("model"), dict(
            input_tokens=v.get("prompt_eval_count"), output_tokens=v.get("eval_count"))
    if provider == "fable":
        content = "".join(c["text"] for c in v["content"] if c["type"] == "text")
    else:
        content = "".join(c["text"] for el in v["output"] if el["type"] == "message"
                          for c in el["content"] if c["type"] == "output_text")
    return content, v.get("model"), v.get("usage", {})


def cases(folder, split):
    if split == "checks":
        data = list(checks())
        return [x for x, _ in data], {x["id"]: y for x, y in data}
    if (folder/"rubric.txt").read_text(encoding="utf8") != RUBRIC:
        raise ValueError("Changed prompt; regenerate blind pairs")
    where = pd.read_csv(folder/"pair_index.csv", dtype=str)
    include = where.split.isin(["historical", "development"]) if split == "study" else where.split.eq(split)
    ids = set(where.id[include])
    rows = [json.loads(line) for line in (folder/"pairs.jsonl").read_text(encoding="utf8").splitlines()]
    subset = [x for x in rows if x["id"] in ids]
    if len(subset) != len(ids) or not ids:
        raise ValueError("Bad blind sample")
    return subset, {}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--provider", choices=MODELS, required=True)
    ap.add_argument("--qwen-tag", help="Override local model tag, e.g. a fine-tuned checkpoint")
    ap.add_argument("--split", choices=["checks", "development", "recent_text_only", "study"],
                    default="checks")
    ap.add_argument("--repeat", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rows, expected = cases(args.data, args.split)
    model, ip, op = MODELS[args.provider]
    if args.qwen_tag:
        if args.provider != "qwen":
            ap.error("--qwen-tag applies to local Qwen only")
        model = args.qwen_tag
    n = len(rows)*args.repeat
    print(json.dumps(dict(model=model, split=args.split, requests=n,
                          estimated_usd_at_5k_in_1k_out=n*(ip*5+op)/1000,
                          execute=args.execute)))
    if not args.execute:
        return
    if not args.out:
        ap.error("Provide a dedicated --out cache directory")
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for pair in rows:
        for trial in range(args.repeat):
            fingerprint = hashlib.sha256(json.dumps(
                [model, RUBRIC, pair, trial], sort_keys=True).encode()).hexdigest()
            dest = args.out/(fingerprint+".json")
            if not dest.exists():
                value, version, usage = request_one(args.provider, model, pair)
                result = dict(id=pair["id"], model=model, version=version, trial=trial,
                              usage=usage, valid=False, output=value, labels=[None, None])
                try:
                    result.update(labels=parse(value, pair), valid=True)
                except ValueError as e:
                    result["error"] = str(e)
                with dest.open("x", encoding="utf8") as f:
                    json.dump(result, f, ensure_ascii=False)
            records.append(json.loads(dest.read_text(encoding="utf8")))
    print(json.dumps(summary(records, expected), indent=2))


if __name__ == "__main__":
    main()
