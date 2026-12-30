"""Phase 8. Prepare/score offline, submit only with the explicit submit command."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from factor_pipeline.krw_pit import walk, evaluate, calibration
from research.fx import pit_fomc as pit
from research.fx.astra_pit import ARMS, MAX_USD, MODEL, compact, digest, ingest, plan

REQUESTS = "SigmaFX_Astra_Phase8.jsonl"


def serialize(rows):
    return "".join(compact(row)+"\n" for row in rows).encode()


def save(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)


def score(folder, records, outcomes, outputs=None):
    results, cost = None, None
    if outputs:
        results, cost = ingest(records, (line for f in outputs for line in f.read_text().splitlines()
                                        if line.strip()))
    rows = walk(records, outcomes, results)
    summary, contrasts = evaluate(rows)
    folder.mkdir(exist_ok=False, parents=True)
    if results:
        save(folder/"validated.json", results)
        quality = []
        for arm in ARMS:
            subset = [item[arm] for item in results.values()]
            quality.append(dict(arm=arm, n=len(subset), valid=sum(x["valid"] for x in subset)))
        save(folder/"audit.json", dict(quality=quality, estimated_usd_uncached=cost))
        calibration(rows, results).to_csv(folder/"calibration.csv", index=False)
        print(quality, "estimated USD", cost)
    for name, frame in (("events", rows), ("metrics", summary), ("tests", contrasts)):
        frame.to_csv(folder/(name+".csv"), index=False)
    print(summary.round(5).to_string(index=False))


def prepare(raw, out):
    index = list(pit.inventory(raw))
    panel = pit.market(raw)
    history = pit.prior_closes(raw)
    records, outcomes = [], {}
    for record, future in pit.replay(raw, panel):
        records.append(pit.extended(record, history))
        outcomes[record["event"]] = future
    if len(outcomes) != 105 or len({x["start"] for x in outcomes.values()}) != 105:
        raise ValueError("Missing or colliding events")
    requests, reserve = plan(records)
    data = serialize(requests)
    issues = {s["file"] for r in records for s in r["sources"] if s.get("archive_note")}
    mismatch = panel[panel.file.str[4:12] != panel.published_day.str.replace("-", "")]
    manifest = dict(model=MODEL, arms=ARMS, n_statements=len(pit.DATES),
                    events=len(records), n_requests=len(requests), reserve_usd=reserve,
                    max_usd=MAX_USD, submitted=False, request_sha256=sha256(data).hexdigest(),
                    inputs_sha256=digest(records), labels_sha256=digest(outcomes),
                    n_h10_weeks=len(pit.release_dates(raw)), h10_date_disagreements=mismatch.file.nunique(),
                    n_quotes=len(panel), unique_quote_dates=panel.index.nunique(), bls_files_with_notices=len(issues),
                    gap_days=[min(r["full"]["market"]["krw_quote_age_days"] for r in records),
                              max(r["full"]["market"]["krw_quote_age_days"] for r in records)])
    out.mkdir(exist_ok=False, parents=True)
    save(out/"sources.json", index)
    save(out/"inputs.json", records)
    save(out/"outcomes.json", outcomes)
    save(out/"plan.json", manifest)
    (out/REQUESTS).write_bytes(data)
    print(manifest)
    score(out/"baselines", records, outcomes)


def verify(out):
    records, outcomes, info = (json.loads((out/f).read_text()) for f in
                               ("inputs.json", "outcomes.json", "plan.json"))
    rows, reserve = plan(records)
    data = serialize(rows)
    if (digest(records) != info["inputs_sha256"] or digest(outcomes) != info["labels_sha256"]
            or (out/REQUESTS).read_bytes() != data or reserve != info["reserve_usd"]
            or sha256(data).hexdigest() != info["request_sha256"]):
        raise ValueError("Research packet changed")
    return records, outcomes, info


def api():
    from openai import OpenAI
    if not os.environ.get("OPENAI_API_KEY"):
        from dotenv import dotenv_values
        key = dotenv_values(".env", interpolate=False).get("OPENAI_API_KEY")
    else:
        key = os.environ["OPENAI_API_KEY"]
    if not key:
        raise SystemExit("Set OPENAI_API_KEY locally or use the OpenAI Batch dashboard.")
    return OpenAI(api_key=key, base_url="https://api.openai.com/v1", max_retries=0)


def submit(out):
    _, _, info = verify(out)
    client = api()
    # Persist before the first paid submission. A network timeout never triggers an automatic retry.
    marker = out/"submission.json"
    if marker.exists() or (out/"batch_id.txt").exists():
        raise SystemExit("Submission already attempted. Reconcile dashboard before any further action.")
    save(marker, {"sha256": info["request_sha256"], "reserve_usd": info["reserve_usd"]})
    with (out/REQUESTS).open("rb") as stream:
        uploaded = client.files.create(file=stream, purpose="batch")
    batch = client.batches.create(input_file_id=uploaded.id, endpoint="/v1/responses",
                                  completion_window="24h", metadata={"study":info["request_sha256"]})
    with (out/"batch_id.txt").open("x") as f:
        f.write(batch.id)
    print(batch.id, batch.status, flush=True)


def wait(out):
    records, outcomes, _ = verify(out)
    client = api()
    while True:
        batch = client.batches.retrieve((out/"batch_id.txt").read_text().strip())
        print(batch.status, batch.request_counts, flush=True)
        if batch.status in ("expired", "failed", "cancelled", "completed"):
            break
        sleep(60)
    files = []
    for name, file_id in [("output", batch.output_file_id), ("error", batch.error_file_id)]:
        if file_id:
            dest = out/(name+".jsonl")
            if not dest.exists():
                body = client.files.content(file_id).content
                with dest.open("xb") as f:
                    f.write(body)
            files.append(dest)
    if not files or batch.status != "completed":
        raise SystemExit("Incomplete batch. Inspect dashboard and saved files. No resubmission.")
    score(out/"results", records, outcomes, files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["download", "prepare", "submit", "wait", "score"])
    parser.add_argument("--raw", type=Path, default=Path("data/phase8/raw"))
    parser.add_argument("--out", type=Path, default=Path("reports/krw/phase8"))
    parser.add_argument("--outputs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.mode == "download":
        pit.download(args.raw)
    elif args.mode == "prepare":
        prepare(args.raw, args.out)
    elif args.mode == "submit":
        submit(args.out)
    elif args.mode == "wait":
        wait(args.out)
    else:
        if not args.outputs:
            parser.error("score needs --outputs")
        records, outcomes, _ = verify(args.out)
        score(args.out/"results", records, outcomes, args.outputs)


if __name__ == "__main__":
    main()
