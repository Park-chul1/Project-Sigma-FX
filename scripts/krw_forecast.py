"""Build the USD/KRW next-noon forecasts, event residuals and blind text pairs offline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factor_pipeline.krw_forecast import design, roll, join_events, correct, metrics
from research.fx.fomc import RUBRIC, load_statements, pairs


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(panel, external, statements, out):
    raw = panel/"aligned.csv"
    manifest = json.loads((panel/"manifest.json").read_text(encoding="utf8"))
    if digest(raw) != manifest["panel_sha256"]:
        raise ValueError("Panel checksum mismatch")
    a = pd.read_csv(raw, index_col="date", parse_dates=True).loc["2014":"2025"]
    s = pd.read_csv(external, index_col="date", parse_dates=True).fed_mid
    data = load_statements(statements)
    index, samples = zip(*pairs(data))
    index = pd.DataFrame(index)
    dates = pd.to_datetime(index.query("'2015' <= date < '2026'").date)
    daily = join_events(roll(design(a)), a.index, s, dates)
    if len(dates) != 89 or (daily.rate_bp.dropna() != 0).sum() != 31:
        raise ValueError("The 2015-25 policy series must cover 89 releases and 31 changes")
    scored = correct(daily)
    if len(scored.loc[scored.event]) != 57:
        raise ValueError("Unexpected number of evaluation events")
    result = metrics(scored)
    event_data = daily.loc[daily.event].copy()
    for field in ("n_prior", "calendar", "decision"):
        event_data[field] = scored[field]
    event_data["id"] = event_data.release.dt.strftime("%Y-%m-%d").map(index.set_index("date").id)
    info = dict(
        purpose="Current-vintage next-noon research proxy. No language inference or trading.",
        first="2019-01-01", last="2025-12-31", train_window=252, ridge=10,
        panel_sha256=digest(raw), policy_sha256=digest(external),
        context_sha256=data[0]["sha256"], rubric_sha256=hashlib.sha256(RUBRIC.encode()).hexdigest(),
        history_count=len(daily), test_count=len(scored), n_statements=len(data),
        autocorr={str(lag): float(scored.residual.autocorr(lag)) for lag in [1, 5, 20]},
        main_release_rule="first quote date strictly after announcement, 11:55 ET",
        rates="sparse effective changes checked through event start",
        weekly_rule="Wednesday after week ending Friday", seed=20261212)
    out.mkdir(parents=True, exist_ok=False)
    for name, frame in [("daily", daily), ("events", event_data), ("evaluation", scored)]:
        frame.to_csv(out/(name+".csv"), index_label="date")
    result.to_csv(out/"metrics.csv", index=False)
    index.to_csv(out/"pair_index.csv", index=False)
    (out/"run.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf8")
    (out/"rubric.txt").write_text(RUBRIC, encoding="utf8")
    # Never send the date key, returns, meeting controls or this index to the model.
    with (out/"pairs.jsonl").open("w", encoding="utf8") as f:
        for sample in sorted(samples, key=lambda x: x["id"]):
            f.write(json.dumps(sample, ensure_ascii=False)+"\n")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("panel", "external", "statements", "out"):
        cli.add_argument("--"+option, type=Path, required=True)
    print(run(**vars(cli.parse_args())).head(16).round(5).to_string(index=False))
