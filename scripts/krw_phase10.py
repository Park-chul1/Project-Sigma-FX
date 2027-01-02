"""Replay the archived Phase 10 extracts locally, without downloads or API calls."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.fx import phase10_consensus as rates
from research.fx import phase10_ndf as ndf


def replay(root, out):
    meetings = pd.read_csv(root / "meetings.csv")
    macro = rates.macro_events(
        pd.read_csv(root / "survey.csv"), pd.read_csv(root / "releases.csv")
    )
    inputs = rates.prior_close(meetings, pd.read_csv(root / "effr.csv"), macro)
    labels = rates.outcomes(inputs, meetings, pd.read_csv(root / "ny_noon.csv"))
    forecasts = rates.walk_forward(inputs, labels)
    metrics, correlations = rates.evaluate(forecasts, labels)
    tape = pd.read_csv(root / "ndf_seconds.csv.gz")
    prices = ndf.event_prices(tape)
    reaction, delay = ndf.reaction_tables(prices, macro)
    profile, clock = ndf.clock_test(prices)
    outputs = {
        "prior_close": forecasts,
        "outcomes": labels,
        "macro_releases": macro,
        "walk_forward": metrics,
        "associations": correlations,
        "ndf_windows": prices,
        "ndf_reaction": reaction,
        "matched_delays": delay,
        "clock_by_quarter": profile,
        "clock_test": clock,
    }
    out.mkdir(parents=True, exist_ok=False)
    for name, frame in outputs.items():
        frame.to_csv(
            out / (name + ".csv"),
            index=False,
            float_format="%.10g",
            encoding="utf-8-sig",
        )
    print(f"{len(inputs)} meetings, {len(macro)} releases, {len(prices)} NDF windows")
    print(metrics.round(4).to_string(index=False))
    print(clock.round(4).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory of extracted research inputs",
    )
    cli.add_argument("--out", type=Path, default=Path("reports/krw/phase10"))
    opts = cli.parse_args()
    replay(opts.input, opts.out)
