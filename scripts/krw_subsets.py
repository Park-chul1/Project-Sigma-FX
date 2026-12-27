"""Compare the 32 extensions of the matched USD/KRW six-factor model locally."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factor_pipeline.krw_subsets import MARKETS, prepare, study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True, help="Verified aligned.csv directory")
    parser.add_argument("--external", type=Path, required=True, help="Daily quotes and policy levels")
    parser.add_argument("--out", type=Path, required=True, help="A new local output directory")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--test-start", default="2025-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--window", type=int, default=126)
    parser.add_argument("--clock", choices=["same", "matched-same", "matched-prior"], default="same",
                        help="Matched runs require both current and previous H.10 market readings")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    path = args.panel / "aligned.csv"
    manifest = json.loads((args.panel / "manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest["panel_sha256"]:
        parser.error("Input digest mismatch")
    panel = pd.read_csv(path, index_col="date", parse_dates=True)
    external = pd.read_csv(args.external, index_col="date", parse_dates=True)
    data = prepare(panel, external, args.clock)
    scores, annual, effects, daily, info = study(
        data, args.start, args.test_start, args.end, args.window
    )
    info.update(panel_sha256=digest, external_sha256=hashlib.sha256(args.external.read_bytes()).hexdigest(),
                market_clock=args.clock, clock_factors=list(MARKETS), panel_lag=manifest["prior_close_lag"],
                purpose="Retrospective attribution with rolling coefficients, not a trading forecast")
    args.out.mkdir(parents=True, exist_ok=False)
    scores.to_csv(args.out / "subsets.csv")
    annual.to_csv(args.out / "annual.csv")
    effects.to_csv(args.out / "contributions.csv")
    daily.to_csv(args.out / "errors.csv")
    (args.out / "run.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    print("Selected on pre-test RMSE:", info["selected"])
    print(scores.loc[scores.selected | (scores.index == "base")].round(5).to_string())
    print("Selected minus base test RMSE, 95% paired interval:", info["test_delta_rmse_bp_ci95"])


if __name__ == "__main__":
    main()
