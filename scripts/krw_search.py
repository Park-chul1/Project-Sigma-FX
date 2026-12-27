"""Exhaustive annual walk-forward study. Run from the repository root."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factor_pipeline.krw_search import FACTORS, SETS, WINDOWS, search
from factor_pipeline.krw_subsets import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start-year", type=int, default=2021)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--clock", default="same",
                        choices=["same", "matched-same", "matched-prior", "lag-all"])
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new report directory")
    panel = args.panel / "aligned.csv"
    meta = json.loads((args.panel / "manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(panel.read_bytes()).hexdigest() != meta["panel_sha256"]:
        parser.error("Panel checksum mismatch")
    raw = pd.read_csv(panel, index_col="date", parse_dates=True)
    ext = pd.read_csv(args.external, index_col="date", parse_dates=True)
    clock = "same" if args.clock == "lag-all" else args.clock
    data = prepare(raw, ext, clock)
    if args.clock == "lag-all":
        # Test stale information on the H.10 grid, before any complete-case filtering.
        cols = [*FACTORS, "flow"]
        data[cols] = data[cols].shift()
    scores, policies, effects, daily = search(data, args.start_year, args.end_year)
    info = {
        "panel_sha256": meta["panel_sha256"],
        "external_sha256": hashlib.sha256(args.external.read_bytes()).hexdigest(),
        "cnh_input": "published changes in bp" if "usd_cnh_change_bp" in ext else "daily prices",
        "clock": args.clock, "panel_lag": meta["prior_close_lag"],
        "windows": WINDOWS, "factors": FACTORS, "subsets": len(SETS),
        "evaluation_dates": [str(d.date()) for d in (daily.index[0], daily.index[-1])],
        "n": len(daily), "history_start": str(policies.prior_start.min().date()),
        "criterion": "Minimum prior pooled RMSE, fewer factors, then shorter window",
        "bootstrap": {"draws": 2000, "block": 20, "seed": 20261212},
        "purpose": "Historical study using current vintages. No reconstruction of release timestamps.",
    }
    args.out.mkdir(exist_ok=False, parents=True)
    scores.to_csv(args.out / "subsets.csv", index=False)
    policies.to_csv(args.out / "walk_forward.csv", index=False)
    effects.to_csv(args.out / "effects.csv", index=False)
    daily.to_csv(args.out / "errors.csv")
    (args.out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info["history_start"], "->", info["evaluation_dates"], len(daily))
    print(policies.loc[policies.year == "pooled", ["policy", "rmse_bp", "mae_bp", "r2",
                                                    "delta_rmse_bp"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
