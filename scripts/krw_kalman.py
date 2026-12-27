"""Compare annual tuning of continuous or windowed Kalman filters to rolling OLS."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factor_pipeline.krw_kalman import RATIOS, run
from factor_pipeline.krw_subsets import match, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--external', type=Path, help="Restrict to the matching 11-factor calendar")
    parser.add_argument('--first', type=int, default=2016)
    parser.add_argument('--last', type=int, default=2025)
    args = parser.parse_args()
    if args.out.exists() or args.last < args.first:
        parser.error("Use ordered years and a fresh output directory")
    path = args.panel/'aligned.csv'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != json.loads((args.panel/'manifest.json').read_text(encoding='utf8'))['panel_sha256']:
        parser.error("Panel checksum mismatch")
    panel = pd.read_csv(path, index_col='date', parse_dates=True).loc[:str(args.last)]
    calendar = None
    meta = dict(panel_sha256=digest, ratios=RATIOS, first=args.first, last=args.last, window=126,
                purpose='Same-day attribution on observation dates, current vintage', block=20,
                draws=2000, seed=20261212)
    if args.external:
        ext = pd.read_csv(args.external, index_col='date', parse_dates=True)
        calendar = match(prepare(panel, ext)).index
        meta['external_sha256'] = hashlib.sha256(args.external.read_bytes()).hexdigest()
    tables = run(panel, args.first, args.last, calendar)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, frame in tables.items():
        frame.to_csv(args.out/(name+'.csv'), index=False)
    (args.out/'run.json').write_text(json.dumps(meta, indent=2), encoding='utf8')
    m = tables["metrics"]
    print(m.loc[(m.period=='pooled') & ~m.model.str.startswith('omit_'),
                ['model','n','rmse_bp','mae_bp','r2','lo','hi']].round(5).to_string(index=False))


if __name__ == '__main__':
    main()
