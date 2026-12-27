"""Exercise the data-to-model handoff in a fresh directory without market data."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from research.fx.prepare import FX, US


ROOT = Path(__file__).resolve().parents[1]


def test_offline_panel_to_dashboard(tmp_path):
    rng = np.random.default_rng(410)
    dates = pd.bdate_range("2019-07-01", periods=480, name="date")
    folder = tmp_path / "data" / "fx"

    def save(name, columns):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns, index=dates).to_csv(path)

    def noise():
        return rng.normal(size=len(dates))

    save("raw/test/h10.csv", {k: 100 + noise() for k in FX})
    save("raw/test/us.csv", {k: 10 + noise() for k in US})
    save("imports/ecos/yields.csv", {"kr3y": 3 + noise() / 10})
    save("imports/krx/flows.csv", {"foreign_net": noise()})
    chips, market = noise() / 100, noise() / 100
    save("derived/crsp/us_chips.csv", {
        "semi_ret": chips, "market_ret": market,
        "semi_excess": chips - market, "n_semi": 14,
    })

    def run(script, *args):
        subprocess.run([sys.executable, ROOT / script, *args], cwd=tmp_path, check=True)

    panel = folder / "derived/test"
    run("research/fx/prepare.py", "--folder", folder, "--snapshot", "test", "--out", panel)
    reports = tmp_path / "reports"
    for window, name in [(63, "w63-release"), (126, "main-release"), (252, "w252-release")]:
        run("scripts/run_krw.py", "--panel", panel, "--window", str(window),
            "--no-bootstrap", "--out", reports / name)

    desk = reports / "KRW_Factor_Desk.html"
    run("scripts/build_krw_desk.py", "--root", reports, "--panel", panel, "--out", desk)
    frame = pd.read_csv(reports / "main-release/matched_six_seoul.csv")
    html = desk.read_text(encoding="utf-8")
    (_, rows, meta), _ = json.JSONDecoder().raw_decode(html.split("const [keys,raw,s]=", 1)[1])
    assert len(rows) == len(frame) > 0
    assert meta["last_input"] == frame.date.iloc[-1]
    assert [row[0] for row in rows] == frame.date.tolist()
