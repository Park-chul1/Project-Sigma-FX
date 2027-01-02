"""Retrospective event windows. Never read this output as features."""

import argparse
from hashlib import sha256
from pathlib import Path

import openpyxl
import pandas as pd

TABS = {
    "statement": "Statements",
    "press": "Press Conferences",
    "combined": "Monetary Events",
    "minutes": "Minutes",
}
LABELS = ["UST2Y", "DXY"]
SCORE_FIELDS = [
    "action_bp",
    "guidance",
    "guidance_diff",
    "usd_pressure",
    "novelty",
    "uncertainty",
    "krw_risk",
]
BOOK_HASH = "5feac163a18b67d403b65007df31ee17d4e99c5d05d823f828908bb74b265bae"


def windows(path):
    if sha256(path.read_bytes()).hexdigest() != BOOK_HASH:
        raise ValueError("Different USMPD vintage. Review before mixing vintages.")
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    tables = {}
    for k, sheet in TABS.items():
        vals = iter(book[sheet].values)
        z = pd.DataFrame(vals, columns=next(vals)).dropna(subset=["date_time"])
        z = z.loc[z.date_time.dt.year.between(2014, 2026)].copy()
        z["event"] = z.date_time.dt.strftime("%Y-%m-%d")
        if z.event.duplicated().any():
            raise ValueError("ambiguous release")
        tables[k] = z.set_index("event")
    book.close()
    return tables


def communications(tables, days, raw=None, frozen=None):
    """Use the SF Fed release time. Conference transcript completion time stays unknown."""
    if frozen is not None:
        meta = pd.read_csv(frozen, keep_default_na=False).set_index("event_id")
        if not meta.index.is_unique:
            raise ValueError("duplicate document")
    rows = []
    for k, series in [("press", "FED_PRESS"), ("minutes", "FED_MINUTES")]:
        for d, r in tables[k].iterrows():
            day = d if k == "press" else max(x for x in ["2013-12-18", *days] if x < d)
            if k == "press" and d not in days:
                raise ValueError("unmatched press conference")
            url = "https://www.federalreserve.gov/" + (
                "mediacenter/files/FOMCpresconf" + day.replace("-", "") + ".pdf"
                if k == "press"
                else "monetarypolicy/fomcminutes" + day.replace("-", "") + ".htm"
            )
            key = series + "_" + d
            if raw:
                p = raw / (key + Path(url).suffix)
                digest = sha256(p.read_bytes()).hexdigest()
            else:
                if meta.loc[key, "source"] != url:
                    raise ValueError("changed document")
                digest = meta.loc[key, "sha256"]
            stamp = r.date_time.tz_localize("America/New_York")
            rows.append(
                {
                    "event_id": key,
                    "series": series,
                    "local_date": d,
                    "meeting_end": day,
                    "local_time": stamp.isoformat(),
                    "utc": stamp.tz_convert("UTC").isoformat(),
                    "kst": stamp.tz_convert("Asia/Seoul").isoformat(),
                    "source": url,
                    "sha256": digest,
                    "clock_source": "USMPD",
                    "usage": "metadata_only",
                    "document_available_at": "",
                }
            )
    return pd.DataFrame(rows).sort_values("utc")


def comparison(scores, tables, regular):
    """Common dates for all windows. Compare absolute responses only for magnitude scores."""
    columns = {}
    for k in ["statement", "press", "combined"]:
        for field in LABELS:
            columns[k + "_" + field] = tables[k][field].reindex(regular)
    y = pd.DataFrame(columns).dropna()
    metrics = []
    for arm, g in scores.groupby("arm"):
        if g.event.duplicated().any():
            raise ValueError("duplicate score")
        z = g.set_index("event").reindex(y.index)
        v = y.join(z[SCORE_FIELDS]).dropna()
        for lo, hi in [("2019", "2025"), ("2019", "2021"), ("2022", "2025")]:
            sample = v[
                v.index.str[:4].isin([str(n) for n in range(int(lo), int(hi) + 1)])
            ]
            for score in SCORE_FIELDS:
                for field in LABELS:
                    mag = score in {"novelty", "uncertainty"}
                    row = {
                        "arm": arm,
                        "period": lo + "-" + hi,
                        "score": score,
                        "label": field,
                        "absolute_response": mag,
                        "n": len(sample),
                    }
                    for k in ["statement", "press", "combined"]:
                        label = sample[k + "_" + field]
                        row[k] = (
                            sample[score]
                            .rank()
                            .corr((label.abs() if mag else label).rank())
                        )
                    metrics.append(row)
    return pd.DataFrame(metrics)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("reports/krw/phase9"))
    p.add_argument("--snapshot", type=Path)
    args = p.parse_args()
    base = args.snapshot or Path("data/phase9/labels")
    t = windows(base / "USMPD.xlsx")
    dates = (
        pd.read_csv(args.out / "SigmaFX_Phase9_Events.csv")
        .query("series=='FOMC'")
        .set_index("local_date")
    )
    for d, r in dates.iterrows():
        if (
            t["statement"]
            .loc[d, "date_time"]
            .tz_localize("America/New_York")
            .isoformat()
            != r.local_time
        ):
            raise ValueError("mismatched clock " + d)
    extra = communications(
        t,
        dates.index,
        raw=None if args.snapshot else Path("data/phase9/raw/fed"),
        frozen=base / "Fed_communications.csv" if args.snapshot else None,
    )
    extra.to_csv(args.out / "Fed_communications.csv", index=False, mode="x")
    regular = dates.loc[
        (dates.emergency == 0)
        & dates.index.str[:4].isin([str(i) for i in range(2019, 2026)])
    ].index
    if t["statement"].loc[regular, "Unscheduled"].sum() != 0:
        raise ValueError("unscheduled")
    scores = pd.read_csv(args.out / "legacy_scores.csv")
    actions = pd.read_csv(args.out / "FOMC_action.csv")
    scores = scores.merge(actions, on="event", validate="many_to_one")
    stats = comparison(scores, t, regular)
    stats.to_csv(args.out / "SF_window_diagnostics.csv", index=False, mode="x")
    print(extra.series.value_counts(), len(dates), "statement clocks matched")
    print(
        stats.query(
            "period=='2019-2025' and score in ['guidance','guidance_diff','usd_pressure']"
        )
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
