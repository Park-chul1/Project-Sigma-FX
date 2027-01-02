"""Build private research inputs and separate post-release diagnostics. No provider/API calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.fx.phase9_factors import (
    bok_target_bp,
    make_packet,
    novelty,
    prior_z,
    reported_value,
    target_bounds_bp,
)


def dump(path, rows):
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def assemble(events, docs, audit, out):
    df = pd.DataFrame(events)
    if df.event_id.duplicated().any() or df.duplicated(["series", "local_date"]).any():
        raise ValueError("duplicate release")
    if set(docs) != set(df.loc[df.text_present == 1, "event_id"]):
        raise ValueError("text universe")
    if not df.local_date.is_monotonic_increasing:
        raise ValueError("unsorted events")
    last = {}
    for e in events:
        if not e["text_present"]:
            continue
        old = last.get(e["series"])
        if (old is None and e["previous_document"]) or (
            old is not None
            and (
                e["previous_document"] != old["event_id"]
                or e["previous_date"] != old["local_date"]
            )
        ):
            raise ValueError("nonadjacent pair")
        last[e["series"]] = e
    flagged = {e["event_id"] for e in events if "revision_notice_review" in e["notes"]}
    pairs = []
    lookup = []
    for e in events:
        if not e["previous_document"]:
            continue
        h, p = make_packet(e, docs)
        risk = e["event_id"] in flagged or e["previous_document"] in flagged
        lookup.append(
            {
                "event_id": e["event_id"],
                "packet_id": h,
                "series": e["series"],
                "local_date": e["local_date"],
                "previous_document": e["previous_document"],
                "gap_days": (
                    pd.Timestamp(e["local_date"]) - pd.Timestamp(e["previous_date"])
                ).days,
                "lexical_novelty": novelty(p["previous_text"], p["current_text"]),
                "revision_check": int(risk),
                "has_clock": e["has_clock"],
            }
        )
        # Reconstruct prompts with make_packet. Keep dates, labels and model results outside the prompt.
        pairs.append(h)
    if len(set(pairs)) != len(pairs):
        raise ValueError("duplicate packet")
    pairs = pd.DataFrame(lookup)
    pairs["novelty_z"] = (
        pairs.lexical_novelty.where(pairs.revision_check.eq(0))
        .groupby(pairs.series)
        .transform(prior_z)
    )
    pairs["clock_no_notice"] = (
        pairs.has_clock.eq(1) & pairs.revision_check.eq(0)
    ).astype(int)
    df["paired"] = df.event_id.isin(pairs.event_id).astype(int)
    df["status"] = np.select(
        [df.text_present.eq(0), df.has_clock.eq(0)],
        ["calendar_only", "text_date_only"],
        default="text_and_clock",
    )
    df["kst_shared_day"] = np.where(
        df.has_clock, df.kst.str[:10].duplicated(keep=False).astype(int), np.nan
    )
    df["revision_review"] = df.notes.str.contains("revision_notice_review").astype(int)
    df["clock_no_notice"] = df.event_id.isin(
        pairs.loc[pairs.clock_no_notice.eq(1), "event_id"]
    ).astype(int)
    df["simultaneous"] = np.where(
        df.has_clock, df.utc.duplicated(keep=False).astype(int), np.nan
    )
    df["year"] = df.local_date.str[:4]
    out.mkdir(parents=True, exist_ok=False)
    candidates = df.loc[df.clock_no_notice.eq(1)].copy()
    candidates["kst_day"] = candidates.kst.str[:10]
    grouped = candidates.groupby("utc").agg(
        kst=("kst", "first"),
        kst_day=("kst_day", "first"),
        events=("event_id", "size"),
        members=("event_id", "|".join),
        simultaneous=("simultaneous", "max"),
    )
    grouped["day_cluster_size"] = grouped.groupby("kst_day").events.transform("sum")
    grouped.to_csv(out / "candidate_windows.csv")
    print(len(grouped), "distinct times on", grouped.kst_day.nunique(), "Korean dates")
    bounds = pd.DataFrame(
        [
            (k[5:], *target_bounds_bp(v))
            for k, v in docs.items()
            if k.startswith("FOMC_")
        ],
        columns=["event", "lower_bp", "upper_bp"],
    ).sort_values("event")
    bounds["action_bp"] = bounds.upper_bp.diff()
    bounds.to_csv(out / "FOMC_action.csv", index=False)
    bok = pd.DataFrame(
        [(k[4:], *bok_target_bp(v)) for k, v in docs.items() if k.startswith("BOK_")],
        columns=["event", "old_bp", "new_bp"],
    ).sort_values("event")
    if not (bok.old_bp.iloc[1:] == bok.new_bp.shift().iloc[1:]).all():
        raise ValueError("BOK rate history inconsistent")
    bok["action_bp"] = bok.new_bp - bok.old_bp
    bok.to_csv(out / "BOK_action.csv", index=False)
    macro = pd.DataFrame(
        [
            (
                e["event_id"],
                *reported_value(e["series"], docs[e["event_id"]]),
                int("revision_notice_review" in e["notes"]),
            )
            for e in events
            if e["series"] in ["CPI", "NFP", "PCE"]
        ],
        columns=["event_id", "measure", "reported", "precision", "revision_review"],
    )
    macro["prior_z"] = (
        macro.reported.where(macro.revision_review.eq(0))
        .groupby(macro.measure)
        .transform(prior_z)
    )
    macro.to_csv(out / "macro_controls.csv", index=False)
    df["text_sha256"] = df.event_id.map(
        {k: hashlib.sha256(v.encode("utf8")).hexdigest() for k, v in docs.items()}
    )
    df.to_csv(out / "SigmaFX_Phase9_Events.csv", index=False, encoding="utf-8-sig")
    pairs.to_csv(out / "packet_index.csv", index=False)
    dump(
        out / "texts.jsonl",
        [{"event_id": k, "text": v} for k, v in sorted(docs.items())],
    )
    pd.DataFrame(audit, columns=["local_date", "reason", "url"]).to_csv(
        out / "excluded.csv", index=False
    )
    z = df.groupby(["series", "year"]).agg(
        events=("event_id", "size"),
        documents=("text_present", "sum"),
        with_clock=("has_clock", "sum"),
        paired=("paired", "sum"),
        revision_review=("revision_review", "sum"),
    )
    z.to_csv(out / "coverage.csv")
    print(z.groupby(level=0).sum())
    print(
        "pairs",
        len(pairs),
        "review flags",
        int(pairs.revision_check.sum()),
        "same KST day",
        df.kst_shared_day.sum(),
    )
    gaps = sorted(
        set(pd.period_range("2014-01", "2026-12", freq="M").astype(str))
        - set(df.loc[df.series == "KR_TRADE", "local_date"].str[:7])
    )
    pd.DataFrame({"unverified_kr_trade_publication_month": gaps}).to_csv(
        out / "trade_gaps.csv", index=False
    )


def diagnosis(out, legacy, jk):
    # JK data are outcomes in a retrospective cross-check, never predictors.
    f = pd.read_csv(legacy).query("arm in ['archive_low','archive_high']").copy()
    f = f[
        [
            "event",
            "arm",
            "guidance",
            "usd_pressure",
            "krw_risk",
            "novelty",
            "uncertainty",
        ]
    ].sort_values(["arm", "event"])
    if f.duplicated(["event", "arm"]).any():
        raise ValueError("duplicate score")
    f["guidance_diff"] = f.groupby("arm").guidance.diff().round(10)
    f["guidance_prior_z"] = f.groupby("arm").guidance.transform(prior_z)
    f.to_csv(out / "legacy_scores.csv", index=False)
    shocks = pd.read_csv(jk)
    shocks = shocks.loc[shocks.Event.str.startswith("FOMC Rate Decision")].copy()
    shocks["event"] = shocks.start.str[:10]
    shocks = shocks[shocks.event.isin(f.event)].copy()
    cols = ["MP1", "FF4", "ED4", "TFUT02", "SP500"]
    y = shocks[["event", "start"] + cols].sort_values("event")
    if y.event.duplicated().any():
        raise ValueError("ambiguous JK label")
    dates = (
        pd.read_csv(out / "SigmaFX_Phase9_Events.csv")
        .query("series=='FOMC'")
        .set_index("local_date")
    )
    if set(f.event) != set(dates.index):
        raise ValueError("mismatched FOMC universe")
    for r in y.itertuples():
        if dates.loc[r.event, "local_time"][11:16] != r.start[11:16]:
            raise ValueError("unmatched JK timestamp " + r.event)
    y.to_csv(out / "JK_post_release_labels.csv", index=False)
    df = f.merge(y, on="event", how="left", validate="many_to_one")
    metrics = []
    for (arm, window), v in [
        ((a, w), g)
        for a, g in df.groupby("arm")
        for w in (
            "2019-25",
            "regular_2019-25",
            "regular_2019-21",
            "regular_2022-25",
            "2026_partial",
        )
    ]:
        lo, hi = (
            {
                "regular_2019-21": ("2019", "2022"),
                "regular_2022-25": ("2022", "2026"),
                "2026_partial": ("2026", "2027"),
            }
        ).get(window, ("2019", "2026"))
        t = v[(v.event >= lo) & (v.event < hi)].copy()
        if window.startswith("regular"):
            t = t[~t.event.isin(["2020-03-03", "2020-03-15"])]
        for factor in [
            "guidance",
            "guidance_diff",
            "usd_pressure",
            "novelty",
            "uncertainty",
        ]:
            for label in cols:
                z = t[[factor, label]].dropna().copy()
                mag = factor in {"uncertainty", "novelty"}
                if mag:
                    z[label] = z[label].abs()
                rho = z.rank().corr().iloc[0, 1]
                metrics.append(
                    {
                        "arm": arm,
                        "window": window,
                        "factor": factor,
                        "target": label,
                        "absolute_target": mag,
                        "n": len(z),
                        "spearman": rho,
                    }
                )
    pd.DataFrame(metrics).to_csv(out / "exploratory_correlations.csv", index=False)
    print("JK linked", len(y), "nonmissing", y[cols].count().to_dict())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("reports/krw/phase9"))
    p.add_argument(
        "--snapshot", type=Path, help="Offline packet with saved events and texts"
    )
    args = p.parse_args()
    if args.snapshot:
        s = args.snapshot
        fields = [
            "event_id",
            "series",
            "local_date",
            "zone",
            "local_time",
            "utc",
            "kst",
            "clock_source",
            "emergency",
            "text_present",
            "has_clock",
            "previous_document",
            "previous_date",
            "source",
            "calendar",
            "sha256",
            "notes",
        ]
        events = pd.read_csv(s / "SigmaFX_Phase9_Events.csv", keep_default_na=False)[
            fields
        ].to_dict("records")
        docs = {
            r["event_id"]: r["text"]
            for r in map(json.loads, (s / "texts.jsonl").read_text().splitlines())
        }
        for r in pd.read_csv(
            s / "SigmaFX_Phase9_Events.csv", keep_default_na=False
        ).itertuples():
            if (
                r.text_present
                and hashlib.sha256(docs[r.event_id].encode()).hexdigest()
                != r.text_sha256
            ):
                raise ValueError("changed text " + r.event_id)
        audit = pd.read_csv(s / "excluded.csv").values.tolist()
        legacy, jk = s / "legacy_scores.csv", s / "fomc_surprises_jk.csv"
    else:
        from research.fx.phase9_events import build

        base = Path("data/phase9")
        jk = base / "labels/fomc_surprises_jk.csv"
        events, docs, audit = build(
            Path("data/phase8/raw"), base / "raw", base / "raw/trade/kr_trade.csv", jk
        )
        legacy = Path("reports/krw/phase8/results/factors.csv")
    assemble(events, docs, audit, args.out)
    diagnosis(args.out, legacy, jk)


if __name__ == "__main__":
    main()
