"""Offline export/import only. No provider, API key, or submission command."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.fx.phase9_factors import combine, make_packet


def load_packets(root, scope="clock"):
    docs = {
        r["event_id"]: r["text"]
        for r in map(
            json.loads, (root / "texts.jsonl").read_text(encoding="utf8").splitlines()
        )
    }
    idx = pd.read_csv(root / "packet_index.csv", keep_default_na=False).set_index(
        "event_id"
    )
    if not idx.index.is_unique:
        raise ValueError("duplicate document")
    events = pd.read_csv(root / "SigmaFX_Phase9_Events.csv", keep_default_na=False)
    pairs = {}
    for e in events.to_dict("records"):
        if not e["paired"]:
            continue
        key = e["event_id"]
        if scope == "clock" and not idx.loc[key, "clock_no_notice"]:
            continue
        if scope == "text" and idx.loc[key, "revision_check"]:
            continue
        h, p = make_packet(e, docs)
        if h != idx.loc[key, "packet_id"] or h in pairs:
            raise ValueError("review packet checksum")
        pairs[h] = (key, p)
    return pairs


def aggregate(pairs, records):
    groups = defaultdict(dict)
    for r in records:
        if set(r) != {"packet_id", "rater", "scores"}:
            raise ValueError("invalid row")
        h = r["packet_id"]
        if h not in pairs:
            raise ValueError("unknown or excluded packet")
        name = r["rater"]
        if not isinstance(name, str) or not name.strip() or name in groups[h]:
            raise ValueError("invalid rater")
        groups[h][name] = r["scores"]
    if not groups:
        raise ValueError("empty responses")
    rows = []
    for h, votes in groups.items():
        event_id, packet = pairs[h]
        combined = combine(packet, list(votes.values()))
        changes = [
            abs(r[a]["change"])
            for r in votes.values()
            for a in r
            if r[a]["change"] is not None
        ]
        for axis, fields in combined.items():
            for measure, stats in fields.items():
                rows.append(
                    dict(
                        event_id=event_id,
                        packet_id=h,
                        axis=axis,
                        measure=measure,
                        **stats,
                    )
                )
        rows.append(
            {
                "event_id": event_id,
                "packet_id": h,
                "axis": "topic_change_share",
                "measure": "novelty",
                "score": sum(changes) / len(changes) if changes else None,
                "n_valid": len(changes),
                "n_total": len(packet["axes"]) * len(votes),
                "disagreement": None,
            }
        )
    return pd.DataFrame(rows).sort_values(["event_id", "axis", "measure"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("reports/krw/phase9"))
    p.add_argument(
        "--scope",
        choices=["clock", "text", "all"],
        default="clock",
        help="clock excludes revision alerts and unknown current times. text excludes alerts only.",
    )
    p.add_argument("--responses", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    pairs = load_packets(args.root, args.scope)
    if args.responses:
        with args.responses.open(encoding="utf8") as f:
            result = aggregate(pairs, map(json.loads, f))
        result.to_csv(args.out, index=False, mode="x")
        print("annotated", result.packet_id.nunique(), "of", len(pairs))
    else:
        with args.out.open("x", encoding="utf8") as f:
            for h, (_, body) in pairs.items():
                f.write(
                    json.dumps(
                        {"packet_id": h, "input": body},
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
        print(len(pairs), "offline pairs. No model called.")


if __name__ == "__main__":
    main()
