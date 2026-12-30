"""Offline Phase 8 diagnostics. Preserve registered scores and report fallback coverage."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import argparse
import json
import re

import numpy as np
import pandas as pd

DIRECT = "archive_high_direct"
# Published Astra knowledge cutoff on our run date. This split is descriptive only.
KNOWLEDGE_CUTOFF = "2026-05-18"
PAIRS = [
    ("archive_high", "same_inputs"), ("archive_high", "archive_low"),
    ("archive_high", "reference"), (DIRECT, "reference"), (DIRECT, "archive_low_direct"),
    ("archive_high_residual", "same_inputs"), ("extended_high", "extended_inputs"),
    ("narrow_high", "narrow_low")
]


def source_ledger(records, manifest):
    """Link each event to the exact source versions accepted by the replay."""
    catalogue = {item["file"]: item for item in manifest}
    if len(catalogue) != len(manifest):
        raise ValueError("Duplicate source name")
    rows = []
    for rec in records:
        cutoff = datetime.fromisoformat(rec["cutoff"])
        for src in rec["sources"]:
            name = src["file"]
            if name not in catalogue or datetime.fromisoformat(src["available_at"]) > cutoff:
                raise ValueError(f"Missing or unavailable source at {rec['event']}")
            if src.get("current_vintage"):
                scope = "extended_only"
            elif name.startswith(("h10-", "cpi-", "empsit-")):
                scope = "archive_and_extended"
            else:
                scope = "all_arms"
            rows.append(dict(event=rec["event"], cutoff=rec["cutoff"], scope=scope,
                             file=name, available_at=src["available_at"],
                             published_at=src.get("published_at"), published_day=src.get("published_day"),
                             observed_day=src.get("observed_at"), archive_note=src.get("archive_note"),
                             source=catalogue[name]["source"], sha256=catalogue[name]["sha256"]))
    return pd.DataFrame(rows)


def factor_table(data):
    """No outcome labels. Rows with missing values remain visible to the analyst."""
    return pd.DataFrame([dict(event=day, arm=arm, valid=item["valid"], error=item.get("error"),
                              **item.get("values", {}))
                         for day in sorted(data) for arm, item in sorted(data[day].items())])


def recent_scores(rows):
    """Subset of 2026, never pooled into the primary tests."""
    sub = rows[rows.event > KNOWLEDGE_CUTOFF]
    x = sub.groupby("model").agg(n=("event", "size"), n_direction=("brier", "count"),
                                 fallback=("fallback", "sum"), mse=("mse", "mean"),
                                 mae=("mae", "mean"), brier=("brier", "mean"),
                                 qlike=("qlike", "mean"))
    x["rmse"] = np.sqrt(x.pop("mse"))
    return x.reset_index()


def policy_action(text):
    """Read only the announced action, ignoring language about possible future changes."""
    decision = re.findall(r"decided (?:today )?to (raise|lower|keep|maintain) the target range",
                          text, flags=re.I)
    if len(decision) == 1:
        return {"raise": 1, "lower": -1, "keep": 0, "maintain": 0}[decision[0].lower()]
    if not decision and re.search(r"current (?:exceptionally low |0 to 1/4 percent )target range "
                                  r"for the federal funds rate", text, flags=re.I):
        return 0
    raise ValueError("Unrecognized decision in statement")


def event_risk_controls(inputs, outcomes):
    """Exploratory controls using the Phase 4 prior weight of 20 historical ratios."""
    rows, history = [], []
    for rec in inputs:
        day = rec["event"]
        stamp = datetime.fromisoformat(rec["cutoff"])
        label = outcomes[day]
        ready = datetime.fromisoformat(label["label_ready"])
        if ready <= stamp:
            raise ValueError("Label already known at cutoff")
        action = policy_action(rec["full"]["current"])
        baseline = rec["full"]["market"]["ewma_rms_bp"]**2
        known = [(moved, ratio) for when, moved, ratio in history if when <= stamp]
        if day >= "2019":
            for tag in ("meeting_ewma", "decision_ewma"):
                old = [ratio for moved, ratio in known
                       if tag == "meeting_ewma" or moved == bool(action)]
                pred = baseline * (20 + sum(old))/(20 + len(old))
                rows.append(dict(event=day, action=action, model=tag, n_train=len(old),
                                 var_bp2=pred, qlike=np.log(pred)+label["actual_bp"]**2/pred))
        history.append((ready, bool(action), label["actual_bp"]**2 / baseline))
    return pd.DataFrame(rows)


def usage(data):
    rows = []
    for arm in sorted(next(iter(data.values()))):
        subset = [r[arm] for r in data.values()]
        n_in, n_out, reason, cached = 0, 0, 0, 0
        failures = Counter()
        for item in subset:
            u = item["usage"]
            n_in += u.get("input_tokens", 0)
            n_out += u.get("output_tokens", 0)
            reason += (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
            cached += (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
            if not item["valid"]:
                failures[item.get("error", "unknown")] += 1
            elif None in item["values"].values():
                failures["null"] += 1
        rows.append(dict(arm=arm, requested=len(subset), valid=sum(x["valid"] for x in subset),
                         complete=len(subset)-sum(failures.values()), input_tokens=n_in,
                         cached_tokens=cached, output_tokens=n_out, reasoning_tokens=reason,
                         uncached_batch_usd=(4*n_in+20*n_out)/1e6,
                         errors=json.dumps(failures, sort_keys=True)))
    return pd.DataFrame(rows)


def compare(rows, outcomes):
    """Post-hoc influence checks. All deltas are candidate minus comparator."""
    results = []
    for model, control in PAIRS:
        a = rows[rows.model == model].set_index("event").sort_index()
        b = rows[rows.model == control].set_index("event").sort_index()
        if not a.index.is_unique or not a.actual_bp.equals(b.actual_bp) or a.empty:
            raise ValueError("Mismatched evaluation dates or labels")
        short = np.array([(pd.Timestamp(outcomes[d]["end"])-pd.Timestamp(outcomes[d]["start"])).days==1
                          for d in a.index])
        for period, win in (("2019-25", a.index < "2026"), ("2026", a.index >= "2026")):
            valid = (~a.fallback & ~b.fallback).to_numpy()
            for name, mask in (("all", win), ("both_valid", win & valid), ("one_day", win & short)):
                for loss in ("mse", "brier", "qlike"):
                    dif = (a[loss]-b[loss]).loc[mask].dropna()
                    if len(dif)<2:
                        continue
                    yr = dif.groupby(dif.index.str[:4]).mean()
                    leave = (dif.sum()-dif)/(len(dif)-1)
                    results.append(dict(model=model, control=control, period=period, subset=name,
                                        loss=loss, n=len(dif), delta=dif.mean(), wins=int((dif<0).sum()),
                                        ties=int((dif==0).sum()), better_years=int((yr<0).sum()),
                                        n_years=len(yr), min_leave_one_out=leave.min(),
                                        max_leave_one_out=leave.max(), best_event=dif.idxmin(),
                                        worst_event=dif.idxmax()))
    return pd.DataFrame(results)


def review(folder):
    results = folder/"results"
    forecasts = pd.read_csv(results/"events.csv")
    data = json.loads((results/"validated.json").read_text())
    outcomes = json.loads((folder/"outcomes.json").read_text())
    inputs = json.loads((folder/"inputs.json").read_text())
    manifest = json.loads((folder/"sources.json").read_text())
    links = source_ledger(inputs, manifest)
    u, d = usage(data), compare(forecasts, outcomes)
    links.to_csv(results/"source_ledger.csv", index=False)
    factor_table(data).to_csv(results/"factors.csv", index=False)
    recent_scores(forecasts).to_csv(results/"post_cutoff_descriptive.csv", index=False)
    event_risk_controls(inputs, outcomes).to_csv(results/"risk_controls.csv", index=False)
    u.to_csv(results/"usage.csv", index=False)
    d.to_csv(results/"sensitivity.csv", index=False)
    print(u.to_string(index=False))
    print(d.loc[(d.subset=="all") & (d.period=="2019-25")].round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/krw/phase8"))
    review(parser.parse_args().out)
