"""Blind change detection controls; a correct answer must include verifiable spans."""
import itertools
import json
import re

AXES = ("inflation", "labor")
# Synthetic, unambiguous contrasts. They are neither Fed data nor a human gold set.
LEVELS = (
    ("Price pressures eased.", "Price pressures were stable.", "Price pressures intensified."),
    ("Employment weakened.", "Employment was steady.", "Employment strengthened."),
)


def checks():
    for i, (a, b) in enumerate(itertools.product(range(3), repeat=2)):
        prev = LEVELS[0][1]+" "+LEVELS[1][1]
        curr = LEVELS[0][a]+" "+LEVELS[1][b]
        yield dict(id="test%02d" % i, previous=prev, current=curr), (a-1, b-1)
    extras = [
        ("Inflation remained elevated.", "Inflation remained high.", (0, None)),
        ("Hiring accelerated.", "Hiring did not accelerate. It slowed markedly.", (None, -1)),
        ("Prices rose faster. Employment increased.", "No assessment is available.", (None, None)),
    ]
    for i, (prev, curr, y) in enumerate(extras, start=9):
        yield dict(id="test%02d" % i, previous=prev, current=curr), y


def parse(text, pair):
    obj = json.loads(text)
    if not isinstance(obj, dict) or set(obj) != set(AXES):
        raise ValueError("Unexpected fields")
    changes = []
    for axis in AXES:
        v = obj[axis]
        if not isinstance(v, dict) or set(v) != {"change", "previous", "current"}:
            raise ValueError("Invalid evidence fields")
        y = v["change"]
        if y is not None and (type(y) is not int or y not in (-1, 0, 1)):
            raise ValueError("Invalid change")
        for key in ("previous", "current"):
            span = v[key]
            if (not isinstance(span, str) or (y is not None and len(span.strip()) < 5)
                    or span not in pair[key]):
                raise ValueError("Missing or hallucinated evidence")
        changes.append(y)
    return tuple(changes)


def summary(records, expected):
    """Include failures in the denominator, never award agreement for a parse failure."""
    n = len(records)
    successes = [x for x in records if x["valid"]]
    metrics = dict(calls=n, valid=len(successes), coverage=len(successes)/n)
    metrics["both_labels"] = sum(None not in x["labels"] for x in successes)/n
    groups = {}
    for row in records:
        groups.setdefault(row["id"], []).append(row)
    repeats = [v for v in groups.values() if len(v) > 1]
    if repeats:
        metrics["exact_repeat_agreement"] = sum(
            all(x["valid"] for x in v) and len({tuple(x["labels"]) for x in v}) == 1
            for v in repeats)/len(repeats)
    if expected:
        metrics["exact_pair_accuracy"] = sum(
            tuple(x["labels"]) == expected[x["id"]] for x in successes)/n
    return metrics


def keyword_factors(pair):
    """Simple unsupervised dictionary comparator only. No labelled returns."""
    def strength(s, subject, positive, negative):
        parts = [p for p in re.split(r"(?<=[.!?])\s+", s.lower()) if re.search(subject, p)]
        if not parts:
            return None
        return sum(bool(re.search(positive,p)) - bool(re.search(negative,p)) for p in parts)

    axes = [
        (r"inflation|price pressure", r"elevated|high|risen|picked up|increased|intensified|lack of",
         r"below|eased|declined|slowed|(?:modest|some) further progress"),
        (r"job|labor|employment|hiring", r"strong|solid|robust|improved|strengthen|picked up",
         r"weaken|slowed|moderated|soften|unemployment rate has (?:risen|moved up)")]
    result = []
    for terms in axes:
        u, v = (strength(pair[k], *terms) for k in ("previous", "current"))
        result.append(None if u is None or v is None else (v > u)-(v < u))
    return tuple(result)
