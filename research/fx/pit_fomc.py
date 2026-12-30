"""Phase 8 archive replay. All timestamps are aware, all cutoffs in New York.

Raw HTML stays immutable. The ledger distinguishes today's retrieval time from
the observable archive date and our conservative replay availability time.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from html import unescape
import json
import re
import time
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import fomc

ET = ZoneInfo("America/New_York")
H10 = "https://www.federalreserve.gov/releases/h10/"
BLS = "https://www.bls.gov/"
COUNTRIES = {"SOUTH KOREA": "KRW", "CHINA, P.R.": "CNY", "*EMU MEMBERS": "EUR",
             "JAPAN": "JPY", "TAIWAN": "TWD", "SINGAPORE": "SGD"}
START, END = "20130101", "20261228"
DATES = fomc.DATES[:fomc.DATES.index("2026-12-09") + 1]


def stamp(day, clock):
    return datetime.fromisoformat(f"{day}T{clock}").replace(tzinfo=ET)


def clean(text):
    return " ".join(unescape(re.sub("<[^>]+>", " ", text)).split())


def files(raw):
    """Yield indexes first, followed by the exact pages required by the study."""
    yield "h10dates.json", H10 + "releaseDates.json"
    for tag in ("cpi", "empsit"):
        yield tag + ".html", f"{BLS}bls/news-release/{tag}.htm"
    for key in PROXIES:
        yield key+".csv", f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={key}"
    for d in DATES:
        yield d + ".html", fomc.url(d)
    for tag in ("cpi", "empsit"):
        days = set(latest(raw, tag, d) for d in DATES[1:])
        for d in sorted(days):
            key = date.fromisoformat(d).strftime("%m%d%Y")
            yield f"{tag}-{d}.html", f"{BLS}news.release/archives/{tag}_{key}.htm"
    for d in release_dates(raw):
        yield f"h10-{d}.html", f"{H10}{d}/"


def release_dates(raw):
    data = json.loads((raw / "h10dates.json").read_text())
    return sorted({d for y in data for m in y["Months"] for d in m["Dates"]
                   if START <= d <= END})


def latest(raw, tag, d):
    page = (raw / (tag + ".html")).read_text(errors="replace")
    days = {datetime.strptime(v, "%m%d%Y").date().isoformat()
            for v in re.findall(tag + r"_(\d{8})\.htm", page)}
    return max(day for day in days if day <= d)


def download(raw):
    raw.mkdir(exist_ok=True, parents=True)
    for name, url in files(raw):
        path = raw / name
        if path.exists():
            continue
        with urlopen(Request(url, headers={"User-Agent": "SigmaFX-Research/1.0"}), timeout=60) as r:
            body = r.read()
        if len(body) < 1000:
            raise ValueError(f"Short response for {name}")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(body)
        tmp.replace(path)
        time.sleep(1)


def inventory(raw):
    for name, url in files(raw):
        path = raw / name
        yield dict(file=name, source=url, sha256=sha256(path.read_bytes()).hexdigest(),
                   retrieved_at=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat())


def statement(path):
    d = path.stem
    text = path.read_text(errors="replace")
    # Some Federal Reserve pages close the release-time paragraph implicitly.
    text = re.sub(r'(<p class="releaseTime">[^<]*)(?=<ul)', r'\1</p>', text)
    row = fomc.parse_page(d, text)
    fomc.validate(d, row)
    if date.fromisoformat(d).strftime("%B %d, %Y").replace(" 0", " ") not in text:
        raise ValueError(f"Wrong statement date {d}")
    match = re.search(r"(\d+:\d+) ([ap])\.m\.", row["release"])
    released = None
    if match:
        clock = datetime.strptime("".join(match.groups()) + "m", "%I:%M%p")
        released = stamp(d, clock.strftime("%H:%M"))
    elif row["release"].lower() != "for immediate release":
        raise ValueError(f"Unknown release clock {d}")
    return row["paragraphs"], released


def news(path):
    tag, d = path.stem.split("-", 1)
    day = date.fromisoformat(d)
    pre = re.search(r"<pre[^>]*>(.*?)</pre>", path.read_text(errors="replace"), re.I | re.S)
    text = clean(pre[1]) if pre else ""
    pattern = day.strftime("%B") + rf"\s+0?{day.day},?\s+{day.year}"
    if not re.search(pattern, text[:400], re.I) or "8:30" not in text[:300]:
        raise ValueError(f"BLS date/time mismatch {path.name}")
    # Only headline narrative. Never copy later errata, contact info or tables.
    start = (r"The Consumer Price Index for All Urban Consumers" if tag == "cpi"
             else r"The unemployment rate|(?:Total )?nonfarm payroll employment")
    body = re.sub(r"\(NOTE:.*?\.\)", "", text, flags=re.I)
    lead = re.search(start, body, re.I)
    if not lead:
        raise ValueError(f"No BLS lead in {path.name}")
    paragraph = body[lead.start():][:740].rsplit(". ", 1)[0] + "."
    if len(paragraph) < 90 or re.search(r"corrected|reissu|errata|@|https?://", paragraph, re.I):
        raise ValueError(f"Review BLS lead {path.name}")
    return paragraph, stamp(d, "08:30"), bool(re.search(r"reissu|correct", text[:1000], re.I))


def weekly(path):
    """Parse the five labeled observation columns, including year boundaries."""
    day = date.fromisoformat(path.stem[4:])
    text = path.read_text(errors="replace")
    release = re.search(r"Release Date:\s*([^<]+)<", text, re.I)
    published = datetime.strptime(clean(release[1]), "%B %d, %Y").date() if release else None
    if not published or abs((published-day).days) > 31:
        raise ValueError(f"Wrong H.10 publication {path.name}")
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", text, re.I | re.S)
    values = {}
    for row in rows:
        cells = [clean(x) for x in re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", row, re.I | re.S)]
        if not cells:
            continue
        country = cells[0].upper()
        if country == "COUNTRY":
            headers = cells[2:]
        if country in COUNTRIES:
            values[COUNTRIES[country]] = cells[2:]
    if set(values) != set(COUNTRIES.values()) or any(len(v) != 5 for v in values.values()):
        raise ValueError(f"Unexpected H.10 layout {path.name} {list(values)}")
    monday = day - timedelta(days=day.weekday() + 7)
    for j in range(5):
        obs = monday + timedelta(days=j)
        header = re.sub(r"[^A-Za-z0-9]", "", headers[j])
        if header[:3].lower() != obs.strftime("%b").lower() or int(re.search(r"\d+", header)[0]) != obs.day:
            raise ValueError(f"Wrong H.10 date columns {path.name} {headers}")
        record = {}
        for k, v in values.items():
            if v[j].upper() in ("ND", "NA", "N.D.", ""):
                continue
            x = float(v[j].replace(",", ""))
            if not np.isfinite(x) or x <= 0:
                raise ValueError("Invalid quote")
            record[k] = 1/x if k == "EUR" else x
        if record:
            yield dict(obs=obs.isoformat(), file=path.name,
                       published_day=published.isoformat(),
                       available=stamp(max(day, published), "23:59"), **record)


def market(raw):
    rows = [r for d in release_dates(raw) for r in weekly(raw / f"h10-{d}.html")]
    frame = pd.DataFrame(rows).sort_values(["obs", "available"]).set_index("obs")
    # A later re-release cannot overwrite an earlier value in the replay.
    return frame


def observable(panel, cutoff):
    asof = panel[panel.available <= cutoff]
    known = asof[~asof.index.duplicated(keep="last")]
    # If an archived week was republished later, do not splice a multi-week
    # gap into what is supposed to be a one-observation return.
    gaps = pd.DatetimeIndex(known.index).to_series().diff().dt.days.gt(7)
    if gaps.any():
        known = known.iloc[:np.flatnonzero(gaps)[0]]
    view = known.tail(253)
    if len(view) < 200 or view.KRW.isna().any():
        raise ValueError("Insufficient released history")
    features = {}
    for k in COUNTRIES.values():
        x = view[k].dropna()
        for n in (5, 20):
            features[f"{k}_per_USD_{n}obs_bp"] = round((x.iloc[-1]/x.iloc[-1-n]-1)*1e4, 4)
    r = view.KRW.pct_change(fill_method=None).dropna()*1e4
    features["ewma_rms_bp"] = round(float(np.sqrt(r.pow(2).ewm(halflife=20).mean().iloc[-1])), 4)
    features["krw_quote_age_days"] = (cutoff.date()-date.fromisoformat(view.index[-1])).days
    return features, view


def target(panel, event):
    # First published version only. This branch never contributes to the prompt.
    first = panel[~panel.index.duplicated(keep="first")].dropna(subset=["KRW"])
    y = first[first.index > event].iloc[:2]
    if len(y) < 2 or y.available.iloc[-1] <= stamp(y.index[-1], "12:00"):
        raise ValueError("Invalid outcome timing")
    return dict(start=y.index[0], end=y.index[1], label_ready=y.available.max().isoformat(),
                actual_bp=(y.KRW.iloc[1]/y.KRW.iloc[0]-1)*1e4)


def masked(s):
    return re.sub(r"\b(?:January|February|March|April|May|June|July|August|September|"
                  r"October|November|December|20\d\d)\b", "[period]", s, flags=re.I)


def replay(raw, panel):
    """Inputs frozen at 23:59:59 ET on release day, before next observed NY noon."""
    fed = {d: statement(raw / (d+".html")) for d in DATES}
    for old, d in zip(DATES, DATES[1:]):
        cutoff = stamp(d, "23:59:59")
        features, view = observable(panel, cutoff)
        sources, texts, short = [], {}, {}
        for label, day in (("previous", old), ("current", d)):
            paragraphs, published = fed[day]
            texts[label] = masked(" ".join(paragraphs))
            short[label] = fomc.excerpts(paragraphs)
            sources.append(dict(file=day+".html", published_at=published.isoformat() if published else None,
                                available_at=stamp(day, "23:59").isoformat()))
        for tag in ("cpi", "empsit"):
            day = latest(raw, tag, d)
            path = raw / f"{tag}-{day}.html"
            lead, published, flag = news(path)
            texts[tag] = masked(lead)
            features[tag+"_age_days"] = (cutoff.date()-published.date()).days
            sources.append(dict(file=path.name, published_at=published.isoformat(),
                                available_at=(published+timedelta(minutes=15)).isoformat(),
                                archive_note=flag))
        for name, group in view.groupby("file"):
            sources.append(dict(file=name, published_day=group.published_day.iloc[0],
                                available_at=group.available.max().isoformat()))
        if any(datetime.fromisoformat(s["available_at"]) > cutoff for s in sources):
            raise ValueError(f"Future input {d}")
        yield dict(event=d, cutoff=cutoff.isoformat(), sources=sources, short=short,
                   full=dict(market=features, **texts)), target(panel, d)


PROXIES = ("DGS2", "DGS10", "VIXCLS")


def prior_closes(raw):
    result = {}
    for key in PROXIES:
        df = pd.read_csv(raw/(key+".csv"), na_values=["."], index_col=0)
        if list(df.columns) != [key] or not df.index.is_unique or not df.index.is_monotonic_increasing:
            raise ValueError("Unordered FRED data")
        result[key] = df[key].dropna()
    return result


def extended(record, history):
    """Current vintage. Kept out of the four paired archive requests."""
    event = date.fromisoformat(record["event"])
    changes, sources = {}, []
    for name, series in history.items():
        past = series.loc[series.index <= (event-timedelta(days=2)).isoformat()]
        last = date.fromisoformat(past.index[-1])
        if (event-last).days > 10 or len(past) < 21:
            raise ValueError(f"Stale proxy at {event}")
        if name == "VIXCLS":
            changes["VIX_level"] = round(float(past.iloc[-1]), 3)
            changes["VIX_5obs_change_points"] = round(float(past.iloc[-1]-past.iloc[-6]), 3)
        else:
            changes[name+"_level_pct"] = round(float(past.iloc[-1]), 4)
            changes[name+"_5obs_change_bp"] = round(100*float(past.iloc[-1]-past.iloc[-6]), 3)
        sources.append(dict(file=name+".csv", observed_at=last.isoformat(), current_vintage=True,
                            available_at=stamp(last+timedelta(days=2), "23:59").isoformat()))
    return dict(record, proxy=changes, sources=record["sources"]+sources)
