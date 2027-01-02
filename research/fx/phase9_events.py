"""Reconstruct a dated macro release inventory from frozen source files. No API requests."""

from __future__ import annotations

import csv
import html
import re
import subprocess
from datetime import UTC, date, datetime
from hashlib import sha256
from zoneinfo import ZoneInfo

import pandas as pd
from bs4 import BeautifulSoup

from research.fx import pit_fomc as pit

NY = "America/New_York"
KR = "Asia/Seoul"
BOK = "https://www.bok.or.kr/portal/singl/crncyPolicyDrcMtg/listYear.do?mtgSe=A&menuNo=200755&pYear="
BEA = "https://www.bea.gov"
EMERGENCY = {"FOMC": {"2020-03-03", "2020-03-15"}, "BOK": {"2020-03-16"}}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def compact(s):
    return " ".join(s.split())


def pdf_text(p):
    return subprocess.run(
        ["pdftotext", "-layout", str(p), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def bea_header(s):
    match = re.search(
        r"(\d{1,2}:\d{2})\s*A\.?M\.?\s+(E[SD]T).*?([A-Z]+)\s+(\d{1,2}),?\s*(20\d\d)",
        s.upper(),
    )
    if not match:
        raise ValueError(s[:130])
    clock, tz, month, day, year = match.groups()
    t = datetime.strptime(f"{month} {day} {year} {clock}", "%B %d %Y %H:%M")
    if t.replace(tzinfo=ZoneInfo(NY)).tzname() != tz:
        raise ValueError("Check daylight saving: " + s)
    return t.date().isoformat(), t.strftime("%H:%M")


def clock_fields(d, zone, hhmm):
    date.fromisoformat(d)
    if not hhmm:
        return ("", "", "")
    t = datetime.fromisoformat(d + "T" + hhmm).replace(tzinfo=ZoneInfo(zone))
    return tuple(
        t.astimezone(z).isoformat() for z in [ZoneInfo(zone), UTC, ZoneInfo(KR)]
    )


def sources_bok(root):
    for f in sorted(root.glob("index-*.html")):
        y = f.stem[-4:]
        table = BeautifulSoup(f.read_bytes(), "lxml").select_one("#tableId")
        if not table:
            raise ValueError(f)
        for tr in table.select("tbody tr"):
            if not tr.th:
                continue
            m = re.search(r"(\d+)월\s*(\d+)일", tr.th.get_text(" ", strip=True))
            if not m:
                raise ValueError("check BOK calendar row")
            d = f"{y}-{int(m[1]):02d}-{int(m[2]):02d}"
            links = [
                a
                for a in tr.select("td")[0].select("a[href]")
                if "pdf" in a.get("title", "").lower()
            ]
            if len(links) != 1:
                raise ValueError(d)
            yield d, "https://www.bok.or.kr" + links[0]["href"], BOK + y


def sources_bea(root):
    for f in sorted(root.glob("index-*.html")):
        for tr in BeautifulSoup(f.read_bytes(), "lxml").select("tr.release-row"):
            yield (
                tr.time["datetime"],
                BEA + tr.a["href"],
                tr.a.get_text(" ", strip=True),
            )
    # Latest release absent from the archive until it is superseded.
    yield (
        "",
        BEA + "/news/2026/personal-income-and-outlays-november-2026",
        "Personal Income and Outlays, November 2026",
    )


def bls_body(p):
    src = p.read_text(errors="replace")
    block = re.search(r"<pre[^>]*>(.*?)</pre>", src, re.DOTALL | re.IGNORECASE)
    raw = pit.clean(block[1])
    raw = re.sub(r"\(NOTE:.*?\.\)", "", raw, flags=re.IGNORECASE)
    start = (
        r"The Consumer Price Index for All Urban Consumers"
        if p.stem.startswith("cpi")
        else r"The unemployment rate|(?:Total )?nonfarm payroll employment"
    )
    i = re.search(start, raw, re.IGNORECASE).start()
    if p.stem.startswith("cpi"):
        return re.split(r"Table A[. ]|-{15,} Corrections to", raw[i:], 1)[0][:4800]
    # Cover headline, household survey, payroll mix, wages and prior revisions.
    text = re.split(
        r"The Employment Situation for .*? is scheduled|HOUSEHOLD DATA Table",
        raw[i:],
        1,
        flags=re.IGNORECASE,
    )[0]
    return text[:14400]


def build(p8, root, trade_file, jkfile):
    j = pd.read_csv(jkfile)
    clocks = {
        r.start[:10]: r.start[11:16]
        for r in j.itertuples()
        if "FOMC Rate Decision" in r.Event
    }
    events = []
    docs = {}
    audit = []

    def add(kind, d, clock, stamp_src, url, path, body, notes="", calendar=""):
        zone = KR if kind in ["BOK", "KR_TRADE"] else NY
        local, utc, kst = clock_fields(d, zone, clock)
        key = kind + "_" + d
        body = compact(body)
        if path is not None:
            if len(body) < 90:
                raise ValueError(f"No text {key}: {body[:60]}")
            docs[key] = body
        events.append(
            {
                "event_id": key,
                "series": kind,
                "local_date": d,
                "zone": zone,
                "local_time": local,
                "utc": utc,
                "kst": kst,
                "clock_source": stamp_src,
                "emergency": int(d in EMERGENCY.get(kind, set())),
                "text_present": int(bool(body)),
                "has_clock": int(bool(utc)),
                "previous_document": "",
                "previous_date": "",
                "source": url,
                "calendar": calendar,
                "sha256": digest(path) if path else "",
                "notes": notes,
            }
        )

    for d in pit.DATES[1:]:
        p = p8 / (d + ".html")
        paras, t = pit.statement(p)
        clock = t.strftime("%H:%M") if t else clocks.get(d)
        add(
            "FOMC",
            d,
            clock,
            "Fed" if t else ("JK_calendar" if clock else "date_only"),
            pit.fomc.url(d),
            p,
            " ".join(paras),
        )
    for tag, kind in [("cpi", "CPI"), ("empsit", "NFP")]:
        for folder in (p8, root / "bls"):
            for p in sorted(folder.glob(tag + "-*.html")):
                d = p.stem.split("-", 1)[1]
                if not "2014" <= d[:4] <= "2026":
                    continue
                _, stamp, notice = pit.news(p)
                if stamp.date().isoformat() != d:
                    raise ValueError(d)
                url = (
                    pit.BLS
                    + "news.release/archives/"
                    + tag
                    + "_"
                    + stamp.strftime("%m%d%Y")
                    + ".htm"
                )
                add(
                    kind,
                    d,
                    stamp.strftime("%H:%M"),
                    "BLS",
                    url,
                    p,
                    bls_body(p),
                    "revision_notice_review" if notice else "",
                    pit.BLS + "bls/news-release/" + tag + ".htm",
                )
    for ts, url, title in sources_bea(root / "bea"):
        idx = ts[:10] or "2026-12-23"
        p = root / "bea" / ("pce-" + idx + ".html")
        b = BeautifulSoup(p.read_bytes(), "lxml")
        if "data update" in title.lower():
            audit.append([idx, "revision_only", url])
            continue
        header = b.select_one(".field--name-field-release-date").get_text(
            " ", strip=True
        )
        if idx == "2021-11-24":
            header = pdf_text(root / "bea" / "pi1021.pdf").splitlines()[0]
        d, clock = (idx, None) if idx == "2019-10-31" else bea_header(header)
        body = b.select_one(".field--name-body")
        lead = compact(
            " ".join(p.get_text(" ", strip=True) for p in body.select("p,pre,li"))
        )
        if len(lead) < 200:
            lead = compact(body.get_text(" ", strip=True))
        note = ""
        if ts and (d != idx or clock != ts[11:16]):
            note = "header_over_archive:" + ts
        if idx == "2021-11-24":
            note = "PDF_over_HTML: https://www.bea.gov/sites/default/files/2021-11/pi1021.pdf"
        if not clock:
            note = "EST vs archive UTC-04 conflict; no intraday clock"
        add(
            "PCE",
            d,
            clock,
            ("BEA_PDF" if idx == "2021-11-24" else "BEA_header")
            if clock
            else "date_only",
            url,
            p,
            re.split(r"Stay informed about BEA", lead)[0][:10600],
            note,
            BEA + "/news/archive",
        )
    for d, url, calendar in sources_bok(root / "bok"):
        p = root / "bok" / ("bok-" + d + ".pdf")
        raw = pdf_text(p)
        # Omit cover contacts from the text packet.
        body = compact(" ".join(raw.split("\f")[1:]))
        if len(body) < 180:
            body = compact(re.split("문의처|공보실", raw)[0])
        add(
            "BOK",
            d,
            None,
            "date_only",
            url,
            p,
            body[:5800],
            "no_intraday_clock",
            calendar,
        )
    with trade_file.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            add(
                "KR_TRADE",
                row["publication_date"],
                None,
                "date_only",
                row["source"],
                None,
                "",
                "calendar_only; " + html.unescape(row["title"]),
            )
    events.sort(key=lambda e: (e["local_date"], e["series"]))
    if len(events) != len({e["event_id"] for e in events}):
        raise ValueError("duplicate")
    prev = {}
    for e in events:
        k = e["series"]
        if k in prev and e["text_present"]:
            old = prev[k]
            if old["local_date"] >= e["local_date"]:
                raise ValueError("future or duplicate context")
            e["previous_document"] = old["event_id"]
            e["previous_date"] = old["local_date"]
        if e["text_present"]:
            prev[k] = e
    return events, docs, audit
