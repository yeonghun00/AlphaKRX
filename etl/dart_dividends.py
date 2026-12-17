#!/usr/bin/env python3
"""Cash dividends per stock from DART dividend-decision filings (현금ㆍ현물배당결정, REIT 금전배당결정).

One row per filing: dividend type (결산/중간/분기), cash per common and preferred share, yield,
record date, payment date and board date. A correction ([기재정정]) is its own row and restates the
whole form, so the latest filing per (stock_code, record_date) is the final terms.
Needs dart_filings (etl/dart_filings.py) and the DART key in config.json.
Filing documents are cached gzip in raw_dart/doc/ (a filing DART has no file for is cached empty).

    python3 etl/dart_dividends.py [--start 20100101] [--end YYYYMMDD] [--workers 4]

Total returns: the ex-date is the trading day before the record date (T+2 settlement).
"""
import argparse
import gzip
import io
import logging
import os
import re
import sqlite3
import sys
import time
import zipfile
from datetime import date
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import load_config  # noqa: E402
from etl.dart_filings import Dart, DartError  # noqa: E402
from etl.krx_api import fetch_ordered  # noqa: E402

URL = "https://opendart.fss.or.kr/api/document.xml"
FIELDS = ("kind", "dps_common", "dps_pref", "yield_common", "record_date", "pay_date", "board_date")
DDL = ("CREATE TABLE IF NOT EXISTS dart_dividends (rcept_no TEXT PRIMARY KEY, stock_code TEXT, rcept_dt TEXT, "
       "report_nm TEXT, kind TEXT, dps_common REAL, dps_pref REAL, yield_common REAL, record_date TEXT, "
       "pay_date TEXT, board_date TEXT)")
FATAL = {"010", "011", "012", "020", "901"}  # bad key, call limit: stop, cached documents are kept
logger = logging.getLogger("dart_dividends")


class Docs(Dart):
    def document(self, rcept_no: str):
        """Main document of one filing (bytes), or None when DART holds no file for it."""
        cache = self.cache_dir / f"{rcept_no}.xml.gz"
        if cache.exists():
            return gzip.decompress(cache.read_bytes()) or None
        if not hasattr(self._local, "s"):
            self._local.s = requests.Session()
        error = ""
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(2 ** attempt)
            self._throttle()
            try:
                body = self._local.s.get(URL, params={"crtfc_key": self.key, "rcept_no": rcept_no}, timeout=60).content
            except requests.RequestException as e:
                error = repr(e)
                continue
            if body[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(body)) as z:
                    names = z.namelist()
                    doc = z.read(next((n for n in names if n.endswith(f"{rcept_no}.xml")), names[0]))
                break
            status = re.search(rb"<status>(\d+)</status>", body)
            error = status.group(1).decode() if status else repr(body[:100])
            if error == "014":  # no file for this filing
                doc = b""
                break
            if error in FATAL:
                raise DartError(f"{rcept_no}: {error}")
        else:
            raise DartError(f"{rcept_no}: {error}")
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(doc))
        os.replace(tmp, cache)
        return doc or None


def cells(raw: bytes):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:  # pre-2012 filings are EUC-KR
        text = raw.decode("cp949", errors="replace")
    text = re.sub(r"(?is)<style.*?</style>", "", text)
    text = re.sub(r"<[^>]+>", "\x00", text).replace("&nbsp;", " ").replace("&cr;", " ")
    return [re.sub(r"\s+", " ", c).strip() for c in text.split("\x00") if c.strip()]


TITLE = re.compile(r"(현금ㆍ현물|현금|부동산투자회사 ?금전) ?배당 ?결정")


def _after(cs, label, n=1):
    """Cells after the first numbered item labelled `label` in the form.

    The form starts at its last title cell: a correction lists the changed items (under the same
    title) above the restated form. First, because notes below the form repeat the labels."""
    start = max((i for i, c in enumerate(cs) if TITLE.fullmatch(c)), default=0)
    hit = next((i for i, c in enumerate(cs) if i > start and len(c) < 30 and re.match(r"\d+\.", c)
                and label in c.replace(" ", "")), None)
    return cs[hit + 1:hit + 1 + n] if hit is not None else []


def _by_class(cs, label):
    window, out = _after(cs, label, 6), {}
    for a, b in zip(window, window[1:]):
        if a.startswith("보통주"):
            out.setdefault("common", b)
        elif a.startswith(("종류주", "우선주")):
            out.setdefault("pref", b)
    return _num(out.get("common")), _num(out.get("pref"))


def _num(s):
    m = re.search(r"\d[\d,]*(?:\.\d+)?", s or "")
    return float(m.group().replace(",", "")) if m else None


def _date(cells_):
    m = re.search(r"(\d{4})\s*[-.년]\s*(\d{1,2})\s*[-.월]\s*(\d{1,2})", cells_[0] if cells_ else "")
    return f"{m[1]}{int(m[2]):02d}{int(m[3]):02d}" if m else None


def parse(raw: bytes) -> dict:
    cs = cells(raw)
    common, pref = _by_class(cs, "1주당배당금")
    kind = _after(cs, "배당구분")
    return {"kind": kind[0] if kind else None, "dps_common": common, "dps_pref": pref,
            "yield_common": _by_class(cs, "시가배당")[0], "record_date": _date(_after(cs, "배당기준일")),
            "pay_date": _date(_after(cs, "지급예정일")), "board_date": _date(_after(cs, "이사회결의일"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="20100101")
    ap.add_argument("--end", default=date.today().strftime("%Y%m%d"))
    ap.add_argument("--db", default="data/krx_stock_data.db")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    key = load_config().get("dart", {}).get("api_key")
    if not key:
        sys.exit("config.json has no dart.api_key (free key: opendart.fss.or.kr)")
    docs = Docs(key, Path(args.db).resolve().parent / "raw_dart" / "doc")
    conn = sqlite3.connect(args.db, timeout=300)
    conn.execute(DDL)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_dart_dividends_stock ON dart_dividends(stock_code, record_date)")
    todo = conn.execute("""
        SELECT rcept_no, stock_code, rcept_dt, report_nm FROM dart_filings
        WHERE report_nm LIKE '%배당결정%' AND report_nm NOT LIKE '%자회사%' AND report_nm NOT LIKE '%주식배당%'
          AND stock_code <> '' AND rcept_dt BETWEEN ? AND ?
          AND rcept_no NOT IN (SELECT rcept_no FROM dart_dividends) ORDER BY rcept_no""",
                        (args.start, args.end)).fetchall()
    meta = {r[0]: r[1:] for r in todo}
    logger.info(f"{len(meta):,} filings to fetch")
    for i, (rcept_no, doc) in enumerate(fetch_ordered(docs.document, list(meta), args.workers), 1):
        fields = parse(doc) if doc else {}
        conn.execute(f"INSERT OR REPLACE INTO dart_dividends VALUES ({', '.join('?' * (4 + len(FIELDS)))})",
                     (rcept_no, *meta[rcept_no], *(fields.get(f) for f in FIELDS)))
        conn.commit()
        if i % 1000 == 0:
            logger.info(f"{i:,}/{len(meta):,}")
    total, no_date, no_dps = conn.execute(
        "SELECT COUNT(*), SUM(record_date IS NULL), SUM(dps_common IS NULL AND dps_pref IS NULL) FROM dart_dividends"
    ).fetchone()
    conn.close()
    logger.info(f"done: {total:,} filings, {no_date or 0} without record date, {no_dps or 0} without cash per share")


if __name__ == "__main__":
    main()
