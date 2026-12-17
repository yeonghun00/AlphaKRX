#!/usr/bin/env python3
"""Point-in-time index of DART disclosures: who filed what, and on which date.

One row per filing (rcept_no), delisted companies included. It dates earnings releases
(periodic reports, 잠정실적), dividend decisions and every other exchange event.
DART allows at most 3 months per query without a company filter, so the range is walked by
quarter, oldest first, pages in ascending date order (new filings append, earlier pages stay put).
Raw pages are cached as gzip once their window is more than 7 days old.

    python3 etl/dart_filings.py [--start 20100101] [--end YYYYMMDD] [--workers 4]
"""
import argparse
import gzip
import json
import logging
import os
import sqlite3
import sys
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import load_config  # noqa: E402
from etl.krx_api import fetch_ordered  # noqa: E402

URL = "https://opendart.fss.or.kr/api/list.json"
TYPES = ("A", "B", "I")  # periodic reports, major-event reports, exchange disclosures
COLS = ("rcept_no", "corp_code", "corp_name", "stock_code", "corp_cls",
        "report_nm", "flr_nm", "rcept_dt", "rm")
logger = logging.getLogger("dart_filings")


class DartError(RuntimeError):
    """DART refused the request (020 = call limit reached; re-run later, cached pages are kept)."""


def quarters(start: date, end: date):
    """Calendar-quarter windows covering [start, end] as (YYYYMMDD, YYYYMMDD)."""
    out, d = [], start
    while d <= end:
        nm = ((d.month - 1) // 3 + 1) * 3 + 1
        q_end = date(d.year + nm // 13, nm if nm <= 12 else 1, 1) - timedelta(days=1)
        out.append((d.strftime("%Y%m%d"), min(q_end, end).strftime("%Y%m%d")))
        d = q_end + timedelta(days=1)
    return out


class Dart:
    def __init__(self, key: str, cache_dir: Path, min_interval: float = 0.2, retries: int = 3):
        self.key, self.cache_dir, self.min_interval, self.retries = key, cache_dir, min_interval, retries
        self._lock, self._next, self._local = threading.Lock(), 0.0, threading.local()

    def _throttle(self):
        with self._lock:
            now = time.monotonic()
            wait, self._next = self._next - now, max(now, self._next) + self.min_interval
        if wait > 0:
            time.sleep(wait)

    def page(self, ty: str, bgn: str, end: str, page_no: int) -> dict:
        cache = self.cache_dir / ty / f"{bgn}_{end}_p{page_no:04d}.json.gz"
        if cache.exists():
            with gzip.open(cache, "rt", encoding="utf-8") as f:
                return json.load(f)
        if not hasattr(self._local, "s"):
            self._local.s = requests.Session()
        params = {"crtfc_key": self.key, "bgn_de": bgn, "end_de": end, "pblntf_ty": ty,
                  "page_no": page_no, "page_count": 100, "sort": "date", "sort_mth": "asc"}
        error = ""
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(2 ** attempt)
            self._throttle()
            try:
                body = self._local.s.get(URL, params=params, timeout=30).json()
            except (requests.RequestException, ValueError) as e:
                error = repr(e)
                continue
            status = body.get("status")
            if status == "000":
                break
            if status == "013":  # no filings in this window
                body = {"status": "013", "total_page": 0, "list": []}
                break
            raise DartError(f"{ty} {bgn}-{end} p{page_no}: {status} {body.get('message')}")
        else:
            raise DartError(f"{ty} {bgn}-{end} p{page_no}: {error}")
        if datetime.strptime(end, "%Y%m%d") < datetime.now() - timedelta(days=7):
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8") as f:
                json.dump(body, f, ensure_ascii=False)
            os.replace(tmp, cache)
        return body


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
    dart = Dart(key, Path(args.db).resolve().parent / "raw_dart" / "list")

    conn = sqlite3.connect(args.db, timeout=300)  # wait out other writers (settlements, price updates)
    conn.execute(f"CREATE TABLE IF NOT EXISTS dart_filings ({', '.join(c + ' TEXT' for c in COLS)}, "
                 "pblntf_ty TEXT, PRIMARY KEY (rcept_no))")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_dart_filings_stock_date ON dart_filings(stock_code, rcept_dt)")

    windows = quarters(datetime.strptime(args.start, "%Y%m%d").date(), datetime.strptime(args.end, "%Y%m%d").date())
    for ty in TYPES:
        total = 0
        for bgn, end in windows:
            first = dart.page(ty, bgn, end, 1)
            pages = [first] + [body for _, body in fetch_ordered(
                lambda p: dart.page(ty, bgn, end, p), range(2, int(first.get("total_page") or 0) + 1), args.workers)]
            rows = [tuple((r.get(c) or "").strip() for c in COLS) + (ty,) for b in pages for r in b["list"]]
            conn.executemany(f"INSERT OR REPLACE INTO dart_filings VALUES ({', '.join('?' * (len(COLS) + 1))})", rows)
            conn.commit()
            total += len(rows)
            if bgn.endswith("0101"):
                logger.info(f"{ty} {bgn[:4]}: {total:,} filings so far")
        logger.info(f"{ty} done: {total:,} filings")
    conn.close()


if __name__ == "__main__":
    main()
