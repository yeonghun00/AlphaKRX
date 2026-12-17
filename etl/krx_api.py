"""KRX Open API client.

One request path for every endpoint: global rate limit, retries with backoff, and an immutable
raw-response cache (gzip JSON per endpoint and date). A failed request raises KRXFetchError
instead of returning an empty list, so a network error can never pass for a market holiday.
The cache makes re-runs free and freezes the exact data a backtest or paper used.
"""

import gzip
import json
import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from itertools import islice
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import requests

BASE_URL = "https://data-dbg.krx.co.kr/svc/apis/"
STOCK_ENDPOINTS = {
    "kospi": "sto/stk_bydd_trd",
    "kosdaq": "sto/ksq_bydd_trd",
    "kodex": "sto/knx_bydd_trd",
}
INDEX_ENDPOINTS = {
    "kospi_index": "idx/kospi_dd_trd",
    "kosdaq_index": "idx/kosdaq_dd_trd",
    "bond_index": "idx/bon_dd_trd.json",
    "govt_bond": "bon/kts_bydd_trd",
    "derivatives": "idx/drvprod_dd_trd",
}
_NUMERIC = ("TDD_CLSPRC", "CMPPREVDD_PRC", "TDD_OPNPRC", "TDD_HGPRC", "TDD_LWPRC",
            "ACC_TRDVOL", "ACC_TRDVAL", "MKTCAP", "LIST_SHRS", "FLUC_RT")
# KRX publishes a day's file the next morning; an empty answer for a recent date may just mean
# "not yet", so only older empty days (holidays) are cached.
_EMPTY_CACHE_AFTER = timedelta(days=7)

logger = logging.getLogger(__name__)


class KRXFetchError(RuntimeError):
    """A request still failed after all retries."""


class KRXAPI:
    def __init__(self, auth_key: str, config: Optional[Dict] = None, cache_dir: Optional[Path] = None):
        cfg = config or {}
        self.min_interval = float(cfg.get("backfill_request_delay", 0.5))
        self.retries = int(cfg.get("max_retries", 3))
        self.timeout = float(cfg.get("timeout", 30))
        self.headers = {"AUTH_KEY": auth_key, "User-Agent": "AlphaKRX-ETL"}
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._local = threading.local()
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def _session(self) -> requests.Session:
        # One keep-alive session per thread: no TLS handshake per request.
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.headers.update(self.headers)
        return self._local.session

    def _throttle(self):
        with self._lock:
            now = time.monotonic()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + self.min_interval
        if wait > 0:
            time.sleep(wait)

    def _get(self, endpoint: str, day: str) -> List[Dict]:
        cache = self.cache_dir / endpoint.replace("/", "_") / f"{day}.json.gz" if self.cache_dir else None
        if cache and cache.exists():
            with gzip.open(cache, "rt", encoding="utf-8") as f:
                return json.load(f)["OutBlock_1"]

        error = ""
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(2 ** attempt)
            self._throttle()
            try:
                r = self._session().get(BASE_URL + endpoint, params={"basDd": day}, timeout=self.timeout)
                if r.status_code == 200:
                    body = r.json()
                    if isinstance(body.get("OutBlock_1"), list):
                        break
                error = f"HTTP {r.status_code}: {r.text[:200]}"
            except (requests.RequestException, ValueError) as e:
                error = repr(e)
            logger.warning("KRX %s %s attempt %d failed: %s", endpoint, day, attempt + 1, error)
        else:
            raise KRXFetchError(f"{endpoint} {day}: {error}")

        rows = body["OutBlock_1"]
        if cache and (rows or datetime.strptime(day, "%Y%m%d") < datetime.now() - _EMPTY_CACHE_AFTER):
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8") as f:
                json.dump(body, f, ensure_ascii=False)
            os.replace(tmp, cache)
        return rows

    def fetch_data_for_date_parallel(self, date: str, markets: List[str], is_backfill: bool = False) -> Dict[str, List[Dict]]:
        """Stock rows per market for one date. Raises KRXFetchError if any market fails."""
        out = {}
        for market in markets:
            rows = []
            for r in self._get(STOCK_ENDPOINTS[market], date):
                if not (r.get("ISU_CD") and r.get("ISU_NM")) or r.get("BAS_DD") != date:
                    continue
                r = {**r, "market_type": market}
                for k in _NUMERIC:
                    r[k] = str(r[k]).replace(",", "") if r.get(k) else None
                rows.append(r)
            out[market] = rows
        return out

    def fetch_index_data_parallel(self, date: str, index_types: Optional[List[str]] = None,
                                  is_backfill: bool = False) -> Dict[str, List[Dict]]:
        """Index rows per type for one date. Raises KRXFetchError if any type fails."""
        return {t: self._get(INDEX_ENDPOINTS[t], date) for t in (index_types or INDEX_ENDPOINTS)}


def fetch_ordered(fetch: Callable[[str], object], dates: Iterable[str], workers: int) -> Iterator[Tuple[str, object]]:
    """Run fetch(date) on `workers` threads; yield (date, result or KRXFetchError) in date order.

    At most 4 * workers results wait in memory, so a slow writer cannot pile up the whole range.
    """
    dates = iter(dates)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        window = deque((d, pool.submit(fetch, d)) for d in islice(dates, 4 * workers))
        while window:
            day, future = window.popleft()
            nxt = next(dates, None)
            if nxt is not None:
                window.append((nxt, pool.submit(fetch, nxt)))
            try:
                yield day, future.result()
            except KRXFetchError as e:
                yield day, e
