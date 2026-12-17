#!/usr/bin/env python3
"""KRX data-portal series the Open API lacks: short selling and index membership.

- short_volume   (2010-01-04 on): daily short-sale and total volume per stock, KOSPI and KOSDAQ
- short_balance  (2016-06-30 on, when reporting began): short position per stock, published T+2
- index_members  (month-end snapshots): KOSPI200 from 2014-05, KOSDAQ150 from its 2015 launch, the KOSPI
                 and KOSDAQ financial-sector indexes from 2014-05; KOSPI200/KOSDAQ150 daily from 2021-04 to
                 2023-11, when membership decided which stocks could be shorted
- investor_flows (2010-01-04 on): daily buy/sell volume and value per stock for individuals, foreigners
                 and institutions

Needs your own data.krx.co.kr login in .env (KRX_ID, KRX_PW) and pykrx, which pins pandas<3, so it
runs in its own venv:
    python3 -m venv .venv-krx && .venv-krx/bin/pip install pykrx==1.2.10 python-dotenv
    .venv-krx/bin/python etl/krx_portal.py [--start 20100101] [--end YYYYMMDD]

Trading days come from daily_prices, so an empty answer is a failure, not a holiday: it is retried,
never cached, and makes the run exit 1 (except the last 7 days, which KRX may not have published).
Raw answers are cached gzip CSV in raw_krx_portal/ next to the DB; a re-run fetches only what is missing.
"""
import argparse
import contextlib
import io
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

logger = logging.getLogger("krx_portal")
MARKETS = ("KOSPI", "KOSDAQ")
# first date the portal serves: KOSPI200, KOSDAQ150, KOSPI 금융, KOSDAQ 금융
INDEXES = {"1028": "20140501", "2203": "20150701", "1021": "20140501", "2031": "20140501"}
DAILY_MEMBERS = ("1028", "2203"), "20210401", "20231130"  # shorting allowed only for these members
INVESTORS = {"individual": "개인", "foreign": "외국인", "institution": "기관합계"}
FLOWS = {"매수거래량": "buy_volume", "매도거래량": "sell_volume", "매수거래대금": "buy_value", "매도거래대금": "sell_value"}
TABLES = {
    "index_members": ("key", "CREATE TABLE IF NOT EXISTS index_members (date TEXT, key TEXT, stock_code TEXT, "
                      "PRIMARY KEY (key, date, stock_code))"),
    "short_volume": ("key", "CREATE TABLE IF NOT EXISTS short_volume (date TEXT, key TEXT, stock_code TEXT, "
                     "short_volume INTEGER, total_volume INTEGER, PRIMARY KEY (stock_code, date))"),
    "short_balance": ("key", "CREATE TABLE IF NOT EXISTS short_balance (date TEXT, key TEXT, stock_code TEXT, "
                      "balance_shares INTEGER, balance_value INTEGER, PRIMARY KEY (stock_code, date))"),
    "investor_flows": ("key", "CREATE TABLE IF NOT EXISTS investor_flows (date TEXT, key TEXT, stock_code TEXT, "
                       "buy_volume INTEGER, sell_volume INTEGER, buy_value INTEGER, sell_value INTEGER, "
                       "PRIMARY KEY (stock_code, date, key))"),
}
# key = market for short tables, index code for index_members, MARKET_investor for investor_flows


def fetchers(stock):
    def by_ticker(frame, cols):
        return frame.rename(columns=cols)[list(cols.values())].rename_axis("stock_code").reset_index()
    return {
        "index_members": lambda key, day: pd.DataFrame({"stock_code": stock.get_index_portfolio_deposit_file(key, day)}),
        "short_volume": lambda key, day: by_ticker(stock.get_shorting_volume_by_ticker(day, market=key),
                                                   {"공매도": "short_volume", "매수": "total_volume"}),
        "short_balance": lambda key, day: by_ticker(stock.get_shorting_balance_by_ticker(day, market=key),
                                                    {"공매도잔고": "balance_shares", "공매도금액": "balance_value"}),
        "investor_flows": lambda key, day: by_ticker(stock.get_market_net_purchases_of_equities(
            day, day, key.split("_")[0], INVESTORS[key.split("_")[1]]), FLOWS),
    }


def month_ends(days):
    return [d for d, nxt in zip(days, days[1:] + ["99999999"]) if d[:6] != nxt[:6]]


def plan(days):
    ends, (daily, lo, hi) = set(month_ends(days)), DAILY_MEMBERS
    jobs = [("index_members", code, d) for d in days for code, first in INDEXES.items()
            if d >= first and (d in ends or (code in daily and lo <= d <= hi))]
    jobs += [("short_volume", m, d) for d in days for m in MARKETS]
    jobs += [("short_balance", m, d) for d in days if d >= "20160630" for m in MARKETS]
    jobs += [("investor_flows", f"{m}_{who}", d) for d in days for m in MARKETS for who in INVESTORS]
    return jobs


class Portal:
    def __init__(self, fetch, cache_dir, min_interval=1.0, retries=3):
        self.fetch, self.cache_dir, self.min_interval, self.retries = fetch, Path(cache_dir), min_interval, retries
        self._next = 0.0

    def get(self, dataset, key, day):
        """Rows for one dataset/key/day, or None if KRX returned nothing after retries."""
        path = self.cache_dir / dataset / key / f"{day}.csv.gz"
        if path.exists():
            return pd.read_csv(path, dtype={"stock_code": str})
        frame = None
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(2 ** attempt)
            time.sleep(max(0.0, self._next - time.monotonic()))
            self._next = time.monotonic() + self.min_interval
            with contextlib.redirect_stdout(io.StringIO()):  # pykrx prints errors and the login ID
                try:
                    frame = self.fetch[dataset](key, day)
                except Exception as e:  # pykrx raises on malformed pages as well as returning empty frames
                    logger.debug(f"{dataset} {key} {day}: {e!r}")
                    frame = None
            if frame is not None and len(frame):
                break
        else:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        frame.to_csv(tmp, index=False, compression="gzip")
        os.replace(tmp, path)
        return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="20100101")
    ap.add_argument("--end", default=datetime.now().strftime("%Y%m%d"))
    ap.add_argument("--db", default="data/krx_stock_data.db")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)
    login = io.StringIO()
    with contextlib.redirect_stdout(login):
        from pykrx import stock  # logs in at import from KRX_ID / KRX_PW
    if "로그인 완료" not in login.getvalue():
        sys.exit("KRX login failed: check KRX_ID / KRX_PW in .env by logging in at data.krx.co.kr "
                 "(not retrying, to avoid locking the account)")

    conn = sqlite3.connect(args.db, timeout=300)
    for _, ddl in TABLES.values():
        conn.execute(ddl)
    days = [d for (d,) in conn.execute("SELECT DISTINCT date FROM daily_prices WHERE date BETWEEN ? AND ? "
                                       "ORDER BY 1", (args.start, args.end))]
    done = {(t, k, d) for t in TABLES for k, d in conn.execute(f"SELECT DISTINCT key, date FROM {t}")}
    jobs = [j for j in plan(days) if j not in done]
    logger.info(f"{len(jobs):,} requests to make ({len(done):,} dataset-days already loaded)")

    portal = Portal(fetchers(stock), Path(args.db).resolve().parent / "raw_krx_portal")
    recent = (datetime.now() - timedelta(days=7)).strftime("%Y%m%d")
    failed = []
    for i, (dataset, key, day) in enumerate(jobs, 1):
        frame = portal.get(dataset, key, day)
        if frame is None:
            if day < recent:
                failed.append((dataset, key, day))
            continue
        frame.insert(0, "key", key)
        frame.insert(0, "date", day)
        cols = ", ".join(frame.columns)
        conn.executemany(f"INSERT OR REPLACE INTO {dataset} ({cols}) VALUES ({', '.join('?' * frame.shape[1])})",
                         frame.astype(object).where(frame.notna(), None).itertuples(index=False, name=None))
        conn.commit()  # per request: other loaders share this DB, never hold the write lock across fetches
        if i % 200 == 0:
            logger.info(f"{i:,}/{len(jobs):,} {dataset} {day}, {len(failed)} failed")
    conn.commit()
    conn.close()
    if failed:
        logger.error(f"{len(failed)} requests returned nothing (re-run to retry): {failed[:10]}")
        sys.exit(1)
    logger.info("done")


if __name__ == "__main__":
    main()
