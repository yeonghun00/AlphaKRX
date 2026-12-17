#!/usr/bin/env python3
"""
Unified ETL Runner

Single entry point for all 3 active ETL pipelines:
  1. Prices (daily_prices)
  2. Delisted stocks (delisted_stocks)
  3. Financials (financial_vintages)

NOTE: Index constituents ETL was REMOVED (2026-04-07) — confirmed lookahead bias.
See docs/AUDIT.md ISSUE 9 for full details.

Modes:
  update   - Auto-detect stale data and fetch only what's missing
  backfill - Load historical data for a date range

Usage:
  python3 scripts/run_etl.py update [--markets kospi,kosdaq] [--workers 4] [--skip prices delisted financial]
  python3 scripts/run_etl.py backfill --start-date 20100101 --end-date 20251231 [--markets kospi,kosdaq] [--workers 4] [--skip prices delisted financial]
"""

import argparse
import json
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "etl"))

from config import load_config
from etl.price_etl import CleanETLPipeline
from etl.krx_api import KRXAPI, KRXFetchError, fetch_ordered
from etl.delisted_stocks_etl import (
    download_delisted_stocks,
    create_database_table,
    insert_delisted_stocks_to_db,
)
from etl.financial_etl import FinancialDataLoader
from etl.delisting_settlements import fill_proxy_settlements

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_etl")

PIPELINES = ["prices", "delisted", "financial"]  # "index" removed (2026-04-07 lookahead bias)

# Marker file for tracking processed financial ZIPs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _trading_weekdays(start: datetime, end: datetime) -> List[str]:
    """Return list of YYYYMMDD strings for weekdays in [start, end]."""
    dates = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            dates.append(cur.strftime("%Y%m%d"))
        cur += timedelta(days=1)
    return dates


def _monthly_first_days(start: datetime, end: datetime) -> List[str]:
    """Return list of YYYY-MM-DD strings for 1st of each month in [start, end]."""
    dates = []
    cur = start.replace(day=1)
    if cur < start:
        # move to next month
        if cur.month == 12:
            cur = cur.replace(year=cur.year + 1, month=1)
        else:
            cur = cur.replace(month=cur.month + 1)
    while cur <= end:
        dates.append(cur.strftime("%Y-%m-%d"))
        if cur.month == 12:
            cur = cur.replace(year=cur.year + 1, month=1)
        else:
            cur = cur.replace(month=cur.month + 1)
    return dates


def _next_month(dt: datetime) -> datetime:
    """Return 1st of next month."""
    if dt.month == 12:
        return dt.replace(year=dt.year + 1, month=1, day=1)
    return dt.replace(month=dt.month + 1, day=1)


def _get_processed_financial_files(db_path: str) -> Set[str]:
    with sqlite3.connect(db_path, timeout=300) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='financial_archive_imports'").fetchone():
            return set()
        return {row[0] for row in conn.execute("SELECT filename FROM financial_archive_imports")}


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

def print_status(db_path: str, raw_financial_dir: Path, skip: List[str]):
    """Print a status table showing each pipeline's current state."""
    print("\n" + "=" * 60)
    print("  ETL Pipeline Status")
    print("=" * 60)

    conn = sqlite3.connect(db_path, timeout=300)
    cursor = conn.cursor()

    # --- Prices ---
    if "prices" not in skip:
        try:
            cursor.execute("SELECT MIN(date), MAX(date), COUNT(DISTINCT date) FROM daily_prices")
            row = cursor.fetchone()
            min_d, max_d, n_dates = row if row else (None, None, 0)
            print(f"\n  Prices")
            print(f"    Date range : {min_d or 'N/A'} ~ {max_d or 'N/A'}")
            print(f"    Trading days: {n_dates or 0}")
            if max_d:
                gap = _trading_weekdays(
                    datetime.strptime(max_d, "%Y%m%d") + timedelta(days=1),
                    datetime.now(),
                )
                print(f"    Gap (est)  : {len(gap)} weekdays to fetch")
        except sqlite3.OperationalError:
            print("\n  Prices")
            print("    Table not found (will be created)")

    # --- Delisted stocks ---
    if "delisted" not in skip:
        try:
            cursor.execute("SELECT COUNT(*), MAX(downloaded_at) FROM delisted_stocks")
            row = cursor.fetchone()
            cnt, last_dl = row if row else (0, None)
            print(f"\n  Delisted Stocks")
            print(f"    Records     : {cnt or 0}")
            print(f"    Last updated: {last_dl or 'never'}")
        except sqlite3.OperationalError:
            print("\n  Delisted Stocks")
            print("    Table not found (will be created)")

    # --- Financials ---
    if "financial" not in skip:
        raw_dir = raw_financial_dir
        all_zips = sorted(raw_dir.glob("*.zip")) if raw_dir.exists() else []
        all_zips = [f for f in all_zips if "_CE_" not in f.name]
        processed = _get_processed_financial_files(db_path)
        new_zips = [f for f in all_zips if f.name not in processed]

        try:
            cursor.execute("SELECT COUNT(*) FROM financial_vintages")
            records = cursor.fetchone()[0]
        except sqlite3.OperationalError:
            records = 0

        print(f"\n  Financials")
        print(f"    Vintage rows  : {records}")
        print(f"    ZIP files     : {len(all_zips)} total, {len(new_zips)} new")

    conn.close()
    print("\n" + "=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Pipeline runners
# ---------------------------------------------------------------------------

def _cache_dir(db_path: str) -> Path:
    """Raw KRX responses live next to the real DB file (follows the data/ symlink)."""
    return Path(db_path).resolve().parent / "raw_krx"


def _load_prices(db_path: str, config: dict, markets: List[str], workers: int, dates: List[str]) -> dict:
    """Fetch dates concurrently, write them in date order, report dates that failed."""
    pipeline = CleanETLPipeline(db_path)
    api = KRXAPI(config["api"]["auth_key"], config.get("api", {}), cache_dir=_cache_dir(db_path))
    days_ok = records = 0
    failed = []
    fetch = lambda day: api.fetch_data_for_date_parallel(day, markets)
    for i, (day, result) in enumerate(fetch_ordered(fetch, dates, workers), 1):
        if isinstance(result, KRXFetchError):
            logger.error(f"  {day}: {result}")
            failed.append(day)
            continue
        rows = [r for recs in result.values() for r in recs]
        if rows:  # empty for every market = holiday
            records += pipeline.process_data(rows, commit=False)["prices_processed"]
            days_ok += 1
        if i % 100 == 0:
            # One commit per 100 days: each scattered (stock_code, date) index page is written once
            # per batch instead of once per day. A crash loses at most this batch, which then
            # reloads from the raw cache.
            pipeline.commit()
            logger.info(f"  Progress: {i}/{len(dates)} dates (at {day})")
    pipeline.commit()
    pipeline.close()
    return {"days_processed": days_ok, "records": records, "failed_dates": failed}


def run_prices_update(db_path: str, config: dict, markets: List[str], workers: int):
    """Update prices: fetch from MAX(date)+1 to today, skip existing."""
    logger.info("--- Prices: update ---")
    try:
        with sqlite3.connect(db_path, timeout=300) as conn:
            max_date = conn.execute("SELECT MAX(date) FROM daily_prices").fetchone()[0]
    except sqlite3.OperationalError:
        max_date = None
    if not max_date:
        logger.warning("No existing price data found. Use 'backfill' mode to load historical data.")
        return {"days_processed": 0, "records": 0}

    start_dt = datetime.strptime(max_date, "%Y%m%d") + timedelta(days=1)
    dates = _trading_weekdays(start_dt, datetime.now())
    if not dates:
        logger.info("Prices already up to date.")
        return {"days_processed": 0, "records": 0}
    logger.info(f"Fetching prices for {len(dates)} days ({dates[0]} ~ {dates[-1]})")
    return _load_prices(db_path, config, markets, workers, dates)


def run_prices_backfill(db_path: str, config: dict, markets: List[str], workers: int,
                        start_date: str, end_date: str):
    """Backfill prices for a date range, skipping dates already in the DB."""
    logger.info("--- Prices: backfill ---")
    all_dates = _trading_weekdays(datetime.strptime(start_date, "%Y%m%d"), datetime.strptime(end_date, "%Y%m%d"))
    existing = CleanETLPipeline(db_path).get_existing_dates(start_date, end_date)
    dates = [d for d in all_dates if d not in existing]
    if not dates:
        logger.info("All dates already present. Nothing to backfill.")
        return {"days_processed": 0, "records": 0}
    logger.info(f"Backfilling {len(dates)} / {len(all_dates)} days with {workers} concurrent requests")
    return _load_prices(db_path, config, markets, workers, dates)


def run_delisted(db_path: str):
    """Download and refresh delisted stocks (idempotent full refresh)."""
    logger.info("--- Delisted Stocks: refresh ---")
    df, name_d = download_delisted_stocks()
    if df is None:
        logger.error("Failed to download delisted stocks")
        return {"status": "error", "records": 0}

    create_database_table(db_path)
    insert_delisted_stocks_to_db(df, db_path)
    logger.info(f"Loaded {len(df)} delisted stocks")
    with sqlite3.connect(db_path, timeout=300) as conn:
        has_prices = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='daily_prices'").fetchone() and conn.execute(
            "SELECT 1 FROM daily_prices LIMIT 1").fetchone()
    settlements = fill_proxy_settlements(db_path) if has_prices else 0
    return {"status": "done", "records": len(df), "proxy_settlements": settlements}


def run_financial_update(db_path: str, raw_dir: Path):
    """Process only new (unprocessed) financial ZIP files."""
    logger.info("--- Financials: update ---")
    if not raw_dir.exists():
        logger.warning(f"Raw financial directory not found: {raw_dir}")
        return {"files_processed": 0}

    all_zips = sorted(raw_dir.glob("*.zip"))
    all_zips = [f for f in all_zips if "_CE_" not in f.name]

    processed = _get_processed_financial_files(db_path)
    new_zips = [f for f in all_zips if f.name not in processed]

    if not new_zips:
        logger.info("No new financial ZIP files to process.")
        return {"files_processed": 0}

    logger.info(f"Processing {len(new_zips)} new financial ZIP files")

    loader = FinancialDataLoader(str(db_path), str(raw_dir))
    loader.connect()
    loader.create_tables()

    files_ok = 0
    total_items = 0
    failed = []
    for zip_path in new_zips:
        try:
            periods, items = loader.process_file(zip_path)
            total_items += items
            files_ok += 1
            processed.add(zip_path.name)
            logger.info(f"  {zip_path.name}: {items} items")
        except Exception as e:
            logger.error(f"  {zip_path.name}: error - {e}")
            failed.append(zip_path.name)

    loader.close()

    return {"files_processed": files_ok, "total_items": total_items, "failed_files": failed}


def run_financial_backfill(db_path: str, raw_dir: Path):
    """Process all financial ZIP files (ignoring marker)."""
    logger.info("--- Financials: backfill ---")
    if not raw_dir.exists():
        logger.warning(f"Raw financial directory not found: {raw_dir}")
        return {"files_processed": 0}

    loader = FinancialDataLoader(str(db_path), str(raw_dir))
    loader.connect()
    loader.create_tables()

    try:
        stats = loader.process_all()
        logger.info(f"Processed {stats['files_processed']} files, {stats['total_items']} items")
    finally:
        loader.close()

    return stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified ETL runner for KRX stock data pipelines",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Pipelines: prices, delisted, financial
(index pipeline removed 2026-04-07 — lookahead bias, see docs/AUDIT.md ISSUE 9)

Examples:
  python3 scripts/run_etl.py update
  python3 scripts/run_etl.py update --markets kospi,kosdaq --workers 4
  python3 scripts/run_etl.py update --skip financial
  python3 scripts/run_etl.py backfill --start-date 20200101 --end-date 20201231
""",
    )

    sub = parser.add_subparsers(dest="mode", required=True)

    # -- update --
    p_update = sub.add_parser("update", help="Auto-detect gaps and fetch missing data")
    p_update.add_argument("--markets", default="kospi,kosdaq",
                          help="Comma-separated markets (default: kospi,kosdaq)")
    p_update.add_argument("--workers", type=int, default=4,
                          help="Concurrent KRX requests (default: 4)")
    p_update.add_argument("--skip", nargs="*", default=[], choices=PIPELINES,
                          help="Pipelines to skip")

    # -- backfill --
    p_backfill = sub.add_parser("backfill", help="Load historical data for a date range")
    p_backfill.add_argument("--start-date", required=True,
                            help="Start date YYYYMMDD")
    p_backfill.add_argument("--end-date", required=True,
                            help="End date YYYYMMDD")
    p_backfill.add_argument("--markets", default="kospi,kosdaq",
                            help="Comma-separated markets (default: kospi,kosdaq)")
    p_backfill.add_argument("--workers", type=int, default=4,
                            help="Concurrent KRX requests (default: 4)")
    p_backfill.add_argument("--skip", nargs="*", default=[], choices=PIPELINES,
                            help="Pipelines to skip")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    markets = [m.strip() for m in args.markets.split(",")]
    skip = set(args.skip)

    config_path = PROJECT_ROOT / "config.json"
    config = load_config(str(config_path))
    db_path = config.get("database", {}).get("path", "data/krx_stock_data.db")
    raw_financial_dir = PROJECT_ROOT / "data" / "raw_financial"

    # Print status before running
    print_status(db_path, raw_financial_dir, skip)

    t0 = time.time()
    results = {}

    if args.mode == "update":
        if "prices" not in skip:
            results["prices"] = run_prices_update(db_path, config, markets, args.workers)
        if "delisted" not in skip:
            results["delisted"] = run_delisted(db_path)
        if "financial" not in skip:
            results["financial"] = run_financial_update(db_path, raw_financial_dir)

    elif args.mode == "backfill":
        if "prices" not in skip:
            results["prices"] = run_prices_backfill(
                db_path, config, markets, args.workers,
                args.start_date, args.end_date,
            )
        if "delisted" not in skip:
            results["delisted"] = run_delisted(db_path)
        if "financial" not in skip:
            results["financial"] = run_financial_backfill(db_path, raw_financial_dir)

    elapsed = time.time() - t0

    # Print summary
    print("\n" + "=" * 60)
    print("  ETL Results Summary")
    print("=" * 60)
    for name, res in results.items():
        print(f"\n  {name}:")
        for k, v in res.items():
            print(f"    {k}: {v}")
    print(f"\n  Total time: {elapsed:.1f}s")
    print("=" * 60 + "\n")

    failed = {name: res.get("failed_dates") or res.get("failed_files") or res.get("status")
              for name, res in results.items()
              if res.get("failed_dates") or res.get("failed_files") or res.get("status") == "error"}
    if failed:
        logger.error(f"Failed dates (re-run to retry; finished dates come from the raw cache): {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
