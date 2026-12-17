#!/usr/bin/env python3
"""
Main runner for Market Index ETL Pipeline

Usage:
    # Check status
    python run_index_etl.py --status

    # Backfill historical data
    python run_index_etl.py --backfill --start-date 20200101 --end-date 20241231

    # Daily update
    python run_index_etl.py --daily-update

    # Force reprocess
    python run_index_etl.py --backfill --start-date 20240101 --end-date 20240131 --force

    # Fetch specific index types only
    python run_index_etl.py --backfill --start-date 20240101 --end-date 20240131 --index-types kospi_index,kosdaq_index
"""

import argparse
import logging
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Set

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from etl.krx_api import KRXAPI, KRXFetchError, fetch_ordered
from etl.index_etl import IndexETLPipeline
from config import load_config

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_trading_dates(start_date: str, end_date: str) -> List[str]:
    """
    Generate list of trading dates (weekdays only).

    Args:
        start_date: Start date in YYYYMMDD format
        end_date: End date in YYYYMMDD format

    Returns:
        List of date strings in YYYYMMDD format
    """
    start = datetime.strptime(start_date, '%Y%m%d')
    end = datetime.strptime(end_date, '%Y%m%d')

    dates = []
    current = start
    while current <= end:
        # Skip weekends
        if current.weekday() < 5:
            dates.append(current.strftime('%Y%m%d'))
        current += timedelta(days=1)

    return dates


def backfill_index_data(api: KRXAPI, pipeline: IndexETLPipeline, start_date: str, end_date: str,
                        index_types: List[str] = None, force: bool = False, workers: int = 4) -> List[str]:
    """Fetch dates concurrently, write in date order. Returns dates that failed."""
    index_types = index_types or ['kospi_index', 'kosdaq_index', 'bond_index', 'govt_bond', 'derivatives']
    dates = generate_trading_dates(start_date, end_date)
    if not force:
        existing = pipeline.get_existing_dates(start_date, end_date, 'market_indices')
        dates = [d for d in dates if d not in existing]
    logger.info(f"Index backfill: {len(dates)} dates, types {', '.join(index_types)}, {workers} concurrent")

    failed, totals = [], {t: 0 for t in index_types}
    fetch = lambda day: api.fetch_index_data_parallel(day, index_types)
    for i, (day, result) in enumerate(fetch_ordered(fetch, dates, workers), 1):
        if isinstance(result, KRXFetchError):
            logger.error(f"{day}: {result}")
            failed.append(day)
            continue
        if any(result.values()):  # all empty = holiday
            for t, n in pipeline.process_all_index_data(result, commit=False).items():
                totals[t] += n
        if i % 100 == 0:  # batch commit: see run_etl._load_prices
            pipeline.commit()
            logger.info(f"  Progress: {i}/{len(dates)} dates (at {day})")
    pipeline.commit()
    logger.info(f"Index backfill done: {totals}; failed dates: {failed or 'none'}")
    return failed


def daily_update(api: KRXAPI, pipeline: IndexETLPipeline, date: str = None,
                 index_types: List[str] = None, force: bool = False) -> List[str]:
    """Fill every missing weekday since the last stored date (or just `date` if given)."""
    if date:
        return backfill_index_data(api, pipeline, date, date, index_types, force)
    last = pipeline._get_connection().execute("SELECT MAX(date) FROM index_daily_prices").fetchone()[0]
    start = (datetime.strptime(last, '%Y%m%d') + timedelta(days=1)) if last else datetime.now() - timedelta(days=7)
    return backfill_index_data(api, pipeline, start.strftime('%Y%m%d'), datetime.now().strftime('%Y%m%d'),
                               index_types, force)


def show_status(pipeline: IndexETLPipeline):
    """Display status of all index tables."""
    stats = pipeline.get_stats()

    print("\n" + "=" * 60)
    print("MARKET INDEX DATA STATUS")
    print("=" * 60)

    for table, info in stats.items():
        print(f"\n{table}:")
        print(f"  Records:      {info['count']:,}")
        print(f"  Unique dates: {info['unique_dates']:,}")
        if info['min_date'] and info['max_date']:
            print(f"  Date range:   {info['min_date']} to {info['max_date']}")
        else:
            print(f"  Date range:   No data")

    # Show sample index names
    print("\n" + "-" * 60)
    print("SAMPLE INDEX NAMES")
    print("-" * 60)

    kospi_indices = pipeline.get_market_index_names('KOSPI')
    if kospi_indices:
        print(f"\nKOSPI Indices ({len(kospi_indices)} total):")
        for name in kospi_indices[:5]:
            print(f"  - {name}")
        if len(kospi_indices) > 5:
            print(f"  ... and {len(kospi_indices) - 5} more")

    kosdaq_indices = pipeline.get_market_index_names('KOSDAQ')
    if kosdaq_indices:
        print(f"\nKOSDAQ Indices ({len(kosdaq_indices)} total):")
        for name in kosdaq_indices[:5]:
            print(f"  - {name}")
        if len(kosdaq_indices) > 5:
            print(f"  ... and {len(kosdaq_indices) - 5} more")

    bond_indices = pipeline.get_bond_index_names()
    if bond_indices:
        print(f"\nBond Indices ({len(bond_indices)} total):")
        for name in bond_indices[:5]:
            print(f"  - {name}")

    deriv_indices = pipeline.get_derivative_index_names()
    if deriv_indices:
        print(f"\nDerivative Indices ({len(deriv_indices)} total):")
        for name in deriv_indices[:5]:
            print(f"  - {name}")
        if len(deriv_indices) > 5:
            print(f"  ... and {len(deriv_indices) - 5} more")

    print("\n" + "=" * 60)


def validate_data(pipeline: IndexETLPipeline):
    """Run data validation checks."""
    results = pipeline.validate_data()

    print("\n" + "=" * 60)
    print("DATA VALIDATION RESULTS")
    print("=" * 60)

    for check, value in results.items():
        if check == 'validation_passed':
            continue
        status = "OK" if value == 0 else f"WARNING: {value}"
        print(f"  {check}: {status}")

    print("-" * 60)
    if results['validation_passed']:
        print("Overall: PASSED")
    else:
        print("Overall: WARNINGS FOUND")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='Market Index ETL Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Show status
  python run_index_etl.py --status

  # Backfill 2020-2024
  python run_index_etl.py --backfill --start-date 20200101 --end-date 20241231

  # Daily update
  python run_index_etl.py --daily-update

  # Specific index types only
  python run_index_etl.py --backfill --start-date 20240101 --end-date 20240131 \\
      --index-types kospi_index,kosdaq_index

  # Force reprocess
  python run_index_etl.py --backfill --start-date 20240101 --end-date 20240131 --force

Available index types:
  kospi_index  - KOSPI market indices
  kosdaq_index - KOSDAQ market indices
  bond_index   - Bond indices (KRX, KTB, etc.)
  govt_bond    - Government bond market data
  derivatives  - Derivatives indices (futures, options, VIX)
"""
    )

    parser.add_argument('--db-path', default='data/krx_stock_data.db',
                        help='Database path (default: krx_stock_data.db)')

    # Mode arguments
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument('--status', action='store_true',
                            help='Show status of index data')
    mode_group.add_argument('--backfill', action='store_true',
                            help='Run historical backfill')
    mode_group.add_argument('--daily-update', action='store_true',
                            help='Run daily update')
    mode_group.add_argument('--validate', action='store_true',
                            help='Run data validation')
    mode_group.add_argument('--optimize', action='store_true',
                            help='Optimize database')

    # Backfill arguments
    parser.add_argument('--start-date', type=str,
                        help='Start date for backfill (YYYYMMDD)')
    parser.add_argument('--end-date', type=str,
                        help='End date for backfill (YYYYMMDD)')
    parser.add_argument('--date', type=str,
                        help='Specific date for daily update (YYYYMMDD)')
    parser.add_argument('--force', action='store_true',
                        help='Force reprocess existing dates')
    parser.add_argument('--workers', type=int, default=4, help='Concurrent KRX requests')
    parser.add_argument('--index-types', type=str,
                        help='Comma-separated list of index types to fetch')

    args = parser.parse_args()

    # Parse index types if specified
    index_types = None
    if args.index_types:
        index_types = [t.strip() for t in args.index_types.split(',')]
        valid_types = ['kospi_index', 'kosdaq_index', 'bond_index', 'govt_bond', 'derivatives']
        invalid = [t for t in index_types if t not in valid_types]
        if invalid:
            parser.error(f"Invalid index types: {invalid}. Valid types: {valid_types}")

    # Initialize pipeline
    with IndexETLPipeline(args.db_path) as pipeline:
        pipeline.init_tables()

        if args.status:
            show_status(pipeline)
            return

        if args.validate:
            validate_data(pipeline)
            return

        if args.optimize:
            print("Optimizing database...")
            pipeline.optimize_database()
            print("Done.")
            return

        # Load config and initialize API for backfill/update operations
        if args.backfill or args.daily_update:
            try:
                config = load_config()
                api = KRXAPI(config['api']['auth_key'], config.get('api', {}),
                             cache_dir=Path(args.db_path).resolve().parent / 'raw_krx')
            except FileNotFoundError:
                parser.error("Configuration file not found. Create config.json with API key.")
            except KeyError:
                parser.error("API auth_key not found in config.json")

        if args.backfill:
            if not args.start_date or not args.end_date:
                parser.error("--backfill requires --start-date and --end-date")

            # Validate date format
            try:
                datetime.strptime(args.start_date, '%Y%m%d')
                datetime.strptime(args.end_date, '%Y%m%d')
            except ValueError:
                parser.error("Invalid date format. Use YYYYMMDD.")

            failed = backfill_index_data(api, pipeline, args.start_date, args.end_date,
                                         index_types, args.force, args.workers)

        elif args.daily_update:
            failed = daily_update(api, pipeline, args.date, index_types, args.force)

        else:
            parser.print_help()
            return

        if failed:
            sys.exit(1)


if __name__ == '__main__':
    main()
