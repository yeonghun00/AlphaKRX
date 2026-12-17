#!/usr/bin/env bash
# Build or refresh data/krx_stock_data.db end to end, then verify it.
# Idempotent: a re-run fetches only missing days, and days already downloaded come from the raw
# KRX cache next to the DB (raw_krx/), so a failed or interrupted run is just run again.
#   scripts/build_db.sh [START YYYYMMDD] [END YYYYMMDD]
set -euo pipefail
cd "$(dirname "$0")/.."

START=${1:-20100101}             # KRX Open API has no stock data before 2010-01-04
END=${2:-$(date -v-1d +%Y%m%d)}  # yesterday (macOS date)

python3 scripts/run_etl.py backfill --start-date "$START" --end-date "$END" --skip delisted financial
python3 scripts/run_index_etl.py --backfill --start-date "$START" --end-date "$END" \
  --index-types kospi_index,kosdaq_index,derivatives
python3 scripts/run_etl.py update --skip prices   # delistings + settlements (need prices), new DART ZIPs
python3 etl/adj_price_etl.py
python3 etl/dart_filings.py --start "$START"   # filing dates (needs dart.api_key in config.json)
python3 etl/dart_dividends.py --start "$START"  # cash dividends from DART dividend-decision filings
[ -x .venv-krx/bin/python ] && .venv-krx/bin/python etl/krx_portal.py --start "$START"  # short selling, index members (KRX login in .env; see etl/krx_portal.py)
python3 scripts/verify_db.py
