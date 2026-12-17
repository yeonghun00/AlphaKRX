#!/usr/bin/env bash
# 3-seed ensemble, universe benchmark, no stop-loss, no cash-out.
# Isolates the benchmark switch vs. the seed5 run.
set -euo pipefail

cd "$(dirname "$0")/.."

python3 scripts/run_backtest.py \
  --start 20100101 \
  --min-market-cap 200000000000 \
  --benchmark universe \
  --horizon 42 \
  --top-n 50 \
  --buy-rank 28 \
  --hold-rank 90 \
  --train-years 3 \
  --buy-fee 0.05 \
  --sell-fee 0.25 \
  --slippage-pct 0.3 \
  --n-seeds 3 \
  --no-cash-out \
  --output seed3_uni \
  --save-picks
