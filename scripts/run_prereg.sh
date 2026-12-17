#!/usr/bin/env bash
# Pre-registered evaluation (docs/PREREGISTRATION.md). Do not edit after the first run:
# any change is a new trial — raise N_TRIALS, record it in the doc, and re-run both modes.
set -euo pipefail
cd "$(dirname "$0")/.."

N_TRIALS=50

for MODE in deadline strict; do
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
    --filing-availability "$MODE" \
    --n-trials "$N_TRIALS" \
    --no-cache \
    --output "prereg_$MODE" \
    --save-picks
done
