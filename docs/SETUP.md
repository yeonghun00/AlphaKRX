# Setup & First Run

> Historical examples and performance claims on this page predate the session-calendar and filing-vintage corrections. For current research assumptions see [backtest evaluation](bias/EVAL.md).

---

## Prerequisites

- Python 3.10+
- Chrome + ChromeDriver (for index constituents ETL — must match Chrome version)
- KRX Open API key (free, sign up at data.krx.co.kr)

```bash
# Option 1: Traditional
pip install -r requirements.txt

# Option 2: With pyproject.toml (recommended)
pip install -e ".[dev]"  # Includes testing, linting tools
```

---

## Configuration

### 1. API key (`config.json`)

Copy the example and fill in your KRX API key:

```bash
cp config.example.json config.json
```

Edit `config.json`:
```json
{
  "api": {
    "auth_key": "YOUR_KRX_API_KEY_HERE"
  }
}
```

### 2. Kiwoom credentials (live trading only)

Create `.env` in the project root:

```
KIWOOM_APP_KEY=your_app_key
KIWOOM_APP_SECRET=your_app_secret
KIWOOM_ACCOUNT=12345678-01
KIWOOM_MOCK=true
```

---

## Step 1: Load Data

### 1a. Download financial statement ZIPs (manual, one-time)

Financial data must be downloaded manually from DART before running the ETL:

1. Go to: **https://opendart.fss.or.kr/disclosureinfo/fnltt/dwld/main.do**
2. Download annual (`사업보고서`) ZIP files for each year 2010–present, all three types: BS, PL, CF
3. Place all ZIPs into `data/raw_financial/`

This is a one-time setup (~45 files). After that, add new quarterly ZIPs as they're released. See [etl/ETL.md](etl/ETL.md) for details.

### 1b. Run the ETL pipelines

First-time full build (about 3 hours, limited by the polite 2 requests/s to KRX):

```bash
scripts/build_db.sh            # 2010-01-01 to yesterday; prices, indices, delistings, DART, adjustment, verify
```

It is safe to re-run: only missing days are fetched, raw KRX responses are cached gzip-per-day in
`raw_krx/` next to the DB (an immutable copy of the source data), and a failed request stops the
build with exit code 1 instead of passing for a holiday. `scripts/verify_db.py` checks every KRX
index trading day has prices for both markets.

Daily updates after that:

```bash
python3 scripts/run_etl.py update --markets kospi,kosdaq --workers 4
```

Verify data loaded correctly:

```bash
sqlite3 data/krx_stock_data.db "SELECT MAX(date) FROM daily_prices;"
sqlite3 data/krx_stock_data.db "SELECT COUNT(*) FROM financial_periods;"
```

See [etl/ETL.md](etl/ETL.md) and [etl/DATABASE.md](etl/DATABASE.md) for pipeline details.

---

## Run Tests

```bash
# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=ml --cov=config_pydantic --cov-report=html
```

See [tests/README.md](../tests/README.md) for details.

---

## Step 2: Run a Backtest

```bash
python3 scripts/run_backtest.py \
  --start 20100101 \
  --min-market-cap 200000000000 \
  --horizon 42 --top-n 50 \
  --buy-rank 28 --hold-rank 90 \
  --train-years 3 \
  --buy-fee 0.05 --sell-fee 0.25 \
  --no-cash-out --no-cache \
  --output run --save-picks
```

> **Note:** This is the canonical production command (3yr rolling window, large-cap universe ≥200B KRW, 42-day horizon). It produced Sharpe 1.30, Ann. Return 21.48%, Max DD -14.28% over 9 out-of-sample years (2018–2026).
> - `--buy-rank`/`--hold-rank` defaults are 10/90

See [model/BACKTEST.md](model/BACKTEST.md) for all CLI flags and model hyperparameters.

---

## Step 3: View Results

Output files in `runs/myrun/`:

| File | What to look at |
|------|----------------|
| `report.png` | Equity curve vs benchmark, rolling Sharpe, sector attribution, IC |
| `results.csv` | Per-rebalance returns, alpha, IC, turnover, quintile returns |
| `picks.csv` | Every stock pick with entry/exit price and forward return |
| `picks.png` | Holdings heatmap and sector allocation over time |

**Key metrics to check:**

| Metric | Good threshold | What it means |
|--------|---------------|---------------|
| Mean IC | ≥ 0.05 | Rank correlation between scores and returns |
| IC IR | ≥ 1.5 | IC stability (signal-to-noise ratio) |
| Quintile monotonicity | Q5 > Q4 > … > Q1 | Ranking consistency |
| Down capture | < 0.7 | Downside protection vs benchmark |
| Sharpe t-stat | > 2.0 | Statistical significance (use Newey-West) |

---

## Step 4: Get Today's Picks

```bash
python3 scripts/get_picks.py --model-path runs/myrun/model.pkl --top 20
```

---

## Step 5: Live Rebalancing

```bash
# Check schedule (dry-run, no orders placed)
python3 scripts/run_live.py --run myrun

# Execute orders on rebalance day
python3 scripts/run_live.py --run myrun --execute
```

See [LIVE_TRADING.md](LIVE_TRADING.md) for full setup including Kiwoom credentials and the automated scheduler.

---

## Verify Backtest Results Independently

```bash
python3 verification/verify_backtest.py --run myrun --tolerance 0.05
```

Cross-checks picks against Naver Finance adjusted prices. See `verification/README.md`.
