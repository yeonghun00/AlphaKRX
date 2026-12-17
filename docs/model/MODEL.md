# Model & Backtest

> Historical examples and performance claims on this page predate the session-calendar and filing-vintage corrections. For current research assumptions see [backtest evaluation](../bias/EVAL.md).

## Architecture

```
DB (data/krx_stock_data.db)
    │
    ▼
ml/features/_pipeline.py     ← data loading, merging, orchestration
    │
    ▼
ml/features/registry.py      ← FeatureGroup base + @register + topological sort
    │
    ├── momentum.py           (intermediates only)
    ├── momentum_academic.py  (4 features)
    ├── volume.py             (2 features)
    ├── volatility.py         (1 feature)
    ├── fundamental.py        (4 features)
    ├── market.py             (1 feature)
    ├── sector.py             (4 features)
    ├── sector_neutral.py     (9 features)
    ├── distress.py           (3 features)
    ├── sector_rotation.py    (3 features)
    ├── macro_interaction.py  (2 features)
    └── earnings_momentum.py  (1 feature — earnings_growth_yoy)
    │
    ▼
ml/models/                    ← multi-model support
    ├── lgbm.py               LGBMRanker (default)
    ├── xgboost.py            XGBRanker
    └── catboost.py           CatBoostRanker
    │
    ▼
scripts/run_backtest.py       ← walk-forward backtest
scripts/get_picks.py          ← live stock picks
```

---

## How It Works

1. `FeatureEngineer` builds a panel of 34 features per stock per trading day from the DB
2. Forward returns are computed as targets (default: 21 trading days ahead)
3. Data is split into yearly walk-forward folds (train on N years, test on the next year)
4. A model (LightGBM/XGBoost/CatBoost) is trained per fold to predict outperformance
5. On each rebalance date, the model scores all eligible stocks, picks the top N, and simulates a portfolio
6. Transaction costs, turnover, and Spearman IC are tracked at every rebalance

See [FEATURES.md](FEATURES.md) for the full feature reference and [BACKTEST.md](BACKTEST.md) for CLI flags and hyperparameters.

---

## Universe Filters

Applied on every rebalance date before scoring:

1. **Penny stock exclusion**: `closing_price >= 2000` KRW
2. **Low liquidity exclusion**: Drop bottom 20% by 20-day average traded value
3. **Accrual quality filter**: Exclude positive net income + negative operating CF
4. **Market cap floor**: Default `200B KRW` (`--min-market-cap 200000000000`)
5. **Delisted stock exclusion**: Remove stocks after their delisting date

---

## Target Variable

Default: `target_residual_rank_{H}d` — cross-sectional rank of (forward return − beta × market return). Falls back to `target_rank_{H}d` if residual target is unavailable.

| Column | What it is |
|--------|------------|
| `target_residual_rank_{H}d` | Rank of (forward_return − beta × market_return), uniform [0,1] within each date. **Default.** |
| `target_composite_residual_rank` | Blend: 0.4×rank_21d + 0.4×rank_42d + 0.2×rank_63d. Opt-in via `--composite-target`. ⚠ Tested — Sharpe 1.34→1.12, quintile not improved. Not recommended. |
| `target_rank_{H}d` | Rank of raw forward return. Fallback only. |

**Why residual rank:** Removes market beta so the model learns stock selection skill, not market timing. The rank transformation normalises the target distribution to uniform [0,1] making cross-date training more stable.

---

## Walk-Forward Validation

```
Fold 1:  Train [2010–2012]  [43-day embargo]  Test [2013]
Fold 2:  Train [2011–2013]  [43-day embargo]  Test [2014]
...
```

- Last year of the training window is held out for early stopping validation (no data from test set)
- Early stopping watches **Huber loss** (stable). IC is logged per iteration via `feval` for diagnostic visibility but does not drive stopping — IC at early iterations is too noisy (spikes at iter 1-5 then crashes) to be a reliable stopping criterion
- 43-day embargo (auto-set to `horizon + exec_lag` at runtime) removes samples that overlap with the test period
- Each fold trains an independent model; final evaluation is out-of-sample across all folds

See [../bias/DATA.md](../bias/DATA.md) for look-ahead and survivorship bias controls, and [../bias/EVAL.md](../bias/EVAL.md) for execution, sample, and liquidity bias.

---

## Benchmark Notes

Default benchmark is `kospi200` (KOSPI 200 large-cap index). The trading universe is KOSPI+KOSDAQ 200B+ market cap, which includes KOSDAQ mid-caps not in KOSPI200.

**Implication:** Alpha vs KOSPI200 includes a size/KOSDAQ premium on top of stock selection skill. Years where KOSPI200 is dominated by a few large-cap names (e.g. 2025 semiconductor boom) will show large negative alpha even when the portfolio performs well in absolute terms.

**Recommended benchmark usage:**

| `--benchmark` | Use case |
|---|---|
| `kospi200` (default) | Investor communication, widely understood |
| `kospi` | Check KOSDAQ style tilt |
| `universe` | Equal-weight universe average — pure stock selection vs every investable stock equally |
| `universe_cap` | **Cap-weighted universe average** — most rigorous: weighted by market_cap from df, no DB query needed |

Run `--benchmark universe_cap` for the most apples-to-apples stock selection measurement. `universe` (equal-weight) slightly over-represents smaller stocks within the 200B+ filter.

---

## How to Add a New Feature

1. Create `ml/features/my_feature.py`:

```python
"""My custom features."""
from __future__ import annotations
import pandas as pd
from .registry import FeatureGroup, register

@register
class MyFeatures(FeatureGroup):
    name = "my_feature"
    columns = ["my_col_1", "my_col_2"]        # every column this group produces
    dependencies = ["closing_price", "ret_1d"] # columns produced by other groups

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        g = df.groupby("stock_code")
        df["my_col_1"] = g["closing_price"].pct_change(10)
        df["my_col_2"] = g["ret_1d"].rolling(10).std().droplevel(0)
        return df
```

2. Import it in `ml/features/__init__.py`:

```python
from ml.features import my_feature  # noqa: F401
```

The `@register` decorator adds it to the registry automatically. `FEATURE_COLUMNS` updates, and the model includes it on the next run.

**Key rules:**
- `columns` must list every column `compute()` adds
- `dependencies` must list columns produced by other groups (registry topologically sorts execution order)

**Coverage Rule (CRITICAL):**

All features in `columns` must have ≥70% coverage across all rows. The pipeline uses `dropna(subset=required_features)` which removes any row with a missing value in any required feature.

If a feature has lower coverage, it will cause row loss and degrade backtest quality:

| Coverage | Impact |
|----------|--------|
| ≥90% | Safe to add |
| 70-90% | Acceptable, monitor |
| <70% | Causes significant row loss |
| <40% | Dangerous - do not add without imputation |

**Before adding a feature:**
1. Compute coverage across multiple years (2018, 2020, 2022, 2024)
2. If coverage <70%, either:
   - **Make it optional**: Don't add to `columns` - compute it but don't require it
   - **Impute missing values**: Fill NaN with sector/date median
   - **Investigate**: Check if missing data is a data quality issue

**Safe example (optional feature):**
```python
@register
class MyOptionalFeatures(FeatureGroup):
    name = "my_optional"
    columns = []  # NOT required by model
    dependencies = []

    def compute(self, df):
        # Computed but not in columns, so not required
        df["my_optional_feature"] = compute_something(df)
        return df
```

---

## How to Add a New Model

1. Create `ml/models/my_model.py`:

```python
from __future__ import annotations
import numpy as np
import pandas as pd
from .base import BaseRanker

class MyRanker(BaseRanker):
    BEST_PARAMS = {"learning_rate": 0.03, "n_estimators": 800}

    def train(self, train_df, val_df=None, params=None, sample_weight=None):
        params = params or self.BEST_PARAMS.copy()
        X = train_df[self.feature_cols].to_numpy()
        y = train_df[self.target_col].to_numpy()
        # ... train model ...
        self.model = trained_model
        return self

    def predict(self, df):
        return self.model.predict(df[self.feature_cols].to_numpy())
```

2. Register in `ml/models/__init__.py`:

```python
from ml.models.my_model import MyRanker

def get_model_class(name):
    models = {
        "lgbm": LGBMRanker,
        "xgboost": XGBRanker,
        "catboost": CatBoostRanker,
        "my_model": MyRanker,    # ← add here
    }
```

3. Use it: `python3 scripts/run_backtest.py --model my_model`
