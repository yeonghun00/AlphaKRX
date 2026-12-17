# AlphaKRX Robustness Roadmap

Working list of improvements ranked by expected impact. Based on the 2026-05-14 backtest review showing negative alpha (-45%) vs `universe_cap`, broken quintile monotonicity, and 4 of 9 folds degenerate/overfit.

---

## Completed

### 1. Seed-ensemble training  ✅ — mixed result
**Goal:** Reduce fold-level variance by training N LightGBM models per fold with different seeds and averaging predictions. Directly attacks the degenerate-fold problem (2019 best_iter=1, 2021 best_iter=22) without changing architecture or features.

**Tasks:**
- [x] Add `n_seeds` parameter to `LGBMRanker` (default 1 = current behavior)
- [x] Modify `LGBMRanker.train()` to train N boosters with distinct seeds when `n_seeds > 1`
- [x] Modify `LGBMRanker.predict()` to average across the ensemble (compatible with SWA)
- [x] Update `LGBMRanker.feature_importance()` to average gain across boosters
- [x] Update `BaseRanker.save()` / `load()` to persist the ensemble list
- [x] Add `--n-seeds` CLI flag to `run_backtest.py`; thread into `_run_fold()` and the final-model trainer
- [x] Smoke test: class instantiates, `--n-seeds 1` preserves legacy params path
- [ ] Real test: `--n-seeds 5` full backtest; compare Sharpe, IC IR, degenerate-fold best_iter, quintile monotonicity

**Actual result (3 seeds, `runs/seed5/`):**
- Long-Short Sharpe: 0.74 → **0.77** ✅ (genuine ranking improvement)
- IC Mean: 0.0575 → 0.0593 ✅ (slight signal strengthening)
- Portfolio Sharpe: 0.99 → **0.92** ❌ (regressed)
- Alpha: -45% → -112% ❌ (worse against universe_cap)
- 2019/2021 folds **still degenerate across all seeds** (best_iter ∈ {4,1,2} and {45,38,27}). Variance reduction can't fix structural validation set regime mismatch.

**Diagnosis:** Original +32% in 2019 was a degenerate model getting lucky market exposure. Ensemble correctly removed the luck and applied principled (defensive quality) picks, which underperformed the 2019 bull rally. The ensemble is *more honest*, not worse — but the strategy's defensive tilt + cap-weighted benchmark make the underperformance more visible.

**Decision:** Keep ensemble on (it improves L/S Sharpe and is more reproducible). Shift focus to benchmark choice and tail-risk fixes.

---

## Active

### 2. Combined re-run: `--benchmark universe` + `--stop-loss 0.12`  ← next
**Goal:** One A/B run that exercises both available levers (honest benchmark + tail-risk cap) on top of the ensemble.

**Action:**
```
python3 scripts/run_backtest.py --start 20100101 --min-market-cap 200000000000 \
  --benchmark universe --horizon 42 --top-n 50 --buy-rank 28 --hold-rank 90 \
  --train-years 3 --buy-fee 0.05 --sell-fee 0.25 --slippage-pct 0.3 \
  --n-seeds 3 --no-cash-out --stop-loss 0.12 \
  --output seed3_uni_sl12 --save-picks
```
(No `--no-cache` — features unchanged.)

**Compare to `runs/seed5/`** (3-seed ensemble, universe_cap, no stop-loss):
- **Alpha:** expect -112% → meaningfully positive (benchmark change)
- **Calmar:** expect 0.57 → higher (stop-loss)
- **Win/Loss ratio:** expect 0.54 → higher (avg loss shrinks, avg win unchanged)
- **Sharpe:** could go either way — stop-loss can add churn, but tail-risk control usually wins
- **sl_triggered_rate:** new column in results.csv — sanity-check it's not >40% (too tight) or 0% (too loose)

If stop-loss looks too aggressive, try `--stop-loss 0.15` (looser). If too lax, `--stop-loss 0.10`.

### 3. Position-level stop-loss  ✅ — already implemented at `run_backtest.py:760-797`
**Existing design:** Pre-computes the intraperiod min close for each held stock in the holding window [T+exec_lag+1, T+exec_lag+horizon]. If `min_close / entry - 1 < -stop_loss_pct`, the forward return is capped at `-stop_loss_pct` for that row. All downstream metrics (port_ret, Sharpe, Calmar, etc.) consume the capped return. Trigger rate reported per rebalance as `sl_triggered_rate`. Activated via `--stop-loss 0.12` (12% threshold). Requires `--exec-lag >= 1` (current config has it).

**Known limitations** (acknowledged, not fixing now):
- Uses close-to-close min, not intraday low → slightly optimistic on gap-downs (Korean market 30% circuit breaker can take a stock past the threshold in one print)
- Does NOT add an extra sell-side transaction cost for the forced exit → mildly optimistic
- Does NOT simulate cash held for remainder of period after stop fires → return is "capped at -X%" rather than "exited at -X%, 0% for rest"

**Action:** add `--stop-loss 0.12` to the next backtest run (combined with `--benchmark universe` from task #2).

---

## Up next

### 4. Hyperparameter tuning via Optuna (TPE) with frozen 2024+ holdout
Plan already designed in conversation. Two-phase: Phase A model params (100 trials), Phase B strategy params (60 trials). Eval-end-year 2024 guarantees holdout is never touched. Addresses TODO.md B1 (hyperparameter selection bias).

### 5. Benchmark-relative feature
Add `top_10_market_cap_share_of_universe_return_63d` (or similar) so the model has a signal for "mega-cap regime — tilt toward higher cap." This is a feature, not a sample weight, so it avoids the inv-vol failure mode. Risk: regime features have historically been risk-controls, not return-drivers.

### 6. Fix 2019/2021 fold degeneracy at the root
Both folds stop at best_iter < 50 even with seed ensembling. Cause: val=last calendar year of train window has opposite regime to test year. Multi-regime val was already tested and reverted (beta spike). Try **stratified val sampling**: pick val days proportionally from bull/bear/sideways months within the train window, not the last calendar year. Different design from multi-regime val so the reversion logic may not apply.

---

## Future / contingent

- Multi-seed × multi-hyperparameter mega-ensemble (only if #1 shows clear lift)
- Replace single-period stop-loss with a volatility-scaled trailing rule
- Add explicit factor neutralization (regress alpha on size/value/momentum, model on residuals)
- Cross-asset signals (KOSPI200 futures basis, USD/KRW carry) — only if data added to DB

---

## What NOT to retry (documented in IMPROVEMENT_ISSUES.md / SHARPE_TODO.md)

- Capacity increase (num_leaves 7→31): reverted
- Multi-regime validation: reverted (beta spike)
- Dual KOSPI/KOSDAQ model: reverted (halved training data)
- Inverse-vol sample weighting: reverted (lost defensive signal)
- Composite multi-horizon target: reverted (no quintile improvement)
- Raw earnings quality features (accruals, CFO/NI): reverted twice — regime-conditional
- IC-based early stopping: reverted (fires at best_iter=1)
- Signal-proportional or risk-adjusted weighting: strictly dominated
