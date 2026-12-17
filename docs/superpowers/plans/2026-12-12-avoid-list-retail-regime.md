# Avoid-list and retail-regime tests Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test whether holding the eligible universe minus the model's predicted bottom decile beats the equal-weighted universe after costs (G1), and whether the model's bottom-bucket underperformance and value signals are stronger in high-retail-share stocks (G2).

**Architecture:** Step 0 reads existing `results.csv` columns (no rerun). Later tasks add a `--save-scores` dump to the backtest so G1 costs and G2 stock-level tests can run from one set of saved full-universe scores. Everything reports into `runs/avoid_list.md` and one ledger section in `docs/PREREGISTRATION.md`.

**Tech Stack:** Python 3.12, pandas, numpy, scipy, sqlite3, pytest. Reuse `ml/backtest/stats.py` (`compute_stat_significance`, `deflated_sharpe`) and `research/alpha_screen.py` (`build_panel`, `flow_factors`, `incremental`).

**Spec:** `docs/superpowers/specs/2026-12-12-avoid-list-retail-regime-design.md`

## Global Constraints

- Base run `runs/prereg_deadline`, robustness `runs/prereg_strict`; never `mc50liq`.
- Primary cut: bottom 10% by score, fixed now. 5% and 20% are reported, never selected.
- No change to model, features, hyperparameters or the preregistered engine config.
- Hypotheses and signs fixed before results: H1 avoid-list active > 0 (HAC p < 0.05, same sign in strict, net of costs); H2 bottom-decile minus universe return more negative in the high-retail tercile than the low; H3 `value_combo` rank x `ind_share_20` rank interaction > 0 in Fama-MacBeth.
- Trial ledger: +3 on the existing 50. Deflated Sharpe uses `n_trials=53`.
- H2 and H3 are exploratory and never a standalone claim.
- The user runs all git commands. Do not commit; leave the commit step to them.

## Review Focus

- A period whose `bottom_decile_return` or `benchmark_return` is NaN: drop it and report the count, do not zero-fill.
- `strict` and `deadline` having different period counts: align on `period_start` before comparing.
- Delisted stocks in the bottom decile: avoided loss must include the proxy settlement return the engine already applies, not drop them.
- Avoid-list needing hundreds of tiny positions at 100M KRW: report positions and KRW per position.
- A tercile with too few stocks on a date (new KOSDAQ listings): skip the date for that tercile and count it.

---

### Task 1: Step 0, free avoid-list check (gross)

**Files:**
- Create: `research/avoid_list.py`
- Test: `tests/test_avoid_list.py`

**Interfaces:**
- Produces: `avoid_active(results: pd.DataFrame, cut: float = 0.10) -> pd.DataFrame` returning columns `period_start, portfolio_return, benchmark_return, active`. Uses `bottom_decile_return` for `cut=0.10`, `q1_ret` for `cut=0.20`, raises `ValueError` otherwise. Portfolio return is `(bench - cut*bottom) / (1 - cut)`, valid because the benchmark is the equal-weighted universe and the bottom bucket is `cut` of its names.
- Produces: `summarize(frame: pd.DataFrame, n_trials: int) -> dict` with `mean_active`, `ann_active`, `nw_tstat`, `nw_pval`, `dsr`, `n`, `h1_sub` (first half, second half mean active), by calling `compute_stat_significance({}, frame, n_trials)`.

- [ ] **Step 1: Write failing tests** in `tests/test_avoid_list.py`:
  - `test_avoid_active_formula`: results with `benchmark_return=0.01`, `bottom_decile_return=-0.02` gives `portfolio_return == (0.01 + 0.002)/0.9` and `active == portfolio - 0.01` (approx).
  - `test_avoid_active_20_uses_q1`: `cut=0.20` reads `q1_ret`.
  - `test_avoid_active_rejects_other_cut`: `cut=0.05` raises `ValueError`.
  - `test_nan_periods_dropped`: NaN in `bottom_decile_return` drops that row.
- [ ] **Step 2:** Run `python3 -m pytest tests/test_avoid_list.py -v`. Expected: FAIL, module missing.
- [ ] **Step 3:** Implement the two functions in `research/avoid_list.py`, plus a `main()` that loads `runs/prereg_{deadline,strict}/results.csv`, prints a table for cuts 0.10 and 0.20, and writes the "Step 0" section of `runs/avoid_list.md`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Run `python3 research/avoid_list.py` and read the result. This is the gate: if gross H1 fails in either mode (mean active <= 0 or NW p >= 0.05 at 10%), record a null in `runs/avoid_list.md`, skip Tasks 3-4, and still run Tasks 5-6 (G2 is independent).

### Task 2: Ledger entry

**Files:**
- Modify: `docs/PREREGISTRATION.md` (append under "Trial log")

- [ ] **Step 1:** Add a dated section listing the three trials (H1 at 10%, H2, H3), the fixed cut and tercile rules, and that total trials become 53. Write it before running Task 1's result into the doc; the Task 1 numbers go in `runs/avoid_list.md`, not here.

### Task 3: `--save-scores` in the backtest

**Files:**
- Modify: `scripts/run_backtest.py` (near the `--save-picks` argument at line 932 and the picks writer at lines 769-799)
- Test: `tests/test_robustness.py` or a new `tests/test_save_scores.py`

**Interfaces:**
- Produces: with `--save-scores`, `runs/<output>/scores.csv` with columns `date, stock_code, score, score_rank, market_cap, sector, forward_return_42d_lag1_close, in_universe` for every eligible stock per rebalance date, same rows the quintile statistics use.

- [ ] **Step 1:** Test that a small synthetic backtest frame written through the new helper has one row per stock per date and the same `score_rank` ordering as the quintile assignment.
- [ ] **Step 2:** Run it, expect FAIL.
- [ ] **Step 3:** Add the flag and a `write_scores(frame, path)` helper reusing the frame the quintile code already ranks; no change to any score, rank or return calculation.
- [ ] **Step 4:** Run tests, expect PASS.
- [ ] **Step 5:** Rerun the prereg configuration for deadline and strict with `--save-scores` and the same seeds. Verify `results.csv` is byte-identical to the existing prereg `results.csv` (same SHA-256 as in `research_run.json`). If not identical, stop and report; the rerun is not the preregistered run.

### Task 4: G1 net of costs and hedge

**Files:**
- Modify: `research/avoid_list.py`
- Test: `tests/test_avoid_list.py`

**Interfaces:**
- Consumes: `scores.csv` from Task 3.
- Produces: `avoid_portfolio(scores: pd.DataFrame, cut: float) -> pd.DataFrame` (per date: names held, return, turnover vs previous date) and `net_active(portfolio: pd.DataFrame, buy_fee: float = 0.0005, sell_fee: float = 0.0025, slippage: float = 0.003) -> pd.Series` charging only the turnover from names entering or leaving the held set.

- [ ] **Step 1:** Tests: a two-date toy frame where one name moves into the excluded set gives turnover `1/n` and a cost equal to that fraction times fee plus slippage on each side; excluded set size equals `round(cut*n)`.
- [ ] **Step 2:** Run, expect FAIL.
- [ ] **Step 3:** Implement, then add a hedge table: subtract beta-scaled KOSPI200 or KOSDAQ150 future return from `deriv_index_daily` over each period, with beta from the prior 60 sessions of daily returns (no look-ahead).
- [ ] **Step 4:** Tests pass. Report positions and mean KRW per position at 100M KRW in `runs/avoid_list.md`.
- [ ] **Step 5:** Apply the H1 decision rule (net, deadline and strict same sign, NW p < 0.05, DSR with `n_trials=53`) and write the verdict.

### Task 5: G2 retail regime

**Files:**
- Create: `research/retail_regime.py`
- Test: `tests/test_retail_regime.py`

**Interfaces:**
- Consumes: `scores.csv` (Task 3) and `flow_factors(conn)` from `research/alpha_screen.py` for `ind_share_20`.
- Produces: `tercile(series_by_date: pd.DataFrame, col: str) -> pd.Series` giving 0/1/2 within each date, NaN when a date has fewer than 30 stocks, and `regime_table(scores, flows) -> pd.DataFrame` with bottom-decile minus universe return per tercile, HAC t for high minus low (H2), and the H3 Fama-MacBeth interaction slope and t using `incremental` controls.

- [ ] **Step 1:** Tests: `tercile` splits a 90-stock date into 30/30/30; a date with 20 stocks returns NaN; `regime_table` on synthetic data where only high-retail stocks have negative bottom-bucket returns gives a negative high-minus-low difference.
- [ ] **Step 2:** Run, expect FAIL.
- [ ] **Step 3:** Implement. Do not tune: terciles by date, `ind_share_20` as already defined, controls as in `alpha_screen.CONTROLS`.
- [ ] **Step 4:** Tests pass; run for deadline and strict and append to `runs/avoid_list.md`.

### Task 6: Verdict and next step

**Files:**
- Modify: `runs/avoid_list.md`, `docs/PREREGISTRATION.md` (results line under the ledger)

- [ ] **Step 1:** State H1, H2, H3 outcomes in three lines, with the trial count used.
- [ ] **Step 2:** If H2 or H3 supports the retail-share effect, note it as motivation for the co-trading network spec (a new brainstorm, not part of this plan). If not, say the retail-share lead is closed.

---

**Self-review notes:** Spec coverage: Step 0 (Task 1), `--save-scores` (Task 3), G1 costs, hedge and implementability (Task 4), H2 and H3 (Task 5), ledger (Task 2), decision rule (Tasks 4 and 6). Task 3 step 5 is the check that the rerun reproduces the preregistered run before any score is used.
