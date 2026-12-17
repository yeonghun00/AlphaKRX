# Design: avoid-list and retail-regime tests (alpha research round 2)

Date: 2026-12-12. Status: draft for approval.

## Intent and why

Parameter tuning is exhausted: 95 trials, every variant below the luck hurdle (Sharpe 0.68), Deflated
Sharpe P(skill) 0.12-0.46. The user wants research that is deeper and more original, not another sweep.
Aim: a defensible finding for quant-job credibility, and a tradable edge if one exists. Both outcomes
(edge found, honest null) are acceptable.

Two linked observations from the repo drive this round:

1. The model's worst quintile is its strongest bucket (Q1 -2.48% vs Q5 +2.20% per 42-session period on
   `mc50liq_strict`). Literature says mispricing sits mostly in the short leg (Stambaugh-Yuan), which a
   long-only Korean book cannot short.
2. `ind_share_20` (retail share of trading value) has the strongest rank IC in the screen (0.11, t 5.3) but a
   weak top-quintile spread (active t 1.0). Korean anomalies are reported to be stronger where retail
   trades heavily (MAX, turnover, crash-probability papers).

## Goals

- G1 (avoid-list). Test whether holding the whole eligible universe minus the predicted bottom decile
  beats the equal-weighted universe, after costs, with an index-futures hedge variant.
- G2 (retail regime). Test whether the model's bottom-bucket underperformance, and the value and lottery
  factors, are stronger in the high-retail-share tercile.
- G3. A trial ledger and a decision rule written before any result is seen.

## Non-goals

- No new model, features or hyperparameters. No change to the preregistered engine config.
- No filing-text embeddings and no co-trading network in this round. The co-trading network is the
  candidate next step if G2 shows the retail-share effect is real.
- No live trading change.

## Anti-goals (failure even if the code runs)

- Choosing the cut size or tercile boundaries after seeing results.
- Reporting only the better of strict and deadline.
- A result that survives only gross of costs, or only with a portfolio of stocks that cannot be bought at
  100M KRW size.
- Not counting trials. Every test below adds to the ledger and to `--n-trials` in later deflation.

## Constraints

- All 2010-2026 history has been looked at, so it is not a holdout. The only unseen sample is forward
  paper trading from 2026-12-05. This round is therefore development evidence, discounted by trial count,
  not confirmation.
- Base run is `runs/prereg_deadline` (config fixed 2026-12-05, 50 trials), with `prereg_strict` as the
  robustness run. Not `mc50liq`, which is one of the 95-trial variants.
- `picks.csv` holds only the top 50 names per date, so full-universe scores are not saved. `results.csv`
  does hold per-period `q1_ret..q5_ret`, `bottom_decile_return`, `benchmark_return`.

## Approaches considered

- **A. Avoid-list first, then retail interaction (chosen).** Cheap, reuses existing output, tests the one
  structural oddity found. Ceiling is small: excluding 10% of names at about -2.5% per period is roughly
  +0.25% per period, about 1.5% a year gross, so it will not rescue the Sharpe by itself.
- B. Co-trading network first. Most novel, but many free choices (window, graph threshold, lead-lag lag),
  heavy compute, and no evidence yet that retail flow matters beyond one IC.
- C. Filing-text embeddings. Korean text, costly, and recent work says embeddings overlap known anomalies.

The user chose A, and said B would follow if A supports it.

## Design

**Step 0, free check (no rerun).** From `runs/prereg_deadline/results.csv` and `prereg_strict`, compute the
avoid-list active return per period as -(0.1 x (bottom_decile_return - benchmark_return)), gross, with
HAC t-stat and sub-period split. This takes minutes and may kill G1 outright.

**Step 1, save scores.** Add a `--save-scores` option so a backtest rerun writes the full-universe score
and forward return per date (same config, same seeds). Needed for G1 net of costs and for all of G2.

**G1 detail.** Portfolio: equal-weighted eligible universe minus the bottom 10% by sector-neutral score.
The 10% cut is fixed now. 5% and 20% are reported as robustness, never selected. Costs: charge the exclusion
turnover only, using the engine's fee and slippage settings. Hedge variant: short KOSPI200/KOSDAQ150 futures
(`deriv_index_daily`) to remove market beta, as a secondary table. Implementability: report how many
positions are needed and the average KRW per position at 100M KRW.

**G2 detail.** Per date, rank stocks by `ind_share_20` (existing `flow_factors` in `research/alpha_screen.py`)
into terciles within the cross-section. Pre-declared hypotheses, all with the sign stated first:
- H1: avoid-list active return > 0, HAC p < 0.05, same sign in strict.
- H2: the model's bottom-decile minus universe return is more negative in the high-retail tercile than in
  the low tercile.
- H3: Fama-MacBeth interaction of `value_combo` rank x `ind_share_20` rank is positive, with the screen's
  existing controls.

**Decision rule.** G1 counts as a candidate only if H1 holds net of costs in deadline and strict, and the
Deflated Sharpe uses the full ledger count. Otherwise record a null. H2 and H3 are exploratory and can
only motivate the co-trading follow-up, never a claim on their own.

**Trial ledger.** New section in `docs/PREREGISTRATION.md`: avoid-list (1 trial at 10%; 5% and 20% not
counted as selectable), H2, H3. Total +3 on top of the existing count.

## Left to the builder

- Where `--save-scores` hooks into `scripts/run_backtest.py` and how little it must change.
- File layout: `research/avoid_list.py`, `research/retail_regime.py`, output `runs/avoid_list.md`. Reuse
  `ml/backtest/stats.py` for HAC and Deflated Sharpe, and `research/alpha_screen.py` for panel and flow
  factors.
- The way to handle 450-position implementability (full list, or a size-weighted subset) is my call to
  settle when numbers exist; the gross result comes first.
