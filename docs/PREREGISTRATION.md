# Pre-registration — corrected engine, first run

Written 2026-12-05, before any result from the corrected engine (filing vintages, session
calendar, execution windows, proxy settlements) has been seen. Every earlier number in `runs/`
came from the superseded engine and does not count.

## What is fixed now

- Command: `scripts/run_prereg.sh`. It is the `seed3_uni` configuration already chosen before
  this date: 3-seed LightGBM, 42-session horizon, top 50, buy rank 28, hold rank 90, 3-year
  rolling training window, market cap ≥ 200B KRW, buy 0.05% + sell 0.25% + 0.3% slippage per
  side, no cash-out, no stop-loss.
- Benchmark: `universe`, the equal-weighted eligible universe. The portfolio is equal-weighted
  stocks from that universe, so this is the like-for-like comparison. It is not switched later.
- Filing dates: `deadline` is the primary run because it matches the live model, whose filings
  are downloaded on time. `strict` runs alongside as the robustness check.
- Trials: `--n-trials 50`. `runs/` holds 19 run folders, and the docs list about 30 kept or
  reverted experiments (capacity, targets, weighting, validation design, dual model, feature
  drops, cap grid, seeds, benchmark, stop-loss). Feature add/revert rounds were not all recorded,
  so 50 is a floor-leaning estimate, not an upper bound.

## Decision rule

The strategy counts as credible only if, in the primary run:

1. Deflated Sharpe P(skill) ≥ 0.95 at 50 trials, and
2. Active return versus `universe` has HAC p < 0.05, and
3. The `strict` run's active return has the same sign.

Otherwise: paper trading only.

## After the first run

- No parameter, feature or benchmark changes. A change is a new trial: raise `N_TRIALS` in
  `scripts/run_prereg.sh`, add a line below, and re-run both modes.
- All history 2010–2026 has been looked at, so it cannot be a true holdout. The only unseen
  sample is forward paper trading from 2026-12-05, with this exact configuration.

## Trial log

| Date | Change | N_TRIALS |
|------|--------|----------|
| 2026-12-05 | Registered | 50 |
| 2026-12-06 | Attempt 1 aborted at fold 2016 (deadline mode): delisting settlements missed exits with no matching KIND record (preferred shares, reused codes, dissolution-by-merger settled at zero, zero-volume delisting-day row read as a market transfer). Data fix only, no model or config change; no test-period result had been produced. Log kept at `runs/prereg_run_aborted1.log`. Re-run from scratch | 50 |
| 2026-12-06 | Attempt 2 aborted at fold 2025 (both modes): the session calendar (exchange_calendars 4.5.5) counted six days KRX was closed (2024-10-01, 2025-01-27, 2025-06-03, 2026-05-25, 2026-06-03, 2026-07-17), so labels ending on them never resolved. Calendar fix only (`KRX_CLOSED` in `ml/backtest/sessions.py`, checked by `scripts/verify_db.py`); no model or config change; no test-period result had been produced. Log kept at `runs/prereg_run_aborted2.log`. Re-run from scratch | 50 |
| 2026-12-06 | Attempt 3 aborted at fold 2025: a universe-benchmark holding (001570 금양) was halted from 2025-03-21 to the data end, so it had no value. New data rule: a stock still halted on the last day of data settles at zero after a halt longer than 365 days (delisting review), otherwise at its last trade (`etl/delisting_settlements.py`); 112 such stocks, 39 at zero. `scripts/verify_db.py` now fails if any stock stops trading without an exit value. No model or config change; no test-period result had been produced. Log kept at `runs/prereg_run_aborted3.log`. Re-run from scratch. Robustness to report: last-trade valuation for all ongoing halts | 50 |
| 2026-12-07 | Alpha search after the failed run. Screen 10 investor-flow and short-selling factors (`research/alpha_screen.py`, predicted signs fixed in code before the first run) on the prereg rebalance dates. Each factor is a trial | 60 |
| 2026-12-07 | Second batch, added before any screen result was seen: value is absent from the model. Book/market, earnings yield, operating cash-flow yield, trailing dividend yield, and their rank composite (book/market, earnings, dividend), all predicted positive | 65 |
| 2026-12-08 | Screen result (`runs/alpha_screen.md`): value (all four, dividend yield IC t 5.5) and retail share of trading (IC t 5.3) add to size and model controls; retail net buying adds with the sign opposite to the prediction; foreign, institutional and short-balance factors do not. Run `alpha1`: the registered configuration plus six features in `ml/features/value_flow.py` (book_to_market, earnings_yield, cashflow_yield, dividend_yield, retail_share_20d, retail_net_20d), both filing modes, same decision rule | 66 |
| 2026-12-08 | `alpha1` attempt 1 stopped while building features, before any fold result: the dividend yield expired each dividend a year after its record date, which empties December payers' yields every January until the new decision is filed. Fixed to 365 days from the filing date (`tests/test_value_flow.py`); no other change. Re-run from scratch | 66 |
| 2026-12-08 | `alpha1` result: deadline Sharpe 0.43, active HAC t=2.05 p=0.044, P(skill)=0.220; strict Sharpe 0.37, HAC p=0.310, same sign. Rule 1 fails. Costs take 0.47% of a 1.17% gross active return per period. Trial 67: promote the low-turnover book the engine already simulates next to the primary (hold rank 120, score smoothing 0.7, `portfolio_return_tuned`), which beat the primary in all four runs so far. Same decision rule, scored on the `alpha1` runs | 67 |
| 2026-12-08 | Trial 67 result: deadline Sharpe 0.54, total 190% vs 18.5%, active HAC t=3.63 p<0.001 (plain t=2.84), P(skill)=0.353, active positive in 13 of 14 years; strict Sharpe 0.48, HAC t=2.01 p=0.048, same sign. Rule 1 fails, rules 2 and 3 pass: paper trading only | 67 |

## Result (attempt 4, 2026-12-06): fails, paper trading only

| | deadline (primary) | strict |
|---|---|---|
| Ann. return / Sharpe | 5.55% / 0.39 | 5.20% / 0.38 |
| Total vs benchmark (2013–2026) | 111.3% vs 18.5% | 102.0% vs 24.1% |
| Active return HAC | t=+1.86, p=0.067 | t=+1.31, p=0.193 |
| Deflated Sharpe P(skill), 50 trials | 0.212 (hurdle Sharpe 0.62) | 0.197 |
| IC mean / t | +0.092 / 8.66 | +0.096 / 8.34 |

Rule 1 fails (0.21 < 0.95), rule 2 fails (p=0.067 ≥ 0.05), rule 3 passes (same sign). Outcome as
registered: paper trading only, no live capital. The ranking signal is real (IC t≈8.7, gross decile
spread Sharpe 1.42); the long-only top-50 portfolio after costs does not clear the bar. Active
return is concentrated in 2013–2015; 2016–2025 spreads are near zero.

## Forward test (frozen 2026-12-08)

The trial-67 book is frozen for forward paper trading. The 2026-12-05 configuration above is
superseded; its forward record had not started.

- Model: `runs/alpha1_deadline/model.pkl` (3-seed LightGBM, 40 features including
  `ml/features/value_flow.py`, trained on the three years before 2026). Before each new year's
  first signal `scripts/run_live.py` refits it with `scripts/refit_model.py`, the backtest's own
  fold training on the latest three years (it reproduces the backtest's 2026 model exactly, score
  correlation 1.0). The refit is not a new trial.
- Book: top 50, equal weight, new names within rank 28, holdings kept within rank 120, score
  smoothing 0.7 (`build_picks` and `smooth_scores` in `ml/models/scoring.py`, shared by the
  backtest and `scripts/run_live.py`), the 42-session schedule of `runs/alpha1_deadline/picks.csv`.
- Account: Kiwoom mock (`KIWOOM_MOCK=true`). First period: the first scheduled rebalance after
  2026-12-08.
- Benchmark: the equal-weighted eligible universe (market cap ≥ 200B KRW) on the same sessions.
- Data each run: prices, index, adjusted prices, KRX investor flows, DART filings and dividends
  (all in `run_live.py`'s update step). DART financial ZIPs are manual and must be added each
  quarter, or the value and profitability features go empty 180 days after the last filing.
- Proposed rule for real money (Claude's proposal, to be confirmed before the first forward
  result): after 12 forward periods (about two years), real capital only if the forward active
  return against the benchmark is positive and its per-period mean is not below the backtest's
  lower 95% bound.

Data refresh, 2026-12-09 (not a new trial): imported DART FY2025 annual and 2026 Q1-Q3 archives,
and investor flows for 2026-07-29 onward. `alpha1` re-run unchanged as `alpha1r_deadline` and
`alpha1r_strict`; only 2026 inputs differ. The frozen forward-test model is still
`runs/alpha1_deadline/model.pkl`.

Data refresh result (2026-12-09, `alpha1` to `alpha1r`, same config). Low-turnover book:
deadline total 190% to 180%, Sharpe 0.54 to 0.52, HAC t 3.63 to 3.61, P(skill) 0.35 to 0.33;
strict total 142% to 138%, Sharpe 0.48 to 0.47, HAC t 2.01 to 1.98 (p 0.048 to 0.051),
P(skill) 0.28 to 0.27. Strict p is now just above 0.05. Decision unchanged: paper trading only.
Correction to the note above: some deadline-mode inputs before 2026 also changed, because the
new archives include companies whose fiscal year ends off December, with periods ending in 2025.

Screen batch 3 (2026-12-09, trials 68 to 78, logged before the first run): seven DART filing events
in the last 180 days (buyback, share cancellation, treasury sale, rights issue, convertible or warrant
bond, supply contract, largest-shareholder change), earnings-announcement reaction, 60-session
overnight and intraday returns, 21-session maximum daily return. Predicted signs and pass mark
(FM t >= 3 and positive slope from 2016) are in `research/event_screen.py`. The frozen model is not
changed by this screen.

Screen batch 3 result: only `rights_issue` met the pass mark (FM t 3.25; t 1.56 from 2016). Six of the
seven events had the predicted sign. See `runs/event_screen.md`.

Trial 79 (`alpha2`, logged before the run): `alpha1` plus all seven event flags (the whole family, not
only the passer, so no feature is chosen on its screen result). Same settings otherwise, run in
`deadline` and `strict` modes. It is proposed to replace `alpha1` as the forward-test model, before the
first signal on 2027-01-05, only if the low-turnover book beats `alpha1r` on both Sharpe and HAC t in
both modes. Otherwise `alpha1` stays.

Trial 79 result (`alpha2` vs `alpha1r`, low-turnover book, 79 trials for alpha2). Deadline: Sharpe 0.52
to 0.55, HAC t 3.61 to 3.44, P(skill) 0.33 to 0.34. Strict: Sharpe 0.47 to 0.52, HAC t 1.98 to 2.29,
P(skill) 0.27 to 0.31. The replacement rule needs both Sharpe and HAC t higher in both modes; deadline
HAC t is lower, so the rule is not met and `alpha1` stays the forward-test model. The high-turnover
book improves in both modes (deadline t 2.03 to 2.31, strict 1.04 to 1.64). Rule 1 still fails
(P(skill) far below 0.95). Paper trading only.

Trials 80 and 81 (breadth, logged 2026-12-09 before the runs): `alpha1` settings with 100 names
(`bw100`: buy rank 56, hold 180, tuned hold 240) and 150 names (`bw150`: buy 84, hold 270, tuned hold
360), scaling the 50-name ranks. Diagnostic that motivated it: the best fifth of the ranking earns the
same active return as the top-50 book (+1.11% against +1.16% per period, gross). Deadline mode first.
A wider book replaces the 50-name book only if its low-turnover book has deadline HAC t above `alpha1r`
(3.61) and Sharpe at least 0.52, and then also improves HAC t in strict mode.

Diagnostic, not a model trial (2026-12-09): futures hedge and index comparison on `alpha1r_deadline`,
2016 onward (63 periods; KOSDAQ150 futures start 2016). Low-turnover book minus a 50/50 KOSPI200 and
KOSDAQ150 futures-index return: Sharpe -0.24 (beta-scaled out-of-sample hedge: -0.21), because the
cap-weighted indices beat the equal-weighted eligible universe (+1.82% against +0.47% per period).
Buy-and-hold KOSPI200 futures index over the same periods: Sharpe 0.56, total +257%, against the book's
0.41 and +86%; 2013 onward it is 0.43 and +197% against 0.53 and +180%. The book beats its registered
benchmark, not the large-cap index, in the later years. Index figures are price indices without dividends;
whether the book's returns include dividends has not been checked. A futures hedge is therefore not a
route to improvement here.

Trials 80 and 81 result (deadline mode, 81 trials): low-turnover book, 50 names (`alpha1r`) Sharpe 0.52,
HAC t 3.61; 100 names (`bw100`) 0.44 and 2.89; 150 names (`bw150`) 0.43 and 2.89. The
adoption rule (deadline HAC t above 3.61 and Sharpe at least 0.52) is met by neither width, and the
frozen 50-name model stays. Strict mode was not run because the deadline condition failed.

Screen batch 4 (2026-12-09, trials 82 to 89, logged before the first run). Direction fixed in advance;
pass mark as batch 3 (FM t >= 3 in the predicted direction and positive FM slope from 2016, controlling for
log size, the six alpha_screen controls, dividend yield and retail share). Sources: the first is a recent
paper found by web search (Kang, arXiv 2512.14134, Dec 2025, preprint, Korean data 2020 to 2024); the rest
are classic anomalies named from memory, not looked up.
  hv_inst_60   (+)  institutions' net buying on high-volume days, share of that volume, 60 sessions.
                    High volume = traded value at least 2x the previous 20-session mean (my operationalisation).
  hv_frg_60    (+)  same for foreigners (my extension of the above).
  limit_hits_60 (-) days closing at the daily price limit (+15% before 2015-06-15, +30% after), 60 sessions.
  ivol_60      (-)  standard deviation of daily returns after removing the equal-weighted market, 60 sessions.
  skew_60      (-)  skewness of daily returns, 60 sessions.
  net_issue_252 (-) log change in split-adjusted share count over 252 sessions.
  asset_growth (-)  total assets over total assets one year earlier, from dated filings.
  season_1_5   (+)  mean return of the same 42-session window in each of the previous 1 to 5 years.
The frozen forward-test model and `alpha1` are unchanged by this batch.

Screen batch 4 result: `limit_hits_60` met the pass mark (IC t 7.8; FM t 3.98, 3.53 from 2016); no other
factor did. Near misses: `net_issue_252` (FM t 2.85), `ivol_60` (IC t 5.9, FM t 1.67). `hv_inst_60`, the
factor from the recent Korean paper, had the wrong sign (FM t -2.66) and did not replicate. Sanity check:
stocks with at least one limit hit in the previous 60 sessions had active return -2.8% over the next 42
sessions (n 2212), three or more hits -7.1% (n 441), negative in 12 of 14 years; 7.8% of stock-dates
have a hit. Details in `runs/lit_screen.md`.

Trial 90 (`alpha3`, logged before the run): `alpha1` plus `limit_hits_60` only (the factor that passed, no
other). Same settings otherwise; deadline mode, then strict. Same adoption rule as `alpha2`: the
low-turnover book must beat `alpha1r` on both Sharpe (0.52 deadline, 0.47 strict) and HAC t (3.61, 1.98) in
both modes. Features other than `limit_hits_60` stay as in `alpha1`, including `alpha2`'s event flags,
which are excluded.

Trial 90 result (`alpha3` vs `alpha1r`, 90 trials for alpha3, low-turnover book). Deadline: Sharpe 0.52 to
0.47, HAC t 3.61 to 2.87, P(skill) 0.33 to 0.23; strict: Sharpe 0.47 to 0.47, HAC t 1.98 to 1.80, P(skill)
0.27 to 0.23. Mean rank IC is unchanged (0.0985 to 0.0984 deadline, 0.1022 to 0.1013 strict). The adoption
rule is not met and `alpha1` stays. The model appears to capture what limit-up hits carry through its
existing features: the factor adds to the six linear controls but not to the LightGBM model.

Trials 91 and 92 (horizon, logged 2026-12-10 before the runs): `alpha1` features and settings with the
label horizon and rebalance interval set to 63 sessions (`h63`, trial 91) and 126 sessions (`h126`,
trial 92); top 50, buy rank 28, hold 90, tuned hold 120, smoothing 0.7, all unchanged. Motivation: 42
sessions was chosen once and never varied; the model is better at avoiding losers, a signal that may
last longer. Run order h63 deadline, h63 strict, h126 deadline, h126 strict. Adoption rule as before: the
low-turnover book must beat `alpha1r` on Sharpe (0.52 deadline, 0.47 strict) and HAC t (3.61, 1.98) in
both modes. Caveat declared now: fewer periods (about 54 and 27 against 81) lower HAC t mechanically, so
a miss on t with a higher Sharpe is reported as inconclusive, not as adoption. `alpha1` features here
means `alpha1r` features: `event_*` and `limit_hits_60` are excluded.

Trial 91 result (`h63` deadline, 91 trials). Plain top-50 Sharpe 0.43; low-turnover book Sharpe 0.44, against
0.52 for `alpha1r`. The rule needs 0.52 or more in both modes, so it is not met. The strict run was stopped
unfinished to save time (adoption already impossible) and no strict figures exist. Trial 92 (`h126`) runs as
planned.

Trial 92 result (`h126`, 92 trials, 27 periods). Low-turnover book: deadline Sharpe 0.45 (total 196%), strict
Sharpe 0.34 (total 118%); plain top-50: deadline 0.38, strict 0.46. Against `alpha1r` (0.52, 0.47) the rule is
not met in either mode. Horizon 42 stays. Neither longer horizon improved risk-adjusted return; 126 sessions
gives 27 periods, too few to separate from noise. No tuning of horizon beyond these two trials.

Trials 93 and 94 (market-cap floor, logged 2026-12-10 before the runs): `alpha1r` features and settings with the
minimum market cap lowered from 200B to 100B (`mc100`, trial 93) and 50B KRW (`mc50`, trial 94). The model is
refit on the wider universe and the equal-weighted benchmark widens with it, so absolute returns are not
like-for-like with `alpha1r`; the rule uses the low-turnover book's Sharpe and HAC t as before. Adoption: Sharpe
and HAC t above `alpha1r` (0.52 / 3.61 deadline, 0.47 / 1.98 strict) in both modes. Also reported, not part of the
rule: median traded value of the picks and the share of picks under 200B, because small-cap results depend on
liquidity the 100M KRW test size may overstate. Order: mc100 deadline, mc100 strict, mc50 deadline, mc50 strict;
a strict run is skipped when the deadline run already misses the rule.

Trial 93 result (`mc100` deadline, 93 trials). Low-turnover book Sharpe 0.53 (alpha1r 0.52 to 0.53 by my
recomputation), total 184% (180%); active return per period 1.02% (0.98%); HAC t on active return 2.82 against
3.27 for `alpha1r` on the same recomputation (reported plain-book t 2.37), P(skill) 0.29. Sharpe about equal,
t lower: the rule is not met in deadline mode. The turnover variant adds nothing here (total
184% for both books). Why so little changed: only 17.7% of picks are under 200B (3.2% under 120B), median pick
market cap 452B; the model rarely selects the added small caps. Trial 94 (`mc50`) runs as planned.

Correction to the trial 93 entry (2026-12-10): the `mc100` strict run was not stopped. It had already finished when
I tried to stop it, and I then deleted `runs/mc100_strict/` by mistake. The report survives in `runs/mc_run.log`
(plain book: Sharpe 0.56, total 205%, HAC t 2.48, rank IC 0.130, P(skill) 0.34; low-turnover variant Sharpe 0.58),
better than `alpha1r` strict (Sharpe 0.47, t 1.98). The artifacts will be regenerated by rerunning
`mc100_strict` after the chain ends. The rule is still not met because deadline mode misses on HAC t; the strict
result is a mixed signal, not adoption.

Trial 94 result (`mc50` deadline, 94 trials; recomputed with the same code as `alpha1r`). Low-turnover book
(the book the rule uses): Sharpe 0.59 (alpha1r 0.53), total 222% (180%), HAC t 2.48 (3.27), so the rule is not
met on t. Plain top-50 book: Sharpe 0.65 (alpha1r plain 0.43), total 277% (121%), HAC t 2.86 (1.90), reported
P(skill) 0.46; rank IC 0.129. The turnover variant hurts here (total 277% to 222%). Of the picks, 38% are under
200B and 14% under 100B (median 271B). The rule was declared on the low-turnover book, so this is not adoption;
the plain-book gain is a post-hoc observation and would need its own pre-registered trial. Strict run follows.

Trial 94 strict result (`mc50` strict, 94 trials, same recomputation). Low-turnover book Sharpe 0.74 (alpha1r 0.48),
total 339% (138%), HAC t 3.38 (1.78); plain book Sharpe 0.69, total 320%, HAC t 2.98 (reported 2.82), rank IC 0.135,
P(skill) 0.51. Deadline: low-turnover Sharpe 0.59, t 2.48 against 0.53 and 3.27. The rule needs both modes and
fails on deadline t, so not adopted; the plain book beats `alpha1r` on Sharpe and t in both modes.

Trial 95 (`mc50liq`, logged 2026-12-11 before the run): the 50B floor plus `--min-daily-value 1000000000` (names
must trade at least 1B KRW a day), to test whether the gain survives restricting to names a larger account could
trade (at 20M KRW a name, a 1B KRW book is under 2% of daily value). Everything else as `mc50`. Because the plain
book is the post-hoc focus, the rule for this trial is declared now on the plain book: Sharpe at least 0.60 and HAC
t at least 2.5 in both modes (deadline first; strict skipped if deadline misses). If met, it is the candidate for a
write-up, still with P(skill) below 0.95 and read as research only. If missed, the 50B gain is a liquidity effect.

Trial 95 result (`mc50liq`, 95 trials, plain book; logged 2026-12-12 from `runs/mc50liq_run.log`). Deadline: Sharpe
0.49, total 171%, HAC t 2.53, P(skill) 0.26. Strict: Sharpe 0.64, total 297%, HAC t 4.12, P(skill) 0.44. The rule
(Sharpe at least 0.60 and t at least 2.5, deadline first) fails on deadline Sharpe, so it is not met and the 50B
gain reads as a liquidity effect. Strict ran although the rule said to skip it after a deadline miss. Ex-2020
stress test failed on deadline (Sharpe 0.52 against the 0.70 bar). All 95 variants sit below the luck hurdle of
Sharpe 0.68. Correction: an earlier chat summary listed the `mc50liq` modes in the wrong order.

Trials 96-98 (avoid-list and retail regime, logged 2026-12-12 before any stock-level result). Design:
`docs/superpowers/specs/2026-12-12-avoid-list-retail-regime-design.md`; plan:
`docs/superpowers/plans/2026-12-12-avoid-list-retail-regime.md`. Base is the `prereg_deadline` and `prereg_strict`
model scores, no model change.
- Trial 96, H1: holding the eligible universe minus the model's worst 10% beats the equal-weighted universe,
  net of costs, with Newey-West p below 0.05 and the same sign in both modes. The 20% cut (`q1_ret`) is a
  robustness row, never selected; 5% needs saved scores and is also robustness only.
- Trial 97, H2: bottom-decile minus universe return is more negative in the high-`ind_share_20` tercile than the
  low, terciles taken within each date.
- Trial 98, H3: Fama-MacBeth interaction of `value_combo` rank and `ind_share_20` rank is positive, with the
  `alpha_screen` controls.
Deflation uses 98 trials (95 model trials plus these 3). The design doc said 53, counting only the 50
preregistered trials; 98 is the stricter count and is the one used. H2 and H3 are exploratory.
Step 0 (gross, from `results.csv`, no stock-level data) was run before this entry was written: avoid-list 10%
active +0.25% (deadline) and +0.33% (strict) per 42-session period, Newey-West t 4.25 and 5.19; it is
reported in `runs/avoid_list.md`. Because Step 0 preceded this entry, H1 is not a clean prediction; the
net-of-costs test on saved scores is the real one.

Trials 96-98 results (2026-12-12; details in `runs/avoid_list.md`). Rulings: (1) The first `--save-scores` rerun
built 48 features against 34 in the preregistered runs (14 added after 2026-12-05) and is not used for any test; a
second rerun with those 14 excluded (`prereg_scores2_*`) is the base. (2) That rerun matches the preregistered
strict results to float noise and the deadline results in 73 of 81 periods; the 8 differing periods start 2025-06
and are attributed to database updates, not to a code change. (3) Costs charge only the trades caused by the
exclusion rule; the benchmark's own equal-weight rebalancing is charged to neither side. (4) The beta-hedge
variant in the plan is not built: the test is active return against the equal-weighted universe, which is already
market-relative, and a futures hedge would need a daily portfolio series the engine does not save; cost if wrong:
no hedged Sharpe figure. Results: H1 net +1.1% a year (deadline, NW t 3.09) and +1.6% (strict, t 4.13), active DSR at
98 trials 0.79 and 0.95, so the Newey-West gate is met in both modes and the 0.95 credibility bar is met in strict
only. H2 not supported (NW t -0.82 deadline, -1.75 strict). H3 interaction FM t 3.99, exploratory.
