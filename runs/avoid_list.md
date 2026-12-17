# Avoid-list test

## Step 0: gross, from preregistered results.csv

Active = (universe minus worst bucket) minus equal-weighted universe, per 42-session period, before costs. `ann_active` = mean x 6 periods/year. NW = Newey-West. `dsr_total` deflates the Sharpe of the avoid-list's total return (mostly market beta, so harsh); `dsr_active` deflates the active series (the right yardstick for a signal). Both at 98 trials.

| mode     |    cut |   n |   mean_active |   ann_active |   nw_tstat |   nw_pval |   dsr_total |   dsr_active |   first_half |   second_half |   hit_rate |
|:---------|-------:|----:|--------------:|-------------:|-----------:|----------:|------------:|-------------:|-------------:|--------------:|-----------:|
| deadline | 0.1000 |  81 |        0.0025 |       0.0152 |     4.2506 |    0.0001 |      0.0568 |       0.9635 |       0.0026 |        0.0025 |     0.7654 |
| deadline | 0.2000 |  81 |        0.0041 |       0.0244 |     4.8904 |    0.0000 |      0.0818 |       0.9734 |       0.0043 |        0.0039 |     0.7284 |
| strict   | 0.1000 |  81 |        0.0033 |       0.0197 |     5.1873 |    0.0000 |      0.0758 |       0.9916 |       0.0030 |        0.0036 |     0.7531 |
| strict   | 0.2000 |  81 |        0.0043 |       0.0256 |     4.2239 |    0.0001 |      0.0933 |       0.9771 |       0.0037 |        0.0048 |     0.6914 |

## Side result: current-code 48-feature model (NOT the preregistered model)

`runs/prereg_scores_{deadline,strict}` reran the preregistered command with `--save-scores` on 2026-12-12, but
current code builds 48 features and the preregistered runs used 34. Extra: `book_to_market`, `cashflow_yield`,
`dividend_yield`, `earnings_yield`, the seven `event_*` flags, `limit_hits_60`, `retail_net_20d`, `retail_share_20d`.
`results.csv` is not byte-identical, so this is a different, never-preregistered model. Shown for information only;
it includes `retail_share_20d` as a feature, so it cannot be used for the retail-regime test (H2).
The binding test uses `runs/prereg_scores2_*` (same command with those 14 excluded), still running.

Avoid-list 10%, full-universe scores, 98-trial deflation of the active series:

| mode | gross ann. active | gross NW t | net ann. active | net NW t | net NW p | net DSR (active) | positions | KRW/position at 100M |
|---|---|---|---|---|---|---|---|---|
| deadline | 1.83% | 4.85 | 1.44% | 3.78 | 0.0003 | 0.892 | 464 | 215,000 |
| strict | 2.03% | 5.78 | 1.66% | 4.72 | 0.0000 | 0.970 | 520 | 192,000 |

Net charges only the trades the exclusion rule causes (sell on entering the excluded set, buy on leaving, fee plus
0.3% slippage). Mean exclusion turnover 13% of names per period.

## G1 on full-universe scores (`prereg_scores2`): the binding test

Cut 10% is primary and fixed; 5% and 20% are robustness only. Net charges only the trades the exclusion rule causes. DSR on the active series at 98 trials.

| mode     |    cut | basis   |   ann_active |   nw_t |   nw_p |   dsr_active |   hit_rate |   positions |   krw_per_position |   turnover |
|:---------|-------:|:--------|-------------:|-------:|-------:|-------------:|-----------:|------------:|-------------------:|-----------:|
| deadline | 0.0500 | gross   |       0.0097 | 4.1494 | 0.0001 |       0.9232 |     0.7778 |    490.4938 |        203876.1641 |     0.0741 |
| deadline | 0.0500 | net     |       0.0076 | 3.2464 | 0.0017 |       0.7534 |     0.7037 |    490.4938 |        203876.1641 |     0.0741 |
| deadline | 0.1000 | gross   |       0.0152 | 4.2302 | 0.0001 |       0.9636 |     0.7654 |    464.6790 |        215202.3167 |     0.1325 |
| deadline | 0.1000 | net     |       0.0112 | 3.0906 | 0.0027 |       0.7947 |     0.7160 |    464.6790 |        215202.3167 |     0.1325 |
| deadline | 0.2000 | gross   |       0.0236 | 4.8632 | 0.0000 |       0.9685 |     0.7284 |    413.0247 |        242116.2756 |     0.2318 |
| deadline | 0.2000 | net     |       0.0158 | 3.1683 | 0.0022 |       0.6819 |     0.6296 |    413.0247 |        242116.2756 |     0.2318 |
| strict   | 0.0500 | gross   |       0.0117 | 4.5103 | 0.0000 |       0.9632 |     0.7407 |    548.9136 |        182178.0397 |     0.0734 |
| strict   | 0.0500 | net     |       0.0096 | 3.7231 | 0.0004 |       0.8808 |     0.7160 |    548.9136 |        182178.0397 |     0.0734 |
| strict   | 0.1000 | gross   |       0.0195 | 5.1666 | 0.0000 |       0.9912 |     0.7531 |    520.0000 |        192307.6923 |     0.1342 |
| strict   | 0.1000 | net     |       0.0155 | 4.1340 | 0.0001 |       0.9455 |     0.7037 |    520.0000 |        192307.6923 |     0.1342 |
| strict   | 0.2000 | gross   |       0.0254 | 4.2262 | 0.0001 |       0.9774 |     0.6914 |    462.2222 |        216346.1538 |     0.2283 |
| strict   | 0.2000 | net     |       0.0177 | 2.9441 | 0.0042 |       0.7560 |     0.6296 |    462.2222 |        216346.1538 |     0.2283 |

## G2: retail regime (H2, H3)

Terciles of `ind_share_20` within each date. Gap = model's worst-decile mean return minus the tercile's mean return, per 42-session period; `diff` = high minus low, H2 predicts negative. H3: Fama-MacBeth slope of `value_combo` rank x `ind_share_20` rank, H3 predicts positive. Exploratory.

| mode     |   gap_low |   gap_mid |   gap_high |   diff_mean |   diff_nw_t |   diff_nw_p |   dates |   share_missing |
|:---------|----------:|----------:|-----------:|------------:|------------:|------------:|--------:|----------------:|
| deadline |   -0.0097 |   -0.0078 |    -0.0230 |     -0.0094 |     -0.8240 |      0.4129 |      67 |          0.0159 |
| strict   |    0.0018 |    0.0014 |    -0.0291 |     -0.0324 |     -1.7515 |      0.0859 |      52 |          0.1243 |

H3 interaction slope 0.1258, FM t 3.99 (`data/alpha_panel.parquet`).

## Verdict (2026-12-12, trials 96-98, deflation at 98)

Reproduction: `runs/prereg_scores2_*` (34 features, same command, `--end 20261204`). Strict matches the
preregistered `results.csv` to 8.5e-11 (hashes differ by float noise only). Deadline matches in 73 of 81 periods;
the differing periods all fall from 2025-06 on and look like database updates since 2026-12-05.

- **H1 (avoid-list, 10% cut): the Newey-West gate is met, the credibility bar is not met in deadline.** Net of
  costs: +1.1% a year (deadline, NW t 3.09, p 0.003) and +1.6% (strict, t 4.13, p 0.0001), same sign. Active-series
  DSR at 98 trials is 0.79 (deadline) and 0.95 (strict). With the 0.95 convention the preregistration uses, deadline
  fails. The 5% and 20% cuts give the same sign. Costs remove about a quarter to a third of the gross edge.
  Implementability: about 465-520 names, roughly 190-215k KRW each at 100M KRW, so it needs an index-style
  vehicle or an account well above 100M KRW. Beta hedge not built (see ruling).
- **H2 (bottom-decile loss larger in high-retail stocks): not supported.** Direction is right in both modes
  (high minus low gap -0.9% deadline, -3.2% strict) but not significant (NW t -0.82, p 0.41; t -1.75, p 0.09).
  Only 52-67 of 81 dates had a bottom-decile name in every tercile, which costs power.
- **H3 (value x retail share interaction): positive, FM t 3.99, exploratory.** One of 98 trials, so a t near 4 is
  suggestive, not a result. It does not need the model, so it is the cleaner lead.

What this means: a small, low-risk overlay exists on the model's scores (about +1-2% a year over the equal-weighted
universe, net), but it is not credible enough in deadline mode to claim. The retail-share story has one positive
test (H3) and one inconclusive (H2), so the co-trading network spec is not yet justified; a clean, out-of-sample
H3 check (post-2026-12-12 data, or a different universe) is the better next step.
