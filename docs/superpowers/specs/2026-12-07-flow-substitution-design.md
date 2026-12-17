# Design: foreign flows as a substitute for short selling in Korea

Date: 2026-12-07. Status: draft for approval.

## Intent and why

A second paper, written to show quant-research ability to hiring managers at quant funds and asset managers,
not to chase a top-3 journal. It links a causal finding to a tradable signal:

1. **Mechanism.** When short selling is banned, do foreign investors take over the arbitrage by selling
   overpriced stocks they already hold?
2. **Signal.** If so, can that flow be traded after realistic costs, in a form a Korean long-only or
   futures-hedged book could run?

It builds on the short-ban paper (`paper/main.tex`). There, an exploratory result showed foreign order
imbalance in banned overpriced stocks moving against them (+0.036, t = 2.20; H5 panel, 2021-05 to 2023-11
partial-ban months). That result is a lead, not evidence. This paper has to confirm it on data it was not
drawn from.

What a reader should take away: an economic story, a confirmation done honestly, and a backtest that
survives costs, a holdout and a multiple-testing haircut. Or an honest report that it does not.

## Goals

- G1. Test the substitution mechanism on regimes not used for the exploratory result.
- G2. Turn it into a simple, transparent signal with a backtest that charges costs and uses only
  information available at signal time.
- G3. A holdout period, fixed and written down before any signal backtest is run, used once.
- G4. A short paper (about 20 pages) for SSRN and arXiv, plus reproducible code in the repo.

## Non-goals

- Not a top-3 journal submission. A field journal (PBFJ, JBF) is a bonus, not the target.
- No machine-learning model. The AlphaKRX LightGBM is not used; its features were tuned on all the data.
- No live trading or paper-trading system.
- No new data sources in the first version. Single-stock futures and the overheated-stock designation
  list are listed as possible extensions only.

## Anti-goals (failure even if the code runs)

- A signal found by search with no mechanism behind it.
- Any look at holdout returns before the signal set is frozen.
- A long-short result whose short leg sits in stocks that could not be shorted at the time. In Korea that
  is most of the small-cap universe for most of 2020-2025, so a naive long-short is a fantasy portfolio.
- Reporting the best variant without counting the variants tried.

## Data (all in `data/krx_stock_data.db`)

| Table | Use | Coverage |
|---|---|---|
| `investor_flows` | daily buy/sell value per stock, by individual, foreign, institution | 2010-01 to 2026-07 |
| `short_volume` | daily short volume; first stage, shortable flag check | 2010-01 on |
| `short_balance` | short position per stock (published T+2) | 2016-06 on |
| `index_members` | KOSPI200/KOSDAQ150 membership, which set shortability 2021-05 to 2023-11 | 2014-05 on |
| `daily_prices`, `adj_daily_prices`, `cash_delistings` | returns, execution, delisting exits | 2010 on |
| `financial_vintages`, `dart_filings` | point-in-time fundamentals, event dates | 2010 on |
| `deriv_index_daily` | KOSPI200 futures index, for the hedged book | available |
| `data/research_monthly.parquet` | MISP composite, shortable status, imbalances (built by `research/measures.py`) | 2010 on |

## Regimes

Short-sale status by period, from `research/short_bans.py`:

| Period | Status | Used for |
|---|---|---|
| 2010-01 to 2011-08 | all shortable | M1 baseline |
| 2011-08 to 2011-11 | all banned | M1 (ban regime) |
| 2011-11 to 2013-11 | financials banned | M1 (cross-section) |
| 2013-11 to 2020-03 | all shortable | M1 baseline |
| 2020-03 to 2021-05 | all banned | M1 (ban regime) |
| 2021-05 to 2023-11 | members shortable, others banned | **excluded from M1**: the exploratory result came from here |
| 2023-11 to 2025-03 | all banned | M1 (ban regime) |
| 2025-03 on | all shortable | M1 baseline |

## Part 1: mechanism (confirmatory)

Monthly panel, as in the short-ban paper: stock fixed effects, month-specific MISP slopes, standard
errors clustered two ways (stock, month). Outcome is the investor type's order imbalance
`(buy - sell) / (buy + sell)` in month m. MISP is the price-based composite, ranked monthly.

- **M1. Foreign substitution.** In ban regimes, the MISP slope of foreign imbalance is more negative than in
  shortable regimes: foreigners sell overpriced stocks harder when no one else can short them.
  `imb_foreign ~ MISP + Ban×MISP + controls`, where Ban marks months in which the stock could not be
  shorted, over the M1 periods in the table. Prediction: Ban×MISP < 0. Ban is constant across stocks within
  each regime month here, so identification is from time variation. Controls: log size, past one-month
  return, the market-wide imbalance in month m.
  Note the sign convention. The exploratory +0.036 was the coefficient on Banned×MISP with MISP coded so that
  a high rank means overpriced. The builder must check the sign convention in `research/measures.py` and
  state M1's predicted sign in that convention before running anything.
- **M2. Who is on the other side.** Same regression for individuals. Prediction: Ban×MISP > 0 (individuals
  buy what foreigners sell).
- **M3. Does it correct prices?** In ban regimes, overpriced stocks with strong foreign selling earn lower
  next-month returns than overpriced stocks without it.
  `ret_{m+1} ~ MISP×ForeignSell + controls`, ban-regime months only. Prediction: negative.
- **Confirmation rule.** M1 is the primary test (one-sided, 5%). M2 and M3 are Holm-adjusted together.
  A failed M1 is reported as a failure. Part 2 still runs, but the paper is framed as "the lead did not
  replicate".

## Part 2: signal (out-of-sample)

### Signal

The signal is fixed in this document, not chosen later.

- `F_i,t` = foreign net buying over the past 20 trading days, as a share of the stock's traded value
  over the same days.
- **S1 (flow only):** cross-sectional rank of `F` within the universe.
- **S2 (mechanism signal):** high-MISP stocks with strong foreign selling are shorts; high-MISP stocks with
  foreign buying are neutral. Concretely: the score is `-rank(MISP) × rank(-F)`, centred.
- **S3 (combined):** the mean of the S1 and S2 ranks.
- Signals are formed at the month-end close and traded at the next session's open, using the existing
  `ml/backtest/execution.py` machinery (`lag`, `basis` and slippage arguments).

### Universe and books

- Universe: stocks passing the short-ban paper's sample filter (`in_sample` in the panel: price, size and
  listing-age screens) at the signal date.
- **Book A, long-only:** top quintile, equal-weighted, against an equal-weighted universe benchmark.
  This is the book a Korean long-only manager can actually hold.
- **Book B, hedged:** Book A long, short KOSPI200 futures at a beta from the past 60 months, rebalanced
  monthly. This is the realistic market-neutral version.
- **Book C, long-short:** top minus bottom quintile, reported for comparison only and flagged in the
  paper as not implementable whenever the short leg contains banned stocks. The paper reports the share
  of short-leg names that were not shortable in each month.

### Costs

- Slippage at the repo default (0.3%).
- Securities transaction tax on sells at the statutory rate for each year (it changed over 2010-2026).
  The builder must check whether `execution.py` already charges it; if it does not, add it there.
- Futures roll cost of 0.02% a quarter for Book B.
- Capacity: report the median daily traded value of holdings and the Sharpe ratio when trades are capped
  at 5% of a stock's 20-day average daily value.

### Discovery and holdout split

- **Discovery: 2010-01 to 2020-12.** All signal development and checks happen here.
- **Holdout: 2021-01 to 2026-07.** It covers the partial ban, the total ban and the 2025 lift, so the
  signal is tested across regime changes.
- Freeze procedure:
  1. Run discovery.
  2. Write down the final signal list and every variant tried in `research/flows/VARIANTS.md`.
  3. The user commits that file. The commit hash dates the freeze.
  4. Only then run the holdout, once. Every variant tried in discovery counts toward the trial count.
- Report the Sharpe ratio, t-stat, max drawdown and turnover for each book, plus a deflated Sharpe ratio
  (`ml/backtest/stats.py::deflated_sharpe`) using the trial count.
- Variants allowed in discovery, all to be listed: lookback of 5, 20 or 60 days; quintile or decile
  books; monthly or weekly rebalancing. Nothing else without adding it to the list.

## Deliverables

- `research/flows/` with `mechanism.py` (Part 1), `signal.py` (Part 2) and `VARIANTS.md`.
- `runs/flows_results.md` for discovery results and `runs/flows_holdout.md` for the holdout.
- `paper/flows/main.tex`, same style as the short-ban paper: plain, honest framing.
- Tests in `tests/test_flows.py` for signal timing (no look-ahead) and the regime labels.

## Constraints

- The user runs all git commands; the builder never commits.
- No new pip dependencies beyond what the repo uses.
- `research/measures.py` builds the panel. Add new monthly columns there, and rebuild the panel before
  running analysis.

## Left to the builder

- Exact control set details, as long as they are fixed before the M tests run.
- Code layout inside `research/flows/`.
- Figures (cumulative returns by book, the M1 coefficient by regime).

## Possible extensions (not in v1)

- The overheated-stock designation (2017 on) as a daily RDD on shortability.
- Single-stock futures basis as a direct overpricing measure.
- Difference-in-discontinuities at the index cut-off.

## Approaches considered

- **A. Signal-only paper:** a flow signal with a backtest. It reaches interviews most directly, but with
  no mechanism it reads as data mining.
- **B. Causal-only paper:** the index-cut-off design. It is rigorous but far from a trading result, and
  overlaps the first paper.
- **C. Mechanism to signal (picked by the user on 2026-12-07):** confirm the substitution mechanism, then
  trade it. It shows both rigour and practicality, and builds on the H5 lead.
