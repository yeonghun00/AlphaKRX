# OSF Preregistration — Short-Sale Bans and Mispricing: Evidence from Korea's On/Off Bans

Draft 2026-12-06. Template: OSF Preregistration (secondary data). Post to osf.io **before** running any
analysis in sections 6–7. Fill every `[ ]` first. After posting, any change goes into a dated
"Deviations" table in the paper; nothing here is edited silently.

Authors: [your name], [co-authors if any]
Code version: [git commit hash of this repository at posting time]
Attached files: this document, `research/short_bans.py`, `research/measures.py`,
`runs/short_bans_first_stage.txt`

---

## 1. Study information

### Title
Short-Sale Bans and Mispricing: Evidence from Korea's Repeated On/Off Bans

### Research question
Do short-sale constraints cause stocks to stay overpriced, and who bears the cost? Korea banned and
re-allowed short selling seven times between 2010 and 2025, with different groups of stocks
affected each time. This gives repeated switches in both directions, inside one market.

### Background
Miller (1977) argues that when pessimists cannot sell short, prices reflect only optimists' views,
so stocks become overpriced. Stambaugh, Yu & Yuan (2012, 2015) show that anomaly returns come mostly
from the short leg (overpriced stocks). Chu, Hirshleifer & Ma (2020) use the US Reg SHO pilot, a
single relaxation of short constraints, and find anomaly returns fall by about 72 bp/month, all from
the short leg. Heath, Ringgenberg, Samadi & Werner (2023) warn that Reg SHO has been reused so often
that its results suffer from multiple testing. Korea's bans are a fresh, repeated experiment.

### Treatment calendar (FSC announcements)

| # | Effective | Announced | Change | Treated (status changes) | Control (status unchanged) |
|---|-----------|-----------|--------|--------------------------|----------------------------|
| 1 | 2011-08-10 | 2011-08-09 | Ban | Non-financial stocks | Financial stocks (banned since 2008-10-01) |
| 2 | 2011-11-10 | 2011-11-08 | Lift | Non-financial stocks | Financial stocks (still banned) |
| 3 | 2013-11-14 | 2013-11-13 | Lift | Financial stocks | Non-financial stocks (shortable) |
| 4 | 2020-03-16 | 2020-03-13 | Ban | All stocks | None |
| 5 | 2021-05-03 | 2021-02-03 | Lift | KOSPI200 and KOSDAQ150 members | Non-members (still banned) |
| 6 | 2023-11-06 | 2023-11-05 | Ban | KOSPI200 and KOSDAQ150 members | Non-members (still banned) |
| 7 | 2025-03-31 | 2024-06-13 | Lift | All stocks: members after 17 months, non-members after 5 years | — |

From 2021-05-03 to 2023-11-05, a stock could be shorted on a given day only if it was a KOSPI200
or KOSDAQ150 member that day; index rebalancing changed which stocks could be shorted.

"Financial" means a member of the KRX financial-sector index (KOSPI 1021, KOSDAQ 2031, SPACs
excluded) at any 2014 month-end, which is the earliest year the KRX portal serves. It also covers 18
hand-checked financial stocks that delisted before 2014-05, and preferred shares of financial
companies. The list is in `research/short_bans.py`.

Market makers were exempt during every ban, so short selling never fell to exactly zero.

### Hypotheses

All predictions are directional. "Overpriced" means a high mispricing score MISP (section 3).

- **H1, switch events.** At a switch, overpriced stocks whose shorting status changes move in the
  Miller direction, relative to (a) underpriced stocks with the same change and (b) stocks whose
  status did not change. When a ban starts, overpriced treated stocks rise relative to the others;
  when a ban lifts, they fall. The effect has the same sign, adjusted for direction, at each switch.
- **H2, within-regime mispricing.** While some stocks can be shorted and others cannot, the
  negative relation between MISP and next-month returns is stronger for banned stocks than for
  shortable stocks, compared with the same two groups when both could be shorted. In short,
  anomaly returns are larger when shorting is banned.
- **H3, length of the ban.** At the 2025-03-31 lift, overpriced non-members, banned for five years,
  fall more than overpriced members, banned for 17 months.
- **H4, price efficiency.** Banned stocks incorporate market-wide information more slowly
  (higher price delay) than shortable stocks, compared with the same groups when both could be
  shorted.
- **H5, who pays.** While a ban applies to some stocks only, individual investors' net buying
  tilts more toward overpriced stocks when those stocks are banned than when they are shortable.

---

## 2. Design plan

- **Study type:** observational study of public market data. The treatment is set by regulators,
  not by us.
- **Blinding:** none possible. This is secondary data.
- **Design:**
  - H1 and H3: stacked event study.
  - H2, H4 and H5: monthly panel. They compare the difference between the banned and shortable
    groups during partial bans with the difference between the same groups during periods when all
    stocks were shortable (a triple difference).

---

## 3. Sampling plan and variables

### Existing data, and what we have already seen

Data were collected before this registration. Registration category: **prior to analysis of the
data**. Disclosed prior exposure:

1. The same 2010–2026 price data were used to build and backtest a machine-learning stock-ranking
   model (`docs/PREREGISTRATION.md`). That work never split returns by ban regime, short-sale
   status, financial sector or index membership.
2. The first stage below (short volume by regime and shortable status) was computed before
   registration, to check that the treatment definition is right. It is reported here, not tested.
3. We know the published literature on Korea's 2020–2021 and 2023–2025 bans. [List any papers
   read.]

No return, mispricing, delay or investor-flow outcome has been computed by ban status.

### First stage, already computed (`runs/short_bans_first_stage.txt`)

Short volume as a percentage of trading volume:

| Group | Short volume (% of trading volume) |
|---|---|
| Shortable stock-days, by regime | 0.40% to 5.83% |
| Banned stock-days | 0.014% to 0.092% |
| Members, 2021-05 to 2023-11 | 5.83% |
| Non-members, same months | 0.014% |

### Data sources

All data are public and sit in one SQLite database. Data vintage: prices through 2026-12-04.

- KRX Open API: daily prices for every KOSPI and KOSDAQ stock, including stocks later delisted.
- KIND: delistings. Exit values come from `etl/delisting_settlements.py`.
- KRX data portal:
  - daily short volume (2010 on)
  - short balance (2016-06 on)
  - index membership, monthly from 2014-05 and daily from 2021-04 to 2023-11
  - daily buying and selling by individuals, foreigners and institutions
- OpenDART:
  - financial statements dated by the day they were filed (fiscal 2015 annual reports on, usable from 2016-04)
  - filing dates
  - cash dividend decisions

### Sample

Period: 2010-01-04 to 2026-11-30.

The sample is common stocks on KOSPI and KOSDAQ. Excluded:
- preferred shares (code not ending in 0)
- SPACs (name contains 스팩)
- REITs and infrastructure funds
- foreign listings (code starting with 9)
- stock-months with fewer than 10 trading days in the formation month
- stock-months below the 10th percentile of market capitalisation at formation

H2's fundamental composite also excludes financial stocks. Financial stocks stay in all
price-based tests, because they are the treated group in events 1 to 3.

### Returns

The daily total return is the price return (`adj_daily_prices`, built from KRX reference prices,
which are not adjusted for cash dividends) plus cash dividend / previous close on the ex-date.

- **Ex-date:** the trading session before the last session on or before the record date (T+2
  settlement).
- **Cash dividend:** the latest DART decision filing for that stock and record date.
- **Monthly return:** daily total returns compounded.
- **Delisted stocks:** earn their exit value from `cash_delistings` on the last trading date.
  Failed companies after a long halt are valued at zero.
- **Halted stocks:** earn zero until trading resumes.

### Treatment variables

- `Banned_it`: 1 if stock i could not be shorted on day t (`research/short_bans.py`). For monthly
  tests, the value on the last trading day of the formation month.
- `Group_i`:
  - financial vs non-financial, for events 1 to 3 and H2(b)
  - index member vs non-member, for events 5 to 7 and H2(a)
  - For H2(a), membership is measured at each month-end.
  - For event 7, membership is measured on 2023-11-03, the last day members could short.

### Mispricing score MISP (main explanatory variable)

**Price-based composite (primary; available for every event).** Measured at the end of formation
month m, or for events, on the last trading day before the announcement. It averages four
indicators:

| Indicator | Definition | Direction |
|---|---|---|
| MOM | Cumulative return from month m-11 to m-1 | Low = overpriced |
| REV | Return in month m | High = overpriced |
| MAX | Highest daily return in month m | High = overpriced |
| IVOL | Standard deviation of daily residuals from regressing the stock's daily return on the value-weighted market return of the sample, over month m (at least 15 days) | High = overpriced |

Steps:
1. Each indicator becomes a cross-sectional percentile, oriented so that high = overpriced.
2. MISP is the average of the available percentiles; at least 3 of the 4 are required.
3. That average is ranked again to [0, 1].

**Fundamental composite (secondary; 2016-04 on, when the first DART statements in our data (fiscal 2015 annual reports) become usable; asset growth from 2017; non-financial stocks).** It averages five
indicators:

| Indicator | Definition | Direction |
|---|---|---|
| Asset growth | Year-on-year change in total assets | High = overpriced |
| Accruals | (net income − operating cash flow) / assets | High = overpriced |
| ROA | Net income / assets | Low = overpriced |
| Gross profitability | Gross profit / assets | Low = overpriced |
| Net issuance | 12-month change in log split-adjusted shares outstanding | High = overpriced |

Each statement is used from its legal filing deadline (90 days after the fiscal year end for annual
reports, 45 days after other quarters); a later correction is used from the day it appeared ("deadline"
mode in `ml/features/filings.py`). Flows (net income, cash flow, gross profit) are year-to-date figures
annualised. A statement more than 400 days old is not used. The composite is built the same way as the
price-based one, with at least 3 of the 5 indicators required.

### Outcome variables

- **H1 and H3:** cumulative total return over trading days [0, +20] from the effective date.
  Secondary windows:
  - [0, +10] and [0, +60]
  - announcement window [announcement, effective − 1]
- **H2:** total return in month m+1.
- **H4:** price delay D1 per stock-month (Hou & Moskowitz 2005), computed from daily returns:
  `1 − R²(market return today only) / R²(market return today plus 4 lags)`.
- **H5:** individual investors' order imbalance per stock-month, `(buy value − sell value) / (buy
  value + sell value)`, from `investor_flows`.

---

## 4. Analysis plan

### H1, stacked event study (primary)

For each event e in {1, 2, 3, 5, 6} and each stock i with data, regress

    CAR_ie = a_e + b_e·MISP_ie + c_e·Treated_ie + β·(Treated_ie × MISP_ie × Dir_e)
             + controls_e + ε_ie

where:
- `Dir_e` is +1 for a ban and −1 for a lift.
- Controls: log market cap and its interactions with `Treated`, and with `MISP`, each specific to
  the event.

**Prediction:** β > 0.

**Inference** (primary): randomization inference. The same regression is run on 1,000 pseudo-events
on random trading days in fully shortable periods (2013-11-14 to 2020-02-14 and 2025-04-01 to
2026-10-30), keeping each event's treated and control group definitions and directions. The p-value
is the share of pseudo-βs at or above the actual β. As a secondary check, we report standard errors
clustered by stock.

We also report each event separately, plus event 4 (all stocks treated). For event 4 the test is
the change in the MISP slope relative to placebo dates, with no control group.

### H2, within-regime panel (primary)

Two samples:
- **(a)** Members vs non-members, 2014-05 to 2026-10.
  - Partial-ban months: 2021-05 to 2023-10.
  - Fully shortable months: 2014-05 to 2020-02 and 2025-04 on.
- **(b)** Financial vs non-financial stocks, 2010-01 to 2020-02.
  - Partial-ban months: 2010-01 to 2013-10, excluding 2011-08 to 2011-10.
  - Fully shortable months: 2013-11 to 2020-02.

Regression:

    r_i,m+1 = α_i + α_m + λ_m·MISP_im + κ·(Group_im × MISP_im) + β·(Banned_im × MISP_im)
              + γ·Banned_im + controls + ε

where:
- `λ_m` is a separate MISP slope for each month, so market-wide swings in anomaly strength drop out.
- In fully banned months, `Banned × MISP` is absorbed by `λ_m`. So β is identified only from
  months when one group could short and the other could not.
- Controls:
  - log market cap and its interaction with MISP
  - size-decile × MISP interactions
  - Book-to-market is not a control, because DART financial statements start with fiscal 2015 (usable 2016-04); it is added
    in robustness 2.

**Prediction:** β < 0.

**Inference:** standard errors clustered by stock and by month.

Sample (a) is the primary sample. Sample (b) is secondary.

### H3, length of the ban (secondary)

For event 7, regress

    CAR_i = a + b·MISP_i + c·NonMember_i + d·(NonMember_i × MISP_i) + controls + ε

**Prediction:** d < 0.

**Inference:** randomization inference as in H1, plus heteroskedasticity-robust standard errors.

A second version restricts the sample to stocks ranked 150 to 250 (KOSPI) or 100 to 200 (KOSDAQ) by
market capitalisation, near the index cut-off.

### H4, price delay (secondary)

Same panel and samples as H2, with D1 as the outcome and `Banned` in place of `Banned × MISP`.

**Prediction:** coefficient on `Banned` > 0.

### H5, who pays (secondary)

Same panel as H2(a), with individual order imbalance in month m as the outcome.

**Prediction:** β on `Banned × MISP` > 0.

Foreign and institutional order imbalance are reported as exploratory.

### Multiple testing and decision rules

- **Primary family:** H1 (pooled β) and H2(a). Holm correction at 5%, one-sided in the predicted
  direction.
- **Secondary family:** H2(b), H3, H4 and H5. Holm correction at 5%, within the family.
- Everything else is reported as exploratory and labelled as such.
- Per-event estimates for H1 are reported whatever their sign. The paper will say how many of the
  five have the predicted sign.

### Robustness (pre-specified; results reported whatever they show)

1. Value-weighted versions, and the cut-off for small stocks raised to the 20th percentile.
2. Market-adjusted returns; log book-to-market (and its interaction with MISP) as a control from
   2016-04 on; returns adjusted by matching on size and book-to-market from 2016-04 on.
3. Excluding financial stocks from sample H2(a).
4. KOSPI only, and KOSDAQ only.
5. Short-volume share as a continuous treatment, using `Banned` as the instrument (2SLS).
6. The fundamental MISP composite in place of the price-based one (2016-04 on).
7. Fuzzy regression discontinuity around the index cut-off for events 5 to 7.
8. de Chaisemartin & D'Haultfœuille (2020) estimator, for treatment that switches on and off.

### Missing data and exclusions

- Stocks with missing MISP are dropped from that month.
- No outlier removal on returns. Returns are winsorised at 0.1% and 99.9% only as a robustness check.
- Any exclusion not listed in this document is a deviation and will be reported.

### Exploratory analyses (not tested as hypotheses)

- Who sold to individuals (foreigners vs institutions).
- Short balance (2016 on) as an intensity measure.
- Crash risk (NCSKEW, DUVOL).
- Liquidity (Amihud, Abdi–Ranaldo).
- The AlphaKRX model score as a third mispricing measure.

---

## 5. Other

**Known limits, stated now.** Each event has different confounders:
- 2011: euro crisis
- 2020: COVID crash
- 2023: political pressure

Members and non-members differ in size and liquidity. The repeated, two-way switches, the
within-month comparisons, the placebo dates and the cut-off designs are meant to make a single
confounder an unlikely explanation for a consistent result.

**Data and code:** the code used to build every variable is in this repository at the commit hash
above. Data come from public sources. We will post scripts that rebuild the database from them.
