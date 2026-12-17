# Research Plan — Short-Sale Constraints and Mispricing: Korea's On/Off Bans

Written 2026-12-05. Target: top-3 finance journal (JF / JFE / RFS). Fallback ladder, in order:
JFQA / Review of Finance / Management Science, then Journal of Financial Markets / JBF / JCF,
then Pacific-Basin Finance Journal. Each rejection's referee reports improve the next submission.

Separate track, unchanged: `docs/PREREGISTRATION.md` (the investing model and its forward
paper-trading record). The two share the data engine, not the hypotheses.

## Why this can be tier-1 shaped

The question is first-order and already accepted at the top: **do limits to arbitrage cause
anomalies?** Chu, Hirshleifer & Ma (2020 JF) answered it with one experiment, the US Reg SHO pilot:
relaxing short constraints cut anomaly long-short returns by 72 bp/month, all from the short legs.
Two problems with that evidence are now published concerns:

- Reg SHO has been reused so often that its results suffer from multiple testing (Heath,
  Ringgenberg, Samadi & Werner 2023 JF, "Reusing Natural Experiments"). A fresh experiment is valuable.
- It is one switch, one direction. Nobody has shown the effect turning on **and off** repeatedly in
  the same market, which is the strongest causal evidence short of a randomized trial.

Precedents that a single Asian market with a list-based shorting rule can carry a top paper:
Chang, Cheng & Yu (2007 JF, Hong Kong shortable list); Choe, Kho & Stulz (1999 JFE, Korean
investor-type data); Barber, Lee, Liu & Odean (2009 RFS, Taiwan investor data).

Korea switched shorting on and off six times inside our 2010–2026 data, with **two different
cut-offs** deciding who was treated:

| Date | Event | Treated (status changes) | Control (status unchanged) |
|------|-------|--------------------------|----------------------------|
| 2011-08-10 | Ban, all stocks, 3 months | Non-financials (lose shorting) | Financials (banned since 2008) |
| 2011-11-10 | Ban ends | Non-financials (regain) | Financials (still banned) |
| 2013-11-14 | Financials lifted | Financials (shortable first time since 2008-10) | Non-financials (always shortable) |
| 2020-03-16 | Ban, all stocks | All | none (time-series only) |
| 2021-05-03 | Partial lift | KOSPI200 + KOSDAQ150 members | Non-members (still banned) |
| 2023-11-06 | Ban, all stocks | KOSPI200 + KOSDAQ150 members | Non-members (banned since 2020) |
| 2025-03-31 | Full lift | Non-members (first time in 5 years) | Members (compare 16-month vs 5-year ban) |

Each event has different confounders (crisis, election politics, sector, size), so a result that
holds across events is hard to explain away. Index membership gives a size-matched comparison
around the KOSPI200 / KOSDAQ150 cut-off.

## Question and pre-specified hypotheses

Main question: **do short-sale constraints cause anomaly returns (Miller 1977; Stambaugh, Yu & Yuan
2012 JFE, 2015 JF; Chu, Hirshleifer & Ma 2020 JF), and who pays for the overpricing?**

- H1 (overpricing, symmetric): when a stock loses shorting, the short leg of anomaly portfolios
  (most-overpriced stocks) earns higher returns; when shorting returns, it falls. Long legs barely
  move. The same sign at every switch, in both directions.
- H2 (cross-section inside one regime): May 2021 – Nov 2023, members (shortable) vs size-matched
  non-members near the KOSPI200 / KOSDAQ150 cut-off (still banned): anomaly spreads are larger in
  non-members. Triple difference: spread × banned × period, baseline 2014–2020 when all were shortable.
- H3 (dose): at the 2025 full lift, stocks banned 5 years (non-members) fall more than stocks
  banned 16 months (members), conditional on mispricing.
- H4 (price efficiency): bans slow the price response to bad news (DART filing dates, price delay).
- H5 (incidence, the welfare result): individual investors buy the overpriced stocks during bans and
  bear the losses at lifts. Korea publishes per-stock daily net buying by investor type; few markets do.

Hypotheses, variables and tests get registered publicly (OSF, timestamped) **before** any outcome
is computed, the same discipline as `docs/PREREGISTRATION.md`.

## Measures (all built point-in-time from our own data)

- Mispricing: price-based signals for every event (momentum, MAX, IVOL, reversal); a fundamentals
  composite (SYY-style: accruals, asset growth, gross profitability, ROA, net issuance, distress)
  from 2015 onward, using DART filing vintages; the AlphaKRX model score as a third, out-of-sample
  composite (robustness only, so the paper does not depend on the model).
- Efficiency: Hou–Moskowitz delay, variance ratios, PEAD around DART filing timestamps.
- Liquidity: Amihud illiquidity; Abdi–Ranaldo spread from daily OHLC.
- Crash risk: NCSKEW, DUVOL.
- First stage: daily short volume (2010–) and short balance (2016–) per stock. Shorting never hit zero
  during bans: market makers were exempt (Samsung 244 shares on 2021-04-30). Report and use as intensity.
- Incidence: per-stock daily net buying by individuals, foreigners and institutions (KRX portal).

## Method

- Stacked DiD per event, firm and date fixed effects, clustered by firm and date.
- Estimators robust to on/off treatment (de Chaisemartin & D'Haultfœuille 2020 AER).
- Fuzzy regression discontinuity around index-membership rank for 2021, 2023, 2025.
- Placebo events, randomization inference, total returns including dividends.

## Data status (2026-12-06)

| Item | Source | Status |
|------|--------|--------|
| Daily prices 2010– (both markets), exact adjustment | KRX Open API | Done, verified |
| Delistings with exit prices (0 unresolved) | KIND + `etl/delisting_settlements.py` | Done |
| Financial vintages 2015– | DART bulk ZIPs | Done |
| Indices, derivatives | KRX Open API | Done |
| DART filing index (dates of every report) | OpenDART `etl/dart_filings.py` | Done: 1.07M filings |
| KOSPI200 / KOSDAQ150 membership: month-end from 2014-05 / 2015-07, daily 2021-04 – 2023-11 | KRX portal `etl/krx_portal.py` | Done |
| Short volume 2010–, short balance 2016-06– | KRX portal `etl/krx_portal.py` | Done |
| Investor-type buying/selling per stock (individual, foreign, institution), 2010– | KRX portal `etl/krx_portal.py` | Downloading |
| Cash dividends (record date, DPS) | DART dividend-decision filings `etl/dart_dividends.py` | Done: 21,940 filings, record dates 2009–2026; ~95 decisions DART holds no file for; REITs lack stock codes in DART |
| Ban calendar, shortable flag per stock-day | FSC announcements, KRX financial-sector index `research/short_bans.py` | Done |
| Analyst dispersion, pre-2010 history | FnGuide DataGuide | Via academic co-author (optional) |

## First stage (2026-12-06, `runs/short_bans_first_stage.txt`)

Short volume as % of volume, by regime and shortable flag (`research/short_bans.py`):
shortable stock-days 0.40–5.83%, banned stock-days 0.014–0.092% (market makers). Every switch
moves short selling by one to two orders of magnitude, so the bans bind and the flag is right.
Largest gap: 2021-05 to 2023-11, members 5.83% vs non-members 0.014% in the same months.

## Steps

1. **Literature check, kill gate: passed (2026-12-06).** Existing work, each one event or one outcome:
   - Eom (2021 JBEF): 2008 ban, market quality, financials vs non-financials; no ban effect.
   - Kim, Kim & Yoo (2016 IJMF): 2008 ban, cannot separate ban from crisis.
   - Kim & Kim (2024 KJFS 53(4)): 2021 partial lift via 92 index entries / 82 exits, PSM DiD;
     shorting improves price delay, little effect on returns.
   - "The Price of Silence" (2026, automated AI-generated preprint, APEP): 2023 ban and 2025 lift,
     69 stocks, pre-ban volatility predicts ban-day gains and lift-day losses. Cite it; ours is the
     full cross-section, all six switches, anomaly portfolios, incidence.
   - Nobody tests anomaly short legs (CHM 2020) across Korea's switches, or who bears the losses.
   Re-check SSRN and KCI before submission; the 2023–2025 events attract new papers.
2. **Data complete (weeks 1–4).** Download finishes; dividends and earnings dates from DART;
   index membership and short data from KRX; validate 50 corporate actions against an
   independent source.
3. **Register hypotheses on OSF** before any outcome regression. Draft: `docs/OSF_PREREGISTRATION.md`.
4. **Build measures and first stage (months 2–3).** Show short activity actually changes at each
   event; without that, there is no paper.
5. **Main tests (months 3–5).** One event at a time, then stacked.
6. **Draft, SSRN, co-author (month 6).** Email authors of Korean short-selling papers with the
   draft; a faculty co-author brings DataGuide, credibility and journal experience.
7. **Submit (months 7–9)** to the top of the ladder.

## Backup ideas (same data, lower ceiling)

- Korea's 2023 dividend-procedure reform (record date after the dividend announcement): dividend
  capture and ex-day pricing. Needs the dividend data. Field journals.
- Corporate Value-up Program (2024): announcement effects of DART "기업가치 제고 계획" filings.
  Topical, likely crowded.
- ML cross-section in Korea, a Leippold, Wang & Zhou (2022 JFE, China) analogue: Korea alone is a
  weaker sell than China; best used inside the main paper (the model score as a mispricing measure).

## Honest risks

- Solo BSc author at a top-3 journal: low acceptance odds even with a good design (well under 10%).
  With a faculty co-author, JFQA / Review of Finance / Management Science is a realistic target, and
  a field journal (JFM, JBF, JCF) is the likely floor. The ladder and a co-author are the mitigation.
- Ban timing is political and crisis-driven. The cross-sectional cut-offs (financials, index
  membership, ban length) exist to difference out the market-wide shock; time-series-only results
  are supporting evidence, never the headline.
- Effects may be small or mixed. The pre-registration makes a clean null still publishable lower
  down the ladder.
- Fundamentals start 2015, so the fundamentals composite covers only the 2020–2025 events;
  price-based signals cover all six.
