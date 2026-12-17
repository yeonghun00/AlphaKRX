# Results — Korea short-sale bans (H1-H5)

Run 2026-12-07, research/analysis.py, 1000 placebo draws.

## Primary (Holm-adjusted across the two)

| Test | Estimate | SE | t | one-sided p | Holm p | N |
|---|---|---|---|---|---|---|
| H1 pooled Treated×MISP×Dir, CAR[0,+20] | +0.0263 | 0.0270 | +0.98 | RI 0.231 (cluster 0.165) | 0.462 | 8,547 |
| H2(a) Banned×MISP, members vs non-members | -0.0022 | 0.0089 | -0.25 | 0.401 | 0.462 | 281,149 |

Predictions: H1 > 0, H2 < 0. RI = randomization inference over placebo dates.

## H1 by event (Dir × Treated×MISP; > 0 is the Miller direction)

| Event | Estimate | SE | t | stocks | treated |
|---|---|---|---|---|---|
| 2011-08 ban, all stocks | +0.1988 | 0.1003 | +1.98 | 1,539 | 1,474 |
| 2011-11 lift, non-financials | -0.0475 | 0.0592 | -0.80 | 1,534 | 1,472 |
| 2013-11 lift, financials | -0.0686 | 0.0352 | -1.95 | 1,522 | 53 |
| 2021-05 lift, index members | -0.0075 | 0.0441 | -0.17 | 1,881 | 346 |
| 2023-11 ban, index members | +0.0678 | 0.0495 | +1.37 | 2,071 | 347 |

Signs in the predicted direction: 2 of 5.

## Secondary (Holm-adjusted within family)

| Test | Estimate | SE | t | one-sided p | Holm p | N |
|---|---|---|---|---|---|---|
| H2(b) Banned×MISP, financials 2010-2020 | -0.0068 | 0.0173 | -0.39 | 0.347 | 1.000 | 198,212 |
| H3 NonMember×MISP, 2025 lift CAR[0,+20] | +0.0118 | 0.0467 | +0.25 | RI 0.591 | 1.000 | 2,091 |
| H4(a) Banned on delay D1, members | +0.0066 | 0.0127 | +0.52 | 0.301 | 1.000 | 279,946 |
| H4(b) Banned on delay D1, financials | -0.0366 | 0.0186 | -1.97 | 0.975 | 1.000 | 197,138 |
| H5 Banned×MISP on individual order imbalance | -0.0173 | 0.0093 | -1.86 | 0.968 | 1.000 | 274,620 |

Predictions: H2(b) < 0, H3 < 0, H4 > 0, H5 > 0.
H5 exploratory, same regression: foreign +0.0358 (t +2.20), institution +0.0100 (t +0.50).
H3 near the index cut-off: -0.0048 (SE 0.0504, N 193)

## Event 4, 2020-03 ban of all stocks (MISP slope of CAR[0,+20] vs placebo dates)

Slope -0.6758 (SE 0.3107); placebo mean -0.0160, sd 0.4298; RI p 0.934 (prediction: above placebo).

## Robustness

| H2(a) variant | Estimate | SE | t | N |
|---|---|---|---|---|
| size cut 20th pct | -0.0054 | 0.0086 | -0.63 | 224,872 |
| excluding financials | -0.0026 | 0.0089 | -0.29 | 273,213 |
| KOSPI only | +0.0017 | 0.0114 | +0.15 | 109,703 |
| KOSDAQ only | -0.0001 | 0.0127 | -0.01 | 171,446 |
| fundamental MISP (2016-04 on) | +0.0075 | 0.0105 | +0.72 | 232,140 |
| value-weighted | -0.0256 | 0.0152 | -1.69 | 281,149 |
| winsorised returns (0.1%, 99.9%) | -0.0008 | 0.0082 | -0.10 | 281,149 |
| log B/M control (2016-04 on) | +0.0000 | 0.0092 | +0.00 | 235,468 |
| size and B/M adjusted returns (2016-04 on) | -0.0004 | 0.0082 | -0.04 | 235,468 |
| 2SLS: short volume % x MISP, instrument Banned x MISP (> 0 predicted) | +0.0005 | 0.0024 | +0.22 | 281,149 |

| H1 variant (200 placebo draws) | Estimate | SE | RI p |
|---|---|---|---|
| window [0,+10] | +0.0269 | 0.0177 | 0.159 |
| window [0,+60] | +0.0168 | 0.0498 | 0.453 |
| market-adjusted [0,+20] | +0.0263 | 0.0270 | 0.229 |
| announcement window | +0.0045 | 0.0328 | 0.279 |
| value-weighted [0,+20] | +0.0399 | 0.0314 | 0.214 |

| H1 event near the index cut-off (direction-adjusted) | Estimate | SE | t | stocks | treated |
|---|---|---|---|---|---|
| 2021-05 lift, index members | -0.0285 | 0.0808 | -0.35 | 187 | 94 |
| 2023-11 ban, index members | +0.1471 | 0.0716 | +2.05 | 194 | 95 |

H2(a): 150 months, 30 with a partial ban, 2,824 stocks. H2(b): 122 months, 43 with a partial ban, 2,436 stocks.
