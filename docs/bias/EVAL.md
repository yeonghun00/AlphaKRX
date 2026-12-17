# Backtest evaluation

## Time and execution

The signal uses end-of-session information. Single-session orders execute at the selected open or close at least one session later. Annual model refits share one XKRX rebalance schedule and portfolio ledger. A period must finish by the evaluation cut-off. A holdout year truncates the input before features, labels or trades are constructed.

Training labels must mature before validation starts, and validation labels must mature before the test fold. The purge covers the longest selected label horizon, including the 63-session composite component. Missing mature outcomes require investigation. Historical results viewed during development remain part of model selection even after enabling a holdout flag.

Rebalances use actual drifted position values, starting capital, integer-share rounding when requested, and separate purchase and sale fees. The final period liquidates the book. A confirmed unavailable entry remains cash, as does a stock whose documented last trade precedes the entry. A confirmed halt (zero traded value) at the scheduled exit sells at the first tradable session after it; the cash counts at the scheduled exit, so long halts carry slight timing optimism. A missing observation at the required exit stops valuation. A close-triggered stop is priced at the subsequent available execution quote and incurs a sale fee. The passive benchmark continues to its original exit.

TWAP splits the entry budget over consecutive sessions and sells equal fractions at the exit closes. A missing slice leaves the valuation unresolved. The TWAP book liquidates at the end of each window. The simulator assumes execution at the observed price with configured flat fees and slippage. Available depth, short borrowing, queue priority and nonlinear impact remain empirical assumptions.

## What the numbers mean

- `portfolio_return` is the net change in portfolio capital across the period. `period_start` and `period_end` identify its boundaries. The equal- and cap-weighted universe benchmarks use the eligible signal-date universe and passive returns over the same window. An index benchmark requires quotes on its own specified dates.
- `alpha` is a legacy CSV name for portfolio return minus benchmark return. The cumulative spread is portfolio cumulative return minus benchmark cumulative return, in percentage points. Factor-adjusted alpha requires a separate regression.
- Sharpe uses the arithmetic mean periodic return and sample standard deviation, with an assumed risk-free return of zero. Annualization uses observed periods per elapsed year. Drawdown is measured at period endpoints from initial capital. Intraperiod drawdowns can be deeper. Year tables group windows by signal year.
- The ordinary and HAC mean-return tests use active returns. The block bootstrap describes uncertainty in portfolio Sharpe. IC measures cross-sectional ranking by period. These diagnostics do not correct for exploratory model selection; the deflated Sharpe (`--n-trials`) does, by asking whether the Sharpe beats the best of that many lucky trials. See `docs/PREREGISTRATION.md`. A gross long–short decile spread omits trading and borrow costs.
- A historical quote match verifies only the specified price comparison. Check unresolved trades, corporate-action proceeds, portfolio accounting and benchmark construction separately.

## Historical results

Earlier performance tables, capacity estimates, feature importances, historical verification percentages and “tests passed” summaries apply to the superseded engine. A corrected market-data replication and a genuinely unseen evaluation sample are still required for performance claims.
