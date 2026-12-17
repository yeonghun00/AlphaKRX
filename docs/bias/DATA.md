# Historical data and availability

The research panel starts with daily KRX prices for the requested markets. Trailing stock-price features and forward labels are computed before the signal-date market-cap, liquidity, minimum-price and accrual filters. Horizon endpoints use the XKRX exchange calendar. Recheck calendar exceptions and historical listing coverage against the data vendor when preparing a paper.

## Financial statements

The financial loader records KRW observations of the five model metrics in `financial_vintages` under the source ZIP timestamp; no other financial tables are written. Consolidated statements are used when filed; firms without subsidiaries (about 20% of filers) use their standalone statements. Each observation becomes usable on the later of the day after the archive timestamp and the estimated filing deadline plus one day. Corrections are separate records. Only the latest fiscal period known by each signal date supplies current ratios and sector classifications. Same-filing quarter comparisons provide earnings growth when both values exist. A late archive of an old period cannot supply a newly current statement. Earlier bulk records without vintage provenance do not supply model features or eligibility filters.

`--filing-availability deadline` dates the first archive of each period from its filing deadline instead, so archives downloaded years later still supply history; later corrections keep their own dates. Restatements already folded into that first archive leak. The current archives for fiscal 2015–2022 were all downloaded in 2023 or later, so `strict` has no fundamentals or sectors before about 2023.

Run `python3 scripts/run_etl.py update --skip prices delisted` to import local financial archives. The import ledger is per database. A 2015 filing first observed in a 2023 export cannot establish what a researcher knew in 2016. Original filings and receipt timestamps are needed to recover that history.

## Adjusted prices and terminal events

The experiment measures price returns. Cash dividends, exchange offers and non-cash mergers require additional source data for a total-return study. Regenerate adjusted prices from verified daily observations with `python3 etl/adj_price_etl.py --db PATH`. The execution calculation requires positive adjusted prices on the actual fill dates.

For a documented cash delisting, populate `cash_delistings(stock_code, last_trade_date, payment_date, net_cash_per_share, source)`. Dates are YYYYMMDD. Quote the payment in KRW per share on the last-trading-day share basis and retain its source. The engine converts the payment through that day's adjustment ratio and credits it only once it is payable. Zero is valid for confirmed zero recovery. A missing settlement is an unknown outcome. A suspended position that cannot exit at the required boundary needs its actual disposition before a completed return can be reported. Coverage by itself cannot establish a survivorship-free sample.

`etl/delisting_settlements.py` (run automatically after the delisting refresh) fills proxy rows, with sources starting `proxy:`, for every delisting without a documented row. Mergers, SPACs, holding-company swaps and tender offers settle at the last close. Other delistings settle at the last close when trading ran up to the delisting (정리매매), or at zero after a silent halt longer than 14 days. Proxies pay on the last trading day. Documented rows always win. A delisting followed within a week by trading under the same code is a market transfer: neither the price filter nor the settlements treat it as an exit.
