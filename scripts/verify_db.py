#!/usr/bin/env python3
"""Completeness check for data/krx_stock_data.db. Exit 1 if the DB is not safe to backtest on.

A missing market day silently drops that day's return for every stock and corrupts every adjusted
price before it, so the KRX index calendar is used as the list of days that must be present.
"""
import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.backtest.sessions import sessions  # noqa: E402


def check(db_path: str) -> list:
    errors = []
    with sqlite3.connect(db_path) as conn:  # read-only URI cannot open a WAL DB without a writer
        q = lambda sql: conn.execute(sql).fetchall()
        calendar = {d for (d,) in q("SELECT DISTINCT date FROM index_daily_prices")}
        counts = {}
        for day, market, n in q("SELECT date, market_type, COUNT(*) FROM daily_prices GROUP BY 1, 2"):
            counts.setdefault(day, {})[market] = n
        markets = {m for c in counts.values() for m in c}

        missing = sorted(calendar - counts.keys())
        if missing:
            errors.append(f"{len(missing)} index trading days have no prices: {missing[:10]}")
        partial = sorted(d for d in calendar & counts.keys() if set(counts[d]) != markets)
        if partial:
            errors.append(f"{len(partial)} days missing a whole market: {partial[:10]}")
        extra = sorted(counts.keys() - calendar)
        if calendar and extra:
            errors.append(f"{len(extra)} price days have no index data: {extra[:10]}")

        for label, sql in (
            ("KOSPI index", "SELECT DISTINCT date FROM index_daily_prices WHERE index_code LIKE 'KOSPI\\_%' ESCAPE '\\'"),
            ("KOSDAQ index", "SELECT DISTINCT date FROM index_daily_prices WHERE index_code LIKE 'KOSDAQ\\_%' ESCAPE '\\'"),
            ("derivatives index", "SELECT DISTINCT date FROM deriv_index_daily"),
        ):
            gap = sorted(calendar - {d for (d,) in q(sql)})
            if gap:
                errors.append(f"{len(gap)} calendar days missing {label}: {gap[:10]}")

        # The backtest stops on a holding it cannot value, so every stock must trade on the last day
        # or have an exit value (etl/delisting_settlements.py).
        if counts:
            end = max(counts)
            open_ = q(f"""SELECT stock_code FROM daily_prices GROUP BY 1 HAVING MAX(date) < '{end}'
                          UNION SELECT stock_code FROM daily_prices WHERE date = '{end}' AND value = 0
                          EXCEPT SELECT stock_code FROM cash_delistings""")
            if open_:
                errors.append(f"{len(open_)} stocks stopped trading with no exit value "
                              f"(run etl/delisting_settlements.py): {[c for (c,) in open_[:10]]}")

        n_prices = q("SELECT COUNT(*) FROM daily_prices")[0][0]
        n_adj = q("SELECT COUNT(*) FROM adj_daily_prices")[0][0]
        if n_adj != n_prices:
            errors.append(f"adj_daily_prices has {n_adj:,} rows, daily_prices {n_prices:,}")
        for table in ("delisted_stocks", "financial_vintages", "deriv_index_daily", "dart_filings"):
            if not q(f"SELECT 1 FROM {table} LIMIT 1"):
                errors.append(f"{table} is empty")

        days = sorted(counts)
        if days:  # labels, embargoes and execution windows count sessions on this calendar
            library = set(sessions(days[0], days[-1]))
            closed, unknown = sorted(library - set(days)), sorted(set(days) - library)
            if closed or unknown:
                errors.append(f"session calendar disagrees with KRX: no KRX trading on {closed[:10]} "
                              f"(add to KRX_CLOSED in ml/backtest/sessions.py), KRX traded on {unknown[:10]}")
        print(f"Prices: {n_prices:,} rows, {len(days):,} days {days[0] if days else '-'}–{days[-1] if days else '-'}, "
              f"markets {sorted(markets)}; index calendar {len(calendar):,} days; "
              f"DB {Path(db_path).resolve().stat().st_size / 2**30:.2f} GB")
    return errors


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/krx_stock_data.db")
    try:
        errors = check(ap.parse_args().db)
    except sqlite3.OperationalError as e:  # a table that was never built
        errors = [str(e)]
    for e in errors:
        print(f"FAIL: {e}")
    print("OK" if not errors else f"{len(errors)} problem(s)")
    sys.exit(1 if errors else 0)
