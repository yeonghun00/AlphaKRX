#!/usr/bin/env python3
"""Fill cash_delistings with last-trade proxies so delisted holdings resolve.

Rows whose source does not start with "proxy:" are documented proceeds and are never touched;
a stock with a documented row gets no proxy.

- Corporate actions settle at the last close, which already prices the deal terms: merger, SPAC,
  holding-company swap, tender offer, dissolution into a merger ("해산 사유 발생"), and delisting on
  the company's own application ("신청": fund maturity, squeeze-out after a tender offer).
- Any other delisting settles at the last close when trading ran up to it (정리매매 liquidation
  trading). A silent halt longer than STALE_DAYS before delisting settles at zero.
- Trading that resumes within a week of the delisting date is a market transfer, not an exit.
- A share whose prices end with no KIND exit record (KIND omits most preferred shares; reused codes
  carry only an older event) follows its common share's delisting when there is one; otherwise it
  settles at its last close (low-float delisting after 정리매매, holding swap, squeeze-out).
- A stock still listed but halted on the last day of data settles at zero after a halt longer than
  HALT_ZERO_DAYS (delisting review), otherwise at its last trade; re-evaluated on every run.
- "Resumed" means a traded day (value > 0); a zero-volume row on the delisting date is not a transfer.

Run after loading prices and the delisting list:  python3 etl/delisting_settlements.py --db PATH
"""
import argparse
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from etl.delisted_stocks_etl import create_database_table

CORPORATE = ("합병", "스팩", "지주회사", "주식교환", "주식이전", "완전자회사", "공개매수", "존속기간",
             "해산", "신청")
STALE_DAYS = 14
TRANSFER_DAYS = 7
HALT_ZERO_DAYS = 365


def _days(a, b):
    return (datetime.strptime(b, "%Y%m%d") - datetime.strptime(a, "%Y%m%d")).days


def proxy_settlements(conn):
    """Return proxy rows (stock_code, last_trade_date, payment_date, net_cash_per_share, source)."""
    documented = {r[0] for r in conn.execute(
        "SELECT stock_code FROM cash_delistings WHERE source NOT LIKE 'proxy:%'")}
    events = conn.execute("""
        SELECT d.stock_code, REPLACE(d.delisting_date, '-', ''), COALESCE(d.delisting_reason, ''),
               (SELECT MIN(p.date) FROM daily_prices p
                 WHERE p.stock_code = d.stock_code AND p.date >= REPLACE(d.delisting_date, '-', '')
                   AND p.value > 0),
               (SELECT p.date || '|' || p.closing_price FROM daily_prices p
                 WHERE p.stock_code = d.stock_code AND p.date < REPLACE(d.delisting_date, '-', '')
                   AND p.value > 0 AND p.closing_price > 0
                 ORDER BY p.date DESC LIMIT 1)
        FROM delisted_stocks d WHERE d.delisting_date IS NOT NULL""").fetchall()
    rows = []
    for code, delisted, reason, resumed, last in events:
        if code in documented or not last or (resumed and _days(delisted, resumed) <= TRANSFER_DAYS):
            continue
        date, close = last.split("|")
        if any(k in reason for k in CORPORATE) or _days(date, delisted) <= STALE_DAYS:
            rows.append((code, date, date, float(close), f"proxy:last_close:{reason}"))
        else:
            rows.append((code, date, date, 0.0, f"proxy:zero_after_halt:{reason}"))

    # Codes whose prices end without a settlement: KIND omits the exit (most preferred shares) or
    # holds only an older event for a reused code. The exit's record is the first KIND row dated at
    # or after the last trade, the code's own, else its common share's.
    kind = {}
    for code, delisted, reason, *_ in events:
        kind.setdefault(code, []).append((delisted, reason))
    settled = documented | {r[0] for r in rows}
    data_end = conn.execute("SELECT MAX(date) FROM daily_prices").fetchone()[0]
    ended = conn.execute("SELECT stock_code FROM daily_prices GROUP BY 1 HAVING MAX(date) < ?", (data_end,))
    for (code,) in ended.fetchall():
        if code in settled:
            continue
        last = conn.execute(
            "SELECT date, closing_price FROM daily_prices WHERE stock_code = ? AND closing_price > 0 "
            "ORDER BY value > 0 DESC, date DESC LIMIT 1", (code,)).fetchone()
        if not last:
            continue
        date, close = last
        exit_ = next((r for c in (code, code[:5] + "0") for r in sorted(kind.get(c, [])) if r[0] >= date), None)
        if exit_ and not any(k in exit_[1] for k in CORPORATE) and _days(date, exit_[0]) > STALE_DAYS:
            rows.append((code, date, date, 0.0, f"proxy:zero_after_halt:{exit_[1]}"))
        else:
            rows.append((code, date, date, float(close), f"proxy:last_close:{exit_[1] if exit_ else 'no KIND exit record'}"))

    # Still listed but halted on the last day of data: the outcome is unknown. A halt longer than
    # HALT_ZERO_DAYS is almost always a delisting review (상장적격성 실질심사) and settles at zero, a
    # shorter one at the last trade. Re-evaluated every run, so a halt that ends drops its proxy.
    settled = documented | {r[0] for r in rows}
    halted = conn.execute("SELECT stock_code FROM daily_prices WHERE date = ? AND value = 0", (data_end,))
    for (code,) in halted.fetchall():
        last = conn.execute("SELECT date, closing_price FROM daily_prices WHERE stock_code = ? AND value > 0 "
                            "AND closing_price > 0 ORDER BY date DESC LIMIT 1", (code,)).fetchone()
        if code in settled or not last:
            continue
        date, close = last
        if _days(date, data_end) > HALT_ZERO_DAYS:
            rows.append((code, date, date, 0.0, "proxy:zero_after_halt:still halted at data end"))
        else:
            rows.append((code, date, date, float(close), "proxy:last_close:still halted at data end"))
    return rows


def fill_proxy_settlements(db_path):
    create_database_table(db_path)
    with sqlite3.connect(db_path, timeout=300) as conn:
        conn.execute("DELETE FROM cash_delistings WHERE source LIKE 'proxy:%'")
        rows = proxy_settlements(conn)
        conn.executemany("INSERT OR IGNORE INTO cash_delistings VALUES (?,?,?,?,?)", rows)
    zero = sum(r[3] == 0 for r in rows)
    print(f"[Settlements] {len(rows)} proxy rows ({zero} zero-recovery)")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", default="data/krx_stock_data.db")
    fill_proxy_settlements(parser.parse_args().db)
