"""Which stocks could be shorted on each trading day, 2010 on: Korea's short-sale bans (FSC).

- 2008-10-01 to 2013-11-13: financial stocks banned (non-financials reopened 2009-06-01).
- 2011-08-10 to 2011-11-09: every stock banned.
- 2020-03-16 to 2021-05-02: every stock banned.
- 2021-05-03 to 2023-11-05: only KOSPI200 and KOSDAQ150 members shortable, as of that day.
- 2023-11-06 to 2025-03-30: every stock banned.
Market makers stayed exempt, so short volume never hits zero; it measures how binding a ban was.

Financial = member of the KRX financial-sector index (KOSPI 1021, KOSDAQ 2031; SPACs excluded) at any
2014 month-end, the portal's first year, plus PRE_2014 financials gone before it; preferred shares
follow their common share. Needs index_members from etl/krx_portal.py.

    python3 research/short_bans.py   # shortable share and short-volume share by regime
"""
import sqlite3
import sys

import numpy as np
import pandas as pd

# Hand-checked by name: banks, savings banks, insurers, 종금, venture capital delisted before 2014-05.
PRE_2014 = {"000470", "000610", "004940", "005270", "005280", "006350", "007200", "007800", "012420",
            "016560", "019430", "021060", "024100", "025340", "025610", "026540", "031920", "034510"}
REGIMES = [("20100101", "financials banned"), ("20110810", "all banned"), ("20111110", "financials banned"),
           ("20131114", "all shortable"), ("20200316", "all banned"), ("20210503", "index members only"),
           ("20231106", "all banned"), ("20250331", "all shortable")]


def banned(date, financial, member):
    d = date
    return (((d >= "20110810") & (d < "20111110")) | (financial & (d < "20131114"))
            | ((d >= "20200316") & (d < "20210503")) | ((d >= "20210503") & (d < "20231106") & ~member)
            | ((d >= "20231106") & (d < "20250331")))


def regime(date):
    starts, labels = [s for s, _ in REGIMES], np.array([f"{s} {n}" for s, n in REGIMES])
    return pd.Series(labels[np.searchsorted(starts, date, side="right") - 1], index=date.index)


def financial_stocks(conn):
    rows = conn.execute("""SELECT DISTINCT m.stock_code FROM index_members m WHERE m.key IN ('1021', '2031')
        AND m.date < '20150101' AND NOT EXISTS (SELECT 1 FROM stock_history h
            WHERE h.stock_code = m.stock_code AND h.name LIKE '%스팩%')""").fetchall()
    return {c for (c,) in rows} | PRE_2014


def short_status(conn, start="20100101", end="99999999"):
    """One row per stock-day in daily_prices: financial, index member (as of the latest snapshot), shortable."""
    panel = pd.read_sql("SELECT date, stock_code, market_type FROM daily_prices WHERE date BETWEEN ? AND ?",
                        conn, params=(start, end))
    fin = financial_stocks(conn)
    panel["financial"] = panel.stock_code.isin(fin) | panel.stock_code.str[:5].add("0").isin(fin)
    snaps = pd.read_sql("SELECT DISTINCT date AS snap, stock_code FROM index_members WHERE key IN ('1028', '2203')",
                        conn)
    dates = np.sort(snaps.snap.unique())
    at = np.searchsorted(dates, panel.date.to_numpy(), side="right") - 1
    panel["snap"] = np.where(at >= 0, dates[at.clip(0)], "")
    panel = panel.merge(snaps.assign(member=True), on=["snap", "stock_code"], how="left")
    panel["member"] = panel.member.fillna(False).astype(bool)
    panel["shortable"] = ~banned(panel.date, panel.financial, panel.member)
    return panel.drop(columns="snap")


def main():
    conn = sqlite3.connect(sys.argv[1] if len(sys.argv) > 1 else "data/krx_stock_data.db")
    panel = short_status(conn)
    short = pd.read_sql("SELECT date, stock_code, short_volume, total_volume FROM short_volume", conn)
    panel = panel.merge(short, on=["date", "stock_code"], how="left")
    panel["regime"] = regime(panel.date)
    out = panel.groupby(["regime", "shortable"], sort=False).agg(
        first=("date", "min"), last=("date", "max"), stock_days=("date", "size"),
        stocks=("stock_code", "nunique"), short_share_pct=("short_volume", "sum"), volume=("total_volume", "sum"))
    out["short_share_pct"] = (100 * out.short_share_pct / out.volume).round(3)
    print(out.drop(columns="volume").sort_values("first").to_string())


if __name__ == "__main__":
    main()
