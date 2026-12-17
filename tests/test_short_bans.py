import sqlite3

import pandas as pd

from research.short_bans import short_status


def test_ban_rules_by_sector_and_index_membership():
    conn = sqlite3.connect(":memory:")
    days = ["20110809", "20111110", "20131113", "20131114", "20200316", "20210503", "20210611",
            "20231106", "20250331"]
    conn.execute("CREATE TABLE daily_prices(date, stock_code, market_type)")
    conn.executemany("INSERT INTO daily_prices VALUES (?,?,'KOSPI')", [(d, c) for d in days for c in ("B00000", "B00005", "N", "M")])
    conn.execute("CREATE TABLE stock_history(stock_code, name)")
    conn.execute("CREATE TABLE index_members(date, key, stock_code)")
    conn.executemany("INSERT INTO index_members VALUES (?,?,?)", [
        ("20140530", "1021", "B00000"), ("20140530", "1028", "M"),   # B: bank (and its preferred B00005)
        ("20210503", "1028", "M"), ("20210611", "1028", "M"), ("20210611", "1028", "N")])  # N joins in June 2021
    got = short_status(conn).pivot(index="date", columns="stock_code", values="shortable")
    want = pd.DataFrame({  # B00000 bank, B00005 its preferred, N non-member, M member
        "20110809": [0, 0, 1, 1], "20111110": [0, 0, 1, 1], "20131113": [0, 0, 1, 1],
        "20131114": [1, 1, 1, 1], "20200316": [0, 0, 0, 0], "20210503": [0, 0, 0, 1],
        "20210611": [0, 0, 1, 1], "20231106": [0, 0, 0, 0], "20250331": [1, 1, 1, 1]},
        index=["B00000", "B00005", "N", "M"]).T.astype(bool)
    pd.testing.assert_frame_equal(got[want.columns], want, check_names=False)
