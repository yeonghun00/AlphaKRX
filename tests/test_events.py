import sqlite3

import pandas as pd

from ml.features.events import event_flags


def test_flag_runs_from_filing_date_for_180_days_and_ignores_corrections():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE dart_filings (stock_code TEXT, rcept_dt TEXT, report_nm TEXT)")
    conn.executemany("INSERT INTO dart_filings VALUES (?,?,?)", [
        ("A", "20200110", "주식소각결정"), ("B", "20200110", "[기재정정]주식소각결정")])
    df = pd.DataFrame({"stock_code": ["A", "A", "A", "A", "B"],
                       "date": ["20200109", "20200110", "20200708", "20200709", "20200110"]})
    assert event_flags(conn, df).event_cancel.tolist() == [0, 1, 1, 0, 0]
