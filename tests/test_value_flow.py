import sqlite3

import pandas as pd

from ml.features._pipeline import FeatureEngineer


def test_trailing_dividend_counts_for_a_year_from_its_filing(tmp_path):
    db = tmp_path / "t.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE dart_dividends (rcept_no TEXT, stock_code TEXT, rcept_dt TEXT, "
                 "record_date TEXT, dps_common REAL)")
    conn.executemany("INSERT INTO dart_dividends VALUES (?,?,?,?,?)", [
        ("1", "A", "20230210", "20221231", 100.0),   # year-end dividend announced after its record date
        ("2", "A", "20230725", "20230630", 50.0),    # interim
        ("3", "A", "20230801", "20230630", 60.0),    # correction of the interim, usable from 08-01 only
    ])
    conn.commit()
    conn.close()
    days = ["20230209", "20230210", "20230726", "20230802", "20240105", "20240210", "20240801"]
    df = pd.DataFrame({"stock_code": "A", "date": days})
    out = FeatureEngineer(str(db))._merge_dividends(df, "20241231").set_index("date").dps_ttm
    assert out["20230209"] == 0            # not yet filed
    assert out["20230210"] == 100
    assert out["20230726"] == 100          # original interim replaced by its later correction
    assert out["20230802"] == 160
    assert out["20240105"] == 160          # year-end dividend still counts in January
    assert out["20240210"] == 60           # 365 days after its filing it drops out
    assert out["20240801"] == 0
