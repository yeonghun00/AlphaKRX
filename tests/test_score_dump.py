import numpy as np
import pandas as pd

from ml.backtest.score_dump import score_rows


def _day(n=50):
    rng = np.random.default_rng(1)
    return pd.DataFrame({"stock_code": [f"{i:06d}" for i in range(n)], "score": rng.normal(size=n),
                         "score_rank": rng.random(n), "market_cap": 3e11, "sector": "S",
                         "market_type": "KOSPI", "passive_return": rng.normal(0, .1, n),
                         "executed_return": rng.normal(0, .1, n), "extra": 1})


def test_one_row_per_stock_with_date_and_fixed_columns():
    day = _day()
    out = score_rows(day, "20130102")
    assert len(out) == len(day)
    assert (out.date == "20130102").all()
    assert list(out.columns) == ["date", "stock_code", "score", "score_rank", "market_cap", "sector",
                                 "market_type", "passive_return", "executed_return"]


def test_bottom_decile_from_dump_matches_engine_rule():
    day = _day()
    out = score_rows(day, "20130102")
    k = max(int(len(day) * 0.10), 1)
    engine = day.nsmallest(k, "score_rank").passive_return.mean()
    dumped = out.nsmallest(k, "score_rank").passive_return.mean()
    assert dumped == engine


def test_missing_optional_columns_are_skipped():
    out = score_rows(_day().drop(columns=["market_type", "sector"]), "20130102")
    assert "market_type" not in out and "sector" not in out
