import numpy as np
import pandas as pd
import pytest

from research.retail_regime import hac, interaction_slope, regime_gaps, tercile


def test_tercile_splits_90_stocks_30_each():
    df = pd.DataFrame({"date": "d", "x": np.random.default_rng(0).random(90)})
    t = tercile(df, "x")
    assert t.value_counts().sort_index().tolist() == [30, 30, 30]


def test_tercile_small_date_is_nan():
    df = pd.DataFrame({"date": "d", "x": np.arange(20.0)})
    assert tercile(df, "x").isna().all()


def _synthetic(dates=30, n=90, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(dates):
        share = rng.random(n)
        rank = rng.random(n)
        ret = rng.normal(0.005, 0.02, n)
        # bottom-decile stocks lose 10% only when retail share is high
        ret[(rank < 0.10) & (share > 2 / 3)] -= 0.10
        rows.append(pd.DataFrame({"date": f"2013{d:04d}", "stock_code": [f"{i:06d}" for i in range(n)],
                                  "score_rank": rank, "passive_return": ret, "ind_share_20": share}))
    return pd.concat(rows, ignore_index=True)


def test_regime_gaps_high_retail_gap_is_more_negative():
    gaps = regime_gaps(_synthetic())
    assert (gaps["high"] < gaps["low"]).mean() > 0.9
    assert gaps["diff"].mean() < -0.03


def test_hac_t_sign_and_size():
    mean, t, p = hac(pd.Series(np.full(60, -0.01) + np.random.default_rng(1).normal(0, 0.005, 60)))
    assert mean == pytest.approx(-0.01, abs=0.003) and t < -10 and p < 0.001


def test_interaction_slope_detects_planted_interaction():
    rng = np.random.default_rng(2)
    rows = []
    for d in range(40):
        a, b = rng.random(200), rng.random(200)
        ret = 0.5 * (a - .5) * (b - .5) + rng.normal(0, 0.05, 200)
        rows.append(pd.DataFrame({"date": d, "a": a, "b": b, "ret": ret, "market_cap": 3e11}))
    mean, t = interaction_slope(pd.concat(rows), "a", "b", controls=[])
    assert mean > 0 and t > 5
