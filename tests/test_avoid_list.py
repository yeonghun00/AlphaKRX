import numpy as np
import pandas as pd
import pytest

from research.avoid_list import avoid_active


def _results(bench=0.01, bottom=-0.02, q1=-0.01):
    return pd.DataFrame({"period_start": [20130103, 20130306], "benchmark_return": [bench, bench],
                         "bottom_decile_return": [bottom, bottom], "q1_ret": [q1, q1]})


def test_avoid_active_formula():
    out = avoid_active(_results())
    expected = (0.01 + 0.1 * 0.02) / 0.9
    assert out.portfolio_return.iloc[0] == pytest.approx(expected)
    assert out.active.iloc[0] == pytest.approx(expected - 0.01)


def test_avoid_active_20_uses_q1():
    out = avoid_active(_results(q1=-0.03), cut=0.20)
    assert out.portfolio_return.iloc[0] == pytest.approx((0.01 + 0.2 * 0.03) / 0.8)


def test_avoid_active_rejects_other_cut():
    with pytest.raises(ValueError):
        avoid_active(_results(), cut=0.05)


def test_nan_periods_dropped():
    r = _results()
    r.loc[0, "bottom_decile_return"] = np.nan
    assert len(avoid_active(r)) == 1


from research.avoid_list import avoid_portfolio, net_active


def _scores(rank_by_date):
    """rank_by_date: {date: [score_rank of stock 0..n-1]}; passive_return = 0.01 for all but rank-lowest = -0.10."""
    rows = []
    for d, ranks in rank_by_date.items():
        low = int(np.argmin(ranks))
        for i, r in enumerate(ranks):
            rows.append({"date": d, "stock_code": f"{i:06d}", "score_rank": r,
                         "passive_return": -0.10 if i == low else 0.01})
    return pd.DataFrame(rows)


def test_excluded_set_size_and_return():
    s = _scores({"20130102": list(np.linspace(0, 1, 20))})
    p = avoid_portfolio(s, 0.10)
    assert p.n_excluded.iloc[0] == 2            # max(int(20*0.10), 1)
    assert p.benchmark_return.iloc[0] == pytest.approx((19 * 0.01 - 0.10) / 20)
    assert p.portfolio_return.iloc[0] == pytest.approx(0.01)   # the -10% stock is excluded, all 18 kept earn 1%


def test_turnover_and_cost_charge_only_status_changes():
    a = list(np.linspace(0, 1, 20))
    b = a[1:] + a[:1]          # every stock's rank shifts, bottom 2 become different stocks
    s = _scores({"20130102": a, "20130306": b})
    p = avoid_portfolio(s, 0.10)
    assert p.turnover.iloc[0] == 0.0           # first date: no prior set, nothing charged
    assert p.turnover.iloc[1] > 0
    net = net_active(p, buy_fee=0.0005, sell_fee=0.0025, slippage=0.003)
    gross = p.portfolio_return - p.benchmark_return
    assert net.iloc[0] == pytest.approx(gross.iloc[0])
    expected_cost = p.entered_excl.iloc[1] / p.n_held.iloc[1] * (0.0025 + 0.003) + p.left_excl.iloc[1] / p.n_held.iloc[1] * (0.0005 + 0.003)
    assert net.iloc[1] == pytest.approx(gross.iloc[1] - expected_cost)


def test_summarize_uses_the_active_column_for_significance():
    from research.avoid_list import summarize
    rng = np.random.default_rng(3)
    n = 60
    frame = pd.DataFrame({"period_start": pd.date_range("2013-01-01", periods=n, freq="42D").strftime("%Y%m%d").astype(int), "benchmark_return": 0.01,
                          "portfolio_return": 0.01 + 0.003 + rng.normal(0, 0.001, n)})
    frame["active"] = frame.portfolio_return - frame.benchmark_return
    gross = summarize(frame)
    net = summarize(frame.assign(active=frame.active - 0.003))   # costs wipe out the edge
    assert gross["nw_tstat"] > 10
    assert abs(net["nw_tstat"]) < 3
