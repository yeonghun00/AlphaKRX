import pandas as pd

from etl.adj_price_etl import compute_adj_prices


def test_split_uses_exact_krx_base_price():
    # Samsung 50:1 split, 2018-05-04: 기준가 = 51,900 - (-1,100) = 53,000 = 2,650,000 / 50.
    # The rounded 등락률 (-2.08%) would miss this by ~0.004%.
    df = pd.DataFrame({
        "stock_code": ["005930"] * 3,
        "date": ["20180427", "20180504", "20180508"],
        "closing_price": [2650000.0, 51900.0, 52600.0],
        "opening_price": [2669000.0, 53000.0, 52600.0],
        "high_price": [1.0] * 3,
        "low_price": [1.0] * 3,
        "change": [43000.0, -1100.0, 700.0],
        "change_rate": [1.65, -2.08, 1.35],
    })
    out = compute_adj_prices(df)
    assert abs(out.adj_closing_price[0] - 53000.0) < 1e-6
    assert out.adj_closing_price[2] == 52600.0
