import pandas as pd

from ml.features.lottery import LimitHitFeatures


def hits(start, rates):
    dates = pd.bdate_range(start, periods=len(rates)).strftime("%Y%m%d")
    df = pd.DataFrame({"stock_code": "A", "date": dates, "change_rate": rates})
    return LimitHitFeatures().compute(df).limit_hits_60.iloc[-1]


def test_limit_hit_is_the_limit_of_its_era():
    assert hits("20150105", [15.0] + [1.0] * 39) == 1  # 15% limit before 2015-06-15
    assert hits("20150105", [29.9] + [1.0] * 39) == 0
    assert hits("20160104", [29.9] + [1.0] * 39) == 1  # 30% limit after
    assert hits("20160104", [15.0] + [1.0] * 39) == 0
