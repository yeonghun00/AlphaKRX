from datetime import date

from etl.dart_filings import quarters


def test_quarters_cover_range_without_gaps_and_stay_within_three_months():
    w = quarters(date(2010, 2, 15), date(2011, 1, 10))
    assert w == [("20100215", "20100331"), ("20100401", "20100630"), ("20100701", "20100930"),
                 ("20101001", "20101231"), ("20110101", "20110110")]
