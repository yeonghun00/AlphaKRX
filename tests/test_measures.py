import numpy as np
import pandas as pd

from research.measures import ex_dates, regression_stats


def test_ex_date_is_the_session_before_the_last_session_on_or_before_record_date():
    days = ["20191226", "20191227", "20191230", "20200102"]
    record = pd.Series(["20191231", "20191230", "20191226"])  # year-end holiday, a session, the first day
    got = ex_dates(record, days)
    assert got[:2].tolist() == ["20191227", "20191227"] and pd.isna(got[2])


def test_grouped_regressions_match_least_squares():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(60), rng.normal(size=(60, 5))])
    y = X @ [0, 1, .5, 0, 0, .2] + rng.normal(scale=.5, size=60)
    gid = np.repeat([0, 1], 30)
    n, ivol, d1 = regression_stats(gid, y, X)
    for g in (0, 1):
        Xg, yg = X[gid == g], y[gid == g]
        r2 = lambda cols: 1 - np.sum((yg - Xg[:, cols] @ np.linalg.lstsq(Xg[:, cols], yg, rcond=None)[0]) ** 2) / np.sum((yg - yg.mean()) ** 2)  # noqa: E731
        resid = yg - Xg[:, :2] @ np.linalg.lstsq(Xg[:, :2], yg, rcond=None)[0]
        assert n[g] == 30 and np.isclose(ivol[g], np.sqrt(resid @ resid / 28))
        assert np.isclose(d1[g], 1 - r2([0, 1]) / r2(list(range(6))))
