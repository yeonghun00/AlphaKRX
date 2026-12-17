import numpy as np
import pandas as pd

from research.analysis import panel_regression


def _panel(seed=0):
    rng = np.random.default_rng(seed)
    stocks, months = 60, 24
    m = pd.DataFrame([(f"{i:06d}", f"2020{t:02d}" if t <= 12 else f"2021{t - 12:02d}")
                      for i in range(stocks) for t in range(1, months + 1)], columns=["stock_code", "month"])
    m["misp"] = rng.random(len(m))
    m["member"] = (m.stock_code.str[-2:].astype(int) < 30).astype(float)
    m["banned"] = ((m.member == 0) & (m.month >= "202101")).astype(float)
    m["shortable"] = m.banned == 0
    m["logmcap"] = rng.normal(size=len(m))
    m["mcap"] = np.exp(m.logmcap)
    m["short"] = 2 - 1.5 * m.banned + rng.normal(scale=.3, size=len(m))
    m["ret_next"] = -.05 * m.banned * m.misp + .01 * m.short + rng.normal(scale=.02, size=len(m))
    return m


def _dummies(m, cols, w=None):
    """Brute force: stock and month dummies plus month x MISP slopes, (weighted) least squares."""
    D = pd.get_dummies(m.stock_code, dtype=float).iloc[:, 1:]
    T = pd.get_dummies(m.month, dtype=float)
    X = np.column_stack([D, T, T.mul(m.misp, axis=0), cols])
    y = m.ret_next.to_numpy()
    if w is not None:
        X, y = X * np.sqrt(w)[:, None], y * np.sqrt(w)
    return np.linalg.lstsq(X, y, rcond=None)[0][-cols.shape[1]]


def test_weighted_and_2sls_match_brute_force():
    m = _panel()
    rows = pd.Series(True, index=m.index)
    dec = m.groupby("month").logmcap.transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False))
    base = [m.member * m.misp, m.member, m.logmcap, m.logmcap * m.misp] + [(dec == k) * m.misp for k in range(1, 10)]
    cols = np.column_stack([m.banned * m.misp, m.banned] + base)

    wls = panel_regression(m, rows, "member", weight="mcap")
    assert np.isclose(wls["coef"], _dummies(m, cols, m.mcap.to_numpy()), atol=1e-6)

    iv = panel_regression(m, rows, "member", treat="short", instrument="banned")
    D = pd.get_dummies(m.stock_code, dtype=float).iloc[:, 1:]
    T = pd.get_dummies(m.month, dtype=float)
    exog = np.column_stack([D, T, T.mul(m.misp, axis=0), np.column_stack(base)])
    Z = np.column_stack([m.banned * m.misp, m.banned, exog])
    endog = np.column_stack([m.short * m.misp, m.short])
    fitted = Z @ np.linalg.lstsq(Z, endog, rcond=None)[0]
    b = np.linalg.lstsq(np.column_stack([fitted, exog]), m.ret_next.to_numpy(), rcond=None)[0]
    assert np.isclose(iv["coef"], b[0], atol=1e-6)
