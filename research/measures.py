"""Stock panels for the short-ban paper: the variables of docs/OSF_PREREGISTRATION.md, section 3.

Daily: total return = price return (KRX reference prices are not adjusted for cash dividends)
+ cash dividend / previous close on the ex-date + delisting exit value on the last trading day.
Monthly, per stock: return, MOM, REV, MAX, IVOL, price delay D1, fundamentals, the price-based and
fundamental MISP composites, investor order imbalance, short-sale status at month end, sample flag.
Nothing here splits an outcome by ban status; that waits for the OSF registration.

    python3 research/measures.py   # writes data/research_daily.parquet and data/research_monthly.parquet
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.features.filings import filing_events  # noqa: E402
from research.short_bans import short_status  # noqa: E402

EXCLUDE = "스팩|리츠|인프라|SPAC|외국기업"  # SPACs, REITs, infrastructure funds, foreign listings (name or 소속부)
LAGS = 4
PRICE_MISP = {"mom": -1, "rev": 1, "max_ret": 1, "ivol": 1}            # sign: +1 = high means overpriced
FUND_MISP = {"asset_growth": 1, "accruals": 1, "roa": -1, "gpa": -1, "net_issuance": 1}


def ex_dates(record_dates, days):
    """Ex-dividend session: the session before the last session on or before the record date (T+2)."""
    days = np.asarray(days)
    last = np.searchsorted(days, record_dates.to_numpy(), side="right") - 1
    return pd.Series(np.where(last >= 1, days[np.clip(last - 1, 0, None)], None), index=record_dates.index)


def regression_stats(gid, y, X):
    """Per group: IVOL (residual sd on [1, market]) and D1 = 1 - R2(market only) / R2(market + lags).

    X columns: 1, market today, then market lags. Sums are pooled per group, so 9M rows solve in one pass."""
    G, k = gid.max() + 1, X.shape[1]
    s = lambda w: np.bincount(gid, w, minlength=G)  # noqa: E731
    xtx = np.empty((G, k, k))
    for i in range(k):
        for j in range(i, k):
            xtx[:, i, j] = xtx[:, j, i] = s(X[:, i] * X[:, j])
    xty, yty, n = np.stack([s(X[:, i] * y) for i in range(k)], 1), s(y * y), xtx[:, 0, 0]
    sst = yty - xty[:, 0] ** 2 / n
    with np.errstate(all="ignore"):
        ssr_r = yty - np.einsum("gi,gi->g", np.einsum("gij,gj->gi", np.linalg.pinv(xtx[:, :2, :2]), xty[:, :2]), xty[:, :2])
        ssr_f = yty - np.einsum("gi,gi->g", np.einsum("gij,gj->gi", np.linalg.pinv(xtx), xty), xty)
        ivol = np.sqrt(np.clip(ssr_r, 0, None) / (n - 2))
        d1 = 1 - (1 - ssr_r / sst) / (1 - ssr_f / sst)
    return n, ivol, d1


def daily_returns(conn):
    d = pd.read_sql("""SELECT p.stock_code, p.date, p.closing_price AS close, p.value, p.market_cap AS mcap,
                              p.market_type AS market, a.adj_closing_price AS adj_close
                       FROM daily_prices p JOIN adj_daily_prices a USING (stock_code, date)""", conn)
    d = d.sort_values(["stock_code", "date"], ignore_index=True)
    by = d.groupby("stock_code")
    d["price_ret"] = d.adj_close / by.adj_close.shift() - 1
    d["prev_close"] = by.close.shift()
    div = pd.read_sql("""SELECT stock_code, record_date, dps_common AS dps FROM dart_dividends d
        WHERE dps_common > 0 AND record_date IS NOT NULL AND rcept_no = (SELECT MAX(rcept_no) FROM dart_dividends x
              WHERE x.stock_code = d.stock_code AND x.record_date = d.record_date AND x.dps_common IS NOT NULL)""",
                      conn)
    div["date"] = ex_dates(div.record_date, np.sort(d.date.unique()))
    div = div.dropna().groupby(["stock_code", "date"], as_index=False).dps.sum()
    exits = pd.read_sql("SELECT stock_code, last_trade_date AS date, net_cash_per_share AS exit_cash "
                        "FROM cash_delistings", conn)
    d = d.merge(div, on=["stock_code", "date"], how="left").merge(exits, on=["stock_code", "date"], how="left")
    d["dividend_yield"] = (d.dps / d.prev_close).where(d.prev_close > 0).fillna(0)
    d["ret"] = d.price_ret + d.dividend_yield
    hit = d.exit_cash.notna() & (d.close > 0)  # cashed out at the exit value after the last trade
    d.loc[hit, "ret"] = (1 + d.ret[hit].fillna(0)) * d.exit_cash[hit] / d.close[hit] - 1
    weight = d.groupby("stock_code").mcap.shift()
    ok = d.stock_code.str.endswith("0") & d.ret.notna() & (weight > 0) & (d.value > 0)
    mkt = (d.ret[ok] * weight[ok]).groupby(d.date[ok]).sum() / weight[ok].groupby(d.date[ok]).sum()
    d["mkt"] = d.date.map(mkt)
    return d.drop(columns=["prev_close", "dps", "exit_cash"])


def monthly(d, conn):
    d["month"] = d.date.str[:6]
    d["traded"] = d.value > 0
    with np.errstate(divide="ignore"):
        d["lr"] = np.log1p(d.ret)
    m = d.groupby(["stock_code", "month"]).agg(
        lr=("lr", "sum"), days=("traded", "sum"), date=("date", "last"), mcap=("mcap", "last"),
        market=("market", "last"), adj_close=("adj_close", "last"))
    m["ret"] = np.expm1(m.lr)

    sessions = d.drop_duplicates("date").set_index("date").mkt.sort_index()
    t = d[d.traded & d.ret.notna()].copy()
    for k in range(1, LAGS + 1):
        t[f"m{k}"] = t.date.map(sessions.shift(k))
    t = t.dropna(subset=["mkt"] + [f"m{k}" for k in range(1, LAGS + 1)])
    gid = t.groupby(["stock_code", "month"]).ngroup().to_numpy()
    X = np.column_stack([np.ones(len(t)), t.mkt] + [t[f"m{k}"] for k in range(1, LAGS + 1)])
    n, ivol, d1 = regression_stats(gid, t.ret.to_numpy(), X)
    keys = t.groupby(["stock_code", "month"]).size().index
    m = m.join(pd.DataFrame({"reg_days": n, "ivol": ivol, "d1": d1}, index=keys))
    m.loc[m.reg_days < 15, ["ivol", "d1"]] = np.nan
    m["max_ret"] = t.groupby(["stock_code", "month"]).ret.max()

    wide = m.lr.unstack("stock_code")  # months x stocks; a missing month breaks the window
    m["mom"] = np.expm1(wide.shift(1).rolling(11, min_periods=11).sum()).stack().swaplevel()
    shares = np.log(m.mcap / m.adj_close).unstack("stock_code")
    m["net_issuance"] = (shares - shares.shift(12)).stack().swaplevel()
    m["rev"] = m.ret
    m = m.reset_index()

    names = pd.read_sql("SELECT stock_code, effective_date AS date, name || ' ' || COALESCE(sector_type, '') AS label "
                        "FROM stock_history", conn)
    key = lambda f: f.assign(day=f.date.astype(int)).sort_values("day")  # noqa: E731
    m = pd.merge_asof(key(m), key(names).drop(columns="date"), on="day", by="stock_code").drop(columns="day")
    m["common"] = (m.stock_code.str.endswith("0") & ~m.stock_code.str.startswith("9")
                   & ~m.label.fillna("").str.contains(EXCLUDE))
    live = m.common & (m.days >= 10)
    m["in_sample"] = live & (m.mcap >= m.month.map(m[live].groupby("month").mcap.quantile(.1)))
    return m.drop(columns=["lr", "adj_close", "label"])


def fundamentals(conn, m):
    ev = filing_events(conn, "99999999", "deadline").dropna(subset=["assets"])
    ev = ev[ev.assets > 0].assign(available=lambda e: e.available_date.astype(int))
    ev["prior_fd"] = (ev.fiscal_date.str[:4].astype(int) - 1).astype(str) + ev.fiscal_date.str[4:]
    prior = ev[["stock_code", "fiscal_date", "available", "assets"]].rename(
        columns={"fiscal_date": "prior_fd", "assets": "prior_assets"}).sort_values("available")
    ev = pd.merge_asof(ev.sort_values("available"), prior, on="available", by=["stock_code", "prior_fd"])
    ev["asset_growth"] = ev.assets / ev.prior_assets - 1
    ev["roa"] = ev.net_income / ev.assets
    ev["accruals"] = (ev.net_income - ev.operating_cf) / ev.assets
    cols = ["asset_growth", "roa", "accruals", "gpa", "equity"]
    m = m.assign(available=m.date.astype(int)).sort_values("available")
    m = pd.merge_asof(m, ev[["stock_code", "available"] + cols].rename(columns={"available": "filed"}),
                      left_on="available", right_on="filed", by="stock_code")
    stale = m.filed.isna() | ((pd.to_datetime(m.date) - pd.to_datetime(m.filed.astype("Int64").astype(str),
                                                                         errors="coerce")).dt.days > 400)
    m.loc[stale, cols] = np.nan
    m["log_bm"] = np.log(m.equity.where(m.equity > 0) / m.mcap)  # robustness control only
    return m.drop(columns=["available", "filed", "equity"])


def composite(m, signs, min_n, rows):
    s = m[rows]
    ranks = pd.DataFrame({c: (sign * s[c]).groupby(s.month).rank(pct=True) for c, sign in signs.items()})
    avg = ranks.mean(axis=1).where(ranks.notna().sum(axis=1) >= min_n)
    return avg.groupby(s.month).rank(pct=True).reindex(m.index)


def investor_imbalance(conn):
    f = pd.read_sql("SELECT stock_code, substr(date, 1, 6) AS month, key, SUM(buy_value) AS b, SUM(sell_value) AS s "
                    "FROM investor_flows GROUP BY 1, 2, 3", conn)
    f["imb"], f["who"] = (f.b - f.s) / (f.b + f.s), f.key.str.split("_").str[1]
    return f.pivot_table(index=["stock_code", "month"], columns="who", values="imb").add_prefix("imb_").reset_index()


def main():
    db = sys.argv[1] if len(sys.argv) > 1 else "data/krx_stock_data.db"
    out = Path(db).resolve().parent
    conn = sqlite3.connect(db)
    d = daily_returns(conn)
    d[["stock_code", "date", "ret", "price_ret", "dividend_yield", "mkt", "value", "mcap", "market"]].to_parquet(
        out / "research_daily.parquet", index=False)
    ex = d[(d.dividend_yield > .005) & d.price_ret.notna() & d.stock_code.str.endswith("0")]
    slope = np.polyfit(ex.dividend_yield, ex.price_ret - ex.mkt, 1)[0]
    print(f"ex-dates: {len(ex):,} with yield > 0.5%; market-adjusted price return on yield slope {slope:.2f} "
          "(near 0 would mean KRX already cut reference prices for dividends; -0.6 is the usual tax-driven drop)")

    m = fundamentals(conn, monthly(d, conn))
    del d
    status = short_status(conn)
    status = status.sort_values("date").assign(month=lambda x: x.date.str[:6]).drop_duplicates(
        ["stock_code", "month"], keep="last")
    m = m.merge(status[["stock_code", "month", "financial", "member", "shortable"]], on=["stock_code", "month"],
                how="left").merge(investor_imbalance(conn), on=["stock_code", "month"], how="left")
    m["misp"] = composite(m, PRICE_MISP, 3, m.in_sample)
    m["misp_fund"] = composite(m, FUND_MISP, 3, m.in_sample & (m.month >= "201604") & ~m.financial.eq(True))
    m = m.sort_values(["stock_code", "month"], ignore_index=True)
    m.to_parquet(out / "research_monthly.parquet", index=False)

    s = m[m.in_sample]
    cover = s.groupby(s.month.str[:4]).agg(stocks=("stock_code", "nunique"), misp=("misp", "count"),
                                            misp_fund=("misp_fund", "count"), d1=("d1", "count"),
                                            imb_individual=("imb_individual", "count"), rows=("month", "size"))
    for c in ["misp", "misp_fund", "d1", "imb_individual"]:
        cover[c] = (100 * cover[c] / cover.rows).round(0).astype(int).astype(str) + "%"
    print(cover.drop(columns="rows").to_string())
    print("component rank correlations (in sample):")
    print(s[list(PRICE_MISP) + list(FUND_MISP)].rank(pct=True).corr().round(2).to_string())


if __name__ == "__main__":
    main()
