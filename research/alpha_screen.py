#!/usr/bin/env python3
"""Screen flow and short-selling factors on the pre-registered backtest's own rebalance dates.

Universe and prices match runs/prereg_deadline: the same 81 signal dates, the model's eligible
universe (FeatureEngineer, deadline filings, cap >= 200B), next-session close entry, 42-session
exit, delisting settlements (ml/backtest/execution.py). Every factor below counts as one trial
in docs/PREREGISTRATION.md. Predicted signs were fixed before the first run.

    python3 research/alpha_screen.py            # writes runs/alpha_screen.md
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.backtest.execution import execution_window  # noqa: E402
from ml.backtest.sessions import sessions  # noqa: E402

DB = ROOT / "data/krx_stock_data.db"
HORIZON, START, END = 42, "20100101", "20261204"
# name: predicted sign of the return relation (+1: high value buys), fixed before any result
FACTORS = {
    "frg_20": +1, "frg_60": +1, "ins_20": +1, "ind_20": -1, "frg_ins_20": +1,
    "frg_mcap_60": +1, "ind_share_20": -1, "short_vol_20": -1, "short_bal": -1, "short_bal_chg_20": -1,
    # value, added as a second batch of trials before its first run
    "bm": +1, "ep": +1, "cfp": +1, "dy": +1, "value_combo": +1,
}


def flow_factors(conn):
    """Daily factor values per stock, known at that day's close (short balance lagged 2 sessions)."""
    flows = pd.read_sql_query(
        """SELECT stock_code, date,
                  SUM(CASE WHEN key LIKE '%foreign' THEN buy_value - sell_value END) AS frg,
                  SUM(CASE WHEN key LIKE '%institution' THEN buy_value - sell_value END) AS ins,
                  SUM(CASE WHEN key LIKE '%individual' THEN buy_value - sell_value END) AS ind,
                  SUM(CASE WHEN key LIKE '%individual' THEN buy_value + sell_value END) AS ind_gross
           FROM investor_flows GROUP BY stock_code, date""", conn)
    px = pd.read_sql_query(
        """SELECT p.stock_code, p.date, p.value, p.market_cap, s.short_volume, s.total_volume, b.balance_value
           FROM daily_prices p LEFT JOIN short_volume s USING (stock_code, date)
           LEFT JOIN short_balance b USING (stock_code, date)""", conn)
    d = px.merge(flows, on=["stock_code", "date"], how="left").sort_values(["stock_code", "date"])
    g = d.groupby("stock_code", sort=False)
    roll = lambda col, n: g[col].rolling(n, min_periods=n // 2).sum().droplevel(0)  # noqa: E731
    value20, value60 = roll("value", 20), roll("value", 60)
    out = d[["stock_code", "date"]].copy()
    out["frg_20"] = roll("frg", 20) / value20
    out["frg_60"] = roll("frg", 60) / value60
    out["ins_20"] = roll("ins", 20) / value20
    out["ind_20"] = roll("ind", 20) / value20
    d["frg_ins"] = d.frg + d.ins
    out["frg_ins_20"] = g["frg_ins"].rolling(20, min_periods=10).sum().droplevel(0) / value20
    out["frg_mcap_60"] = roll("frg", 60) / d.market_cap.replace(0, np.nan)
    out["ind_share_20"] = roll("ind_gross", 20) / (2 * value20)
    out["short_vol_20"] = roll("short_volume", 20) / roll("total_volume", 20).replace(0, np.nan)
    # KRX publishes the balance at T+2: on day t only the balance of t-2 is known.
    bal = (d.balance_value / d.market_cap.replace(0, np.nan)).groupby(d.stock_code).shift(2)
    out["short_bal"] = bal
    out["short_bal_chg_20"] = bal - bal.groupby(d.stock_code).shift(20)
    return out


def value_factors(conn, panel):
    """Book/market, earnings and cash-flow yield from dated filings (deadline mode, as the model),
    trailing 12-month cash dividend yield from DART dividend decisions dated by their filing."""
    from ml.features.filings import filing_events
    fin = filing_events(conn, END, "deadline")[["stock_code", "available_date", "net_income", "operating_cf", "equity"]]
    fin = fin.assign(t=pd.to_datetime(fin.available_date)).sort_values("t")
    x = panel.assign(t=pd.to_datetime(panel.date)).sort_values("t")
    x = pd.merge_asof(x, fin.drop(columns="available_date"), on="t", by="stock_code",
                      tolerance=pd.Timedelta(days=400))
    cap = x.market_cap.replace(0, np.nan)
    x["bm"], x["ep"], x["cfp"] = x.equity / cap, x.net_income / cap, x.operating_cf / cap
    div = pd.read_sql_query(
        """SELECT stock_code, rcept_dt, record_date, dps_common FROM dart_dividends
           WHERE dps_common > 0 AND record_date IS NOT NULL""", conn)
    # a correction replaces the original and is usable only from its own filing date
    div = div.sort_values("rcept_dt").groupby(["stock_code", "record_date"]).last().reset_index()
    div = div.assign(avail=pd.to_datetime(div.rcept_dt), rec=pd.to_datetime(div.record_date, errors="coerce"))
    keys = x[["stock_code", "t"]].drop_duplicates()
    m = keys.merge(div, on="stock_code")
    m = m[(m.avail <= m.t) & (m.rec > m.t - pd.Timedelta(days=365))]
    ttm = m.groupby(["stock_code", "t"]).dps_common.sum().rename("dps_ttm").reset_index()
    x = x.merge(ttm, on=["stock_code", "t"], how="left")
    # ponytail: nominal DPS over today's raw price; a split inside the window distorts the yield
    x["dy"] = x.dps_ttm.fillna(0) / x.closing_price.replace(0, np.nan)
    ranks = x.groupby("date")[["bm", "ep", "dy"]].rank(pct=True)
    x["value_combo"] = ranks.mean(axis=1, skipna=False)
    return x.drop(columns=["t", "net_income", "operating_cf", "equity", "dps_ttm"])


# model features a new factor must add to, not repeat
CONTROLS = ["mom_126d", "volatility_63d", "turnover_21d", "amihud_21d", "high_52w_proximity", "rolling_beta_60d"]


def build_panel():
    from ml.features import FeatureEngineer
    dates = pd.read_csv(ROOT / "runs/prereg_deadline/results.csv", dtype={"date": str}).date.tolist()
    fe = FeatureEngineer(str(DB), "deadline")
    panel = fe.prepare_ml_data(start_date=START, end_date=END, target_horizon=HORIZON,
                               min_market_cap=200_000_000_000, use_cache=True)
    panel = panel[panel.date.isin(dates)][["stock_code", "date", "market_type", "closing_price", "market_cap", *CONTROLS]]
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    calendar = list(sessions(START, END))
    rets = []
    for date in dates:
        codes = panel.loc[panel.date.eq(date), "stock_code"].unique()
        window = calendar[calendar.index(date):calendar.index(date) + HORIZON + 2]
        r = execution_window(conn, codes, window, 1, HORIZON, "close", 0, 0)
        rets.append(pd.DataFrame({"stock_code": r.index, "date": date, "ret": r.executed_return.to_numpy()}))
    panel = panel.merge(pd.concat(rets), on=["stock_code", "date"]).dropna(subset=["ret"])
    panel = panel.merge(flow_factors(conn), on=["stock_code", "date"], how="left")
    return value_factors(conn, panel)


def incremental(panel, name, sign, controls=CONTROLS):
    """Fama-MacBeth slope of the return rank on the factor rank, controlling for log size and CONTROLS."""
    slopes = []
    for _, x in panel.dropna(subset=[name, *controls]).groupby("date"):
        if len(x) < 50:
            continue
        cols = [sign * x[name], np.log(x.market_cap), *[x[c] for c in controls]]
        X = np.column_stack([np.ones(len(x))] + [c.rank(pct=True) - 0.5 for c in cols])
        slopes.append(np.linalg.lstsq(X, x.ret.rank(pct=True) - 0.5, rcond=None)[0][1])
    s = pd.Series(slopes)
    return s.mean(), s.mean() / s.std(ddof=1) * np.sqrt(len(s))


def main():
    panel = build_panel()
    panel.to_parquet(ROOT / "data/alpha_panel.parquet")
    rows = []
    for name, sign in FACTORS.items():
        per = []
        for date, x in panel.dropna(subset=[name]).groupby("date"):
            if len(x) < 50:
                continue
            ic = sign * x[name].rank().corr(x.ret.rank())
            q = pd.qcut((sign * x[name]).rank(method="first"), 5, labels=False)
            per.append((date, ic, x.ret[q.eq(4)].mean() - x.ret.mean(), len(x)))
        p = pd.DataFrame(per, columns=["date", "ic", "top_active", "n"])
        t = lambda s: s.mean() / s.std(ddof=1) * np.sqrt(len(s))  # noqa: E731
        late = p[p.date >= "20160101"]
        rows.append([name, "+" if sign > 0 else "-", len(p), int(p.n.median()), p.ic.mean(), t(p.ic),
                     p.top_active.mean(), t(p.top_active), late.ic.mean(), t(late.ic),
                     late.top_active.mean(), t(late.top_active), *incremental(panel, name, sign)])
    res = pd.DataFrame(rows, columns=["factor", "sign", "dates", "stocks", "IC", "IC t", "top-Q active",
                                      "active t", "IC 2016+", "IC t 2016+", "active 2016+", "active t 2016+",
                                      "FM slope", "FM t"])
    corr = panel[list(FACTORS)].corr(method="spearman").round(2)
    report = ["# Alpha screen: flow and short factors", "",
              "Signs are predicted (+: buy high). IC and top-quintile active return (gross, per 42-session "
              "period, vs the equal-weighted eligible universe) on the prereg rebalance dates, sign applied. "
              "FM: Fama-MacBeth slope of return rank on factor rank with log size and model controls "
              f"({', '.join(CONTROLS)}).", "",
              res.round(4).to_markdown(index=False), "", "## Spearman correlation between factors", "",
              corr.to_markdown(), ""]
    (ROOT / "runs/alpha_screen.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
