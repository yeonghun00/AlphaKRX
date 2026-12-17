#!/usr/bin/env python3
"""Fourth screen batch (8 trials): literature-based factors on the alpha_screen panel.

Same dates, universe, execution and test as research/event_screen.py. Signs and pass mark are in
docs/PREREGISTRATION.md, logged before the first run.

    python3 research/lit_screen.py              # writes runs/lit_screen.md
"""
import sqlite3

import numpy as np
import pandas as pd

from alpha_screen import CONTROLS, DB, ROOT, incremental

SIGNS = {"hv_inst_60": +1, "hv_frg_60": +1, "limit_hits_60": -1, "ivol_60": -1, "skew_60": -1,
         "net_issue_252": -1, "asset_growth": -1, "season_1_5": +1}
HORIZON, LIMIT_CHANGE = 42, "20150615"


def price_factors(conn, dates):
    px = pd.read_sql_query(
        """SELECT p.stock_code, p.date, p.value, p.market_cap, p.change_rate, a.adj_closing_price AS adj
           FROM daily_prices p JOIN adj_daily_prices a USING (stock_code, date)
           ORDER BY p.stock_code, p.date""", conn)
    fl = pd.read_sql_query(
        """SELECT stock_code, date,
                  SUM(CASE WHEN key LIKE '%institution' THEN buy_value - sell_value END) AS ins,
                  SUM(CASE WHEN key LIKE '%foreign' THEN buy_value - sell_value END) AS frg
           FROM investor_flows GROUP BY stock_code, date""", conn)
    px = px.merge(fl, on=["stock_code", "date"], how="left")
    g = px.groupby("stock_code", sort=False)
    roll = lambda s, n, f="sum", m=None: getattr(s.groupby(px.stock_code, sort=False).rolling(n, min_periods=m or n // 2), f)().droplevel(0)  # noqa: E731

    px["r"] = (g.adj.pct_change(fill_method=None)).clip(-0.31, 0.31)
    px["m"] = px.groupby("date").r.transform("mean")
    # high-volume days: traded value at least twice the previous 20-session mean
    hv = (px.value >= 2 * g.value.transform(lambda s: s.shift().rolling(20, min_periods=10).mean())).astype(float)
    for col, name in (("ins", "hv_inst_60"), ("frg", "hv_frg_60")):
        px["_n"], px["_d"] = px[col] * hv, px.value * hv
        px[name] = roll(px._n, 60, m=20) / roll(px._d, 60, m=20).replace(0, np.nan)
    limit = np.where(px.date < LIMIT_CHANGE, 15.0, 30.0)
    hit = ((px.change_rate >= limit - 0.6) & (px.change_rate <= limit + 0.6)).astype(float)
    px["limit_hits_60"] = roll(hit, 60, m=30)
    # residual volatility from rolling moments of the stock and the market
    px["rm"], px["rr"], px["mm"] = px.r * px.m, px.r ** 2, px.m ** 2
    e = {c: roll(px[c], 60, "mean", 30) for c in ("r", "m", "rm", "rr", "mm")}
    cov, varm = e["rm"] - e["r"] * e["m"], (e["mm"] - e["m"] ** 2).replace(0, np.nan)
    px["ivol_60"] = np.sqrt((e["rr"] - e["r"] ** 2 - cov ** 2 / varm).clip(lower=0))
    px["skew_60"] = roll(px.r, 60, "skew", 30)
    shares = px.market_cap.where(px.market_cap > 0) / px.adj.where(px.adj > 0)
    px["net_issue_252"] = np.log(shares / shares.groupby(px.stock_code, sort=False).shift(252)).clip(-1, 1)

    # seasonality: same forward window in each of the previous 1-5 years
    wide = px.pivot(index="date", columns="stock_code", values="adj").sort_index()
    pos = {d: i for i, d in enumerate(wide.index)}
    arr, rows = wide.to_numpy(), []
    for d in dates:
        i, past = pos[d], []
        for k in range(1, 6):
            a = i - 252 * k
            if a >= 0:
                past.append(arr[a + HORIZON] / arr[a] - 1)
        if len(past) >= 2:
            season = np.nanmean(np.vstack(past), axis=0)
            rows.append(pd.DataFrame({"stock_code": wide.columns, "date": d, "season_1_5": season}))
    keep = ["stock_code", "date", "hv_inst_60", "hv_frg_60", "limit_hits_60", "ivol_60", "skew_60", "net_issue_252"]
    return px[px.date.isin(dates)][keep].merge(pd.concat(rows), on=["stock_code", "date"], how="left")


def asset_growth(conn, panel):
    from ml.features.filings import filing_events
    ev = filing_events(conn, "20261204", "deadline")[["stock_code", "available_date", "fiscal_date", "assets"]].dropna()
    now = ev.assign(t=pd.to_datetime(ev.available_date)).sort_values("t")
    prev = ev[["stock_code", "fiscal_date", "assets"]].drop_duplicates(["stock_code", "fiscal_date"], keep="last")
    prev = prev.assign(fiscal_date=(pd.to_datetime(prev.fiscal_date) + pd.DateOffset(years=1)).dt.strftime("%Y-%m-%d"),
                       assets_prev=prev.assets).drop(columns="assets")
    now = now.assign(fiscal_date=pd.to_datetime(now.fiscal_date).dt.strftime("%Y-%m-%d")).merge(
        prev, on=["stock_code", "fiscal_date"], how="left")
    now["asset_growth"] = (now.assets / now.assets_prev.where(now.assets_prev > 0) - 1).clip(-1, 5)
    x = panel[["stock_code", "date"]].assign(t=pd.to_datetime(panel.date)).sort_values("t")
    m = pd.merge_asof(x, now[["stock_code", "t", "asset_growth"]].dropna(), on="t", by="stock_code",
                      tolerance=pd.Timedelta(days=400))
    return panel.merge(m[["stock_code", "date", "asset_growth"]], on=["stock_code", "date"], how="left")


def main():
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    panel = pd.read_parquet(ROOT / "data/alpha_panel.parquet")
    panel = panel.merge(price_factors(conn, sorted(panel.date.unique())), on=["stock_code", "date"], how="left")
    panel = asset_growth(conn, panel)
    controls = [*CONTROLS, "dy", "ind_share_20"]
    t = lambda s: s.mean() / s.std(ddof=1) * np.sqrt(len(s))  # noqa: E731
    rows = []
    for name, sign in SIGNS.items():
        usable, per = panel.dropna(subset=[name]), []
        for date, x in usable.groupby("date"):
            if len(x) < 50:
                continue
            ic = sign * x[name].rank().corr(x.ret.rank())
            top = (sign * x[name]).rank(pct=True) > 0.8
            per.append((date, ic, x.ret[top].mean() - x.ret.mean(), top.mean()))
        p = pd.DataFrame(per, columns=["date", "ic", "active", "share"])
        late = usable[usable.date >= "20160101"]
        rows.append([name, "+" if sign > 0 else "-", len(p), int(usable.groupby("date").size().median()),
                     p.ic.mean(), t(p.ic), p.active.mean(), t(p.active),
                     *incremental(usable, name, sign, controls), *incremental(late, name, sign, controls)])
    res = pd.DataFrame(rows, columns=["factor", "sign", "dates", "stocks", "IC", "IC t", "top-Q active", "active t",
                                      "FM slope", "FM t", "FM slope 2016+", "FM t 2016+"])
    res["pass"] = (res["FM t"] >= 3) & (res["FM slope 2016+"] > 0)
    report = ["# Alpha screen: literature factors (batch 4)", "",
              "Signs predicted before the run (docs/PREREGISTRATION.md). `top-Q active` is the best fifth by the "
              "signed factor, gross, per 42-session period against the eligible universe. FM controls: log size, "
              f"{', '.join(controls)}.", "", res.round(4).to_markdown(index=False), ""]
    (ROOT / "runs/lit_screen.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
