#!/usr/bin/env python3
"""Third screen batch: DART filing events and overnight/intraday returns (11 trials).

Reuses the panel of research/alpha_screen.py (same dates, universe, execution). Signs and the pass
mark were fixed before the first run: FM t >= 3 in the predicted direction, controlling for the
alpha_screen controls plus dividend yield and retail share, and a positive FM slope from 2016.

    python3 research/event_screen.py            # writes runs/event_screen.md
"""
import sqlite3

import numpy as np
import pandas as pd

from alpha_screen import CONTROLS, DB, ROOT, incremental
from ml.features.events import EVENTS, event_flags

EARNINGS_DAYS = 90
PRICE = {"earnings_reaction": +1, "overnight_60": -1, "intraday_60": +1, "max_ret_21": -1}
SIGNS = {**{k: v[0] for k, v in EVENTS.items()}, **PRICE}


def recent(panel, events, days):
    """Latest event per panel row filed on or before the signal date and within `days` of it."""
    left = panel[["stock_code", "date"]].assign(t=pd.to_datetime(panel.date)).sort_values("t")
    right = events.assign(t=pd.to_datetime(events.known)).sort_values("t")
    m = pd.merge_asof(left, right, on="t", by="stock_code", tolerance=pd.Timedelta(days=days))
    return panel[["stock_code", "date"]].merge(m.drop(columns="t"), on=["stock_code", "date"], how="left")


def add_factors(conn, panel):
    panel = event_flags(conn, panel).rename(columns={f"event_{n}": n for n in EVENTS})

    px = pd.read_sql_query("SELECT stock_code, date, adj_opening_price AS o, adj_closing_price AS c "
                           "FROM adj_daily_prices ORDER BY stock_code, date", conn)
    prev = px.groupby("stock_code").c.shift()
    opened = px.o.where(px.o > 0)  # no open price: halted
    px["ret"] = (px.c / prev - 1).clip(-0.3, 0.3)
    px["night"] = (opened / prev - 1).clip(-0.3, 0.3)
    px["day"] = (px.c / opened - 1).clip(-0.3, 0.3)
    g = px.groupby("stock_code", sort=False)
    px["overnight_60"] = g.night.rolling(60, min_periods=30).sum().droplevel(0)
    px["intraday_60"] = g.day.rolling(60, min_periods=30).sum().droplevel(0)
    px["max_ret_21"] = g.ret.rolling(21, min_periods=10).max().droplevel(0)
    cols = ["overnight_60", "intraday_60", "max_ret_21"]
    out = panel.merge(px[["stock_code", "date", *cols]], on=["stock_code", "date"], how="left")

    # abnormal return over the filing session and the next one, known at the second close
    abn = px.ret - px.groupby("date").ret.transform("mean")
    px["car"] = abn + abn.groupby(px.stock_code).shift(-1)
    px["known"] = px.groupby("stock_code").date.shift(-1)
    ev = pd.read_sql_query("SELECT stock_code, rcept_dt FROM dart_filings WHERE report_nm LIKE '%(잠정)실적%' "
                           "AND report_nm NOT LIKE '[%' AND report_nm NOT LIKE '%자회사%'", conn)
    ev = pd.merge_asof(
        ev.assign(t=pd.to_datetime(ev.rcept_dt)).sort_values("t"),
        px[["stock_code", "date", "car", "known"]].assign(t=pd.to_datetime(px.date)).sort_values("t"),
        on="t", by="stock_code", direction="forward", tolerance=pd.Timedelta(days=7))
    ev = ev.dropna(subset=["car", "known"])[["stock_code", "known", "car"]]
    out["earnings_reaction"] = recent(out, ev, EARNINGS_DAYS).car.to_numpy()
    return out


def main():
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    panel = pd.read_parquet(ROOT / "data/alpha_panel.parquet")
    panel = add_factors(conn, panel)
    controls = [*CONTROLS, "dy", "ind_share_20"]
    t = lambda s: s.mean() / s.std(ddof=1) * np.sqrt(len(s))  # noqa: E731
    rows = []
    for name, sign in SIGNS.items():
        usable, per = panel, []
        if name in EVENTS:  # a date with almost no event carries no information
            usable = panel[panel.groupby("date")[name].transform("sum") >= 5]
        for date, x in usable.dropna(subset=[name]).groupby("date"):
            if len(x) < 50:
                continue
            if name in EVENTS:
                picked = x[name].eq(1)
            else:
                picked = (sign * x[name]).rank(pct=True) > 0.8
            active = x.ret[picked].mean() - x.ret.mean()
            # events: the flagged stocks, signed; ranks: the side we would buy
            per.append((date, sign * active if name in EVENTS else active, picked.mean()))
        p = pd.DataFrame(per, columns=["date", "active", "share"])
        late = usable[usable.date >= "20160101"]
        rows.append([name, "+" if sign > 0 else "-", len(p), p.share.mean(), p.active.mean(), t(p.active),
                     *incremental(usable, name, sign, controls), *incremental(late, name, sign, controls)])
    res = pd.DataFrame(rows, columns=["factor", "sign", "dates", "share picked", "active", "active t",
                                      "FM slope", "FM t", "FM slope 2016+", "FM t 2016+"])
    res["pass"] = (res["FM t"] >= 3) & (res["FM slope 2016+"] > 0)
    report = ["# Alpha screen: filing events and overnight/intraday returns", "",
              "Signs predicted before the run. `active` is per 42-session period against the eligible universe, "
              "gross, positive when the predicted direction holds. FM controls: log size, "
              f"{', '.join(controls)}.", "", res.round(4).to_markdown(index=False), ""]
    (ROOT / "runs/event_screen.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
