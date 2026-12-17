"""Price each signal on specified exchange sessions independently of later eligibility."""
import numpy as np
import pandas as pd

from .settlements import cash_settlements


def execution_window(conn, codes, dates, lag, horizon, basis, twap, stop):
    """Return execution prices on a full tape; row selection is already fixed at signal time."""
    codes = pd.Index(codes, name="stock_code")
    history = pd.read_sql_query(
        """SELECT p.date, p.stock_code, p.value, p.opening_price, p.closing_price,
                  a.adj_closing_price, a.adj_opening_price
           FROM daily_prices p LEFT JOIN adj_daily_prices a USING (stock_code, date)
           WHERE p.date BETWEEN ? AND ?""", conn, params=(dates[0], dates[-1]),
    )
    history = history[history.stock_code.isin(codes)]
    def panel(column):
        return history.pivot(index="date", columns="stock_code", values=column).reindex(
            index=dates, columns=codes
        )

    basis = "close" if twap else basis
    field = "closing_price" if basis == "close" else "opening_price"
    value = panel("value")
    raw = panel(field)
    adjusted = panel("adj_" + field)
    tradable = value.gt(0) & raw.gt(0)
    fills = adjusted.where(tradable & adjusted.gt(0))
    if twap:
        entries, exits = dates[1:1 + twap], dates[horizon - twap + 1:horizon + 1]
    else:
        entries, exits = dates[lag:lag + 1], dates[lag + horizon:lag + horizon + 1]
    buy = 1 / (1 / fills.loc[entries]).mean(skipna=False)
    sell = fills.loc[exits].mean(skipna=False)
    raw_buy = raw.loc[entries].mean(skipna=False)
    sell_dates = pd.Series(exits[-1], index=codes)
    settled = pd.Series(False, index=codes)
    gone = pd.Series(False, index=codes)
    for payout in cash_settlements(conn, dates[0], exits[-1]).itertuples():
        code = payout.stock_code
        if code not in codes:
            continue
        if payout.last_trade_date < entries[0] and raw.loc[entries, code].isna().all():
            gone.loc[code] = True  # documented last trade came before the order could be placed
            continue
        if payout.last_trade_date < entries[-1] or payout.payment_date > exits[0]:
            continue
        sell.loc[code] = payout.adj_cash
        sell_dates.loc[code] = payout.payment_date
        settled.loc[code] = True
    delayed = pd.Series(False, index=codes)
    if not twap:
        # A confirmed halt (value=0) at the scheduled exit sells at the first tradable session after it.
        # A missing observation stays unresolved.
        # ponytail: the delayed sale's cash counts as available at the scheduled exit; slight timing
        # optimism for long halts. Carry the position across periods if halts turn out frequent.
        halted = value.loc[exits[-1]].eq(0) & sell.isna() & ~settled
        for code in halted[halted].index:
            later = conn.execute(
                f"""SELECT p.date, a.adj_{field} FROM daily_prices p
                    JOIN adj_daily_prices a USING (stock_code, date)
                    WHERE p.stock_code=? AND p.date>? AND p.value>0 AND p.{field}>0 AND a.adj_{field}>0
                    ORDER BY p.date LIMIT 1""", (code, exits[-1])).fetchone()
            if later:
                sell_dates.loc[code], sell.loc[code] = later
                delayed.loc[code] = True
    passive_sell = sell.copy()
    stopped = pd.Series(False, index=codes)
    if stop:
        closes = panel("adj_closing_price").where(value.gt(0))
        # A close signal is executable at the following tradable session's selected basis.
        pending = pd.Series(False, index=codes)
        for i in range(lag, lag + horizon + 1):
            date = dates[i]
            trigger_fill = pending & fills.loc[date].notna() & ~stopped
            sell.loc[trigger_fill] = fills.loc[date, trigger_fill]
            sell_dates.loc[trigger_fill] = date
            stopped |= trigger_fill
            pending |= closes.loc[date].le(buy * (1 - stop))

    # A known suspended entry receives cash. Missing observations are unresolved.
    unfilled = value.loc[entries].eq(0).all() | (raw.loc[entries].eq(0) & value.loc[entries].notna()).all() | gone
    plain = passive_sell / buy - 1
    result = pd.DataFrame({
        "buy_date": entries[0], "sell_date": sell_dates,
        "period_start": entries[0], "period_end": exits[-1],
        "buy_price": buy, "sell_price": sell, "raw_buy": raw_buy,
        "unfilled": unfilled, "settled": settled & ~stopped, "_sl_triggered": stopped,
        "_delayed_exit": delayed & ~stopped,
        "passive_return": plain.mask(unfilled, 0),
        "executed_return": (sell / buy - 1).mask(unfilled, 0),
    }, index=codes)
    if twap:
        for i, date in enumerate(entries):
            result[f"slice_raw_{i}"] = raw.loc[date]
            result[f"slice_adj_{i}"] = fills.loc[date]
    return result


def account_period(picks, prior, nav, cash_weight, weighting, buy_fee, sell_fee, discrete, liquidate):
    """Rebalance from drifted pre-trade values, paying fees from available capital."""
    p = picks.set_index("stock_code")
    if nav == 0:
        zeros = pd.Series(0., index=p.index)
        return dict(shares=zeros, invested=zeros, returns=zeros, tranche_costs=None, gross=0.,
                    net=0., cost=0., turnover=0., cash=0., holdings={}, nav=0.)
    w = pd.Series(1.0, index=p.index)
    if weighting in ("signal", "signal_vol"):
        w = p.score_rank.clip(lower=0)
        if weighting == "signal_vol":
            vol = p.volatility_21d.replace(0, np.nan)
            w = w / vol.fillna(vol.median()).clip(lower=1e-6)
        w = w.fillna(0)
        if not w.sum():
            w[:] = 1.0
    w = (1 - cash_weight) * w / w.sum()
    w = w.mask(p.unfilled, 0)
    old = pd.Series(prior, dtype=float)
    prices = p.raw_buy.where(w.gt(0), 1)
    tranche_raw = p.filter(regex=r"^slice_raw_").to_numpy(dtype=float)
    tranche_adj = p.filter(regex=r"^slice_adj_").to_numpy(dtype=float)
    missing_entry = prices.isna() | prices.le(0)
    if tranche_raw.shape[1]:
        missing_entry |= w.gt(0) & ~(np.isfinite(tranche_raw) & (tranche_raw > 0)).all(axis=1)
    if missing_entry.any():
        raise ValueError(f"Unresolved entry prices on {p.period_start.iloc[0]}: {list(p.index[missing_entry])[:10]}")

    def allocation(budget):
        if tranche_raw.shape[1]:
            # Each slice has its own cash budget. Earlier orders never see later prices.
            slice_shares = np.divide((w.to_numpy() * budget / tranche_raw.shape[1])[:, None],
                                     tranche_raw, out=np.zeros_like(tranche_raw), where=tranche_raw>0)
            if discrete:
                slice_shares = np.floor(slice_shares)
            shares = pd.Series(slice_shares.sum(axis=1), index=p.index)
            costs = slice_shares * np.nan_to_num(tranche_raw)
            values = pd.Series(costs.sum(axis=1), index=p.index)
        else:
            shares = w * budget / prices
            if discrete:
                shares = np.floor(shares)
            values = shares * prices
            costs = None
        trades = values.subtract(old, fill_value=0)
        bought = trades.clip(lower=0).sum()
        sold = -trades.clip(upper=0).sum()
        return shares, values, bought, sold, costs

    # Reserve fees before integer rounding, preserving cash and avoiding leverage.
    budget = nav
    if tranche_raw.shape[1]:
        # TWAP periods begin in cash. Reserve the maximum commission up front.
        budget = nav / (1 + buy_fee)
    for _ in range(20):
        shares, values, bought, sold, costs = allocation(budget)
        fees = bought * buy_fee + sold * sell_fee
        if values.sum() + fees <= nav + nav * 1e-12:
            break
        budget = nav - fees
    else:
        # A complete liquidation is feasible for nonnegative fees below 100%.
        low, high = 0., nav
        for _ in range(48):
            middle = (low + high) / 2
            _, proposed, buys, sells, _ = allocation(middle)
            if proposed.sum() + buys * buy_fee + sells * sell_fee <= nav:
                low = middle
            else:
                high = middle
        shares, values, bought, sold, costs = allocation(low)
        fees = bought * buy_fee + sold * sell_fee
    missing = p.executed_return.isna() & values.gt(0)
    if missing.any():
        raise ValueError(f"Unresolved execution or terminal proceeds for {list(p.index[missing])[:10]} on {p.period_start.iloc[0]}")
    returns = p.executed_return.mask(values.eq(0), 0.0)
    if costs is not None:
        units = np.divide(costs, tranche_adj, out=np.zeros_like(costs), where=tranche_adj>0).sum(axis=1)
        pnl = pd.Series(units * p.sell_price.fillna(0).to_numpy(), index=p.index) - values
        returns = pnl.div(values.where(values.gt(0))).fillna(0)
    end_values = values * (1 + returns)
    settled = p["settled"]
    forced = p._sl_triggered | settled | p.get("_delayed_exit", False) | liquidate
    exit_value = end_values[forced & ~settled].sum()
    exit_fee = exit_value * sell_fee
    total_fees = fees + exit_fee
    pnl = (values * returns).sum()
    end_nav = nav + pnl - total_fees
    if end_nav < -nav * 1e-12:
        raise ValueError("Portfolio valuation would imply negative capital")
    end_nav = max(0., end_nav)
    holdings = end_values[(~forced) & end_values.gt(0)].to_dict()
    return dict(shares=shares, invested=values, returns=returns, tranche_costs=costs, gross=pnl/nav, net=end_nav/nav-1,
                cost=total_fees/nav, turnover=max(bought, sold + exit_value)/nav,
                cash=1-(values.sum()+fees)/nav, holdings=holdings, nav=end_nav)
