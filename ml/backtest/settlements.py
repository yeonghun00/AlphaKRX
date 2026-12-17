"""Optional documented cash delisting proceeds, expressed in adjusted-price units."""
import pandas as pd


def cash_settlements(conn, start, end):
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='cash_delistings'").fetchone():
        return pd.DataFrame()
    payouts = pd.read_sql_query(
        """SELECT s.stock_code, s.last_trade_date, s.payment_date,
                  s.net_cash_per_share * a.adj_closing_price / p.closing_price AS adj_cash
           FROM cash_delistings s
           LEFT JOIN daily_prices p ON p.stock_code=s.stock_code AND p.date=s.last_trade_date
           LEFT JOIN adj_daily_prices a ON a.stock_code=p.stock_code AND a.date=p.date
           WHERE s.payment_date BETWEEN ? AND ? ORDER BY s.payment_date""", conn, params=(start, end))
    if not payouts.empty and (payouts.adj_cash.isna().any() or payouts.adj_cash.lt(0).any()
                              or payouts.payment_date.lt(payouts.last_trade_date).any()):
        raise ValueError("Invalid delisting proceeds or missing last-trade price adjustment")
    return payouts
