"""Value and retail-flow features (added 2026-12-07 after research/alpha_screen.py; trials 51-65)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .registry import FeatureGroup, register


@register
class ValueFeatures(FeatureGroup):
    """Yields on market cap from dated filings (stale after 180 days) and the trailing dividend yield."""
    name = "value"
    columns = ["book_to_market", "earnings_yield", "cashflow_yield", "dividend_yield"]
    phase = 1

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        cap = df["market_cap"].where(df["market_cap"] > 0)
        df["book_to_market"] = (df["equity"] / cap).clip(-5, 20)
        df["earnings_yield"] = (df["net_income"] / cap).clip(-5, 5)
        df["cashflow_yield"] = (df["operating_cf"] / cap).clip(-5, 5)
        # ponytail: nominal DPS over today's raw price; a split inside the year distorts it
        df["dividend_yield"] = (df["dps_ttm"] / df["closing_price"].where(df["closing_price"] > 0)).clip(0, 1)
        return df


@register
class RetailFlowFeatures(FeatureGroup):
    """Individuals' share of trading and their net buying over 20 sessions, as a share of traded value."""
    name = "retail_flow"
    columns = ["retail_share_20d", "retail_net_20d"]
    phase = 1

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        g = df.groupby("stock_code", sort=False)
        value = g["value"].rolling(20, min_periods=10).sum().droplevel(0).replace(0, np.nan)
        gross = g["ind_gross"].rolling(20, min_periods=10).sum().droplevel(0)
        net = g["ind_net"].rolling(20, min_periods=10).sum().droplevel(0)
        df["retail_share_20d"] = (gross / (2 * value)).clip(0, 1)
        df["retail_net_20d"] = (net / value).clip(-1, 1)
        return df
