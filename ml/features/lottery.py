"""Price-limit hits (added 2026-12-09 after research/lit_screen.py; trial 90)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .registry import FeatureGroup, register

LIMIT_CHANGE_DATE = "20150615"  # daily limit widened from 15% to 30%


@register
class LimitHitFeatures(FeatureGroup):
    """Closes at the daily upper limit over the last 60 sessions (a lottery-like stock marker)."""
    name = "limit_hits"
    columns = ["limit_hits_60"]
    phase = 1

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        limit = np.where(df["date"] < LIMIT_CHANGE_DATE, 15.0, 30.0)
        hit = ((df["change_rate"] >= limit - 0.6) & (df["change_rate"] <= limit + 0.6)).astype(float)
        hit = hit.where(df["change_rate"].notna())
        df["limit_hits_60"] = hit.groupby(df["stock_code"], sort=False).rolling(60, min_periods=30).sum().droplevel(0)
        return df
