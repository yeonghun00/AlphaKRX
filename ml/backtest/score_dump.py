"""Full-universe score rows for research use (avoid-list and regime tests)."""
import pandas as pd

COLUMNS = ["stock_code", "score", "score_rank", "market_cap", "sector", "market_type",
           "passive_return", "executed_return"]


def score_rows(day_df: pd.DataFrame, date: str) -> pd.DataFrame:
    """One row per eligible stock on a rebalance date, with the columns the quintile statistics use."""
    out = day_df[[c for c in COLUMNS if c in day_df.columns]].copy()
    out.insert(0, "date", date)
    return out.reset_index(drop=True)
