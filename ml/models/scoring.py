"""Identical cross-sectional signal transformation for research and prediction."""
import numpy as np


def portfolio_scores(model, frame):
    from .dual_lgbm import DualMarketRanker
    from .lgbm import LGBMRanker

    if isinstance(model, (LGBMRanker, DualMarketRanker)):
        return model.predict(frame, swa=True)
    return model.predict(frame)


def rank_scores(frame, column, sector_neutral):
    scores = frame[column]
    if sector_neutral and "sector" in frame:
        groups = scores.groupby(frame.sector)
        scores = ((scores - groups.transform("mean")) / groups.transform("std").replace(0, np.nan)).fillna(0)
    if "market_type" in frame and frame.market_type.nunique() > 1:
        groups = scores.groupby(frame.market_type)
        scores = (groups.rank(method="average") - 0.5) / groups.transform("count")
    return scores


def smooth_scores(frame, column, previous, alpha):
    """alpha * today's score + (1 - alpha) * the stock's last smoothed score, where one exists."""
    scores = frame[column].astype(float)
    if not 0.0 < alpha < 1.0:
        return scores
    prior = frame["stock_code"].map(previous)
    known = prior.notna()
    scores[known] = alpha * scores[known] + (1.0 - alpha) * prior[known].astype(float)
    return scores


def build_picks(frame, rank_col, rank_pos_col, previous_holdings, hold_rank_limit, top_n, buy_rank):
    """Hysteresis: holdings ranked within hold_rank_limit stay; free slots go to new names ranked
    within buy_rank, then to the next best within hold_rank_limit."""
    import pandas as pd

    keep_pool = frame[
        frame["stock_code"].isin(previous_holdings) & (frame[rank_pos_col] <= hold_rank_limit)
    ].sort_values(rank_col, ascending=False)
    buy_candidates = frame[
        ~frame["stock_code"].isin(set(keep_pool["stock_code"])) & (frame[rank_pos_col] <= buy_rank)
    ].sort_values(rank_col, ascending=False)
    protected = keep_pool.head(top_n)
    new_entries = buy_candidates.head(max(top_n - len(keep_pool), 0))
    picks = pd.concat([protected, new_entries]).sort_values(rank_col, ascending=False).drop_duplicates("stock_code")
    if len(picks) < top_n:
        fill_pool = frame[
            ~frame["stock_code"].isin(set(picks["stock_code"])) & (frame[rank_pos_col] <= hold_rank_limit)
        ].sort_values(rank_col, ascending=False)
        picks = pd.concat([picks, fill_pool.head(top_n - len(picks))])
    return picks.sort_values(rank_col, ascending=False).drop_duplicates("stock_code").head(top_n).copy()
