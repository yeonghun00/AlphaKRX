"""KRX session dates for labels, embargoes and execution windows."""
from functools import lru_cache

import exchange_calendars as xc
import pandas as pd


# Days KRX was closed that exchange_calendars 4.5.5 lists as sessions: one-off public holidays,
# election days, new substitute holidays (KRX returned no trading for both markets and the index).
# scripts/verify_db.py fails when this calendar and the KRX tape disagree, naming dates to add here.
KRX_CLOSED = frozenset({"20241001", "20250127", "20250603", "20260525", "20260603", "20260717"})


@lru_cache(maxsize=32)
def _sessions(first_year, last_year):
    calendar = xc.get_calendar("XKRX", start=f"{first_year}-01-01", end=f"{last_year}-12-31")
    dates = calendar.sessions.strftime("%Y%m%d")
    return dates[~dates.isin(KRX_CLOSED)]


def sessions(start, end):
    dates = _sessions(int(start[:4]), int(end[:4]))
    return dates[(dates >= start) & (dates <= end)]


def session_offset(dates, offset):
    return pd.Series(dates, index=dates).shift(-offset)


def purged_training(train, test_start, calendar, embargo, target):
    """Purge both boundaries before removing rows with unresolved training labels."""
    def before(frame, boundary):
        pos = calendar.searchsorted(boundary) - embargo
        if pos <= 0:
            return frame.iloc[:0].copy()
        valid = frame["date"].lt(calendar[pos])
        if "label_complete_date" in frame:
            maturity = "composite_complete_date" if target == "target_composite_residual_rank" else "label_complete_date"
            mature = valid & frame[maturity].notna() & frame[maturity].lt(boundary)
            missing = mature & frame[target].isna()
            if missing.any():
                sample = frame.loc[missing, ["stock_code", "date"]].head().to_dict("records")
                raise ValueError(f"Unresolved mature training labels (price, benchmark or settlement): {sample}")
            valid = mature
        valid &= frame[target].notna()
        return frame.loc[valid].copy()

    val_year = train["date"].max()[:4]
    validation = train["date"].str.startswith(val_year)
    if validation.all():
        return before(train, test_start), None
    sub_train = before(train.loc[~validation], train.loc[validation, "date"].min())
    val = before(train.loc[validation], test_start)
    return sub_train, val if len(val) else None
