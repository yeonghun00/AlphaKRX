"""DART filing-event flags (added 2026-12-09 after research/event_screen.py; trials 68-79)."""

from __future__ import annotations

import pandas as pd

from .registry import FeatureGroup, register

EVENT_DAYS = 180
# name: (sign predicted before the screen, SQL LIKE patterns on the original filing's name)
EVENTS = {
    "buyback": (+1, ["주요사항보고서(자기주식취득%결정)"]),
    "cancel": (+1, ["주식소각결정"]),
    "treasury_sale": (-1, ["주요사항보고서(자기주식처분결정)", "자기주식처분결정"]),
    "rights_issue": (-1, ["주요사항보고서(유상증자결정)", "유상증자결정"]),
    "convertible": (-1, ["주요사항보고서(전환사채권발행결정)", "주요사항보고서(신주인수권부사채권발행결정)"]),
    "contract": (+1, ["단일판매ㆍ공급계약체결", "단일판매ㆍ공급계약체결(자율공시)"]),
    "owner_change": (-1, ["최대주주변경"]),
}


def event_flags(conn, df: pd.DataFrame) -> pd.DataFrame:
    """Add event_<name> = 1 when such a filing was made on or before `date`, within EVENT_DAYS.

    Corrections carry a "[...]" prefix, so exact names pick up original filings only."""
    t = pd.to_datetime(df.date, format="%Y%m%d")
    left = pd.DataFrame({"stock_code": df.stock_code.astype(str).to_numpy(), "t": t.to_numpy(), "row": range(len(df))})
    left = left.sort_values("t")
    have = conn.execute("SELECT 1 FROM sqlite_master WHERE name='dart_filings'").fetchone()
    for name, (_, patterns) in EVENTS.items():
        values = [0.0] * len(df)
        if have:
            where = " OR ".join("report_nm LIKE ?" for _ in patterns)
            ev = pd.read_sql_query(f"SELECT stock_code, rcept_dt FROM dart_filings WHERE {where}",
                                   conn, params=patterns)
            ev = pd.DataFrame({"stock_code": ev.stock_code.astype(str),
                               "t": pd.to_datetime(ev.rcept_dt, format="%Y%m%d"), "flag": 1.0}).sort_values("t")
            ev["t"] = ev.t.astype(left.t.dtype)
            ev["stock_code"] = ev.stock_code.astype(left.stock_code.dtype)
            m = pd.merge_asof(left, ev, on="t", by="stock_code", tolerance=pd.Timedelta(days=EVENT_DAYS))
            values = m.sort_values("row").flag.fillna(0.0).to_numpy()
        df[f"event_{name}"] = values
    return df


@register
class FilingEventFeatures(FeatureGroup):
    """Flags merged from dart_filings by the pipeline (event_flags)."""
    name = "filing_events"
    columns = [f"event_{name}" for name in EVENTS]
    phase = 1

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        return df
