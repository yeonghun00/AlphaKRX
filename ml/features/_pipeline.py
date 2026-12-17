"""Feature engineering pipeline — data loading, merging, and orchestration.

This module contains all the database-level logic (loading prices, financials,
index membership, etc.) and orchestrates feature groups via the registry.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from ml.backtest.settlements import cash_settlements
from ml.backtest.sessions import session_offset, sessions

from .filings import filing_events
from .events import event_flags
from .registry import get_all_feature_columns, get_all_groups, resolve_order


def _code_fingerprint() -> str:
    """Hash of the code that shapes cached features, so editing it invalidates the cache."""
    here = Path(__file__).resolve().parent
    files = sorted(here.glob("*.py")) + [here.parent / "backtest" / "settlements.py",
                                         here.parent / "backtest" / "sessions.py",
                                         here.parents[1] / "etl" / "financial_etl.py"]
    return hashlib.md5(b"".join(f.read_bytes() for f in files)).hexdigest()[:10]


class _FeatureColumnsDescriptor:
    """Descriptor that works on both class and instance access."""

    def __get__(self, obj, objtype=None):
        return get_all_feature_columns()


class FeatureEngineer:
    """Build a unified feature set for model training.

    All data loading and merging happens here. Feature computation is delegated
    to registered FeatureGroup classes.
    """

    CACHE_VERSION = "session_labels_snapshot_fundamentals_v1"
    FEATURE_COLUMNS = _FeatureColumnsDescriptor()

    def __init__(self, db_path: str = "data/krx_stock_data.db", filing_availability: str = "strict"):
        self.db_path = os.fspath(db_path)
        self.filing_availability = filing_availability
        self.logger = logging.getLogger(__name__)
        self._conn: Optional[sqlite3.Connection] = None

    # ------------------------------------------------------------------
    # Database helpers
    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA cache_size=-256000")
        try:
            conn.execute("PRAGMA mmap_size=2147483648")
        except Exception:
            pass
        self._conn = conn
        return conn

    def close(self) -> None:
        """Close the cached database connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __del__(self) -> None:
        self.close()

    @staticmethod
    def _to_iso(date_yyyymmdd: str) -> str:
        if len(date_yyyymmdd) == 8 and "-" not in date_yyyymmdd:
            return f"{date_yyyymmdd[:4]}-{date_yyyymmdd[4:6]}-{date_yyyymmdd[6:]}"
        return date_yyyymmdd

    def _ensure_indexes(self) -> None:
        with self._connect() as conn:
            conn.execute("CREATE INDEX IF NOT EXISTS idx_dp_stock_date ON daily_prices(stock_code, date)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_dp_date_mcap ON daily_prices(date, market_cap)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ds_code_date ON delisted_stocks(stock_code, delisting_date)")
            conn.commit()

    def _cache_path(self, cache_key: str) -> str:
        os.makedirs(".cache", exist_ok=True)
        digest = hashlib.md5(cache_key.encode()).hexdigest()[:12]
        return f".cache/features_unified_{digest}.parquet"

    def _normalize_delist_date(self, s: pd.Series) -> pd.Series:
        text = s.astype(str).str.strip()
        text = text.str.replace("-", "", regex=False)
        return text.where(text.str.len() == 8, None)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _load_prices(
        self,
        start_date: str,
        end_date: str,
        markets: List[str],
    ) -> pd.DataFrame:
        """Load the full tape. Signal-date eligibility is applied after label construction."""
        placeholders = ",".join(["?" for _ in markets])
        with self._connect() as conn:
            prices = pd.read_sql_query(
                f"""SELECT p.stock_code, p.date, p.market_type, p.closing_price,
                           p.opening_price, p.high_price, p.low_price, p.volume,
                           p.value, p.market_cap, p.change_rate, a.adj_closing_price, a.adj_opening_price
                    FROM daily_prices p LEFT JOIN adj_daily_prices a USING (stock_code, date)
                    WHERE p.date BETWEEN ? AND ? AND p.market_type IN ({placeholders})
                    ORDER BY p.stock_code, p.date""",
                conn, params=[start_date, end_date, *markets],
            )
            # Individual investors' daily trading, published after the close (KRX portal).
            flows = pd.read_sql_query(
                """SELECT stock_code, date, SUM(buy_value - sell_value) AS ind_net,
                          SUM(buy_value + sell_value) AS ind_gross
                   FROM investor_flows WHERE key LIKE '%individual' AND date BETWEEN ? AND ?
                   GROUP BY stock_code, date""",
                conn, params=[start_date, end_date],
            ) if conn.execute("SELECT 1 FROM sqlite_master WHERE name='investor_flows'").fetchone() else None
            if flows is not None:
                prices = prices.merge(flows, on=["stock_code", "date"], how="left")
            else:
                prices["ind_net"] = prices["ind_gross"] = np.nan
            stocks = pd.read_sql_query(
                """
                SELECT stock_code,
                       current_name AS name
                FROM stocks
                """,
                conn,
            )
        return prices.merge(stocks, on="stock_code", how="left")

    def _exclude_delisted(self, df: pd.DataFrame) -> pd.DataFrame:
        with self._connect() as conn:
            delisted = pd.read_sql_query(
                "SELECT stock_code, delisting_date FROM delisted_stocks WHERE delisting_date IS NOT NULL",
                conn,
            )
            resumed = pd.read_sql_query(
                """SELECT d.stock_code, MIN(p.date) AS resumed FROM delisted_stocks d
                   JOIN daily_prices p ON p.stock_code = d.stock_code
                    AND p.date >= REPLACE(d.delisting_date, '-', '') AND p.value > 0
                   GROUP BY d.stock_code""",
                conn,
            )
        if delisted.empty:
            return df
        delisted["delisting_date"] = self._normalize_delist_date(delisted["delisting_date"])
        delisted = delisted.dropna(subset=["delisting_date"]).drop_duplicates("stock_code", keep="last")
        # Trading that continues within a week of the delisting date is a market transfer
        # (KOSDAQ -> KOSPI under the same code), not an exit. Checked on the full tape, not the chunk.
        gap = (pd.to_datetime(resumed.set_index("stock_code").resumed, format="%Y%m%d")
               - pd.to_datetime(delisted.set_index("stock_code").delisting_date, format="%Y%m%d")).dt.days
        delisted = delisted[~delisted.stock_code.isin(gap[gap <= 7].index)]
        merged = df.merge(delisted, on="stock_code", how="left")
        keep = merged["delisting_date"].isna() | (merged["date"] < merged["delisting_date"])
        return merged.loc[keep].drop(columns=["delisting_date"])

    # _load_index_membership / _merge_index_membership REMOVED (2026-04-07)
    # index_constituents DB stores a static current-snapshot back-filled to all
    # historical dates — confirmed lookahead bias (permutation test: Sharpe 1.34→0.98).
    # All derived features (constituent_index_count, sector_breadth_21d,
    # sector_constituent_share) removed from FEATURE_COLUMNS.
    # To restore: rebuild ETL with real historical rebalancing events (Bloomberg /
    # Refinitiv / KRX corporate-action history), not a KRX OTP scrape snapshot.

    def _merge_sector_pit(self, data: pd.DataFrame, sector_pit: pd.DataFrame) -> pd.DataFrame:
        """PIT-join industry_name from financial_periods onto the price data.

        For each (stock_code, date) row in *data*, picks the most recent
        industry_name whose available_date <= date.  Sets data["sector"].
        """
        if sector_pit.empty:
            data["sector"] = "UNMAPPED_SECTOR"
            return data
        data["_date_dt"] = pd.to_datetime(data["date"], format="%Y%m%d", errors="coerce")
        right = sector_pit.copy()
        right["_avail_dt"] = pd.to_datetime(right["available_date"], format="%Y%m%d", errors="coerce")
        right = right.dropna(subset=["_avail_dt"]).sort_values(["_avail_dt", "stock_code"])
        merged = pd.merge_asof(
            data.sort_values(["_date_dt", "stock_code"]),
            right[["stock_code", "_avail_dt", "sector"]],
            left_on="_date_dt",
            right_on="_avail_dt",
            by="stock_code",
            direction="backward",
        )
        merged["sector"] = merged["sector"].fillna("UNMAPPED_SECTOR")
        merged = merged.drop(columns=["_date_dt", "_avail_dt"], errors="ignore")
        return merged.sort_values(["stock_code", "date"])

    def _load_market_regime(self, start_date: str, end_date: str, target_horizon: int) -> pd.DataFrame:
        with self._connect() as conn:
            idx = pd.read_sql_query(
                """
                SELECT date, closing_index
                FROM index_daily_prices
                WHERE index_code = 'KOSPI_코스피_200'
                  AND date >= ? AND date <= ?
                ORDER BY date
                """,
                conn,
                params=[start_date, end_date],
            )
        if idx.empty:
            print(
                "[Pipeline] WARNING: KOSPI_코스피_200 has NO data in index_daily_prices for "
                f"{start_date}–{end_date}. All market-regime features will be 0/NaN. "
                "Run: algostock index backfill -s <start> -e <end> -t kospi_index --force",
                flush=True,
            )
            fwd_cols = [f"market_forward_return_{h}d" for h in sorted({21, 42, 63, target_horizon})]
            return pd.DataFrame(columns=["date", "market_regime_120d", "market_regime_20d", "market_ret_1d"] + fwd_cols)
        # Warn if coverage is sparse (< 60% of expected trading days ≈ 252/year).
        n_days = (pd.to_datetime(end_date) - pd.to_datetime(start_date)).days
        expected_trading_days = max(1, int(n_days * 5 / 7 * 0.98))  # rough weekday estimate
        coverage = len(idx) / expected_trading_days
        if coverage < 0.6:
            print(
                f"[Pipeline] WARNING: KOSPI_코스피_200 coverage is only {coverage:.1%} "
                f"({len(idx)} rows vs ~{expected_trading_days} expected) for {start_date}–{end_date}. "
                "Market-regime features will be unreliable. "
                "Run: algostock index backfill -s <start> -e <end> -t kospi_index --force",
                flush=True,
            )
        idx = idx.set_index("date").reindex(sessions(start_date, end_date)).rename_axis("date").reset_index()
        idx["market_regime_120d"] = idx["closing_index"] / idx["closing_index"].rolling(120, min_periods=60).mean() - 1
        idx["market_regime_20d"] = idx["closing_index"] / idx["closing_index"].rolling(20, min_periods=10).mean() - 1
        idx["market_ret_1d"] = idx["closing_index"].pct_change(fill_method=None)
        all_horizons = sorted({21, 42, 63, target_horizon})
        for h in all_horizons:
            idx[f"market_forward_return_{h}d"] = idx["closing_index"].shift(-h) / idx["closing_index"] - 1
        fwd_cols = [f"market_forward_return_{h}d" for h in all_horizons]
        return idx[["date", "market_regime_120d", "market_regime_20d", "market_ret_1d"] + fwd_cols]

    def _load_macro_indices(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Load deriv_index_daily data and compute 13 macro features (V5.5 Macro Layer).

        All raw signals are normalized via a 252-day rolling percentile so that
        features with different units land on the same [0, 1] scale as stock
        features.  NaN values (pre-history indices or warmup period) are filled
        with 0.5 (neutral percentile).

        Returns a date-indexed DataFrame (date in YYYYMMDD string format) with
        13 macro feature columns ready to merge onto the stock-level DataFrame.
        """
        MACRO_CODES = [
            "DERIV_전략지수_국채선물_3년_10년_일드커브_스티프닝_지수",
            "DERIV_전략지수_국채선물_3년_10년_일드커브_플래트닝_지수",
            "DERIV_선물지수_미국달러선물지수",
            "DERIV_선물지수_엔선물지수",
            "DERIV_옵션지수_코스피_200_변동성지수",
            "DERIV_전략지수_코스피_200_TR",
            "DERIV_옵션지수_코스피_200_커버드콜_5%_OTM_지수",
            "DERIV_전략지수_코스닥150_롱_100%_코스피200_숏_100%_선물지수",
            "DERIV_전략지수_KRX_반도체_TR_지수",
            "DERIV_전략지수_KRX_2차전지_TOP_10_TR_지수",
            "DERIV_전략지수_KRX_BBIG_리스크컨트롤_12%_지수",
            "DERIV_전략지수_KRX_300_TR",
        ]
        iso_start = self._to_iso(start_date)
        iso_end = self._to_iso(end_date)
        placeholders = ",".join(["?" for _ in MACRO_CODES])
        try:
            with self._connect() as conn:
                raw = pd.read_sql_query(
                    f"""
                    SELECT REPLACE(date, '-', '') AS date, index_code, closing_index
                    FROM deriv_index_daily
                    WHERE date >= ? AND date <= ?
                      AND index_code IN ({placeholders})
                    ORDER BY date
                    """,
                    conn,
                    params=[iso_start, iso_end] + MACRO_CODES,
                )
        except Exception as exc:
            self.logger.warning("[Pipeline] _load_macro_indices: deriv_index_daily unavailable: %s", exc)
            return pd.DataFrame(columns=["date"])

        if raw.empty:
            self.logger.warning(
                "[Pipeline] _load_macro_indices: no data for %s–%s. "
                "Run: algostock index backfill -t derivatives --force",
                start_date, end_date,
            )
            return pd.DataFrame(columns=["date"])

        raw["closing_index"] = pd.to_numeric(raw["closing_index"], errors="coerce")
        wide = raw.pivot_table(
            index="date", columns="index_code", values="closing_index", aggfunc="last"
        )
        wide.columns.name = None
        wide = wide.sort_index()

        def pct_norm(s: pd.Series, window: int = 252, min_periods: int = 60) -> pd.Series:
            """252-day rolling percentile normalization → [0, 1]. Robust to outliers."""
            return s.rolling(window, min_periods=min_periods).rank(pct=True)

        macro = pd.DataFrame(index=wide.index)

        # --- Group A: Interest Rate — Yield Curve ---
        steep = wide.get("DERIV_전략지수_국채선물_3년_10년_일드커브_스티프닝_지수")
        flat  = wide.get("DERIV_전략지수_국채선물_3년_10년_일드커브_플래트닝_지수")
        if steep is not None and flat is not None:
            yc_regime = steep.pct_change(20, fill_method=None) - flat.pct_change(20, fill_method=None)
            macro["yield_curve_regime"] = pct_norm(yc_regime)
            macro["yield_curve_momentum_5d"] = pct_norm(yc_regime.pct_change(5, fill_method=None))
        else:
            macro["yield_curve_regime"] = np.nan
            macro["yield_curve_momentum_5d"] = np.nan

        # --- Group B: Currency — FX Pressure ---
        usd = wide.get("DERIV_선물지수_미국달러선물지수")
        jpy = wide.get("DERIV_선물지수_엔선물지수")
        if usd is not None:
            macro["usd_pressure_5d"] = pct_norm(usd.pct_change(5, fill_method=None))
            macro["usd_ma_ratio_20d"] = pct_norm(
                usd / usd.rolling(20, min_periods=10).mean() - 1
            )
        else:
            macro["usd_pressure_5d"] = np.nan
            macro["usd_ma_ratio_20d"] = np.nan
        if usd is not None and jpy is not None:
            usd_r20 = usd.pct_change(20, fill_method=None)
            jpy_r20 = jpy.pct_change(20, fill_method=None)
            fx_idx = usd_r20 / jpy_r20.replace(0, np.nan)
            macro["fx_pressure_index"] = pct_norm(fx_idx)
        else:
            macro["fx_pressure_index"] = np.nan

        # --- Group C: Sentiment — Volatility ---
        vkos   = wide.get("DERIV_옵션지수_코스피_200_변동성지수")
        k200tr = wide.get("DERIV_전략지수_코스피_200_TR")
        cc5otm = wide.get("DERIV_옵션지수_코스피_200_커버드콜_5%_OTM_지수")
        if vkos is not None:
            macro["vkospi_level_pct"] = pct_norm(vkos)
            macro["vkospi_change_5d"] = pct_norm(vkos.pct_change(5, fill_method=None))
        else:
            macro["vkospi_level_pct"] = np.nan
            macro["vkospi_change_5d"] = np.nan
        if k200tr is not None and cc5otm is not None:
            vol_eff = k200tr.pct_change(20, fill_method=None) - cc5otm.pct_change(20, fill_method=None)
            macro["market_vol_efficiency"] = pct_norm(vol_eff)
        else:
            macro["market_vol_efficiency"] = np.nan

        # --- Group D: Relative Strength — KOSDAQ/KOSPI Rotation ---
        rot = wide.get("DERIV_전략지수_코스닥150_롱_100%_코스피200_숏_100%_선물지수")
        if rot is not None:
            ma5  = rot.rolling(5, min_periods=3).mean()
            ma20 = rot.rolling(20, min_periods=10).mean()
            rot_signal = ma5 / ma20.replace(0, np.nan) - 1
            macro["kosdaq_kospi_rotation"] = pct_norm(rot_signal)
            macro["rotation_momentum_5d"] = pct_norm(rot.pct_change(5, fill_method=None))
        else:
            macro["kosdaq_kospi_rotation"] = np.nan
            macro["rotation_momentum_5d"] = np.nan

        # --- Group E: Sector Leadership vs KRX 300 TR ---
        semi   = wide.get("DERIV_전략지수_KRX_반도체_TR_지수")
        batt   = wide.get("DERIV_전략지수_KRX_2차전지_TOP_10_TR_지수")
        bbig   = wide.get("DERIV_전략지수_KRX_BBIG_리스크컨트롤_12%_지수")
        krx300 = wide.get("DERIV_전략지수_KRX_300_TR")
        if krx300 is not None:
            bm_r21 = krx300.pct_change(21, fill_method=None)
            macro["sector_semicon_rel_21d"] = (
                pct_norm(semi.pct_change(21, fill_method=None) - bm_r21)
                if semi is not None else np.nan
            )
            macro["sector_battery_rel_21d"] = (
                pct_norm(batt.pct_change(21, fill_method=None) - bm_r21)
                if batt is not None else np.nan
            )
            macro["sector_bbig_rel_21d"] = (
                pct_norm(bbig.pct_change(21, fill_method=None) - bm_r21)
                if bbig is not None else np.nan
            )
        else:
            macro["sector_semicon_rel_21d"] = np.nan
            macro["sector_battery_rel_21d"] = np.nan
            macro["sector_bbig_rel_21d"] = np.nan

        # Fill NaN (warmup period, short-history indices pre-2015/2016) → 0.5 neutral
        macro = macro.fillna(0.5)
        macro = macro.reset_index()  # 'date' becomes a column
        return macro

    def _merge_financial_features(self, df: pd.DataFrame, fin_df: pd.DataFrame) -> pd.DataFrame:
        if fin_df.empty:
            df["roe"] = np.nan
            df["gpa"] = np.nan
            df["net_income"] = np.nan
            df["operating_cf"] = np.nan
            df["equity"] = np.nan
            return df

        df["date_dt"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
        right = fin_df.copy()
        right["available_dt"] = pd.to_datetime(right["available_date"], format="%Y%m%d", errors="coerce")
        right = right.dropna(subset=["available_dt"]).sort_values(["stock_code", "available_dt"])

        # merge_asof requires left_on to be globally sorted
        df = df.sort_values(["date_dt", "stock_code"])
        merged = pd.merge_asof(
            df,
            right.sort_values(["available_dt", "stock_code"]),
            left_on="date_dt",
            right_on="available_dt",
            by="stock_code",
            direction="backward",
            suffixes=("", "_fin"),
        )

        # --- Staleness guard: 180 days covers annual filers (90d deadline + buffer);
        #     tighter than 450 but avoids dropping slow-filers mid-year ---
        staleness = (merged["date_dt"] - merged["available_dt"]).dt.days
        is_stale = staleness > 180  # ~6 months
        for col in ["roe", "gpa", "net_income", "operating_cf", "equity"]:
            if col in merged.columns:
                merged.loc[is_stale, col] = np.nan

        merged = merged.drop(columns=["date_dt", "available_dt", "available_date"], errors="ignore")

        for col in ["roe", "gpa"]:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")
            # Explicit missing indicator: missing ROE/GPA is itself a signal
            # (negative equity, no profitability data, filing delay).
            # Naming the signal explicitly is more honest than implicit NaN routing.
            merged[f"{col}_missing"] = merged[col].isna().astype(float)
            merged[col] = merged[col].clip(-5.0, 5.0)
        merged["net_income"] = pd.to_numeric(merged["net_income"], errors="coerce")
        merged["operating_cf"] = pd.to_numeric(merged["operating_cf"], errors="coerce")
        merged["equity"] = pd.to_numeric(merged.get("equity"), errors="coerce")
        return merged

    def _merge_dividends(self, df: pd.DataFrame, end_date: str) -> pd.DataFrame:
        """Trailing 12-month cash DPS per common share, known from each DART decision's filing date.

        A decision counts for 365 days from its filing date, so a year-end dividend stays in until
        next year's is announced (a record-date window would empty it every January). A correction
        replaces the original and counts from its own filing date.
        ponytail: a few days of double count or gap when next year's decision is filed earlier or
        later than last year's."""
        conn = self._connect()
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='dart_dividends'").fetchone():
            df["dps_ttm"] = np.nan
            return df
        div = pd.read_sql_query(
            """SELECT stock_code, rcept_dt, record_date, dps_common FROM dart_dividends
               WHERE dps_common > 0 AND record_date IS NOT NULL AND rcept_dt <= ?""", conn, params=[end_date])
        div = div.sort_values("rcept_dt").groupby(["stock_code", "record_date"]).last().reset_index()
        expiry = (pd.to_datetime(div.rcept_dt, format="%Y%m%d", errors="coerce")
                  + pd.Timedelta(days=365)).dt.strftime("%Y%m%d")
        events = pd.concat([
            pd.DataFrame({"stock_code": div.stock_code, "date": div.rcept_dt, "dps": div.dps_common}),
            pd.DataFrame({"stock_code": div.stock_code, "date": expiry, "dps": -div.dps_common}),
        ]).dropna().groupby(["stock_code", "date"]).dps.sum().groupby(level=0).cumsum().rename("dps_ttm")
        events = events.reset_index()
        events["t"] = pd.to_datetime(events.date, format="%Y%m%d")
        df["t"] = pd.to_datetime(df.date, format="%Y%m%d")
        merged = pd.merge_asof(df.sort_values("t"), events.drop(columns="date").sort_values("t"),
                               on="t", by="stock_code", direction="backward")
        merged["dps_ttm"] = merged.dps_ttm.fillna(0.0).clip(lower=0.0)
        return merged.drop(columns="t").sort_values(["stock_code", "date"])

    # ------------------------------------------------------------------
    # Quarterly earnings momentum (YoY growth)
    # ------------------------------------------------------------------

    def _merge_quarterly_earnings(self, df: pd.DataFrame, qe_df: pd.DataFrame) -> pd.DataFrame:
        """merge_asof quarterly earnings growth into the panel (PIT-safe)."""
        if qe_df.empty:
            df["earnings_growth_yoy"] = np.nan
            return df

        df["date_dt"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
        right = qe_df.copy()
        right["available_dt"] = pd.to_datetime(right["available_date"], format="%Y%m%d", errors="coerce")
        right = right.dropna(subset=["available_dt"]).sort_values(["stock_code", "available_dt"])

        df = df.sort_values(["date_dt", "stock_code"])
        merged = pd.merge_asof(
            df,
            right.sort_values(["available_dt", "stock_code"]),
            left_on="date_dt",
            right_on="available_dt",
            by="stock_code",
            direction="backward",
        )

        # Staleness guard: discard if the quarterly filing is >5 months old
        staleness = (merged["date_dt"] - merged["available_dt"]).dt.days
        merged.loc[staleness > 150, "earnings_growth_yoy"] = np.nan

        merged = merged.drop(columns=["date_dt", "available_dt", "available_date"], errors="ignore")
        merged["earnings_growth_yoy"] = pd.to_numeric(merged["earnings_growth_yoy"], errors="coerce")
        return merged

    # ------------------------------------------------------------------
    # Universe filters
    # ------------------------------------------------------------------

    def _apply_hard_universe_filters(
        self,
        df: pd.DataFrame,
        min_price: int = 2000,
        liquidity_drop_pct: float = 0.20,
    ) -> pd.DataFrame:
        mask = df["closing_price"] >= min_price
        if "avg_value_20d" in df.columns and mask.any():
            liq_cut = df.groupby("date")["avg_value_20d"].transform(
                lambda s: s.quantile(liquidity_drop_pct)
            )
            mask &= df["avg_value_20d"] >= liq_cut
        if "net_income" in df.columns and "operating_cf" in df.columns:
            bad_accrual = (df["net_income"] > 0) & (df["operating_cf"] < 0)
            mask &= ~bad_accrual
        # Exclude stocks with extreme ROE (likely negative/micro equity)
        if "roe" in df.columns:
            mask &= df["roe"].isna() | df["roe"].abs().le(3.0)  # |ROE| > 300% = distressed or data issue
        return df.loc[mask]

    # ------------------------------------------------------------------
    # Rolling beta (needs market_ret_1d which comes from regime merge)
    # ------------------------------------------------------------------

    def _compute_rolling_beta(self, df: pd.DataFrame, window: int = 60, min_periods: int = 20) -> pd.DataFrame:
        out = df.sort_values(["stock_code", "date"])
        if "market_ret_1d" not in out.columns:
            out["rolling_beta_60d"] = 1.0
            return out
        out["_xy"] = out["ret_1d"] * out["market_ret_1d"]
        out["_y2"] = out["market_ret_1d"] ** 2
        g = out.groupby("stock_code", sort=False)
        roll_xy = g["_xy"].rolling(window, min_periods=min_periods).mean().droplevel(0)
        roll_x = g["ret_1d"].rolling(window, min_periods=min_periods).mean().droplevel(0)
        roll_y = g["market_ret_1d"].rolling(window, min_periods=min_periods).mean().droplevel(0)
        roll_y2 = g["_y2"].rolling(window, min_periods=min_periods).mean().droplevel(0)
        cov = roll_xy - roll_x * roll_y
        var = roll_y2 - roll_y ** 2
        beta = cov / var.replace(0, np.nan)
        out = out.drop(columns=["_xy", "_y2"])
        out["rolling_beta_60d"] = beta.replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(-3.0, 3.0)
        return out

    # ------------------------------------------------------------------
    # Targets
    # ------------------------------------------------------------------

    def _add_targets(self, df: pd.DataFrame, target_horizon: int) -> pd.DataFrame:
        out = df.sort_values(["stock_code", "date"])
        fwd_col = f"forward_return_{target_horizon}d"
        rank_col = f"target_rank_{target_horizon}d"
        risk_adj_col = f"target_riskadj_{target_horizon}d"
        risk_adj_rank_col = f"target_riskadj_rank_{target_horizon}d"
        residual_col = f"target_residual_{target_horizon}d"
        residual_rank_col = f"target_residual_rank_{target_horizon}d"

        out[rank_col] = out.groupby("date")[fwd_col].rank(method="average", pct=True)
        vol = out["volatility_21d"] if "volatility_21d" in out.columns else np.nan
        out[risk_adj_col] = out[fwd_col] / pd.to_numeric(vol, errors="coerce").replace(0, np.nan)
        out[risk_adj_rank_col] = out.groupby("date")[risk_adj_col].rank(method="average", pct=True)
        market_fwd_col = f"market_forward_return_{target_horizon}d"
        if market_fwd_col in out.columns and "rolling_beta_60d" in out.columns:
            out[residual_col] = out[fwd_col] - (out["rolling_beta_60d"] * out[market_fwd_col])
            out[residual_rank_col] = out.groupby("date")[residual_col].rank(method="average", pct=True)
        else:
            missing = []
            if market_fwd_col not in out.columns:
                missing.append(market_fwd_col)
            if "rolling_beta_60d" not in out.columns:
                missing.append("rolling_beta_60d")
            print(
                f"[Pipeline] WARNING: residual target falling back to raw returns "
                f"(missing: {', '.join(missing)}). Market data may be incomplete.",
                flush=True,
            )
            out[residual_col] = out[fwd_col]
            out[residual_rank_col] = out[rank_col]
        return out

    def _add_composite_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """Composite multi-horizon residual rank: 0.4*rank_21d + 0.4*rank_42d + 0.2*rank_63d."""
        weights = {21: 0.4, 42: 0.4, 63: 0.2}
        composite = pd.Series(0.0, index=df.index)
        for h, w in weights.items():
            fwd_col = f"forward_return_{h}d"
            market_fwd_col = f"market_forward_return_{h}d"
            if fwd_col not in df.columns or market_fwd_col not in df.columns or "rolling_beta_60d" not in df.columns:
                residual_rank_col = f"target_residual_rank_{h}d"
                if residual_rank_col in df.columns:
                    composite += w * df[residual_rank_col]
                continue
            _tmp = f"_comp_residual_{h}"
            df[_tmp] = df[fwd_col] - (df["rolling_beta_60d"] * df[market_fwd_col])
            rank = df.groupby("date")[_tmp].rank(method="average", pct=True)
            df = df.drop(columns=[_tmp])
            composite += w * rank
        df["target_composite_residual_rank"] = composite
        return df

    # ------------------------------------------------------------------
    # Year-chunk batching
    # ------------------------------------------------------------------

    def _build_year_chunks(self, start_date: str, end_date: str, target_horizon: int) -> List[dict]:
        start_dt = datetime.strptime(start_date, "%Y%m%d")
        end_dt = datetime.strptime(end_date, "%Y%m%d")
        warmup_days = 420
        # Convert trading-day horizon to calendar days with a safety buffer.
        # 42 trading days ≈ 63 calendar days (× 7/5).  Add 15-day buffer for
        # holidays and month-end signals so shift(-N) always has enough lookahead.
        lookahead_days = max(2 * max(target_horizon, 63) + 20, 42)
        chunks: List[dict] = []
        for year in range(start_dt.year, end_dt.year + 1):
            trim_start = max(start_dt, datetime(year, 1, 1))
            trim_end = min(end_dt, datetime(year, 12, 31))
            if trim_start > trim_end:
                continue
            core_start = trim_start - timedelta(days=warmup_days)
            core_end = min(end_dt, trim_end + timedelta(days=lookahead_days))
            chunks.append({
                "year": year,
                "core_start": core_start.strftime("%Y%m%d"),
                "core_end": core_end.strftime("%Y%m%d"),
                "trim_start": trim_start.strftime("%Y%m%d"),
                "trim_end": trim_end.strftime("%Y%m%d"),
            })
        return chunks

    # ------------------------------------------------------------------
    # Core range pipeline (loads data, merges, runs feature groups)
    # ------------------------------------------------------------------

    def _prepare_range_core(
        self,
        start_date: str,
        end_date: str,
        target_horizon: int,
        min_market_cap: int,
        markets: List[str],
        max_market_cap: Optional[int] = None,
    ) -> pd.DataFrame:
        raw = self._load_prices(start_date, end_date, markets)
        if raw.empty:
            return raw

        data = self._exclude_delisted(raw)

        # --- External data merges ---
        filings = filing_events(self._connect(), end_date, self.filing_availability)
        sector_pit = filings[["stock_code", "available_date", "sector"]].dropna().copy()
        sector_pit["sector"] = sector_pit.sector.str.replace(r"\s+", "", regex=True)
        regime = self._load_market_regime(start_date, end_date, target_horizon)
        macro_regime = self._load_macro_indices(start_date, end_date)

        data = self._merge_sector_pit(data, sector_pit)

        data = self._merge_financial_features(data, filings.drop(columns=["sector", "earnings_growth_yoy", "fiscal_date", "assets"]))
        data = self._merge_dividends(data, end_date)
        data = event_flags(self._connect(), data)
        data = self._merge_quarterly_earnings(data, filings[["stock_code", "available_date", "earnings_growth_yoy"]])

        # Sort before feature computation
        data = data.sort_values(["stock_code", "date"])

        # --- Phase 1: price-based feature groups (before filters and external merges) ---
        all_groups = resolve_order(get_all_groups())
        phase1_groups = [g for g in all_groups if g.phase == 1]
        phase2_groups = [g for g in all_groups if g.phase == 2]

        for group_cls in phase1_groups:
            group = group_cls()
            data = group.compute(data)

        calendar = sessions(start_date, end_date)
        data["prior_market_cap"] = data.set_index(["stock_code", "date"]).market_cap.reindex(
            pd.MultiIndex.from_arrays([data.stock_code, data.date.map(session_offset(calendar, -1))])
        ).to_numpy()
        g = data.groupby("stock_code", sort=False)
        fast = g.value.rolling(20, min_periods=10).mean().droplevel(0)
        slow = g.value.rolling(252, min_periods=60).mean().droplevel(0)
        data["liquidity_decay_score"] = (fast / slow.replace(0, np.nan)).clip(0, 5)
        prices = data.set_index(["stock_code", "date"])["adj_closing_price"]
        payouts = cash_settlements(self._connect(), start_date, end_date)
        for h in sorted({21, 42, 63, target_horizon}):
            end_dates = data["date"].map(session_offset(calendar, h))
            keys = pd.MultiIndex.from_arrays([data["stock_code"], end_dates])
            end_price = prices.reindex(keys).where(lambda price: price > 0).to_numpy(copy=True)
            for payout in payouts.itertuples():
                paid = (data.stock_code.eq(payout.stock_code) & data.date.le(payout.last_trade_date)
                        & end_dates.ge(payout.payment_date))
                end_price[paid.to_numpy()] = payout.adj_cash
            data[f"forward_return_{h}d"] = end_price / data["adj_closing_price"].where(
                data["adj_closing_price"].gt(0)
            ) - 1

        # --- Merge market regime ---
        data = data.merge(regime, on="date", how="left")
        data["market_regime_120d"] = data["market_regime_120d"].fillna(0.0)
        # market_regime_20d must also be filled: NaN leaves the cash-out rule permanently disabled
        # for any date where index data is missing (most years in the current DB).
        data["market_regime_20d"] = data["market_regime_20d"].fillna(0.0)
        data["market_ret_1d"] = data["market_ret_1d"].fillna(0.0)
        # --- Merge macro features (deriv_index_daily) ---
        _macro_cols = [c for c in macro_regime.columns if c != "date"]
        if _macro_cols:
            data = data.merge(macro_regime, on="date", how="left")
            for col in _macro_cols:
                data[col] = data[col].fillna(0.5)

        # --- Rolling beta (needs market_ret_1d from regime) ---
        data = self._compute_rolling_beta(data)

        data["label_complete_date"] = data.date.map(session_offset(calendar, target_horizon))
        data["composite_complete_date"] = data.date.map(session_offset(calendar, 63))
        eligible = data["market_cap"].ge(min_market_cap) & data["value"].gt(0)
        if max_market_cap is not None:
            eligible &= data["market_cap"].le(max_market_cap)
        data = self._apply_hard_universe_filters(data.loc[eligible].copy())
        # --- Phase 2: feature groups needing sector/market data ---
        for group_cls in phase2_groups:
            group = group_cls()
            data = group.compute(data)

        # --- Targets ---
        data = self._add_targets(data, target_horizon)
        data = self._add_composite_target(data)
        data = data.drop(columns=["membership_date"], errors="ignore")
        return data

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prepare_ml_data(
        self,
        start_date: str,
        end_date: str,
        target_horizon: int = 21,
        min_market_cap: int = 500_000_000_000,
        max_market_cap: Optional[int] = None,
        markets: Optional[List[str]] = None,
        include_fundamental: bool = True,
        include_macro: bool = True,
        use_cache: bool = True,
        n_workers: Optional[int] = None,
    ) -> pd.DataFrame:
        del include_fundamental, include_macro

        markets = markets or ["kospi", "kosdaq"]
        self._ensure_indexes()
        workers = max(1, n_workers or 4)

        feature_columns = self.FEATURE_COLUMNS
        max_cap_key = f"_max{max_market_cap}" if max_market_cap else ""
        cache_key = (
            f"{os.path.realpath(self.db_path)}_{self.CACHE_VERSION}_{start_date}_{end_date}_{target_horizon}_{min_market_cap}{max_cap_key}_"
            f"{'_'.join(sorted(markets))}_{self.filing_availability}_{_code_fingerprint()}"
        )
        cache_path = self._cache_path(cache_key)
        if use_cache and os.path.exists(cache_path):
            db_mtime = max(os.stat(name).st_mtime_ns for name in (self.db_path, self.db_path + "-wal") if os.path.exists(name))
            if os.stat(cache_path).st_mtime_ns > db_mtime:
                cached = pd.read_parquet(cache_path)
                self.logger.info("Loaded features from cache: %s rows", len(cached))
                return cached

        chunks = self._build_year_chunks(start_date, end_date, target_horizon)
        if not chunks:
            return pd.DataFrame()

        years = [c["year"] for c in chunks]
        print(
            f"[Features] year-batch mode years={years} workers={workers} cache={'on' if use_cache else 'off'}",
            flush=True,
        )

        frames: List[pd.DataFrame] = []
        if workers == 1 or len(chunks) == 1:
            for chunk in chunks:
                print(
                    f"[Features] year={chunk['year']} load core={chunk['core_start']}~{chunk['core_end']} "
                    f"trim={chunk['trim_start']}~{chunk['trim_end']}",
                    flush=True,
                )
                chunk_df = self._prepare_range_core(
                    start_date=chunk["core_start"],
                    end_date=chunk["core_end"],
                    target_horizon=target_horizon,
                    min_market_cap=min_market_cap,
                    max_market_cap=max_market_cap,
                    markets=markets,
                )
                if chunk_df.empty:
                    print(f"[Features] year={chunk['year']} produced 0 rows", flush=True)
                    continue
                chunk_df = chunk_df[
                    (chunk_df["date"] >= chunk["trim_start"]) & (chunk_df["date"] <= chunk["trim_end"])
                ]
                print(f"[Features] year={chunk['year']} rows={len(chunk_df):,}", flush=True)
                frames.append(chunk_df)
        else:
            payloads = [
                {
                    "db_path": self.db_path,
                    "filing_availability": self.filing_availability,
                    "core_start": c["core_start"],
                    "core_end": c["core_end"],
                    "trim_start": c["trim_start"],
                    "trim_end": c["trim_end"],
                    "target_horizon": target_horizon,
                    "min_market_cap": min_market_cap,
                    "max_market_cap": max_market_cap,
                    "markets": markets,
                    "year": c["year"],
                }
                for c in chunks
            ]
            try:
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    futures = {ex.submit(_prepare_year_chunk_worker, p): p["year"] for p in payloads}
                    for fut in as_completed(futures):
                        year = futures[fut]
                        chunk_df = fut.result()
                        if not chunk_df.empty:
                            frames.append(chunk_df)
                            print(f"[Features] year={year} rows={len(chunk_df):,}", flush=True)
                        else:
                            print(f"[Features] year={year} produced 0 rows", flush=True)
            except (PermissionError, OSError) as exc:
                self.logger.warning(
                    "Multiprocessing unavailable (%s). Falling back to sequential.", exc,
                )
                print(f"[Features] multiprocessing unavailable ({exc}); fallback to sequential", flush=True)
                for p in payloads:
                    print(
                        f"[Features] year={p['year']} load core={p['core_start']}~{p['core_end']} "
                        f"trim={p['trim_start']}~{p['trim_end']}",
                        flush=True,
                    )
                    chunk_df = _prepare_year_chunk_worker(p)
                    if not chunk_df.empty:
                        frames.append(chunk_df)
                        print(f"[Features] year={p['year']} rows={len(chunk_df):,}", flush=True)
                    else:
                        print(f"[Features] year={p['year']} produced 0 rows", flush=True)

        if not frames:
            return pd.DataFrame()
        data = pd.concat(frames, ignore_index=True)
        data = data.sort_values(["date", "stock_code"]).drop_duplicates(["date", "stock_code"], keep="last")

        # Log feature coverage so sparse features are visible.
        feature_cols = [c for c in feature_columns if c in data.columns]
        nan_rates = {c: data[c].isna().mean() for c in feature_cols if data[c].isna().any()}
        if nan_rates:
            worst = sorted(nan_rates.items(), key=lambda x: -x[1])[:5]
            print(f"[Features] NaN rates (top 5): " + ", ".join(f"{c}={r:.1%}" for c, r in worst), flush=True)

        for col in feature_cols:
            lo = data.groupby("date")[col].transform(lambda s: s.quantile(0.01))
            hi = data.groupby("date")[col].transform(lambda s: s.quantile(0.99))
            data[col] = data[col].clip(lower=lo, upper=hi)

        data = data.sort_values(["date", "stock_code"]).reset_index(drop=True)
        print(f"[Features] merged rows={len(data):,}", flush=True)

        if use_cache:
            import tempfile
            with tempfile.NamedTemporaryFile(dir=os.path.dirname(cache_path), delete=False) as tmp:
                tmp_path = tmp.name
            try:
                data.to_parquet(tmp_path, index=False)
                os.replace(tmp_path, cache_path)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        self.logger.info("Prepared unified ML dataset: %s rows", len(data))
        return data

    def prepare_prediction_data(
        self,
        end_date: str,
        target_horizon: int = 21,
        min_market_cap: int = 500_000_000_000,
        max_market_cap: Optional[int] = None,
        markets: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        markets = markets or ["kospi", "kosdaq"]
        self._ensure_indexes()

        warmup_days = 420
        start_dt = datetime.strptime(end_date, "%Y%m%d") - timedelta(days=warmup_days)
        start_date = start_dt.strftime("%Y%m%d")

        print(f"[Prediction] building features {start_date}~{end_date}", flush=True)

        data = self._prepare_range_core(
            start_date=start_date,
            end_date=end_date,
            target_horizon=target_horizon,
            min_market_cap=min_market_cap,
            max_market_cap=max_market_cap,
            markets=markets,
        )

        if data.empty:
            return data

        latest_date = self._connect().execute(
            "SELECT MAX(date) FROM daily_prices WHERE date <= ?", (end_date,)
        ).fetchone()[0]
        pred = data.loc[data["date"].eq(latest_date)].copy()
        for col in self.FEATURE_COLUMNS:
            if col in pred and not pred.empty:
                pred[col] = pred[col].clip(pred[col].quantile(0.01), pred[col].quantile(0.99))
        print(f"[Prediction] date={latest_date}, universe={len(pred)}", flush=True)
        return pred


def _prepare_year_chunk_worker(payload: dict) -> pd.DataFrame:
    fe = FeatureEngineer(payload["db_path"], payload.get("filing_availability", "strict"))
    chunk_df = fe._prepare_range_core(
        start_date=payload["core_start"],
        end_date=payload["core_end"],
        target_horizon=payload["target_horizon"],
        min_market_cap=payload["min_market_cap"],
        max_market_cap=payload.get("max_market_cap"),
        markets=payload["markets"],
    )
    if chunk_df.empty:
        return chunk_df
    return chunk_df[
        (chunk_df["date"] >= payload["trim_start"]) & (chunk_df["date"] <= payload["trim_end"])
    ].copy()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build unified feature dataset")
    parser.add_argument("--start", default="20110101")
    parser.add_argument("--end", default="20260213")
    parser.add_argument("--horizon", type=int, default=21)
    parser.add_argument("--min-market-cap", type=int, default=500_000_000_000)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    fe = FeatureEngineer("data/krx_stock_data.db")
    out = fe.prepare_ml_data(
        start_date=args.start,
        end_date=args.end,
        target_horizon=args.horizon,
        min_market_cap=args.min_market_cap,
        use_cache=not args.no_cache,
    )
    print(f"rows={len(out):,}, cols={len(out.columns)}")
    print("features:")
    for feature in fe.FEATURE_COLUMNS:
        print(f"- {feature}")
