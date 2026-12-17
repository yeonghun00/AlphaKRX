#!/usr/bin/env python3
"""Unified backtest runner (single model, single feature pipeline)."""

from __future__ import annotations

import argparse
import logging
import json
import hashlib
import os
from pathlib import Path
import sys
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from ml.models.scoring import build_picks, portfolio_scores, rank_scores, smooth_scores
from ml.backtest.sessions import purged_training, sessions
from ml.backtest.execution import account_period, execution_window
from ml.backtest.score_dump import score_rows
from ml.backtest import (
    BENCHMARK_INDEX_MAP,
    load_benchmark_returns as _load_benchmark_returns,
    compute_core_stats as _compute_core_stats,
    compute_stat_significance as _compute_stat_significance,
    compute_performance as _compute_performance,
    parse_exclude_years as _parse_exclude_years,
    format_sector_names as _format_sector_names,
    print_table as _print_table,
    print_requested_tests as _print_requested_tests,
    generate_summary as summarize,
    generate_visual_report as _generate_visual_report,
    generate_picks_chart as _generate_picks_chart,
)

compute_core_stats = _compute_core_stats
compute_stat_significance = _compute_stat_significance
compute_performance = _compute_performance
parse_exclude_years = _parse_exclude_years
load_benchmark_returns = _load_benchmark_returns


def _run_fold(payload: dict) -> dict:
    """Run one walk-forward fold in a worker process."""
    from ml.models import get_model_class

    train_df: pd.DataFrame = payload["train_df"]
    test_df: pd.DataFrame = payload["test_df"]
    info: dict = payload["info"]
    feature_cols: list[str] = payload["feature_cols"]
    target_col: str = payload["target_col"]
    fwd_col: str = payload["fwd_col"]
    eval_fwd_col: str = payload.get("eval_fwd_col", fwd_col)
    min_daily_value: int = payload.get("min_daily_value", 0)
    portfolio_size: int = payload.get("portfolio_size", 100_000_000)
    top_n: int = payload["top_n"]
    rebalance_days: int = payload["rebalance_days"]
    time_decay: float = payload["time_decay"]
    model_jobs: int = payload["model_jobs"]
    buy_fee_rate: float = payload["buy_fee_rate"]
    sell_fee_rate: float = payload["sell_fee_rate"]
    learning_rate: float = payload["learning_rate"]
    n_estimators: int = payload["n_estimators"]
    patience: int = payload["patience"]
    n_seeds: int = payload.get("n_seeds", 1)
    min_market_cap: int = payload["min_market_cap"]
    max_market_cap: int | None = payload.get("max_market_cap")
    stress_mode: bool = payload["stress_mode"]
    vol_exclude_pct: float = payload["vol_exclude_pct"]
    sector_neutral_score: bool = payload["sector_neutral_score"]
    buy_rank: int = payload["buy_rank"]
    hold_rank: int = payload["hold_rank"]
    embargo_days: int = payload["embargo_days"]
    cash_out_enabled: bool = payload.get("cash_out", False)
    weighting: str = payload.get("weighting", "equal")
    bench_returns_by_date: dict = payload.get("bench_returns_by_date", {})
    model_class_name: str = payload.get("model_class", "lgbm")
    run_turnover_test: bool = payload.get("run_turnover_test", True)
    turnover_test_hold_rank: int = payload.get("turnover_test_hold_rank", hold_rank)
    turnover_test_smoothing_alpha: float = payload.get("turnover_test_smoothing_alpha", 1.0)
    stop_loss_pct: float = payload.get("stop_loss_pct", 0.0)
    print(
        f"[Fold {info['test_year']}] start "
        f"(train={info['train_period']}, train_rows={len(train_df):,}, test_rows={len(test_df):,})",
        flush=True,
    )

    sub_train, val_df = purged_training(train_df, test_df["date"].min(),
                                        payload["calendar"], embargo_days, target_col)
    # Stress-mode volatility filter: applied to training data only so test-set
    # universe is never filtered using future volatility quantiles.
    if stress_mode and 0 < vol_exclude_pct < 1 and "volatility_21d" in sub_train.columns:
        vol_cut_train = sub_train.groupby("date")["volatility_21d"].transform(
            lambda s: s.quantile(1.0 - vol_exclude_pct)
        )
        sub_train = sub_train[sub_train["volatility_21d"] <= vol_cut_train].copy()
        if val_df is not None and "volatility_21d" in val_df.columns:
            vol_cut_val = val_df.groupby("date")["volatility_21d"].transform(
                lambda s: s.quantile(1.0 - vol_exclude_pct)
            )
            val_df = val_df[val_df["volatility_21d"] <= vol_cut_val].copy()

    if sub_train.empty:
        raise ValueError(f"No mature training labels for fold {info['test_year']}")

    ModelClass = get_model_class(model_class_name)
    model = ModelClass(feature_cols=feature_cols, target_col=target_col, time_decay=time_decay)
    params = model.BEST_PARAMS.copy()
    params["n_jobs"] = model_jobs
    params["learning_rate"] = learning_rate
    params["n_estimators"] = n_estimators
    model.patience = patience
    if hasattr(model, "n_seeds"):
        model.n_seeds = max(1, int(n_seeds))

    model.train(sub_train, val_df, params=params)

    # ── IC diagnostics: train IC vs val IC (overfitting check) ──────────────
    def _ic(frame):
        ranked = frame.groupby("date")[[fwd_col, "score"]].rank()
        usable = ranked.groupby(frame.date).std().gt(0).all(axis=1)
        correlations = [group[fwd_col].corr(group.score)
                        for d, group in ranked.groupby(frame.date) if usable.at[d]]
        return np.mean(correlations) if correlations else np.nan

    train_probe = sub_train.copy()
    train_probe["score"] = model.predict(train_probe)
    train_ic = _ic(train_probe)

    if val_df is not None and len(val_df) > 100 and fwd_col in val_df.columns:
        val_probe = val_df.copy()
        val_probe["score"] = model.predict(val_probe)
        val_ic = _ic(val_probe)
        score_rank_probe = val_probe.groupby("date")["score"].rank(method="average", pct=True)
        val_probe["quintile"] = np.ceil(score_rank_probe * 5).clip(1, 5).astype(int)
        qv = val_probe.groupby("quintile")[fwd_col].mean()
        mono_ok = False
        if all(q in qv.index for q in [1, 2, 3, 4, 5]):
            mono_ok = bool(qv.loc[5] > qv.loc[4] > qv.loc[3] > qv.loc[2] > qv.loc[1])
        if not mono_ok:
            # Per-fold val quintile ordering is noisy (6 rebalances, ~1yr window).
            # Treat as informational only — the aggregate OOS quintile table is authoritative.
            print(f"[Fold {info['test_year']}] quintiles not monotonic (val set noise — see aggregate OOS table)", flush=True)
        print(
            f"[Fold {info['test_year']}] IC  train={train_ic:.4f}  val={val_ic:.4f}  "
            f"ratio={(val_ic/train_ic if train_ic else np.nan):.2f}",
            flush=True,
        )
    else:
        print(f"[Fold {info['test_year']}] IC  train={train_ic:.4f}  val=N/A", flush=True)
    print(f"[Fold {info['test_year']}] model trained", flush=True)

    rows = []
    sector_rows = []
    pick_rows = []
    score_frames = []
    scheduled = test_df[test_df.date.isin(payload["schedule"])]
    date_groups = dict(tuple(scheduled.groupby("date", sort=False)))
    rebalance_dates = payload["schedule"]
    holdings = payload.get("holdings", {})
    tuned_holdings = payload.get("tuned_holdings", {})
    nav = payload.get("nav", float(portfolio_size or 1))
    tuned_nav = payload.get("tuned_nav", float(portfolio_size or 1))
    prev_scores_tuned: dict[str, float] = dict(payload.get("prev_scores_tuned", {}))

    def _build_picks(frame, rank_col, rank_pos_col, previous_holdings, hold_rank_limit, effective_top_n):
        return build_picks(frame, rank_col, rank_pos_col, previous_holdings, hold_rank_limit,
                           effective_top_n, buy_rank)

    for d in rebalance_dates:
        if d not in date_groups:
            raise ValueError(f"No eligible universe on scheduled session {d}")
        day_df = date_groups[d].copy()
        # PIT universe on rebalance date
        day_df = day_df[day_df["market_cap"] >= min_market_cap].copy()
        if max_market_cap:
            day_df = day_df[day_df["market_cap"] <= max_market_cap].copy()
        # Exclude suspended stocks (trading halted): zero daily trading value means
        # the stock is halted and cannot be traded at this rebalance date.
        if "value" in day_df.columns:
            day_df = day_df[day_df["value"] > 0].copy()
        # Liquidity filter: exclude stocks whose daily trading value is below threshold.
        # Prevents allocating to illiquid names that cannot be filled in practice.
        if min_daily_value > 0 and "value" in day_df.columns:
            day_df = day_df[day_df["value"] >= min_daily_value].copy()
        if stress_mode and 0 < vol_exclude_pct < 1 and "volatility_21d" in day_df.columns and len(day_df) > 10:
            vol_cut = day_df["volatility_21d"].quantile(1.0 - vol_exclude_pct)
            day_df = day_df[day_df["volatility_21d"] <= vol_cut].copy()
        if day_df.empty:
            raise ValueError(f"Empty universe on scheduled session {d}")
        with closing(sqlite3.connect(payload["db"])) as conn:
            marked = execution_window(conn, day_df.stock_code, payload["windows"][d],
                                      payload["lag"], rebalance_days, payload["basis"],
                                      payload["twap"], stop_loss_pct)
        day_df = day_df.join(marked, on="stock_code")
        day_df[eval_fwd_col] = day_df.executed_return
        # Cash-out: two-layer risk-off switch
        # Layer 1 (existing): KOSPI200 below 20-day MA → halve positions
        # Layer 2 (new):      VKOSPI fear index in top 20% → additional 50% cash
        effective_top_n = top_n
        cash_weight = 0.0
        if cash_out_enabled:
            # Layer 1: trend filter (KOSPI200 below 20d MA)
            if "market_regime_20d" in day_df.columns:
                regime_val = day_df["market_regime_20d"].iloc[0]
                if pd.notna(regime_val) and regime_val < 0:
                    effective_top_n = min(top_n, max(top_n // 2, 1))
                    cash_weight = 1.0 - (effective_top_n / top_n)
            # Layer 2: fear filter (VKOSPI in top-20% of 1-year distribution)
            # vkospi_level_pct is a 252d rolling percentile: >0.8 = extreme fear
            if "vkospi_level_pct" in day_df.columns:
                vkos_val = day_df["vkospi_level_pct"].iloc[0]
                if pd.notna(vkos_val) and vkos_val > 0.8:
                    # Additional 50% into cash on top of Layer 1
                    cash_weight = min(cash_weight + 0.5, 1.0)
                    effective_top_n = max(int(top_n * (1.0 - cash_weight)), 1)
        day_df["score"] = portfolio_scores(model, day_df)
        day_df["score_rank"] = rank_scores(day_df, "score", sector_neutral_score)
        day_df["rank_pos"] = day_df["score_rank"].rank(ascending=False, method="first")
        score_rank = day_df["score_rank"].rank(method="average", pct=True)
        day_df["quintile"] = np.ceil(score_rank * 5).clip(1, 5).astype(int)
        if payload.get("save_scores"):
            score_frames.append(score_rows(day_df, d))
        # Use eval_fwd_col (the actually-traded return) for all signal-quality metrics.
        # When exec_lag > 0, this is open[T+lag]/open[T+H+lag] rather than close[T]/close[T+H].
        _ret_col = "passive_return"
        qret = day_df.groupby("quintile")[_ret_col].mean()
        q1 = float(qret.get(1, np.nan))
        q2 = float(qret.get(2, np.nan))
        q3 = float(qret.get(3, np.nan))
        q4 = float(qret.get(4, np.nan))
        q5 = float(qret.get(5, np.nan))
        q_mono = int(q5 > q4 > q3 > q2 > q1) if np.all(pd.notna([q1, q2, q3, q4, q5])) else 0
        ic = day_df[["score_rank", _ret_col]].corr(method="spearman").iloc[0, 1]
        ic = float(ic) if pd.notna(ic) else np.nan
        decile_n = max(int(len(day_df) * 0.10), 1)
        top_decile_return = float(day_df.nlargest(decile_n, "score_rank")[_ret_col].mean())
        bottom_decile_return = float(day_df.nsmallest(decile_n, "score_rank")[_ret_col].mean())
        long_short_return = top_decile_return - bottom_decile_return

        if day_df.passive_return.isna().any() or day_df.score_rank.nunique() < 2:
            q1 = q2 = q3 = q4 = q5 = ic = np.nan
            top_decile_return = bottom_decile_return = long_short_return = np.nan
            q_mono = np.nan

        picks = _build_picks(
            frame=day_df,
            rank_col="score_rank",
            rank_pos_col="rank_pos",
            previous_holdings=set(holdings),
            hold_rank_limit=hold_rank,
            effective_top_n=effective_top_n,
        )
        if picks.empty:
            continue

        liquidate = d in payload["liquidations"]
        beginning_nav = nav
        period = account_period(picks, holdings, nav, cash_weight, weighting, buy_fee_rate,
                                sell_fee_rate, portfolio_size > 0, liquidate)
        holdings, nav = period["holdings"], period["nav"]
        picks[eval_fwd_col] = picks.stock_code.map(period["returns"])
        if period["tranche_costs"] is not None:
            picks["entry_costs"] = [",".join(map(str, row)) for row in period["tranche_costs"]]
            picks["buy_price"] = picks.sell_price / (1 + picks[eval_fwd_col])
        picks["shares"] = picks.stock_code.map(period["shares"])
        picks["invested_krw"] = picks.stock_code.map(period["invested"])
        sl_triggered_rate = picks["_sl_triggered"].mean()
        turnover, transaction_cost = period["turnover"], period["cost"]
        port_ret, net_port_ret, cash_drag_pct = period["gross"], period["net"], period["cash"]
        if payload["benchmark"] in ("universe", "universe_cap"):
            if day_df.passive_return.isna().any():
                unresolved = day_df.loc[day_df.passive_return.isna(), "stock_code"].tolist()
                raise ValueError(f"Unresolved universe benchmark proceeds at {d}: {unresolved[:10]}")
            cap = day_df.market_cap if payload["benchmark"] == "universe_cap" else None
            bench_ret = float(np.average(day_df.passive_return, weights=cap))
        else:
            bench_ret = bench_returns_by_date.get(d, np.nan)
            if not np.isfinite(bench_ret):
                raise ValueError(f"Missing {payload['benchmark']} execution prices at {d}")

        # Turnover reduction test: relaxed hold threshold + score smoothing.
        net_port_ret_tuned = np.nan
        turnover_tuned = np.nan
        transaction_cost_tuned = np.nan
        if run_turnover_test:
            day_df["score_tuned"] = smooth_scores(day_df, "score", prev_scores_tuned, turnover_test_smoothing_alpha)

            prev_scores_tuned.update(
                {str(c): float(v) for c, v in zip(day_df["stock_code"], day_df["score_tuned"])}
            )

            day_df["score_rank_tuned"] = rank_scores(day_df, "score_tuned", sector_neutral_score)
            day_df["rank_pos_tuned"] = day_df["score_rank_tuned"].rank(ascending=False, method="first")
            picks_tuned = _build_picks(
                frame=day_df,
                rank_col="score_rank_tuned",
                rank_pos_col="rank_pos_tuned",
                previous_holdings=set(tuned_holdings),
                hold_rank_limit=turnover_test_hold_rank,
                effective_top_n=effective_top_n,
            )
            if not picks_tuned.empty:
                picks_tuned["score_rank"] = picks_tuned["score_rank_tuned"]
                comparison = account_period(picks_tuned, tuned_holdings, tuned_nav, cash_weight,
                                            weighting, buy_fee_rate, sell_fee_rate,
                                            portfolio_size > 0, liquidate)
                tuned_holdings, tuned_nav = comparison["holdings"], comparison["nav"]
                net_port_ret_tuned = comparison["net"]
                turnover_tuned, transaction_cost_tuned = comparison["turnover"], comparison["cost"]

        _attr_col = eval_fwd_col if eval_fwd_col in picks.columns else fwd_col
        picks["weight"] = picks.invested_krw / beginning_nav if beginning_nav > 0 else 0.0
        picks["contribution"] = picks.weight * picks[_attr_col]
        sec = (picks.groupby("sector", as_index=False)
               .agg(n=("stock_code", "size"), weight=("weight", "sum"),
                    contribution=("contribution", "sum"))
               .sort_values("weight", ascending=False))
        sec["sector_forward_return"] = sec.contribution.div(sec.weight.where(sec.weight.gt(0)))
        top_sector = str(sec.iloc[0]["sector"]) if len(sec) > 0 else "N/A"
        top_sector_weight = float(sec.iloc[0]["weight"]) if len(sec) > 0 else 0.0
        sector_hhi = float((sec["weight"] ** 2).sum()) if len(sec) > 0 else np.nan
        for _, srow in sec.iterrows():
            sector_rows.append(
                {
                    "date": d,
                    "test_year": info["test_year"],
                    "sector": srow["sector"],
                    "weight": float(srow["weight"]),
                    "sector_forward_return": float(srow["sector_forward_return"]),
                    "contribution": float(srow["contribution"]),
                }
            )

        # Collect per-pick details for optional CSV export
        pick_detail_cols = ["stock_code", "name", "sector", "closing_price", "shares", "invested_krw",
                            "buy_price", "buy_date", "sell_price", "sell_date", "settled", "entry_costs", "unfilled", "_sl_triggered", "_delayed_exit", "market_cap", "score", "score_rank", "rank_pos", eval_fwd_col]
        pick_detail_cols = [c for c in pick_detail_cols if c in picks.columns]
        for _, prow in picks.iterrows():
            pick_rows.append({
                "date": d,
                "test_year": info["test_year"],
                **{c: prow[c] for c in pick_detail_cols},
            })

        rows.append(
            {
                "date": d,
                "year": int(d[:4]),
                "period_start": picks.period_start.iloc[0],
                "period_end": picks.period_end.iloc[0],
                "portfolio_return": net_port_ret,
                "portfolio_return_gross": port_ret,
                "benchmark_return": bench_ret,
                "alpha": net_port_ret - bench_ret,
                "transaction_cost": transaction_cost,
                "turnover": turnover,
                "cash_drag_pct": cash_drag_pct,
                "sl_triggered_rate": sl_triggered_rate,
                "unresolved_universe_returns": int(day_df.passive_return.isna().sum()),
                "ic_spearman": ic,
                "q1_ret": q1,
                "q2_ret": q2,
                "q3_ret": q3,
                "q4_ret": q4,
                "q5_ret": q5,
                "q_monotonic": q_mono,
                "top_decile_return": top_decile_return,
                "bottom_decile_return": bottom_decile_return,
                "long_short_return": long_short_return,
                "portfolio_return_tuned": net_port_ret_tuned,
                "turnover_tuned": turnover_tuned,
                "transaction_cost_tuned": transaction_cost_tuned,
                "top_sector": top_sector,
                "top_sector_weight": top_sector_weight,
                "sector_hhi": sector_hhi,
                "top_picks": " | ".join(
                    (
                        f"{row['stock_code']}({str(row.get('name', ''))[:10]}):{row[eval_fwd_col]:+.1%}"
                        if eval_fwd_col in picks.columns and pd.notna(row.get(eval_fwd_col))
                        else f"{row['stock_code']}({str(row.get('name', ''))[:10]})"
                    )
                    for _, row in picks.head(10).iterrows()
                ),
                "train_period": info["train_period"],
                "test_year": info["test_year"],
            }
        )

    print(
        f"[Fold {info['test_year']}] done "
        f"(rebalance_points={len(rebalance_dates)}, result_rows={len(rows)})",
        flush=True,
    )
    _fi = None
    if hasattr(model, "feature_importance"):
        try:
            _fi_df = model.feature_importance()
            _fi = dict(zip(_fi_df["feature"], _fi_df["importance"]))
        except Exception:
            pass

    return {
        "test_year": info["test_year"],
        "rows": rows,
        "sector_rows": sector_rows,
        "pick_rows": pick_rows,
        "score_frames": score_frames,
        "holdings": holdings, "tuned_holdings": tuned_holdings,
        "nav": nav, "tuned_nav": tuned_nav,
        "final_scores_tuned": prev_scores_tuned,
        "feature_importance": _fi,
        "model": model if payload["save_model"] else None,
    }


def run(args: argparse.Namespace) -> None:
    from ml.features import FeatureEngineer
    from ml.model import walk_forward_split
    from ml.models import get_model_class

    slippage_pct = getattr(args, "slippage_pct", 0.0)
    effective_buy_fee = args.buy_fee + slippage_pct
    effective_sell_fee = args.sell_fee + slippage_pct
    if getattr(args, "no_sector_neutral", False):
        args.sector_neutral_score = False
    if getattr(args, "no_cash_out", False):
        args.cash_out = False
    effective_sector_neutral = args.sector_neutral_score or args.stress_mode
    if args.stress_mode:
        effective_buy_fee = 1.0
        effective_sell_fee = 1.0

    if args.horizon <= 0:
        raise ValueError("--horizon must be >= 1")

    exec_lag = int(getattr(args, "exec_lag", 1))
    if exec_lag < 0:
        raise ValueError("--exec-lag must be >= 0")
    if args.top_n < 1 or args.portfolio_size < 0 or args.train_years < 1:
        raise ValueError("Specify a positive portfolio count and train window, and nonnegative capital")
    if not all(0 <= rate < 100 for rate in (effective_buy_fee, effective_sell_fee)):
        raise ValueError("Effective per-side fees must be between 0 and 100 percent")
    args.exec_lag = exec_lag

    exec_price = str(getattr(args, "exec_price", "open")).lower()
    if exec_price not in {"open", "close"}:
        raise ValueError("--exec-price must be one of: open, close")
    args.exec_price = exec_price

    twap_days = args.twap_days
    stop_loss_pct = args.stop_loss
    if not 0 <= twap_days <= args.horizon // 2:
        raise ValueError("TWAP buy and sell windows must be disjoint")
    if not 0 <= stop_loss_pct < 1 or (twap_days and stop_loss_pct):
        raise ValueError("Use a stop in [0,1) with single-session execution")
    if exec_lag == 0 and not twap_days:
        raise ValueError("End-of-day signals require execution on a later session")
    label_horizon = max(args.horizon, 63) if args.composite_target else args.horizon
    args.embargo_days = max(args.embargo_days, label_horizon + exec_lag)
    with closing(sqlite3.connect(args.db)) as conn:
        latest_price = conn.execute("SELECT MAX(date) FROM daily_prices").fetchone()[0]
    if not latest_price:
        raise ValueError("daily_prices is empty; load historical equity prices before backtesting")
    args.end = min(args.end or latest_price, latest_price)
    if args.holdout_start_year:
        args.end = min(args.end, f"{args.holdout_start_year - 1}1231")
    if args.end < args.start:
        raise ValueError("No prices in the requested development period")
    calendar = sessions(args.start, args.end)
    print(f"[Backtest] loading data {args.start}~{args.end} ...", flush=True)
    fe = FeatureEngineer(args.db, args.filing_availability)
    df = fe.prepare_ml_data(
        start_date=args.start,
        end_date=args.end,
        target_horizon=args.horizon,
        min_market_cap=args.min_market_cap,
        max_market_cap=getattr(args, "max_market_cap", None),
        use_cache=not args.no_cache,
        n_workers=args.workers,
    )

    if df.empty:
        print("No ML data available for the requested range.")
        return
    exclude_years = _parse_exclude_years(args.exclude_years)
    if exclude_years:
        before_rows = len(df)
        df = df[~df["date"].str[:4].isin(exclude_years)].copy()
        maturity = "composite_complete_date" if args.composite_target else "label_complete_date"
        # Keep these signal rows eligible for predictions, but never fit to excluded-year outcomes.
        for year in exclude_years:
            crosses = df.date.lt(year + "0101") & df[maturity].ge(year + "0101")
            df.loc[crosses, [maturity]] = None
            label_cols = [c for c in df if c.startswith("target_")]
            df.loc[crosses, label_cols] = np.nan
        print(
            f"[Backtest] excluded years={sorted(exclude_years)} "
            f"(rows {before_rows:,} -> {len(df):,})",
            flush=True,
        )
        if df.empty:
            print("No rows left after applying --exclude-years filter.")
            return
    # Stress-mode vol filter is applied per-fold inside _run_fold (train data only)
    # to avoid using future volatility quantiles when filtering the test universe.
    print(f"[Backtest] feature rows={len(df):,}, cols={len(df.columns)}", flush=True)

    feature_cols = [c for c in FeatureEngineer.FEATURE_COLUMNS if c in df.columns]
    _exclude = {f.strip() for f in getattr(args, "exclude_features", "").split(",") if f.strip()}
    if _exclude:
        removed = [f for f in feature_cols if f in _exclude]
        feature_cols = [f for f in feature_cols if f not in _exclude]
        print(f"[Backtest] --exclude-features: dropped {removed} ({len(feature_cols)} features remain)", flush=True)
    fwd_col = f"forward_return_{args.horizon}d"

    eval_fwd_col = f"{fwd_col}_lag{exec_lag}_{exec_price}"
    if twap_days:
        eval_fwd_col = f"{fwd_col}_twap{twap_days}"
    if stop_loss_pct:
        eval_fwd_col += f"_sl{100*stop_loss_pct:g}"

    permute_feature = getattr(args, "permute_feature", "")
    if permute_feature:
        rng = np.random.default_rng(seed=42)
        if permute_feature.lower() == "all":
            targets = [c for c in feature_cols if c in df.columns]
        else:
            targets = [f for f in permute_feature.split(",") if f.strip() in df.columns]
            unknown = [f for f in permute_feature.split(",") if f.strip() not in df.columns]
            if unknown:
                print(f"[Permutation] WARNING: unknown feature(s) skipped: {unknown}", flush=True)
        for feat in targets:
            df[feat] = df.groupby("date")[feat].transform(lambda group: rng.permutation(group.to_numpy()))
        print(
            f"[Permutation] Test 4: shuffled {len(targets)} feature(s) → "
            f"{targets if len(targets) <= 5 else str(targets[:5]) + '...'}\n"
            f"  Expected: IC ≈ 0, Sharpe ≈ 0 if these features drive signal (no leakage).",
            flush=True,
        )

    residual_rank_col = f"target_residual_rank_{args.horizon}d"
    rank_label_col = f"target_rank_label_{args.horizon}d"
    if getattr(args, "composite_target", False) and "target_composite_residual_rank" in df.columns:
        base_col = "target_composite_residual_rank"
    elif residual_rank_col in df.columns:
        base_col = residual_rank_col
    else:
        base_col = f"target_rank_{args.horizon}d"

    # Ranking objectives (lambdarank) require integer labels [0-4].
    # Regression objectives (huber, rmse, etc.) use the continuous rank [0,1] directly.
    _model_objective = get_model_class(args.model).BEST_PARAMS.get("objective", "")
    _is_ranking = _model_objective in ("lambdarank", "rank_xendcg")
    if _is_ranking and base_col in df.columns:
        df[rank_label_col] = np.clip(np.floor(df[base_col] * 5), 0, 4)
        target_col = rank_label_col
    else:
        target_col = base_col  # continuous residual rank [0,1]

    # Load benchmark index returns
    _bench_label = getattr(args, "benchmark", "kospi200")
    _bench_index_code = BENCHMARK_INDEX_MAP.get(_bench_label)
    bench_returns_by_date = {}

    splits = walk_forward_split(df, train_years=args.train_years)
    if not splits:
        print("No walk-forward splits available. Widen date range or reduce train years.")
        return

    start_index = calendar.searchsorted(splits[0][1]["date"].min())
    last_offset = args.horizon if twap_days else args.horizon + exec_lag
    windows = {}
    for i in range(start_index, len(calendar) - last_offset, args.horizon):
        dates = calendar[i:i + last_offset + 1]
        if not any(date[:4] in exclude_years for date in dates):
            windows[dates[0]] = dates
    if not windows:
        raise ValueError("No complete execution window in the evaluation period")
    schedule = list(windows)
    liquidations = set()
    for i, d in enumerate(schedule):
        if (twap_days or i == len(schedule) - 1
                or windows[d][-1] != windows[schedule[i+1]][exec_lag]):
            liquidations.add(d)
    if _bench_index_code:
        field = "opening_index" if exec_price == "open" and not twap_days else "closing_index"
        with closing(sqlite3.connect(args.db)) as conn:
            index = pd.read_sql_query(
                f"SELECT date, {field} AS price FROM index_daily_prices WHERE index_code=?",
                conn, params=(_bench_index_code,), index_col="date",
            ).price
        for d, dates in windows.items():
            entries = dates[1:1 + twap_days] if twap_days else dates[exec_lag:exec_lag+1]
            exits = dates[-twap_days:] if twap_days else dates[-1:]
            buy = 1 / (1 / index.reindex(entries).where(lambda x: x > 0)).mean(skipna=False)
            sell = index.reindex(exits).where(lambda x: x > 0).mean(skipna=False)
            bench_returns_by_date[d] = sell / buy - 1

    cpu_count = os.cpu_count() or 4
    workers = max(1, args.workers)
    split_years = [int(s[2]["test_year"]) for s in splits]

    if args.model_jobs > 0:
        model_jobs = args.model_jobs
    else:
        model_jobs = max(1, cpu_count // workers) if workers > 1 else -1

    # Resolve model params for summary
    ModelClassInfo = get_model_class(args.model)
    model_params = ModelClassInfo.BEST_PARAMS.copy()
    model_params["learning_rate"] = args.learning_rate
    model_params["n_estimators"] = args.n_estimators

    # ── Config Summary ──
    print("\n" + "=" * 70)
    print("  BACKTEST CONFIG")
    print("=" * 70)
    print(f"\n{'--- Data ---':^70}")
    print(f"  Period:           {args.start} ~ {args.end}")
    print(f"  Filing Dates:     {args.filing_availability}   Trials counted: {args.n_trials}")
    _max_cap = getattr(args, "max_market_cap", None)
    _cap_str = f"{args.min_market_cap:,} ~ {_max_cap:,}" if _max_cap else f">= {args.min_market_cap:,}"
    print(f"  Universe:         market_cap {_cap_str}")
    print(f"  Rows:             {len(df):,}   Features: {len(feature_cols)}")
    print(f"\n{'--- Model ---':^70}")
    print(f"  Type:             {args.model}")
    obj = model_params.get('objective', 'N/A')
    obj_detail = ""
    if obj == "lambdarank":
        trunc = model_params.get('lambdarank_truncation_level', 'N/A')
        obj_detail = f" (truncation={trunc}, eval_at={model_params.get('eval_at', 'N/A')})"
    elif "huber" in str(obj):
        obj_detail = f" (huber_delta={model_params.get('huber_delta', 'N/A')})"
    print(f"  Objective:        {obj}{obj_detail}")
    print(f"  Target:           {target_col}")
    print(f"  Target Source:    {base_col}")
    print(f"  LR / Estimators:  {args.learning_rate} / {args.n_estimators}")
    print(f"  Early Stop:       patience={args.patience}")
    depth = model_params.get('max_depth', 'N/A')
    print(f"  Leaves / Depth:   {model_params.get('num_leaves', 'N/A')} / max_depth={depth}")
    print(f"  Min Data/Leaf:    {model_params.get('min_data_in_leaf', 'N/A')}")
    print(f"  Feature Frac:     {model_params.get('feature_fraction', 'N/A')}")
    print(f"  Time Decay:       {args.time_decay}")
    if getattr(args, "n_seeds", 1) > 1:
        print(f"  Seed Ensemble:    {args.n_seeds}  (per-fold seed-bagged LightGBMs, averaged)")
    print(f"\n{'--- Walk-Forward ---':^70}")
    print(f"  Train Window:     {args.train_years} years (rolling)")
    print(f"  Folds:            {len(splits)}   Test Years: {split_years}")
    print(f"  Embargo:          {args.embargo_days} days")
    if exclude_years:
        print(f"  Excluded Years:   {sorted(exclude_years)}")
    print(f"\n{'--- Portfolio ---':^70}")
    print(f"  Top N:            {args.top_n}")
    print(f"  Portfolio Size:   {args.portfolio_size:,} KRW  (discrete share rounding)")
    print(f"  Rebalance/Horizon: every {args.horizon} trading days")
    _bench_display_map = {
        "universe": "universe (equal-weight)",
        "universe_cap": "universe (cap-weighted)",
    }
    _bench_display = _bench_display_map.get(_bench_label) or _bench_index_code or _bench_label
    print(f"  Benchmark:        {_bench_display}  [{_bench_label}]")
    print(f"  Buy Rank:         <= {args.buy_rank}   Hold Rank: <= {args.hold_rank}")
    _slip_str = f"  slippage={slippage_pct:.2f}%/side" if slippage_pct else ""
    print(f"  Fees:             buy={effective_buy_fee:.2f}%  sell={effective_sell_fee:.2f}%{_slip_str}")
    print(f"  Sector Neutral:   {effective_sector_neutral}")
    print(f"  Weighting:        {args.weighting}")
    cash_out_flag = getattr(args, "cash_out", False)
    print(f"  Cash-Out (20d):   {cash_out_flag}")
    print(
        "  Turnover Test:    "
        f"hold_rank<={args.turnover_test_hold_rank}, "
        f"smoothing_alpha={args.turnover_test_smoothing_alpha:.2f}"
    )
    if args.stress_mode:
        print(f"  Stress Mode:      ON (vol_exclude={args.vol_exclude_pct:.0%})")
    if exec_lag > 0 and twap_days == 0:
        print(f"  Exec Lag:         T+{exec_lag} {exec_price}  [{eval_fwd_col}]  ← Test 1")
    if stop_loss_pct > 0:
        print(f"  Stop-Loss:        {stop_loss_pct:.0%}  (next tradable fill after close trigger)")
    if twap_days > 0:
        H = args.horizon
        print(f"  TWAP:             {twap_days}d — entry avg(T+1~T+{twap_days}), exit avg(T+{H-twap_days+1}~T+{H})  [{eval_fwd_col}]")
    if getattr(args, "min_daily_value", 0) > 0:
        print(f"  Liquidity Floor:  daily_value >= {args.min_daily_value:,} KRW  ← Test 5")
    if permute_feature:
        print(f"  Permutation:      feature='{permute_feature}' (shuffled within session)  ← Test 4")
    print("=" * 70 + "\n", flush=True)

    rows = []
    sector_rows = []
    fold_payloads = [
        {
            "db": args.db, "calendar": calendar, "windows": windows,
            "schedule": [d for d in schedule if int(d[:4]) == info["test_year"]],
            "liquidations": liquidations, "benchmark": _bench_label,
            "lag": exec_lag, "basis": exec_price, "twap": twap_days,
            "train_df": train_df,
            "test_df": test_df,
            "info": info,
            "feature_cols": feature_cols,
            "target_col": target_col,
            "fwd_col": fwd_col,
            "eval_fwd_col": eval_fwd_col,
            "save_scores": args.save_scores,
            "min_daily_value": getattr(args, "min_daily_value", 0),
            "top_n": args.top_n,
            "rebalance_days": args.horizon,
            "time_decay": args.time_decay,
            "model_jobs": model_jobs,
            "buy_fee_rate": effective_buy_fee / 100.0,
            "sell_fee_rate": effective_sell_fee / 100.0,
            "learning_rate": args.learning_rate,
            "n_estimators": args.n_estimators,
            "patience": args.patience,
            "n_seeds": getattr(args, "n_seeds", 1),
            "min_market_cap": args.min_market_cap,
            "max_market_cap": getattr(args, "max_market_cap", None),
            "stress_mode": args.stress_mode,
            "vol_exclude_pct": args.vol_exclude_pct,
            "sector_neutral_score": effective_sector_neutral,
            "buy_rank": args.buy_rank,
            "hold_rank": args.hold_rank,
            "embargo_days": args.embargo_days,
            "cash_out": args.cash_out,
            "weighting": getattr(args, "weighting", "equal"),
            "bench_returns_by_date": bench_returns_by_date,
            "model_class": args.model,
            "run_turnover_test": not args.disable_turnover_test,
            "turnover_test_hold_rank": args.turnover_test_hold_rank,
            "turnover_test_smoothing_alpha": args.turnover_test_smoothing_alpha,
            "portfolio_size": args.portfolio_size,
            "stop_loss_pct": stop_loss_pct,
        }
        for train_df, test_df, info in splits
    ]

    fold_results = []
    carry = {}
    active_payloads = [p for p in fold_payloads if p["schedule"]]
    if not active_payloads:
        raise ValueError("No complete evaluation periods")
    for payload in active_payloads:
        payload["save_model"] = payload is active_payloads[-1]
        result = _run_fold({**payload, **carry})
        fold_results.append(result)
        carry = {key: result[key] for key in ("nav", "tuned_nav", "holdings", "tuned_holdings")}
        carry["prev_scores_tuned"] = result["final_scores_tuned"]

    fold_results.sort(key=lambda x: x["test_year"])
    pick_rows = []
    score_frames = []
    for res in fold_results:
        score_frames.extend(res.get("score_frames", []))
        rows.extend(res["rows"])
        sector_rows.extend(res.get("sector_rows", []))
        pick_rows.extend(res.get("pick_rows", []))

    results = pd.DataFrame(rows)
    if not results.empty:
        results = results.sort_values(["date", "test_year"]).reset_index(drop=True)
    if not results.empty:
        # ── Output folder: runs/<name>/ ────────────────────────────────────
        run_name = Path(args.output).stem   # strip any accidental .csv suffix
        run_dir  = Path("runs") / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        out_csv = run_dir / "results.csv"
        results.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"Saved detailed results to {out_csv}")


        if args.save_scores and score_frames:
            scores_df = pd.concat(score_frames, ignore_index=True)
            scores_df.to_csv(run_dir / "scores.csv", index=False, encoding="utf-8-sig")
            print(f"Saved scores to {run_dir / 'scores.csv'} ({len(scores_df)} rows)")

        if args.save_picks and pick_rows:
            picks_df = pd.DataFrame(pick_rows).sort_values(["date", "rank_pos"])
            picks_df.to_csv(run_dir / "picks.csv", index=False, encoding="utf-8-sig")
            print(f"Saved picks to {run_dir / 'picks.csv'} ({len(picks_df)} rows)")
            _generate_picks_chart(picks_df, fwd_col=eval_fwd_col, output_path=str(run_dir / "picks.png"))

    latest_model = fold_results[-1]["model"]
    if latest_model is not None:
        latest_model.metadata = {
            "min_market_cap": args.min_market_cap,
            "max_market_cap": getattr(args, "max_market_cap", None),
            "horizon": args.horizon,
            "top_n": args.top_n,
            "sector_neutral_score": effective_sector_neutral,
            "min_daily_value": getattr(args, "min_daily_value", 0),
            "backtest_end": args.end,
            "first_signal_date": active_payloads[-1]["test_df"].date.min(),
        }
        run_name = Path(args.output).stem
        run_dir  = Path("runs") / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        model_path = run_dir / "model.pkl"
        latest_model.save(str(model_path))
        print(f"Saved unified model to {model_path}")

    run_name = Path(args.output).stem
    run_dir  = Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    files = ["results.csv", "model.pkl"]
    if args.save_picks and pick_rows:
        files.append("picks.csv")
    manifest = {
        "parameters": vars(args), "features": feature_cols, "target": target_col,
        "feature_version": FeatureEngineer.CACHE_VERSION,
        "first_entry": results.period_start.iloc[0], "last_exit": results.period_end.iloc[-1],
        "periods": len(results),
        "sha256": {name: hashlib.sha256((run_dir / name).read_bytes()).hexdigest() for name in files},
    }
    (run_dir / "research_run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # ── Feature Importance (avg gain across folds) ────────────────────────
    _fi_rows = [r.get("feature_importance") for r in fold_results if r.get("feature_importance")]
    if _fi_rows:
        all_features = list(_fi_rows[0].keys())
        avg_importance = {f: sum(d.get(f, 0) for d in _fi_rows) / len(_fi_rows) for f in all_features}
        total = sum(avg_importance.values()) or 1.0
        sorted_fi = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)

        print("\n" + "=" * 70)
        print("  FEATURE IMPORTANCE (avg gain across folds)")
        print("=" * 70)
        print(f"  {'Feature':<35} {'Avg Gain%':>9}  Bar")
        print("-" * 70)
        for feat, imp in sorted_fi:
            pct = imp / total * 100
            bar = "█" * int(pct / 1.5)
            dead = "  ← dead" if pct < 0.05 else ""
            print(f"  {feat:<35} {pct:>8.2f}%  {bar}{dead}")
        print("=" * 70)

    summarize(results, sector_rows, output_path=str(run_dir / "report.png"), model=latest_model,
              n_trials=args.n_trials)

    # ── Auto-generate interactive dashboard ───────────────────────────────
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        import dashboard as _dash
        print("\n[Dashboard] Generating interactive HTML dashboard ...")
        results_dt = results.copy()
        results_dt["date"] = pd.to_datetime(results_dt["date"].astype(str).str[:8], format="%Y%m%d")

        universe_df = _dash.query_universe(
            args.db,
            results_dt["date"].dt.strftime("%Y%m%d").tolist(),
            args.min_market_cap,
        )
        picks_df = _dash.parse_top_picks(results_dt)
        sector_df_dash = pd.DataFrame(sector_rows) if sector_rows else pd.DataFrame()

        figs = {
            "cumret":        _dash.fig_cumret(results_dt),
            "3d_picks":      _dash.fig_3d_picks(picks_df),
            "3d_quintile":   _dash.fig_3d_quintile(results_dt),
            "3d_alpha":      _dash.fig_3d_risk_return(results_dt, universe_df),
            "return_dist":   _dash.fig_return_dist(results_dt),
            "ic":            _dash.fig_ic_bar(results_dt),
            "annual_sharpe": _dash.fig_annual_sharpe(results_dt),
            "drawdown":      _dash.fig_drawdown(results_dt),
            "turnover":      _dash.fig_turnover(results_dt),
            "sector":        _dash.fig_sector_bar(sector_df_dash),
        }
        html = _dash.build_html(figs, title=run_name)
        dash_path = run_dir / "dashboard.html"
        dash_path.write_text(html, encoding="utf-8")
        size_mb = dash_path.stat().st_size / 1_048_576
        print(f"[Dashboard] ✅ Saved → {dash_path}  ({size_mb:.1f} MB)")
        print(f"  open {dash_path}")
    except Exception as _e:
        print(f"[Dashboard] Warning: dashboard generation failed ({_e}). Run manually: python3 scripts/dashboard.py {run_name}")


def main() -> None:
    class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.MetavarTypeHelpFormatter):
        """Show defaults and type-based metavars in --help output."""

    parser = argparse.ArgumentParser(
        description="Run unified model backtest",
        formatter_class=HelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="lgbm",
        choices=["lgbm", "xgboost", "catboost", "dual_lgbm"],
        help="Model family",
    )
    parser.add_argument("--db", type=str, default="data/krx_stock_data.db", help="SQLite DB path")
    parser.add_argument("--start", type=str, default="20100101", help="Start date (YYYYMMDD)")
    parser.add_argument("--end", type=str, default=None, help="End date (YYYYMMDD, default: latest date in DB)")
    parser.add_argument("--horizon", type=int, default=63, help="Forward return horizon (trading days)")
    parser.add_argument(
        "--benchmark", type=str, default="kospi200",
        choices=list(BENCHMARK_INDEX_MAP.keys()),
        help="Benchmark index for performance comparison "
             "(kospi200, kospi, kosdaq, kosdaq150, universe). Default: kospi200",
    )
    parser.add_argument("--top-n", type=int, default=30, help="Portfolio size at each rebalance")
    parser.add_argument("--portfolio-size", type=int, default=100_000_000,
                        help="Portfolio size in KRW for discrete share rounding (default: 100,000,000 = 100M KRW)")
    parser.add_argument("--train-years", type=int, default=5, help="Walk-forward training window in years")
    parser.add_argument("--min-market-cap", type=int, default=500_000_000_000, help="Minimum market cap filter")
    parser.add_argument("--max-market-cap", type=int, default=None, help="Maximum market cap filter (e.g. 5000000000000 = 5T KRW, targets SMID-cap universe)")
    parser.add_argument("--time-decay", type=float, default=0.2, help="Sample time-decay strength")
    parser.add_argument("--learning-rate", type=float, default=0.005, help="Model learning rate")
    parser.add_argument("--n-estimators", type=int, default=3000, help="Max boosting rounds")
    parser.add_argument("--patience", type=int, default=300, help="Early-stopping rounds")
    parser.add_argument("--n-seeds", type=int, default=1,
        help="Seed-ensemble size: train N LightGBMs with distinct seeds per fold and average predictions (1=disabled)")
    parser.add_argument("--output", type=str, default="run",
                        help="Run name — all outputs saved to runs/<name>/ (results.csv, report.png, model.pkl, ...)")
    parser.add_argument("--model-out", type=str, default="",
                        help="(ignored) model saved to runs/<name>/model.pkl automatically")
    parser.add_argument("--workers", type=int, default=1, help="Parallel feature preparation workers; portfolio folds always run chronologically")
    parser.add_argument("--model-jobs", type=int, default=0, help="Model threads per worker (0=auto)")
    parser.add_argument("--buy-fee", type=float, default=0.05, help="Buy fee percent per trade")
    parser.add_argument("--slippage-pct", type=float, default=0.3, help="Slippage percent added to both buy and sell fees (e.g. 0.1 = 0.1%% per side). Typical SMID-cap range: 0.10-0.50%%. Default: 0.3%%")
    parser.add_argument("--sell-fee", type=float, default=0.25, help="Sell fee percent per trade")
    parser.add_argument("--stress-mode", action="store_true", help="Enable realism stress tests")
    parser.add_argument("--vol-exclude-pct", type=float, default=0.10, help="Exclude top N%% volatility names")
    parser.add_argument("--sector-neutral-score", action="store_true", default=True, help="Enable sector-neutral ranking")
    parser.add_argument("--no-sector-neutral", action="store_true", help="Disable sector-neutral ranking")
    parser.add_argument("--buy-rank", type=int, default=10, help="Buy only if rank <= threshold")
    parser.add_argument("--hold-rank", type=int, default=90, help="Hold while rank <= threshold")
    parser.add_argument("--embargo-days", type=int, default=21, help="Purged embargo gap in trading days")
    parser.add_argument("--cash-out", action="store_true", default=True, help="Enable 20d regime cash-out rule")
    parser.add_argument("--no-cash-out", action="store_true", help="Disable cash-out rule")
    parser.add_argument("--exclude-years", type=str, default="", help="Comma-separated years to remove (e.g. 2023,2024)")
    parser.add_argument("--holdout-start-year", type=int, default=0, help="Stop data, labels and execution before January 1 of this year (0 = disabled).")
    parser.add_argument("--exclude-features", type=str, default="", help="Comma-separated feature columns to drop from model (e.g. rolling_beta_60d,value_regime_boost)")
    parser.add_argument("--turnover-test-hold-rank", type=int, default=120, help="Hold-rank in turnover test variant")
    parser.add_argument("--turnover-test-smoothing-alpha", type=float, default=0.70, help="EMA alpha for turnover test")
    parser.add_argument("--disable-turnover-test", action="store_true", help="Disable turnover test variant")
    parser.add_argument("--save-picks", action="store_true", help="Save picked stocks per rebalance date to CSV")
    parser.add_argument("--save-scores", action="store_true", help="Save every eligible stock's score and return per rebalance date to scores.csv")
    parser.add_argument("--composite-target", action="store_true", help="Use composite multi-horizon target (0.4*rank_21d + 0.4*rank_42d + 0.2*rank_63d) instead of single-horizon residual rank")
    parser.add_argument("--weighting", type=str, default="equal",
                        choices=["equal", "signal", "signal_vol"],
                        help="Portfolio weighting: equal (default), signal (∝ score_rank), signal_vol (∝ score_rank / volatility_21d)")
    parser.add_argument("--no-cache", action="store_true", help="Disable feature cache")
    parser.add_argument("--filing-availability", type=str, default="strict", choices=["strict", "deadline"],
                        help="When a financial statement becomes usable. strict: after the archive was downloaded "
                             "and the filing deadline passed (no fundamentals before ~2023 with current archives). "
                             "deadline: first archive of each period counts from its filing deadline.")
    parser.add_argument("--n-trials", type=int, default=1,
                        help="Configurations tried while developing this strategy; deflates the reported Sharpe. "
                             "See docs/PREREGISTRATION.md.")
    parser.add_argument("--log-level", type=str, default="WARNING", help="Python logging level")
    # ── Stress Tests ──────────────────────────────────────────────────────
    parser.add_argument("--exec-lag", type=int, default=1,
                        help="Test 1 (Execution Lag): execute at T+N (default: 1 = next session)")
    parser.add_argument("--exec-price", type=str, default="close", choices=["open", "close"],
                        help="Execution price basis when --exec-lag > 0 (default: close)")
    parser.add_argument("--min-daily-value", type=int, default=0,
                        help="Test 5 (Liquidity): exclude stocks with daily trading value < N KRW (0=off, e.g. 10000000000 for 10B KRW)")
    parser.add_argument("--twap-days", type=int, default=0,
                        help="TWAP execution: spread buy/sell over N trading days. "
                             "entry=avg(close T+1..T+N), exit=avg(close T+H-N+1..T+H). "
                             "Suspended days (value=0) excluded. Windows must be disjoint. "
                             "Overrides --exec-lag. (0=off, e.g. 5)")
    parser.add_argument("--permute-feature", type=str, default="",
                        help="Test 4 (Feature Permutation): shuffle specified feature(s) within each session. "
                             "Use 'all' to permute every feature. Comma-separated for multiple. "
                             "If IC/Sharpe collapses → feature has real signal. "
                             "If performance maintained after 'all' → look-ahead leakage. (''=off)")
    parser.add_argument("--stop-loss", type=float, default=0.0,
                        help="Intraperiod stop-loss threshold (0=off, e.g. 0.10 = 10%%). "
                             "If a holding drops >N%% from entry during the period, "
                             "sell at the following tradable execution price and hold cash. "
                             "Requires --exec-lag >= 1.")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.WARNING))
    run(args)


if __name__ == "__main__":
    main()
