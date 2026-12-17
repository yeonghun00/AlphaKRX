#!/usr/bin/env python3
"""Avoid-list test: equal-weighted eligible universe minus the model's predicted worst bucket.

Step 0 (gross, no rerun) reads per-period bucket returns from the preregistered runs.
Spec: docs/superpowers/specs/2026-12-12-avoid-list-retail-regime-design.md

    python3 research/avoid_list.py     # writes runs/avoid_list.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.backtest.stats import compute_stat_significance, deflated_sharpe  # noqa: E402

N_TRIALS = 98  # 95 model trials + 3 from the 2026-12-12 ledger entry
BUCKET = {0.10: "bottom_decile_return", 0.20: "q1_ret"}


def avoid_active(results: pd.DataFrame, cut: float = 0.10) -> pd.DataFrame:
    """Gross return of (universe minus worst `cut` bucket). Benchmark is the equal-weighted universe,
    so universe = (1-cut)*kept + cut*bucket, giving kept = (bench - cut*bucket) / (1-cut)."""
    if cut not in BUCKET:
        raise ValueError(f"cut must be one of {sorted(BUCKET)}")
    cols = ["period_start", "benchmark_return", BUCKET[cut]]
    r = results[cols].dropna().copy()
    r["portfolio_return"] = (r.benchmark_return - cut * r[BUCKET[cut]]) / (1 - cut)
    r["active"] = r.portfolio_return - r.benchmark_return
    return r[["period_start", "portfolio_return", "benchmark_return", "active"]].reset_index(drop=True)


def avoid_portfolio(scores: pd.DataFrame, cut: float = 0.10) -> pd.DataFrame:
    """Per date: hold every eligible stock except the `cut` fraction with the lowest score_rank
    (same rule as the engine's bottom_decile_return: nsmallest of max(int(n*cut), 1)).
    Returns, per date, portfolio and benchmark return, set sizes and how many names changed status."""
    rows, previous = [], None
    for date, day in scores.sort_values("date").groupby("date", sort=True):
        k = max(int(len(day) * cut), 1)
        excluded = set(day.nsmallest(k, "score_rank").stock_code)
        kept = day[~day.stock_code.isin(excluded)]
        entered = len(excluded - previous) if previous is not None else 0
        left = len(previous - excluded) if previous is not None else 0
        rows.append({"date": date, "portfolio_return": kept.passive_return.mean(),
                     "benchmark_return": day.passive_return.mean(), "n_held": len(kept),
                     "n_excluded": k, "entered_excl": entered, "left_excl": left,
                     "turnover": (entered + left) / len(day)})
        previous = excluded
    return pd.DataFrame(rows)


def net_active(portfolio: pd.DataFrame, buy_fee: float = 0.0005, sell_fee: float = 0.0025,
               slippage: float = 0.003) -> pd.Series:
    """Active return after charging only the trades the exclusion rule causes: selling names that enter the
    excluded set and buying back names that leave it, each as a fraction of the kept portfolio. The benchmark's
    own equal-weight rebalancing is not charged to either side (same drift trades), see the plan ruling."""
    cost = (portfolio.entered_excl * (sell_fee + slippage) + portfolio.left_excl * (buy_fee + slippage)) / portfolio.n_held
    return portfolio.portfolio_return - portfolio.benchmark_return - cost


def summarize(frame: pd.DataFrame, n_trials: int = N_TRIALS) -> dict:
    # significance is computed on `active` (so net-of-cost series are tested, not the gross ones)
    frame = frame.assign(portfolio_return=frame.benchmark_return + frame.active,
                         period_end=frame.period_start, year=frame.period_start.astype(str).str[:4])
    sig = compute_stat_significance({}, frame, n_trials)
    half = len(frame) // 2
    per_year = len(frame) / (len(frame) * 42 / 252)
    return {"n": len(frame), "mean_active": frame.active.mean(), "ann_active": frame.active.mean() * per_year,
            "nw_tstat": sig["nw_tstat"], "nw_pval": sig["nw_pval"], "dsr_total": sig["dsr"],
            "dsr_active": deflated_sharpe(frame.active, n_trials)[0],
            "first_half": frame.active[:half].mean(), "second_half": frame.active[half:].mean(),
            "hit_rate": (frame.active > 0).mean()}


def full_score_section(prefix: str = "prereg_scores2") -> list[str]:
    """G1 on full-universe scores: gross and net of the engine's costs, positions and KRW per position."""
    rows = []
    for mode in ("deadline", "strict"):
        scores = pd.read_csv(ROOT / f"runs/{prefix}_{mode}/scores.csv", dtype={"date": str, "stock_code": str},
                             encoding="utf-8-sig")
        for cut in (0.05, 0.10, 0.20):
            p = avoid_portfolio(scores, cut)
            p["period_start"] = p.date.astype(int)
            for label, active in (("gross", p.portfolio_return - p.benchmark_return), ("net", net_active(p))):
                r = summarize(p.assign(active=active)[["period_start", "portfolio_return", "benchmark_return", "active"]])
                rows.append({"mode": mode, "cut": cut, "basis": label, "ann_active": r["ann_active"],
                             "nw_t": r["nw_tstat"], "nw_p": r["nw_pval"], "dsr_active": r["dsr_active"],
                             "hit_rate": r["hit_rate"], "positions": p.n_held.mean(),
                             "krw_per_position": 1e8 / p.n_held.mean(), "turnover": p.turnover.mean()})
    return ["", f"## G1 on full-universe scores (`{prefix}`): the binding test", "",
            "Cut 10% is primary and fixed; 5% and 20% are robustness only. Net charges only the trades the "
            "exclusion rule causes. DSR on the active series at 98 trials.", "",
            pd.DataFrame(rows).to_markdown(index=False, floatfmt=".4f"), ""]


def main():
    rows = []
    for mode in ("deadline", "strict"):
        results = pd.read_csv(ROOT / f"runs/prereg_{mode}/results.csv", encoding="utf-8-sig")
        for cut in BUCKET:
            rows.append({"mode": mode, "cut": cut, **summarize(avoid_active(results, cut))})
    table = pd.DataFrame(rows)
    pd.options.display.float_format = "{:.4f}".format
    print(table.to_string(index=False))
    out = ROOT / "runs/avoid_list.md"
    out.write_text("# Avoid-list test\n\n## Step 0: gross, from preregistered results.csv\n\n"
                   "Active = (universe minus worst bucket) minus equal-weighted universe, per 42-session period, "
                   "before costs. `ann_active` = mean x 6 periods/year. NW = Newey-West. `dsr_total` deflates the Sharpe of the avoid-list's total return (mostly market beta, so harsh); `dsr_active` deflates the active series (the right yardstick for a signal). Both at 98 trials.\n\n"
                   + table.to_markdown(index=False, floatfmt=".4f") + "\n")


if __name__ == "__main__":
    main()
