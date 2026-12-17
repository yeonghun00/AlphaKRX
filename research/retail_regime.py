#!/usr/bin/env python3
"""Retail-regime tests (H2, H3): are the model's bottom-bucket losses and the value signal stronger in
stocks with a high retail share of trading? Spec: docs/superpowers/specs/2026-12-12-avoid-list-retail-regime-design.md

    python3 research/retail_regime.py     # needs runs/prereg_scores2_{deadline,strict}/scores.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.backtest.stats import compute_stat_significance  # noqa: E402

MIN_STOCKS = 30  # a date with fewer stocks cannot form three terciles worth comparing


def tercile(df: pd.DataFrame, col: str) -> pd.Series:
    """0 (low), 1, 2 (high) of `col` within each date; NaN on dates with fewer than MIN_STOCKS non-null values."""
    def one(x):
        x = x.dropna()
        if len(x) < MIN_STOCKS:
            return pd.Series(np.nan, index=x.index)
        return pd.Series(np.floor(x.rank(method="first") * 3 / (len(x) + 1)), index=x.index)
    return df.groupby("date", group_keys=False)[col].apply(one).reindex(df.index)


def hac(series: pd.Series) -> tuple[float, float, float]:
    """Mean, Newey-West t and p of a per-period series (the engine's own HAC, via compute_stat_significance)."""
    s = series.dropna()
    frame = pd.DataFrame({"portfolio_return": s.to_numpy(), "benchmark_return": 0.0,
                          "period_start": 20130101, "period_end": 20130102, "year": 2013})
    sig = compute_stat_significance({}, frame)
    return float(s.mean()), float(sig["nw_tstat"]), float(sig["nw_pval"])


def regime_gaps(scores: pd.DataFrame, share_col: str = "ind_share_20") -> pd.DataFrame:
    """Per date and retail tercile: mean passive return of the model's worst decile (over the whole date)
    minus the mean return of all stocks in that tercile. `diff` is high minus low; H2 predicts it is negative."""
    s = scores.copy()
    s["terc"] = tercile(s, share_col)
    rows = []
    for date, day in s.groupby("date"):
        k = max(int(len(day) * 0.10), 1)
        bottom = day.nsmallest(k, "score_rank")
        gap = {}
        for t, name in enumerate(("low", "mid", "high")):
            members, worst = day[day.terc == t], bottom[bottom.terc == t]
            gap[name] = worst.passive_return.mean() - members.passive_return.mean() if len(worst) and len(members) else np.nan
        rows.append({"date": date, **gap})
    out = pd.DataFrame(rows).set_index("date")
    out["diff"] = out["high"] - out["low"]
    return out


def interaction_slope(panel: pd.DataFrame, a: str, b: str, controls: list[str]) -> tuple[float, float]:
    """Fama-MacBeth mean slope and t of the a x b rank interaction on the return rank, with log size and controls."""
    slopes = []
    for _, x in panel.dropna(subset=[a, b, *controls]).groupby("date"):
        if len(x) < 50:
            continue
        ra, rb = x[a].rank(pct=True) - 0.5, x[b].rank(pct=True) - 0.5
        cols = [ra, rb, ra * rb, np.log(x.market_cap), *[x[c] for c in controls]]
        X = np.column_stack([np.ones(len(x))] + [c.rank(pct=True) - 0.5 if i > 2 else c for i, c in enumerate(cols)])
        slopes.append(np.linalg.lstsq(X, x.ret.rank(pct=True) - 0.5, rcond=None)[0][3])
    s = pd.Series(slopes)
    return float(s.mean()), float(s.mean() / s.std(ddof=1) * np.sqrt(len(s)))


def main():
    from research.alpha_screen import CONTROLS
    panel = pd.read_parquet(ROOT / "data/alpha_panel.parquet")
    lines = ["", "## G2: retail regime (H2, H3)", "",
             "Terciles of `ind_share_20` within each date. Gap = model's worst-decile mean return minus the "
             "tercile's mean return, per 42-session period; `diff` = high minus low, H2 predicts negative. "
             "H3: Fama-MacBeth slope of `value_combo` rank x `ind_share_20` rank, H3 predicts positive. Exploratory.", ""]
    rows = []
    for mode in ("deadline", "strict"):
        scores = pd.read_csv(ROOT / f"runs/prereg_scores2_{mode}/scores.csv", dtype={"date": str, "stock_code": str},
                             encoding="utf-8-sig")
        scores = scores.merge(panel[["date", "stock_code", "ind_share_20"]].assign(date=lambda d: d.date.astype(str)),
                              on=["date", "stock_code"], how="left")
        gaps = regime_gaps(scores)
        m, t, p = hac(gaps["diff"])
        rows.append({"mode": mode, "gap_low": gaps.low.mean(), "gap_mid": gaps.mid.mean(), "gap_high": gaps.high.mean(),
                     "diff_mean": m, "diff_nw_t": t, "diff_nw_p": p, "dates": int(gaps["diff"].notna().sum()),
                     "share_missing": scores.ind_share_20.isna().mean()})
    h3m, h3t = interaction_slope(panel.assign(date=panel.date.astype(str)), "value_combo", "ind_share_20", CONTROLS)
    lines += [pd.DataFrame(rows).to_markdown(index=False, floatfmt=".4f"), "",
              f"H3 interaction slope {h3m:.4f}, FM t {h3t:.2f} (`data/alpha_panel.parquet`).", ""]
    with open(ROOT / "runs/avoid_list.md", "a") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
