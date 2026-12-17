from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


def elapsed_years(results):
    if {"period_start", "period_end"}.issubset(results):
        start = pd.to_datetime(results.period_start.astype(str), format="%Y%m%d").min()
        end = pd.to_datetime(results.period_end.astype(str), format="%Y%m%d").max()
        return max((end - start).days, 1) / 365.2425
    return max(results["year"].nunique(), 1)


def deflated_sharpe(returns, n_trials: int = 1, trial_sharpe_var: float | None = None) -> tuple[float, float]:
    """Probability that the true per-period Sharpe beats the best of n_trials lucky draws.

    Bailey & López de Prado (2014). Without a measured spread of the trials' Sharpe ratios,
    their variance is the null sampling variance 1/(T-1). Returns (probability, per-period benchmark).
    n_trials=1 gives the probabilistic Sharpe ratio against zero.
    """
    r = pd.Series(returns, dtype=float).dropna().to_numpy()
    t = len(r)
    if t < 3 or r.std(ddof=1) <= 1e-12 * max(abs(r.mean()), 1e-12):
        return np.nan, np.nan
    sr = r.mean() / r.std(ddof=1)
    var = trial_sharpe_var if trial_sharpe_var is not None else 1 / (t - 1)
    sr0 = 0.0
    if n_trials > 1:
        g = np.euler_gamma
        norm = scipy_stats.norm
        sr0 = np.sqrt(var) * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * np.e)))
    spread = 1 - scipy_stats.skew(r) * sr + (scipy_stats.kurtosis(r, fisher=False) - 1) / 4 * sr ** 2
    if spread <= 0:
        return np.nan, float(sr0)
    return float(scipy_stats.norm.cdf((sr - sr0) * np.sqrt(t - 1) / np.sqrt(spread))), float(sr0)


def compute_core_stats(results: pd.DataFrame, n_trials: int = 1) -> dict:
    """Compute all backtest statistics from results DataFrame."""
    s = {}
    s["n_rebalances"] = len(results)
    s["n_years"] = max(results["year"].nunique(), 1)

    s["total_return"] = (1.0 + results["portfolio_return"]).prod() - 1.0
    s["benchmark_return"] = (1.0 + results["benchmark_return"]).prod() - 1.0
    s["alpha"] = s["total_return"] - s["benchmark_return"]

    cum = (1.0 + results["portfolio_return"]).cumprod()
    drawdown = cum / cum.cummax().clip(lower=1.0) - 1.0
    s["max_dd"] = float(drawdown.min())
    s["cum_portfolio"] = cum
    s["cum_benchmark"] = (1.0 + results["benchmark_return"]).cumprod()
    s["drawdown"] = drawdown

    uw = 0
    max_uw = 0
    for flag in (drawdown < 0).tolist():
        uw = uw + 1 if flag else 0
        max_uw = max(max_uw, uw)
    s["max_underwater"] = max_uw

    s["elapsed_years"] = elapsed_years(results)
    rebals_per_year = len(results) / s["elapsed_years"]
    s["ann_vol"] = float(results["portfolio_return"].std() * np.sqrt(rebals_per_year))
    s["ann_return"] = (1.0 + s["total_return"]) ** (1.0 / s["elapsed_years"]) - 1.0
    s["sharpe"] = results.portfolio_return.mean() * rebals_per_year / s["ann_vol"] if s["ann_vol"] > 0 else np.nan
    s["calmar"] = s["ann_return"] / abs(s["max_dd"]) if s["max_dd"] < 0 else np.nan

    wins = results[results["alpha"] > 0]["alpha"]
    losses = results[results["alpha"] <= 0]["alpha"]
    s["hit_rate"] = float((results["alpha"] > 0).mean())
    s["avg_win"] = float(wins.mean()) if len(wins) > 0 else 0.0
    s["avg_loss"] = float(losses.mean()) if len(losses) > 0 else 0.0
    total_profit = float(wins.sum()) if len(wins) > 0 else 0.0
    total_loss = float(losses.abs().sum()) if len(losses) > 0 else 0.0
    s["profit_factor"] = total_profit / total_loss if total_loss > 0 else np.inf
    s["win_loss_ratio"] = abs(s["avg_win"] / s["avg_loss"]) if s["avg_loss"] != 0 else np.inf

    if "ic_spearman" in results.columns:
        s["ic_mean"] = float(results["ic_spearman"].mean())
        ic_std = float(results["ic_spearman"].std())
        s["ic_ir"] = s["ic_mean"] / ic_std if ic_std > 0 else np.nan
    else:
        s["ic_mean"] = np.nan
        s["ic_ir"] = np.nan

    up_mask = results["benchmark_return"] > 0
    down_mask = results["benchmark_return"] < 0
    if up_mask.sum() > 0:
        s["up_capture"] = float(results.loc[up_mask, "portfolio_return"].mean() / results.loc[up_mask, "benchmark_return"].mean())
    else:
        s["up_capture"] = np.nan
    if down_mask.sum() > 0:
        s["down_capture"] = float(results.loc[down_mask, "portfolio_return"].mean() / results.loc[down_mask, "benchmark_return"].mean())
    else:
        s["down_capture"] = np.nan

    s["rolling_sharpe_12"] = (
        results["portfolio_return"].rolling(12).mean()
        / results["portfolio_return"].rolling(12).std().replace(0, np.nan)
        * np.sqrt(rebals_per_year)
    )

    cov_window = 12
    port_r = results["portfolio_return"]
    bench_r = results["benchmark_return"]
    roll_cov = port_r.rolling(cov_window).cov(bench_r)
    roll_var = bench_r.rolling(cov_window).var()
    s["rolling_beta"] = (roll_cov / roll_var.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    s["overall_beta"] = float(port_r.cov(bench_r) / bench_r.var()) if bench_r.var() > 0 else np.nan

    s["avg_turnover"] = float(results["turnover"].mean()) if "turnover" in results.columns else np.nan
    s["total_tx_cost"] = float(results["transaction_cost"].sum()) if "transaction_cost" in results.columns else np.nan
    s["avg_cash_drag"] = float(results["cash_drag_pct"].mean()) if "cash_drag_pct" in results.columns else np.nan
    s["avg_sl_triggered"] = float(results["sl_triggered_rate"].mean()) if "sl_triggered_rate" in results.columns and results["sl_triggered_rate"].gt(0).any() else 0.0

    annual = results.groupby("year").agg(
        ann_port=("portfolio_return", lambda x: (1 + x).prod() - 1),
        ann_bench=("benchmark_return", lambda x: (1 + x).prod() - 1),
        ann_vol=("portfolio_return", lambda x: x.std() * np.sqrt(rebals_per_year)),
    )
    annual["ann_alpha"] = annual["ann_port"] - annual["ann_bench"]
    annual["ann_sharpe"] = results.groupby("year").portfolio_return.mean() * rebals_per_year / annual["ann_vol"].replace(0, np.nan)
    s["annual"] = annual

    if {"q1_ret", "q2_ret", "q3_ret", "q4_ret", "q5_ret"}.issubset(results.columns):
        s["q_means"] = results[["q1_ret", "q2_ret", "q3_ret", "q4_ret", "q5_ret"]].mean()
        s["q_mono"] = bool(
            s["q_means"]["q5_ret"] > s["q_means"]["q4_ret"] > s["q_means"]["q3_ret"]
            > s["q_means"]["q2_ret"] > s["q_means"]["q1_ret"]
        )
    else:
        s["q_means"] = None
        s["q_mono"] = False

    s["sig"] = compute_stat_significance(s, results, n_trials)

    return s


def compute_stat_significance(s: dict, results: pd.DataFrame, n_trials: int = 1) -> dict:
    """Compute statistical significance metrics for the backtest."""
    sig: dict = {}
    port_r = results["portfolio_return"].dropna()
    sig["n_trials"] = n_trials
    sig["dsr"], sr0 = deflated_sharpe(port_r, n_trials)
    sig["dsr_hurdle_sharpe"] = sr0 * np.sqrt(len(port_r) / elapsed_years(results)) if pd.notna(sr0) else np.nan
    alpha_r = (results.portfolio_return - results.benchmark_return).dropna()
    n = len(alpha_r)
    rebals_per_year = len(port_r) / elapsed_years(results)
    if n > 1:
        mean = alpha_r.mean()
        demeaned = (alpha_r - mean).to_numpy()
        lags = min(n - 1, max(1, int(np.ceil(4 * (n / 100) ** (2 / 9)))))
        variance = demeaned @ demeaned / n
        for lag in range(1, lags + 1):
            variance += 2 * (1 - lag / (lags + 1)) * (demeaned[lag:] @ demeaned[:-lag]) / n
        for name, se in (("ols", alpha_r.std() / np.sqrt(n)),
                         ("nw", np.sqrt(max(0, variance) / n))):
            t = mean / se if se > 0 else np.nan
            sig[name + "_tstat"] = t
            sig[name + "_pval"] = 2 * scipy_stats.t.sf(abs(t), df=n-1)
        sig["nw_lags"] = lags

    if "ic_spearman" in results.columns:
        ic_series = results["ic_spearman"].dropna()
        ic_n = len(ic_series)
        ic_ir = s.get("ic_ir", np.nan)
        if pd.notna(ic_ir) and ic_n > 1:
            ic_tstat = float(ic_ir) * np.sqrt(ic_n)
            ic_pval = 2.0 * float(scipy_stats.t.sf(abs(ic_tstat), df=ic_n - 1))
        else:
            ic_tstat = np.nan
            ic_pval = np.nan
        sig["ic_tstat"] = ic_tstat
        sig["ic_pval"] = ic_pval
    else:
        sig["ic_tstat"] = np.nan
        sig["ic_pval"] = np.nan

    # Circular moving-block bootstrap preserves local dependence between adjacent periods.
    rng = np.random.default_rng(42)
    values = port_r.to_numpy()
    if len(values) > 1:
        block = max(1, round(len(values) ** (1/3)))
        starts = rng.integers(len(values), size=(2000, int(np.ceil(len(values)/block))))
        indices = (starts[:, :, None] + np.arange(block)) % len(values)
        draws = values[indices.reshape(len(starts), -1)[:, :len(values)]]
        std = draws.std(axis=1, ddof=1)
        valid = std > 0
        if valid.any():
            sharpes = draws[valid].mean(axis=1) / std[valid] * np.sqrt(rebals_per_year)
            sig["sharpe_ci_lower"], sig["sharpe_ci_upper"] = np.percentile(sharpes, [2.5, 97.5])
    sig["binom_pval"] = scipy_stats.binomtest(int((alpha_r > 0).sum()), n, 0.5,
                                              alternative="greater").pvalue if n else np.nan
    return sig


def compute_performance(returns: pd.Series, years: pd.Series | None = None, *, periods_per_year=None) -> dict:
    """Compute annualized return/vol/sharpe for a return series."""
    r = returns.dropna()
    if r.empty:
        return {"total_return": np.nan, "ann_return": np.nan, "ann_vol": np.nan, "sharpe": np.nan}

    if years is not None:
        y = years.loc[r.index]
        n_years = max(int(y.nunique()), 1)
    else:
        n_years = 1
    rebals_per_year = periods_per_year or max(len(r) / n_years, 1)
    n_years = len(r) / rebals_per_year

    total_return = float((1.0 + r).prod() - 1.0)
    ann_return = float((1.0 + total_return) ** (1.0 / n_years) - 1.0)
    ann_vol = float(r.std() * np.sqrt(rebals_per_year))
    sharpe = r.mean() * rebals_per_year / ann_vol if ann_vol > 0 else np.nan
    return {
        "total_return": total_return,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
    }


def parse_exclude_years(raw: str) -> set[str]:
    years: set[str] = set()
    if not raw:
        return years
    for token in raw.split(","):
        t = token.strip()
        if len(t) == 4 and t.isdigit():
            years.add(t)
    return years
