"""LightGBM ranker — the default model."""

from __future__ import annotations

from typing import Dict, List, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr as _spearmanr

from .base import BaseRanker


def _ic_eval(y_pred: np.ndarray, dataset: lgb.Dataset) -> tuple:
    """Custom eval metric: Spearman IC (higher = better rank prediction)."""
    y_true = dataset.get_label()
    if np.ptp(y_pred) == 0 or np.ptp(y_true) == 0:
        return "ic", 0.0, True
    corr = _spearmanr(y_pred, y_true).statistic
    return "ic", float(corr) if not np.isnan(corr) else 0.0, True



class LGBMRanker(BaseRanker):
    """LightGBM ranking model using LambdaRank for cross-sectional stock ranking."""

    # Default ensemble size. 1 = single model (legacy behavior). >1 trains
    # multiple boosters with distinct seeds and averages predictions to
    # damp degenerate-fold variance (e.g. 2019 best_iter=1, 2021 best_iter=22).
    n_seeds: int = 1

    BEST_PARAMS = {
        "objective": "huber",
        "metric": "huber",  # Huber for early stopping (stable) — IC logged separately via feval
        "alpha": 0.9,
        "boosting_type": "gbdt",
        # ── Tree structure ────────────────────────────────────────────────────
        "num_leaves": 7,            # kept shallow — 2^3=8 max with depth=3
        "max_depth": 3,
        # ── Regularisation (primary overfitting fix) ──────────────────────────
        "lambda_l1": 0.1,           # L1: pushes small weights to zero (feature sparsity)
        "lambda_l2": 1.0,           # L2: shrinks all leaf weights — biggest overfit reducer
        "min_gain_to_split": 0.01,  # discard splits that add < 0.01 gain (prunes noisy splits)
        "min_data_in_leaf": 1500,   # each leaf needs strong evidence to form
        # ── Stochastic subsampling (decorrelates trees) ───────────────────────
        "feature_fraction": 0.4,    # 0.5 → 0.4: sample fewer features per tree
        "bagging_fraction": 0.7,    # 0.8 → 0.7: sample fewer rows per tree
        "bagging_freq": 5,
        # ── Learning ─────────────────────────────────────────────────────────
        "learning_rate": 0.05,      # overridden to 0.005 by run_backtest.py
        "verbose": -1,
        "n_estimators": 1000,       # overridden to 3000 by run_backtest.py
        "n_jobs": -1,
        "seed": 42,
    }

    @staticmethod
    def _compute_groups(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Sort by date and compute group sizes for ranking objective."""
        sorted_df = df.sort_values("date").reset_index(drop=True)
        groups = sorted_df.groupby("date", sort=True).size().values
        return sorted_df, groups

    def _train_one(
        self,
        params: Dict,
        train_data: lgb.Dataset,
        val_data: Optional[lgb.Dataset],
        verbose: bool,
    ) -> lgb.Booster:
        callbacks = []
        if verbose:
            callbacks.append(lgb.log_evaluation(period=100))
        if val_data is not None:
            callbacks.append(lgb.early_stopping(self.patience, first_metric_only=True, verbose=verbose))
            return lgb.train(
                params, train_data,
                num_boost_round=params.get("n_estimators", 3000),
                valid_sets=[val_data],
                feval=_ic_eval,
                callbacks=callbacks,
            )
        return lgb.train(
            params, train_data,
            num_boost_round=params.get("n_estimators", 3000),
            callbacks=callbacks or None,
        )

    def train(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        params: Optional[Dict] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "LGBMRanker":
        params = params or self.BEST_PARAMS.copy()
        is_ranking = params.get("objective") in ("lambdarank", "rank_xendcg")

        # Sort by date and compute groups for ranking objectives
        if is_ranking:
            train_df, train_groups = self._compute_groups(train_df)
        else:
            train_groups = None

        X_train = train_df[self.feature_cols].to_numpy()
        y_train = train_df[self.target_col].to_numpy()
        time_weight = self._calculate_time_weights(train_df)
        if sample_weight is not None and time_weight is not None:
            weight = sample_weight * time_weight
            weight = weight / weight.mean()
        elif sample_weight is not None:
            weight = sample_weight
        else:
            weight = time_weight

        has_val = val_df is not None and len(val_df) > 0
        X_val = y_val = val_groups = None
        if has_val:
            if is_ranking:
                val_df, val_groups = self._compute_groups(val_df)
            else:
                val_groups = None
            X_val = val_df[self.feature_cols].to_numpy()
            y_val = val_df[self.target_col].to_numpy()

        n = max(1, int(self.n_seeds))
        base_seed = int(params.get("seed", 42))
        boosters: List[lgb.Booster] = []
        for i in range(n):
            if n == 1:
                seed_params = params  # legacy path: identical to single-model behavior
            else:
                seed_params = dict(params)
                # Distinct seeds for every source of stochasticity so the
                # boosters are decorrelated, not just identically retrained.
                seed_params["seed"] = base_seed + i * 1000
                seed_params["bagging_seed"] = base_seed + i * 1000 + 1
                seed_params["feature_fraction_seed"] = base_seed + i * 1000 + 2
                seed_params["data_random_seed"] = base_seed + i * 1000 + 3
                print(f"  [Seed {i+1}/{n}] training...", flush=True)
            # Fresh Dataset per seed — LightGBM bakes data_random_seed into the
            # Dataset on first train() call and refuses to change it afterward.
            train_data = lgb.Dataset(
                X_train, label=y_train, weight=weight,
                feature_name=self.feature_cols, group=train_groups,
            )
            val_data = None
            if has_val:
                val_data = lgb.Dataset(
                    X_val, label=y_val, reference=train_data, group=val_groups,
                )
            booster = self._train_one(seed_params, train_data, val_data, verbose=(i == 0))
            boosters.append(booster)
            if n > 1:
                print(
                    f"  [Seed {i+1}/{n}] done (best_iter={getattr(booster, 'best_iteration', '?')})",
                    flush=True,
                )

        self.models = boosters
        self.model = boosters[0]  # back-compat: feature_importance, num_trees, etc.

        self.logger.info(
            "Trained LGBMRanker with %s samples (ensemble size=%d)", len(train_df), n,
        )
        return self

    def _predict_one(self, booster: lgb.Booster, X: np.ndarray, swa: bool) -> np.ndarray:
        if not swa:
            return booster.predict(X)
        n = booster.best_iteration  # 1-indexed in LightGBM 4.x
        total = booster.num_trees()
        # Average three checkpoints along the gradient path.
        # At degenerate best_iter (e.g. 23): averages [1, 23, 73] —
        # pulls the prediction toward a slightly more trained state
        # without relying on a single noisy stopping point.
        iters = sorted({max(1, n - 50), n, min(total, n + 50)})
        return np.mean(
            [booster.predict(X, num_iteration=i) for i in iters], axis=0
        )

    def predict(self, df: pd.DataFrame, swa: bool = False) -> np.ndarray:
        boosters = getattr(self, "models", None) or ([self.model] if self.model is not None else [])
        if not boosters:
            raise ValueError("Model not trained. Call train() first.")
        X = df[self.feature_cols].to_numpy()
        if len(boosters) == 1:
            return self._predict_one(boosters[0], X, swa)
        # Ensemble: average predictions across all seed boosters.
        preds = [self._predict_one(b, X, swa) for b in boosters]
        return np.mean(preds, axis=0)

    def feature_importance(self) -> pd.DataFrame:
        boosters = getattr(self, "models", None) or ([self.model] if self.model is not None else [])
        if not boosters:
            raise ValueError("Model not trained.")
        # Average gain importance across the ensemble.
        gains = np.mean(
            [b.feature_importance(importance_type="gain") for b in boosters], axis=0,
        )
        return (
            pd.DataFrame({"feature": self.feature_cols, "importance": gains})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
