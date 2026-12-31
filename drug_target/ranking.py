"""XGBoost ranking model that prioritises therapeutic targets within an indication.

Targets are only ever compared against other candidates for the same disease, so
this is a learning-to-rank problem with one group per indication rather than a
regression over a flat table. Ranking the whole table at once would let a model
win by learning which diseases have well-studied targets, which is not the
question being asked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xgboost as xgb


@dataclass
class RankerResult:
    booster: xgb.Booster
    feature_names: list[str]

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        dmatrix = xgb.DMatrix(matrix, feature_names=self.feature_names)
        return np.asarray(self.booster.predict(dmatrix), dtype=float)

    def gains(self) -> dict[str, float]:
        """Total gain per feature, normalised to sum to one."""
        raw = self.booster.get_score(importance_type="total_gain")
        total = sum(raw.values()) or 1.0
        return {name: value / total for name, value in sorted(raw.items(), key=lambda kv: -kv[1])}


def train_ranker(
    features: np.ndarray,
    labels: np.ndarray,
    groups: list[int],
    feature_names: list[str],
    rounds: int = 180,
    max_depth: int = 5,
    learning_rate: float = 0.09,
    seed: int = 13,
) -> RankerResult:
    dtrain = xgb.DMatrix(features, label=labels, feature_names=feature_names)
    dtrain.set_group(groups)
    params = {
        "objective": "rank:ndcg",
        "eval_metric": "ndcg@10",
        "eta": learning_rate,
        "max_depth": max_depth,
        "min_child_weight": 4,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "lambda": 1.4,
        "seed": seed,
        # Single-threaded on purpose. With more than one thread XGBoost builds
        # its histograms in whatever order the threads finish, and the
        # floating-point accumulation order changes with it, so the same command
        # returns slightly different numbers on each run. The models here are
        # small and the determinism is worth far more than the seconds lost.
        "nthread": 1,
        "tree_method": "exact",
    }
    booster = xgb.train(params, dtrain, num_boost_round=rounds)
    return RankerResult(booster=booster, feature_names=feature_names)
