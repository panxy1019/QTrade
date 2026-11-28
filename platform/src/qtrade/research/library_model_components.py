"""Narrow Qlib Model interface for installed sklearn ElasticNet; no new dependencies."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from qlib.model.base import Model  # type: ignore[import-not-found]
from sklearn.linear_model import ElasticNet  # type: ignore[import-not-found]


class ElasticNetModel(Model):  # type: ignore[misc]
    """Train only DatasetH's learning train view; infer without labels or fitting."""

    def __init__(self) -> None:
        self.coef_: Any = None
        self.intercept_ = 0.0
        self.n_iter_ = 0
        self.dual_gap_ = 0.0

    def fit(self, dataset: Any, reweighter: Any = None) -> ElasticNetModel:
        if reweighter is not None:
            raise ValueError("LIBRARY_ELASTICNET_REWEIGHTING_NOT_SUPPORTED")
        frame = dataset.prepare("train", col_set=["feature", "label"], data_key="learn")
        x, y = frame["feature"].to_numpy(), frame["label"].to_numpy().reshape(-1)
        if not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("LIBRARY_ELASTICNET_INVALID_TRAINING_VALUES")
        model = ElasticNet(
            alpha=0.0001,
            l1_ratio=0.5,
            max_iter=5000,
            tol=1e-6,
            fit_intercept=True,
            random_state=20261030,
            selection="cyclic",
        )
        model.fit(x, y)
        self.coef_, self.intercept_ = model.coef_.copy(), float(model.intercept_)
        self.n_iter_, self.dual_gap_ = int(model.n_iter_), float(model.dual_gap_)
        return self

    def predict(self, dataset: Any, segment: Any = "test") -> Any:
        if self.coef_ is None:
            raise ValueError("LIBRARY_ELASTICNET_NOT_FITTED")
        features = dataset.prepare(segment, col_set="feature", data_key="infer")
        return pd.Series(features.to_numpy() @ self.coef_ + self.intercept_, index=features.index)
