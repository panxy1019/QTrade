"""Pickleable Qlib Models with the reviewed CPU, fixed-round, train-only recipes.

Qlib's TrainerR calls ``fit``.  These classes deliberately do not construct a
Trainer, Recorder or a portfolio.  The old model recipe and safe export formats
are numerical compatibility adapters, rather than a second task lifecycle.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qlib.model.base import Model  # type: ignore[import-not-found]

from . import components


def native_model(algorithm: str) -> Any:
    """Construct only a registered recipe, including importable optional models."""
    return components.model(algorithm).adapter.create()


def load_native(root: Path, algorithm: str, feature_count: int) -> Any:
    return components.model(algorithm).adapter.load(root, feature_count)


class TrainOnlyModel(Model):  # type: ignore[misc]
    """One importable wrapper around the code-reviewed numerical recipes."""

    def __init__(self, algorithm: str, frozen_model_root: str | None = None) -> None:
        components.model(algorithm)
        self.algorithm = algorithm
        self.frozen_model_root = frozen_model_root
        self.native: Any = None
        self.history: dict[str, Any] = {}
        self.fit_called = False

    def fit(self, dataset: Any, reweighter: Any = None, **kwargs: Any) -> TrainOnlyModel:
        if reweighter is not None or kwargs:
            raise ValueError("QLIB_CORE_UNREVIEWED_FIT_ARGUMENTS")
        if self.native is not None:
            raise ValueError("QLIB_CORE_MODEL_ALREADY_INITIALIZED")
        if self.frozen_model_root is not None:
            from .runner import verify_frozen

            root = Path(self.frozen_model_root)
            verify_frozen(root, dataset.identity, dataset.spec["frozen_model_id"])
            self.native = load_native(root, self.algorithm, len(dataset.feature_spec["factor_ids"]))
        else:
            self.native = native_model(self.algorithm)
            components.fit_model(self.algorithm, self.native, dataset.training, self.history)
            self.fit_called = True
        return self

    def predict(self, dataset: Any, segment: Any = "test") -> Any:
        if self.native is None:
            raise ValueError("QLIB_CORE_MODEL_NOT_FITTED")
        return components.model(self.algorithm).adapter.predict(self.native, dataset, segment)
