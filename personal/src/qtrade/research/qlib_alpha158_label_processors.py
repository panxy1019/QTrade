"""Train-scoped native label transform for the one predeclared Alpha158 recipe."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_native = import_module("qlib.data.dataset.processor")


class TrainOnlyCSZScoreNorm(_native.Processor):  # type: ignore[misc,name-defined]
    """Invoke Qlib's stateless CSZScoreNorm on purged training rows only.

    Holdout labels remain raw even in the handler's learning view. The processor
    has no fitted statistics, never calls a native fit method and never replaces
    undefined cross sections with zero. Feature values are untouched.
    """

    def __init__(self, train_start: str, train_end: str) -> None:
        self.train_start = train_start
        self.train_end = train_end
        self.native = _native.CSZScoreNorm(fields_group="label", method="zscore")

    def __call__(self, df: Any) -> Any:
        days = df.index.get_level_values("datetime")
        selected = (days >= self.train_start) & (days <= self.train_end)
        result = df.copy()
        if selected.any():
            transformed = self.native(df.loc[selected].copy())
            result.loc[selected, "label"] = transformed["label"].to_numpy()
        return result

    def is_for_infer(self) -> bool:
        return False
