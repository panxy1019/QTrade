"""Small native extensions for a single-registry historical OnlineManager run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
from qlib.workflow.online.strategy import OnlineStrategy  # type: ignore[import-not-found]
from qlib.workflow.online.utils import OnlineToolR  # type: ignore[import-not-found]
from qlib.workflow.record_temp import RecordTemp  # type: ignore[import-not-found]

from qtrade.research import combinatorial_execution as adapters
from qtrade.research import library_models
from qtrade.research.workflow import digest

from .contract import require, write_once


class LifecycleExportRecord(RecordTemp):  # type: ignore[misc]
    """Export the actual TrainerR fit; official SignalRecord subsequently predicts test."""

    def __init__(
        self, output_root: str, model: Any = None, dataset: Any = None, recorder: Any = None
    ) -> None:
        super().__init__(recorder=recorder)
        self.root, self.model, self.dataset = Path(output_root), model, dataset

    def generate(self, **kwargs: Any) -> dict[str, Any]:
        from .runner import MODEL_SCHEMA, inventory

        require(
            not kwargs
            and self.model.fit_called is True
            and self.dataset.spec["model_mode"] == "FIT_NEW",
            "LIFECYCLE_REAL_FIT_REQUIRED",
        )
        root, dataset = self.root, self.dataset
        model_root = root / "model"
        require(not model_root.exists(), "LIFECYCLE_MODEL_CREATE_ONLY")
        model_root.mkdir()
        structure = library_models._freeze(
            self.model.native, dataset.spec["model_id"], dataset.norm, model_root
        )
        write_once(
            model_root / "processor.json",
            {
                "feature_order": dataset.feature_spec["factor_ids"],
                "fit_rows": len(dataset.views["fit_frame"]),
                "fit_index_sha256": dataset.views["fit_index_sha256"],
                "validation_in_fit": False,
            },
        )
        body = {
            "schema_version": MODEL_SCHEMA,
            "identity": dataset.identity,
            "structure": structure,
            "files": inventory(model_root, {"frozen.json"}),
        }
        frozen = {**body, "model_id": digest(body)}
        write_once(model_root / "frozen.json", frozen)
        scores = library_models._predict(self.model, dataset)
        require(scores.index.equals(dataset.views["score_index"]), "LIFECYCLE_PREDICTION_GRID")
        scores.to_frame().to_parquet(root / "scores.parquet")
        report = adapters.diagnostics(
            scores, dataset.views["raw_labels"], dataset.views["label_endpoints"], dataset.spec
        )
        write_once(root / "diagnostics.json", report)
        test_start, test_end = map(pd.Timestamp, dataset.spec["segments"]["test"])
        labels = dataset.views["raw_labels"].copy()
        dates = labels.index.get_level_values("datetime")
        endpoints = dataset.views["label_endpoints"]
        labels.loc[~((endpoints > dates) & (endpoints <= test_end))] = float("nan")
        labels = labels.loc[(dates >= test_start) & (dates <= test_end)]
        # PreparedResearchDataset is a native Dataset extension rather than
        # DatasetH, so SignalRecord leaves this explicitly purged label alone.
        self.recorder.save_objects(**{"label.pkl": labels.to_frame("LABEL0")})
        result = {
            "schema_version": "qtrade.qlib-core-historical-window.v1",
            "recorder_id": self.recorder.id,
            "experiment_id": str(self.recorder.experiment_id),
            "model_ref": frozen["model_id"],
            "model_id": dataset.spec["model_id"],
            "segments": dataset.spec["segments"],
            "fit_rows": len(dataset.views["fit_frame"]),
            "fit_index_sha256": dataset.views["fit_index_sha256"],
            "prediction_rows": len(scores),
            "test_prediction_rows": int(
                (
                    (scores.index.get_level_values("datetime") >= test_start)
                    & (scores.index.get_level_values("datetime") <= test_end)
                ).sum()
            ),
            "fit_called": True,
            "validation_in_fit": False,
            "signal_record": "qlib.workflow.record_temp.SignalRecord",
            "classification": "HISTORICAL_DEVELOPMENT_NOT_FORWARD_OR_UNSEEN",
            "portfolio_replay_performed": False,
            "paper_admission": False,
            "live_trading_enabled": False,
        }
        write_once(root / "window.json", result)
        for path in sorted(root.iterdir()):
            self.recorder.save_objects(
                local_path=str(path),
                artifact_path=("lifecycle/" + path.name if path.is_dir() else "lifecycle"),
            )
        return result


class CurrentWindowCollector:
    """Read the actual current native Recorder, within its declared test window."""

    def __init__(self, strategy: Any) -> None:
        self.strategy = strategy

    def __call__(self) -> dict[str, Any]:
        records = self.strategy.tool.online_models()
        require(len(records) == 1, "ONLINE_CURRENT_RECORDER")
        prediction = records[0].load_object("pred.pkl")
        bounds = self.strategy.current_bounds
        dates = prediction.index.get_level_values("datetime")
        selected = prediction.loc[
            (dates >= pd.Timestamp(bounds[0])) & (dates <= pd.Timestamp(bounds[1]))
        ]
        require(
            not selected.empty
            and selected.index.is_unique
            and selected.index.equals(prediction.index),
            "ONLINE_TEST_SIGNAL_GRID",
        )
        return {"test": selected}


class PreparedWindowStrategy(OnlineStrategy):  # type: ignore[misc]
    """OnlineManager owns training and native online/offline tag transitions."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.tool = OnlineToolR(name)
        self.pending: list[dict[str, Any]] = []
        self.current_bounds: list[str] = []

    def first_tasks(self) -> list[dict[str, Any]]:
        current, self.pending = self.pending, []
        require(len(current) == 1, "ONE_ROLLING_TASK_PER_TRANSITION")
        return current

    def prepare_tasks(self, cur_time: Any, **kwargs: Any) -> list[dict[str, Any]]:
        require(
            not kwargs and str(cur_time.date()) == self.current_bounds[0],
            "ONLINE_DECLARED_WINDOW_CLOCK",
        )
        return self.first_tasks()

    def get_collector(self, **kwargs: Any) -> CurrentWindowCollector:
        require(not kwargs, "ONLINE_COLLECTOR_ARGUMENTS")
        return CurrentWindowCollector(self)
