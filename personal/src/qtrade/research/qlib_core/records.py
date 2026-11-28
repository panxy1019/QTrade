"""Native Recorder research extension for the reviewed multisegment contract."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any

from qlib.workflow.record_temp import RecordTemp  # type: ignore[import-not-found]

from qtrade.research import combinatorial_execution as adapters
from qtrade.research import factor_feature_model as resources
from qtrade.research import library_models
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest

from . import components


class ResearchRecord(RecordTemp):  # type: ignore[misc]
    """TrainerR owns the lifecycle; this extension owns required research outputs.

    Predictions include train/valid/test, with causal inference rows and purged
    train-only processors.  The portfolio subprocess only runs native execution;
    it never calls the historical execute_job or fits any model.
    """

    def __init__(
        self,
        output_root: str,
        model: Any = None,
        dataset: Any = None,
        recorder: Any = None,
    ) -> None:
        super().__init__(recorder=recorder)
        self.model, self.dataset = model, dataset
        self.output_root = Path(output_root)

    def generate(self, **kwargs: Any) -> dict[str, Any]:
        from .runner import (
            MODEL_SCHEMA,
            RESULT_SCHEMA,
            inventory,
            require,
            run_child,
            verify_frozen,
        )

        require(not kwargs, "UNREVIEWED_RECORD_ARGUMENTS")
        root, dataset, model = self.output_root, self.dataset, self.model
        spec, views = dataset.spec, dataset.views
        attempt = adapters._read(root / "attempt.json")
        started, stages = attempt["start_monotonic"], []

        def observe(stage: str) -> None:
            stages.append(
                {
                    "stage": stage,
                    "elapsed_seconds": monotonic() - started,
                    "peak_rss_bytes": resources._peak_rss(),
                    "observed_at": datetime.now(UTC).isoformat(),
                }
            )
            adapters._guard(started)

        dataset.materialize_compatibility_inputs()
        scores = library_models._predict(model, dataset)
        require(scores.index.equals(views["score_index"]), "PREDICTION_GRID")
        scores.to_frame().to_parquet(root / "scores.parquet")
        self.recorder.save_objects(**{"pred.pkl": scores.to_frame()})
        self.recorder.save_objects(**{"label.pkl": views["raw_labels"].to_frame("LABEL0")})
        adapters._write(root / "numeric-runtime.json", adapters._numeric_runtime())
        observe("NATIVE_TRAINER_MODEL_AND_MULTISEGMENT_PREDICTION_COMPLETE")
        model_root = root / "model"
        if spec["model_mode"] == "REUSE_FROZEN":
            require(model.fit_called is False, "REUSE_FIT_FORBIDDEN")
            shutil.copytree(Path(model.frozen_model_root), model_root)
            frozen = verify_frozen(model_root, dataset.identity, spec["frozen_model_id"])
        else:
            require(model.fit_called is True, "TRAINER_DID_NOT_FIT")
            model_root.mkdir()
            structure = components.model(spec["model_id"]).adapter.export(
                model.native, dataset.norm, model_root
            )
            from . import processor_registry

            if processor_registry.recipe_id(spec) != processor_registry.DEFAULT:
                processor_registry.write_state_receipt(
                    dataset.norm, model_root, dataset.feature_spec, views["fit_index_sha256"]
                )
            adapters._write(
                model_root / "processor.json",
                {
                    "feature_order": dataset.feature_spec["factor_ids"],
                    "fit_rows": len(views["fit_frame"]),
                    "fit_index_sha256": views["fit_index_sha256"],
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
            adapters._write(model_root / "frozen.json", frozen)
        artifacts = Path(self.recorder.get_local_dir()) / "artifacts"
        reference = {
            "recorder_id": self.recorder.id,
            "artifact_directory": artifacts.relative_to(root).as_posix(),
            "params_sha256": file_hash(artifacts / "params.pkl"),
            "dataset_sha256": file_hash(artifacts / "dataset"),
        }
        adapters._write(root / "recorder-reference.json", reference)
        run_child(root, "restore", dataset.runtime, started)
        proof = adapters._read(root / "restore-proof.json")
        require(
            proof.get("model_id") == frozen["model_id"]
            and proof.get("fresh_process") is True
            and proof.get("fit_called") is False
            and proof.get("max_difference") == 0,
            "INDEPENDENT_NO_FIT_PARITY",
        )
        observe("FRESH_PROCESS_NATIVE_RECORDER_NO_FIT_RESTORE_COMPLETE")
        adapters._write(root / "training-history.json", model.history)
        report = adapters.diagnostics(scores, views["raw_labels"], views["label_endpoints"], spec)
        adapters._write(root / "diagnostics.json", report)
        from . import execution_alignment

        if spec.get("label_id") in execution_alignment.LABEL_HORIZONS:
            adapters._write(root / "execution-window-diagnostics.json",
                           execution_alignment.signal_diagnostics(scores, views, spec))
        run_child(root, "portfolio", dataset.runtime, started)
        outcomes = adapters._read(root / "portfolio-outcomes.json")
        observe("NATIVE_PORTFOLIO_MATRIX_COMPLETE")
        runs = outcomes["portfolio_runs"]
        result = {
            "schema_version": RESULT_SCHEMA,
            "run_id": attempt["run_id"],
            "recorder_id": self.recorder.id,
            "experiment_id": str(self.recorder.experiment_id),
            "execution_backend": "qlib_core",
            "workflow_engine": "TrainerR/Recorder/RecordTemp",
            "execution_engine": "QLIB_TRAINER_R",
            "experiment_name": self.recorder.client.get_experiment(
                self.recorder.experiment_id
            ).name,
            "task_sha256": digest(adapters._read(root / "task.json")),
            "research_authority": "NATIVE_RECORDER_ARTIFACTS",
            "native_records": [
                "params.pkl",
                "dataset",
                "task",
                "pred.pkl",
                "label.pkl",
                "research/record-result.json",
            ],
            "state": adapters._portfolio_result_state(runs, spec),
            "model_ref": frozen["model_id"],
            "model_mode": spec["model_mode"],
            "prediction_rows": len(scores),
            "train_rows": len(views["fit_frame"]),
            "spec_sha256": digest(spec),
            "portfolio_runs": runs,
            "completed_portfolio_count": sum(
                row["state"] == "COMPLETE_RESEARCH_ONLY" for row in runs
            ),
            "rejected_portfolio_count": sum(row["state"] == "REJECTED" for row in runs),
            "market_benchmarks": outcomes["market_benchmarks"],
            "diagnostics": report,
            "limitations": [
                *adapters.LIMITATIONS,
                "LEGACY_DATA_PROCESSOR_AND_PORTFOLIO_ADAPTERS_VERSION_PINNED",
                "TRUSTED_LOCAL_RECORDER_PICKLE_NO_EXTERNAL_UPLOAD",
            ],
            "live_trading_enabled": False,
            "wiring_only": spec["wiring_only"],
            "valuation_policy": spec.get("valuation_policy", "STRICT_OBSERVED"),
            "feature_set_id": spec["feature_set_id"],
            "preparation_sha256": spec["preparation_sha256"],
            "resource_policy": adapters.resource_policy(),
        }
        result.update(components.recipe_result_metadata(dataset.bundle, spec))
        adapters._write(
            root / "resource-stages.json",
            {
                "stages": stages,
                "resource_policy": adapters.resource_policy(),
            },
        )
        adapters._write(root / "record-result.json", result)
        metrics = {
            "prediction_rows": len(scores),
            "train_rows": len(views["fit_frame"]),
            "completed_portfolio_count": result["completed_portfolio_count"],
            "rejected_portfolio_count": result["rejected_portfolio_count"],
        }
        for name, value in report.items():
            for field in ("ic", "rank_ic"):
                if value[field] is not None:
                    metrics[f"{name}.{field}"] = value[field]
        self.recorder.log_metrics(**metrics)
        # Recorder owns the task, model, dataset and all accepted/rejected evidence.
        # Product-facing files are projections whose equality is checked at read.
        for path in sorted(root.iterdir()):
            if path.name == "tracking":
                continue
            self.recorder.save_objects(
                local_path=str(path),
                artifact_path=("research/" + path.name if path.is_dir() else "research"),
            )
        return result

    def list(self) -> list[str]:
        return ["pred.pkl", "label.pkl", "research/record-result.json"]
