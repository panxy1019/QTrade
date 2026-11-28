"""Thin process boundary for native TrainerR tasks and verified Recorder projection.

MLflow metadata (status, end time and TrainerR tags) is mutable.  It is excluded
from the product archive inventory; the completed Recorder's artifact tree has
its own immutable seal.  Verification reads JSON and hashes bytes, never pickle.
"""

from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from qtrade.research import combinatorial_execution as adapters
from qtrade.research import factor_feature_model as resources
from qtrade.research import library_factors, library_models
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest

from . import components
from .selection import VALUATION_POLICIES, validate_selection

SCHEMA = "qtrade.combinatorial-experiment.v1"
RESULT_SCHEMA = adapters.RESULT_SCHEMA
MODEL_SCHEMA = adapters.MODEL_SCHEMA
EXPERIMENT_NAME = "qtrade-qlib-core"
SOURCE_FILES = tuple(
    dict.fromkeys(
        (
            *adapters.SOURCE_FILES,
            "src/qtrade/research/qlib_core/__init__.py",
            "src/qtrade/research/qlib_core/analysis.py",
            "src/qtrade/research/qlib_core/contract.py",
            "src/qtrade/research/qlib_core/components.py",
            "src/qtrade/research/qlib_core/data.py",
            "src/qtrade/research/qlib_core/features.py",
            "src/qtrade/research/qlib_core/feature_registry.py",
            "src/qtrade/research/qlib_core/processor_registry.py",
            "src/qtrade/research/qlib_core/label_registry.py",
            "src/qtrade/research/qlib_core/policy_parameters.py",
            "src/qtrade/research/qlib_core/prepared_reuse.py",
            "src/qtrade/research/qlib_core/public_feature_bridge.py",
            "src/qtrade/research/qlib_core/public_factors.py",
            "src/qtrade/research/qlib_core/public_factor_materialization.py",
            "src/qtrade/research/qlib_core/lifecycle.py",
            "src/qtrade/research/qlib_core/lifecycle_records.py",
            "src/qtrade/research/qlib_core/models.py",
            "src/qtrade/research/qlib_core/records.py",
            "src/qtrade/research/qlib_core/portfolio.py",
            "src/qtrade/research/qlib_core/reference.py",
            "src/qtrade/research/qlib_core/runner.py",
            "src/qtrade/research/qlib_core/selection.py",
            "src/qtrade/research/qlib_core/task.py",
            "scripts/prepare_qlib_core.py",
            "scripts/run_qlib_core.py",
            "scripts/run_qlib_core_lifecycle.py",
            "scripts/smoke_qlib_core.py",
            *components.source_files(),
        )
    )
)


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("QLIB_CORE_" + code)


def catalog() -> dict[str, Any]:
    from . import feature_registry, policy_parameters, processor_registry

    aliases, models = list(library_factors.ALIASES), list(components.MODELS)
    return {
        "schema_version": "qtrade.qlib-core-capabilities.v1",
        "execution_backend": "qlib_core",
        "workflow_engine": "TrainerR/Recorder/RecordTemp",
        "engine": "NATIVE_QLIB",
        "qlib_version": "0.9.7",
        "model_ids": models,
        "policy_ids": list(components.POLICIES),
        "valuation_policy_ids": list(VALUATION_POLICIES),
        "factor_ids": [*aliases, "Alpha158", *(
            parent + "." + name for parent, names in feature_registry.SETS.items() for name in names
        )],
        "feature_registry": feature_registry.catalog(),
        "processor_registry": processor_registry.catalog(),
        "policy_parameter_schema": policy_parameters.catalog(),
        "feature_sets": [
            {
                "id": "legacy9",
                "label": "Reviewed legacy factors",
                "factor_ids": aliases,
                "compatible_model_ids": models,
                "selection_mode": "SUBSET",
            },
            {
                "id": "native9",
                "label": "Qlib expression factors",
                "factor_ids": aliases,
                "compatible_model_ids": models,
                "selection_mode": "SUBSET",
            },
            {
                "id": "alpha158",
                "label": "Qlib Alpha158",
                "factor_ids": ["Alpha158"],
                "compatible_model_ids": models,
                "selection_mode": "COMPLETE",
            },
            {
                "id": feature_registry.COMPOSED_ID,
                "label": "Ordered prepared feature composition",
                "factor_ids": [parent + "." + name for parent, names in
                               feature_registry.SETS.items() for name in names],
                "compatible_model_ids": models,
                "selection_mode": "ORDERED_COMPOSITION",
                "preparation_dependencies": "ACTUAL_SELECTED_PARENT_SETS",
            },
        ],
    }


def source_hashes() -> dict[str, str]:
    repo = Path(__file__).resolve().parents[4]
    names = dict.fromkeys((*SOURCE_FILES, *components.source_files()))
    return {name: file_hash(repo / name) for name in names}


def compile_task(
    dataset_root: Path,
    preparation_root: Path,
    spec: dict[str, Any],
    output_root: Path,
    source_revision: str,
    frozen_model_root: Path | None = None,
) -> dict[str, Any]:
    """Export a standard Qlib task without importing the numerical runtime."""
    spec = validate_selection(spec)
    return {
        "model": {
            "class": "TrainOnlyModel",
            "module_path": "qtrade.research.qlib_core.models",
            "kwargs": {
                "algorithm": spec["model_id"],
                "frozen_model_root": str(frozen_model_root) if frozen_model_root else None,
            },
        },
        "dataset": {
            "class": "PreparedResearchDataset",
            "module_path": "qtrade.research.qlib_core.task",
            "kwargs": {
                "dataset_root": str(dataset_root),
                "preparation_root": str(preparation_root),
                "spec": spec,
                "output_root": str(output_root),
                "source_revision": source_revision,
                "processor_root": str(frozen_model_root) if frozen_model_root else None,
            },
        },
        "record": [
            {
                "class": "ResearchRecord",
                "module_path": "qtrade.research.qlib_core.records",
                "kwargs": {"output_root": str(output_root)},
            }
        ],
    }


def inventory(
    root: Path,
    excluded: set[str] | None = None,
    *,
    skip_tracking: bool = False,
) -> dict[str, Any]:
    excluded = excluded or set()
    require(not any(path.is_symlink() for path in (root, *root.parents)), "ARTIFACT_SYMLINK")
    result = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        require(not path.is_symlink(), "ARTIFACT_SYMLINK")
        if skip_tracking and (name == "tracking" or name.startswith("tracking/")):
            continue
        if path.is_file() and name not in excluded:
            require(path.stat().st_nlink == 1, "ARTIFACT_HARDLINK")
            result[name] = {"sha256": file_hash(path), "bytes": path.stat().st_size}
    return result


def verify_frozen(
    root: Path,
    identity: dict[str, Any],
    expected_id: str | None = None,
) -> dict[str, Any]:
    frozen = adapters._read(root / "frozen.json")
    body = {key: value for key, value in frozen.items() if key != "model_id"}
    require(
        frozen.get("schema_version") == MODEL_SCHEMA and frozen.get("identity") == identity,
        "FROZEN_IDENTITY",
    )
    require(
        frozen.get("model_id") == digest(body)
        and (expected_id is None or frozen["model_id"] == expected_id),
        "FROZEN_CONTENT_ID",
    )
    require(frozen["files"] == inventory(root, {"frozen.json"}), "FROZEN_PHYSICAL_BYTES")
    return frozen


def _preparation_root(path: Path) -> Path:
    path = path.resolve()
    if (path / "preparation.json").is_file():
        return path
    if path.name == "provider" and (path.parent.parent / "preparation.json").is_file():
        return path.parent.parent
    require(False, "PREPARATION_REQUIRED")
    raise AssertionError


def _initialize(provider: Path, tracking: Path) -> None:
    qlib = importlib.import_module("qlib")
    require(qlib.__version__ == "0.9.7", "AUDITED_QLIB_REQUIRED")
    qlib.init(
        provider_uri=str(provider),
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
        joblib_backend="sequential",
        exp_manager={
            "class": "MLflowExpManager",
            "module_path": "qlib.workflow.expm",
            "kwargs": {"uri": str(tracking), "default_exp_name": EXPERIMENT_NAME},
        },
    )


def run_child(root: Path, command: str, runtime: dict[str, Any], started: float) -> None:
    repo = Path(__file__).resolve().parents[4]
    env = library_models._restore_environment(repo, runtime)
    env["LIVE_TRADING_ENABLED"] = "false"
    args = [sys.executable, "-B", "-m", "scripts.run_qlib_core", command, "--run-root", str(root)]
    if command == "restore":
        args += ["--proof-output", str(root / "restore-proof.json")]
    with (root / f"{command}.log").open("xb") as log:
        subprocess.run(
            args,
            cwd=repo,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=adapters._remaining_timeout(started),
        )


def execute_job(
    dataset_root: Path,
    spec: dict[str, Any],
    output_root: Path,
    source_revision: str,
    frozen_model_root: Path | None = None,
    *,
    training_executor: Callable[[list[dict[str, Any]], Any], list[Any]] | None = None,
) -> dict[str, Any]:
    """Create one native task attempt. No uncertain attempt is automatically retried."""
    spec = validate_selection(spec)
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION")
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    require(os.environ.get("PYTHONHASHSEED") == "0", "STARTUP_HASHSEED_ZERO")
    adapters._numeric_environment()
    require(not output_root.exists(), "OUTPUT_MUST_BE_NEW")
    repo, root, dataset_root = (
        Path(__file__).resolve().parents[4],
        output_root.resolve(),
        dataset_root.resolve(),
    )
    require(
        not root.is_relative_to(repo)
        and not root.is_relative_to(dataset_root)
        and not dataset_root.is_relative_to(root)
        and not any(path.is_symlink() for path in (root, *root.parents)),
        "ISOLATED_OUTPUT",
    )
    raw_preparation = spec.get("preparation_root")
    require(bool(raw_preparation), "PREPARATION_REQUIRED")
    preparation = _preparation_root(Path(str(raw_preparation)))
    require(
        not root.is_relative_to(preparation) and not preparation.is_relative_to(root),
        "ISOLATED_PREPARATION",
    )
    pin = file_hash(preparation / "preparation.json")
    require(spec.get("preparation_sha256", pin) == pin, "PREPARATION_PIN")
    spec.update(preparation_root=str(preparation), preparation_sha256=pin)
    require(
        (spec["model_mode"] == "FIT_NEW" and frozen_model_root is None)
        or (spec["model_mode"] == "REUSE_FROZEN" and frozen_model_root is not None),
        "FROZEN_ROOT_MODE",
    )
    root.mkdir(parents=True)
    run_id, started, sources = "qlib-core-" + uuid4().hex, monotonic(), source_hashes()
    adapters._write(root / "spec.json", spec)
    adapters._write(
        root / "attempt.json",
        {
            "run_id": run_id,
            "state": "ATTEMPTED",
            "source_revision": source_revision,
            "sources": sources,
            "spec_sha256": digest(spec),
            "automatic_retry": False,
            "execution_backend": "qlib_core",
            "started_at": datetime.now(UTC).isoformat(),
            "start_monotonic": started,
        },
    )
    try:
        require(
            file_hash(dataset_root / "contract.json") == spec["dataset_contract_sha256"],
            "DATASET_PHYSICAL_PIN",
        )
        _initialize(preparation / "inputs" / "provider", root / "tracking")
        task = compile_task(
            dataset_root, preparation, spec, root, source_revision, frozen_model_root
        )
        adapters._write(root / "task.json", task)
        trainer = importlib.import_module("qlib.model.trainer").TrainerR(
            experiment_name=EXPERIMENT_NAME,
            default_rec_name=run_id,
            call_in_subproc=False,
        )
        recorders = (
            trainer([task]) if training_executor is None else training_executor([task], trainer)
        )
        require(len(recorders) == 1, "RECORDER_CARDINALITY")
        recorder = recorders[0]
        # TrainerR sets its final lifecycle tag after the context has ended.
        if recorder.async_log is not None:
            recorder.async_log.wait()
        actual = recorder.client.get_run(recorder.id)
        require(actual.info.status == "FINISHED", "RECORDER_NOT_FINISHED")
        artifact_root = Path(recorder.get_local_dir()) / "artifacts"
        require(
            artifact_root.resolve().is_relative_to((root / "tracking").resolve()),
            "RECORDER_ARTIFACT_LOCATION",
        )
        authority = adapters._read(artifact_root / "research" / "record-result.json")
        require(
            authority["run_id"] == run_id and authority["recorder_id"] == recorder.id,
            "RECORDER_IDENTITY",
        )
        require(
            source_hashes() == sources
            and file_hash(preparation / "preparation.json") == pin
            and file_hash(dataset_root / "contract.json") == spec["dataset_contract_sha256"],
            "INPUT_CHANGED",
        )
        adapters._guard(started)
        seal = {
            "schema_version": "qtrade.qlib-recorder-seal.v1",
            "recorder_id": recorder.id,
            "experiment_id": str(recorder.experiment_id),
            "status_at_seal": "FINISHED",
            "artifact_directory": artifact_root.relative_to(root).as_posix(),
            "artifacts": inventory(artifact_root),
            "metadata_policy": (
                "MLFLOW_MUTABLE_STATUS_TAGS_AND_TIMES_EXCLUDED_ARTIFACT_BYTES_SEALED"
            ),
        }
        adapters._write(root / "recorder.json", seal)
        result = {
            **authority,
            "recorder_seal_sha256": file_hash(root / "recorder.json"),
            "files": inventory(root, {"result.json"}, skip_tracking=True),
            "elapsed_seconds": monotonic() - started,
            "peak_rss_bytes": resources._peak_rss(),
        }
        adapters._write(root / "result.json", {**result, "result_sha256": digest(result)})
        return verify_result(root)
    except Exception as error:
        adapters._write(
            root / "failure.json",
            {
                "run_id": run_id,
                "state": "FAILED",
                "error_type": type(error).__name__,
                "error_code": str(error)
                if re.fullmatch(r"(?:QLIB_CORE|COMBINATORIAL)_[A-Z0-9_]+", str(error))
                else "DEPENDENCY_OR_NATIVE_FAILURE",
                "metrics": None,
                "accepted_nav": None,
                "automatic_retry": False,
            },
        )
        raise


def verify_result(root: Path) -> dict[str, Any]:
    require(not (root / "failure.json").exists(), "FAILED_ARCHIVE")
    result = adapters._read(root / "result.json")
    body = {key: value for key, value in result.items() if key != "result_sha256"}
    require(
        result.get("schema_version") == RESULT_SCHEMA
        and result.get("execution_backend") == "qlib_core"
        and result.get("live_trading_enabled") is False
        and result.get("result_sha256") == digest(body),
        "RESULT_CONTENT_ID",
    )
    require(
        result["files"] == inventory(root, {"result.json"}, skip_tracking=True),
        "RESULT_PHYSICAL_BYTES",
    )
    spec = validate_selection(adapters._read(root / "spec.json"))
    require(result["spec_sha256"] == digest(spec), "RESULT_SPEC")
    require(
        result["state"] == adapters._portfolio_result_state(result["portfolio_runs"], spec),
        "RESULT_OUTCOMES",
    )
    require(result["recorder_seal_sha256"] == file_hash(root / "recorder.json"), "RECORDER_SEAL")
    seal = adapters._read(root / "recorder.json")
    relative = Path(seal["artifact_directory"])
    require(
        not relative.is_absolute()
        and bool(relative.parts)
        and ".." not in relative.parts
        and relative.parts[0] == "tracking"
        and relative.parts[-1] == "artifacts",
        "RECORDER_ARTIFACT_LOCATION",
    )
    artifact_root = root / relative
    require(
        seal["status_at_seal"] == "FINISHED"
        and seal["recorder_id"] == result["recorder_id"]
        and seal["artifacts"] == inventory(artifact_root),
        "RECORDER_ARTIFACT_BYTES",
    )
    authority = adapters._read(artifact_root / "research" / "record-result.json")
    require(
        all(result.get(key) == value for key, value in authority.items()),
        "RECORDER_PROJECTION_MISMATCH",
    )
    return result


def restore_probe(run_root: Path, proof_output: Path) -> dict[str, Any]:
    """Fresh process: native Recorder model restore with every fit route forbidden."""
    import pickle

    import numpy as np
    import pandas as pd  # type: ignore[import-untyped]

    from .models import TrainOnlyModel
    from .task import PreparedResearchDataset

    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    adapters._numeric_environment()
    spec = validate_selection(adapters._read(run_root / "spec.json"))
    frozen = adapters._read(run_root / "model" / "frozen.json")
    identity = frozen["identity"]
    require(source_hashes() == identity["source_sha256"], "RESTORE_SOURCE_IDENTITY")
    require(
        components.model(spec["model_id"]).adapter.runtime() == identity["runtime"],
        "RESTORE_RUNTIME_IDENTITY",
    )
    verify_frozen(run_root / "model", identity, frozen["model_id"])
    _initialize(
        _preparation_root(Path(spec["preparation_root"])) / "inputs" / "provider",
        proof_output.parent / "restore-tracking",
    )

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("QLIB_CORE_RESTORE_FIT_FORBIDDEN")

    library_models._fit = forbidden
    components.fit_model = forbidden
    TrainOnlyModel.fit = forbidden  # type: ignore[method-assign]
    importlib.import_module("qlib.data.dataset.processor").ZScoreNorm.fit = forbidden
    importlib.import_module("qlib.data.dataset.processor").RobustZScoreNorm.fit = forbidden
    reference = adapters._read(run_root / "recorder-reference.json")
    artifacts = run_root / reference["artifact_directory"]
    # These are locally generated TrainerR artifacts, pinned before loading.
    require(
        file_hash(artifacts / "params.pkl") == reference["params_sha256"]
        and file_hash(artifacts / "dataset") == reference["dataset_sha256"],
        "RESTORE_RECORDER_BYTES",
    )
    with (artifacts / "params.pkl").open("rb") as handle:
        model = pickle.load(handle)
    with (artifacts / "dataset").open("rb") as handle:
        dataset = pickle.load(handle)
    require(
        type(model) is TrainOnlyModel and type(dataset) is PreparedResearchDataset,
        "RESTORE_CONTROLLED_CLASSES",
    )
    dataset._load()
    require(dataset.identity == identity, "RESTORE_DATASET_IDENTITY")
    model.native.fit = forbidden
    scores = library_models._predict(model, dataset)
    expected = pd.read_parquet(run_root / "scores.parquet")["score"]
    require(
        scores.index.equals(expected.index)
        and np.array_equal(scores.to_numpy(), expected.to_numpy()),
        "INDEPENDENT_NO_FIT_PARITY",
    )
    proof = {
        "model_id": frozen["model_id"],
        "prediction_rows": len(scores),
        "max_difference": 0,
        "fresh_process": True,
        "fit_called": False,
        "restored_from": "NATIVE_RECORDER_PARAMS",
        "recorder_id": reference["recorder_id"],
        "numeric_runtime": adapters._numeric_runtime(),
        "peak_rss_bytes": resources._peak_rss(),
    }
    adapters._write(proof_output, proof)
    return proof


def portfolio_child(run_root: Path) -> dict[str, Any]:
    """Native portfolios get a separate provider process, preserving the active R."""
    pd = importlib.import_module("pandas")

    from . import data

    spec = validate_selection(adapters._read(run_root / "spec.json"))
    bundle = data.load_bundle(
        Path(adapters._read(run_root / "task.json")["dataset"]["kwargs"]["dataset_root"]),
        Path(spec["preparation_root"]),
        spec,
    )
    scores = pd.read_parquet(run_root / "scores.parquet")["score"]
    from . import policy_parameters
    from . import portfolio as native

    runs, benchmarks = [], {}
    for segment in spec["portfolio_segments"]:
        benchmark = native.run_market_benchmark(
            bundle.get("market_benchmark"),
            spec,
            segment,
            run_root / "market-benchmarks" / segment,
        )
        benchmarks[segment] = benchmark
        for policy in spec["policy_ids"]:
            portfolio = native.run_portfolio_attempt(
                bundle,
                spec,
                scores,
                segment,
                policy,
                run_root / "portfolios" / f"{segment}-{policy}",
            )
            portfolio.update(
                market_benchmark_state=benchmark["state"],
                market_benchmark_sha256=digest(benchmark),
                alpha=None,
                market_excess_total_return_net=(
                    portfolio["metrics"]["total_return_net"]
                    - benchmark["metrics"]["total_return_net"]
                    if benchmark["state"] == portfolio["state"] == "COMPLETE_RESEARCH_ONLY"
                    else None
                ),
            )
            parameter_binding = policy_parameters.metadata(spec, policy)
            if parameter_binding is not None:
                portfolio["policy_parameter_binding"] = parameter_binding
            runs.append(portfolio)
    result = {"portfolio_runs": runs, "market_benchmarks": benchmarks}
    adapters._write(run_root / "portfolio-outcomes.json", result)
    return result
