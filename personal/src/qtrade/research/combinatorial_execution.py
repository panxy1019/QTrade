"""Additive ordered-factor -> native Qlib Model -> native portfolio adapter.

Source/gap audit: library_factors owns the nine reviewed definitions and registry;
library_models owns the fixed five-model recipes and safe native model formats;
qlib_benchmark_strategies owns the seven policies. Their old 100/200/158-column
contracts are deliberately not widened. This module only supplies new data views,
strict reuse identity, and orchestration. Qlib 0.9.7 owns fitting and execution.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from time import monotonic
from typing import Any, cast
from uuid import uuid4

from qtrade.research import factor_feature_model as resources
from qtrade.research import library_factors, library_models
from qtrade.research import qlib_benchmark_strategies as policies
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import canonical, digest
from qtrade.research_startup import NUMERIC_ENV

SCHEMA = "qtrade.combinatorial-experiment.v1"
RESULT_SCHEMA = "qtrade.combinatorial-result.v1"
MODEL_SCHEMA = "qtrade.combinatorial-model.v1"
MODEL_IDS = ("ridge", "lightgbm", "elasticnet", "xgboost", "catboost")
VALUATION_POLICIES = ("STRICT_OBSERVED", "CONFIRMED_SUSPENSION_LAST_MARK")
SOURCE_FILES = (
    "src/qtrade/research/combinatorial_execution.py",
    "src/qtrade/research/combinatorial_native.py",
    "src/qtrade/research/combinatorial_data.py",
    "src/qtrade/research/dynamic_pool.py",
    "src/qtrade/research/research_dataset_acceptance.py",
    "src/qtrade/research_startup.py",
    "src/qtrade/research/library_factors.py",
    "src/qtrade/research/factor_registry.py",
    "src/qtrade/research/library_models.py",
    "src/qtrade/research/library_model_components.py",
    "src/qtrade/research/qlib_benchmark_strategies.py",
    "src/qtrade/research/factor_strategy_backtest.py",
    "src/qtrade/research/factor_long_backtest.py",
    "src/qtrade/research/factor_feature_model.py",
    "src/qtrade/research/factors.py",
    "src/qtrade/research/workflow.py",
    "src/qtrade/research/data_versions.py",
    "src/qtrade/research/qlib_adapter.py",
    "src/qtrade/monitoring/data_freshness.py",
    "configs/observer_calendar_2026.json",
    "scripts/run_combinatorial_research.py",
)
LIMITATIONS = [
    "RETROSPECTIVE_OBSERVED_HISTORY_NOT_UNSEEN_OR_FORWARD_EVIDENCE",
    "CURRENT_POOL_SELECTION_AND_SURVIVORSHIP_BIAS_DISCLOSED",
    "VENDOR_ADJUSTMENTS_AND_HISTORICAL_STATUS_NOT_INDEPENDENTLY_CERTIFIED",
    "DAILY_OPEN_LIMIT_AND_CAPACITY_PROXY_NOT_AUCTION_REPLAY",
    "NATIVE_ACCOUNTING_CASH_ZERO_COLUMN_EXTERNAL_TRADABLE_ETF_BENCHMARK_SEPARATE",
    "TERMINAL_HOLDINGS_MARKED_NOT_LIQUIDATED",
    "NO_PAPER_MODEL_ACTIVATION_OR_LIVE_AUTHORITY",
]


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("COMBINATORIAL_" + code)


def _numeric_environment() -> dict[str, str]:
    require(all(os.environ.get(name) == "2" for name in NUMERIC_ENV), "NUMERIC_STARTUP_ENV")
    return {name: "2" for name in NUMERIC_ENV}


def _numeric_runtime() -> dict[str, Any]:
    environment = _numeric_environment()
    pools = importlib.import_module("threadpoolctl").threadpool_info()
    require(bool(pools) and all(pool["num_threads"] == 2 for pool in pools), "NUMERIC_THREADPOOLS")
    return {"startup_environment": environment, "threadpools": pools}


def catalog() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA,
        "factor_ids": list(library_factors.ALIASES),
        "model_ids": list(MODEL_IDS),
        "policy_ids": list(policies.STRATEGIES),
        "engine": "NATIVE_QLIB",
        "qlib_version": "0.9.7",
        "valuation_policy_ids": list(VALUATION_POLICIES),
    }


def _pin(value: Any) -> bool:
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def validate_selection(value: dict[str, Any]) -> dict[str, Any]:
    """Serializable closed specification. Server injects physical admission pins."""
    require(type(value) is dict, "SPEC_OBJECT")
    required = {
        "dataset_id",
        "factor_ids",
        "model_id",
        "policy_ids",
        "segments",
        "portfolio_segments",
        "costs",
        "model_mode",
        "frozen_model_id",
    }
    optional = {
        "schema_version", "dataset_contract_sha256", "acceptance_sha256", "wiring_only",
        "valuation_policy",
    }
    require(required <= set(value) and set(value) <= required | optional, "SPEC_FIELDS")
    spec = json.loads(canonical(value))
    require(spec.get("schema_version", SCHEMA) == SCHEMA, "SPEC_SCHEMA")
    spec["schema_version"] = SCHEMA
    require(
        type(spec["dataset_id"]) is str
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", spec["dataset_id"]) is not None,
        "DATASET_ID",
    )
    for field, allowed in (
        ("factor_ids", library_factors.ALIASES),
        ("policy_ids", policies.STRATEGIES),
    ):
        items = spec[field]
        require(
            type(items) is list
            and 1 <= len(items) <= len(allowed)
            and all(type(item) is str and item in allowed for item in items)
            and len(items) == len(set(items)),
            field.upper(),
        )
    require(spec["model_id"] in MODEL_IDS, "MODEL_ID")
    require(spec["model_mode"] in {"FIT_NEW", "REUSE_FROZEN"}, "MODEL_MODE")
    require(
        (spec["model_mode"] == "FIT_NEW" and spec["frozen_model_id"] is None)
        or (spec["model_mode"] == "REUSE_FROZEN" and _pin(spec["frozen_model_id"])),
        "FROZEN_MODEL_ID",
    )
    segments = spec["segments"]
    require(type(segments) is dict and set(segments) == {"train", "valid", "test"}, "SEGMENTS")
    for bounds in segments.values():
        require(
            type(bounds) is list
            and len(bounds) == 2
            and all(type(day) is str and re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) for day in bounds),
            "SEGMENT_DATES",
        )
        try:
            require(
                all(date.fromisoformat(day).isoformat() == day for day in bounds)
                and bounds[0] <= bounds[1],
                "SEGMENT_ORDER",
            )
        except ValueError:
            raise ValueError("COMBINATORIAL_SEGMENT_DATES") from None
    require(
        segments["train"][1] < segments["valid"][0] and segments["valid"][1] < segments["test"][0],
        "SEGMENT_OVERLAP",
    )
    names = spec["portfolio_segments"]
    require(
        type(names) is list
        and bool(names)
        and len(names) == len(set(names))
        and all(name in {"valid", "test"} for name in names),
        "PORTFOLIO_SEGMENTS",
    )
    costs = spec["costs"]
    require(
        type(costs) is dict and set(costs) == {"buy_cost_bps", "sell_cost_bps", "min_cost"},
        "COST_FIELDS",
    )
    for field, raw in costs.items():
        require(type(raw) in {int, float, str} and type(raw) is not bool, "COST_VALUE")
        try:
            number = float(raw)
        except (ValueError, OverflowError):
            raise ValueError("COMBINATORIAL_COST_VALUE") from None
        require(math.isfinite(number) and 0 <= number <= 100, "COST_VALUE")
        costs[field] = number
    require(type(spec.get("wiring_only", False)) is bool, "WIRING_FLAG")
    spec["wiring_only"] = spec.get("wiring_only", False)
    require(
        spec.get("valuation_policy", "STRICT_OBSERVED") in VALUATION_POLICIES,
        "VALUATION_POLICY",
    )
    for key in ("dataset_contract_sha256", "acceptance_sha256"):
        require(key not in spec or _pin(spec[key]), key.upper())
    return cast(dict[str, Any], spec)


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(canonical(value) + b"\n")


def _read(path: Path) -> dict[str, Any]:
    require(
        path.is_file()
        and path.stat().st_size <= 32 * 1024**2
        and not any(item.is_symlink() for item in (path, *path.parents)),
        "JSON_FILE",
    )
    result = json.loads(path.read_bytes())
    require(type(result) is dict, "JSON_OBJECT")
    return cast(dict[str, Any], result)


def _sources() -> dict[str, str]:
    repo = Path(__file__).resolve().parents[3]
    return {name: file_hash(repo / name) for name in SOURCE_FILES}


def _inventory(root: Path, excluded: set[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "ARTIFACT_SYMLINK")
        if path.is_file() and path.relative_to(root).as_posix() not in excluded:
            require(path.stat().st_nlink == 1, "ARTIFACT_HARDLINK")
            result[path.relative_to(root).as_posix()] = {
                "sha256": file_hash(path),
                "bytes": path.stat().st_size,
            }
    maximum = _operator_budget("MAX_OUTPUT_BYTES")
    require(
        maximum is None or sum(row["bytes"] for row in result.values()) <= maximum, "OUTPUT_BUDGET"
    )
    return result


def _operator_budget(name: str) -> int | None:
    raw = os.environ.get("QTRADE_COMBINATORIAL_" + name)
    if raw is None:
        return None
    require(re.fullmatch(r"[1-9][0-9]*", raw) is not None, "OPERATOR_BUDGET")
    return int(raw)


def resource_policy() -> dict[str, Any]:
    return {
        "policy": "USER_NO_ARTIFICIAL_RESOURCE_LIMIT_UNLESS_OPERATOR_EXPLICIT",
        "max_seconds": _operator_budget("MAX_SECONDS"),
        "max_rss_bytes": _operator_budget("MAX_RSS_BYTES"),
        "max_output_bytes": _operator_budget("MAX_OUTPUT_BYTES"),
        "native_expression_symbol_shard": 100,
        "native_expression_session_chunk": 64,
    }


def _guard(start: float) -> None:
    seconds, rss = _operator_budget("MAX_SECONDS"), _operator_budget("MAX_RSS_BYTES")
    require(seconds is None or monotonic() - start <= seconds, "TIME_BUDGET")
    require(rss is None or resources._peak_rss() <= rss, "RSS_BUDGET")


def _remaining_timeout(start: float) -> float | None:
    maximum = _operator_budget("MAX_SECONDS")
    return None if maximum is None else max(1, maximum - (monotonic() - start))


def prepare_views(bundle: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Separate causal inference eligibility from future-dependent learning rows."""
    import numpy as np
    import pandas as pd  # type: ignore[import-untyped]

    features, labels, endpoints = (bundle[key] for key in ("factors", "labels", "label_endpoints"))
    score = bundle["score_eligible"]
    train = bundle.get("learning_eligible", bundle["train_eligible"])
    index = features.index
    require(
        index.names == ["datetime", "instrument"]
        and index.is_unique
        and index.is_monotonic_increasing
        and len(index) > 0
        and features.columns.is_unique
        and set(spec["factor_ids"]) <= set(features.columns),
        "FACTOR_GRID",
    )
    for item in (labels, endpoints, score, train):
        require(item.index.equals(index), "INPUT_GRID")
    require(
        score.dtype == bool
        and train.dtype == bool
        and not score.isna().any()
        and not train.isna().any()
        and (~train | score).all(),
        "ELIGIBILITY_MASKS",
    )
    days = index.get_level_values("datetime")
    in_scope = np.zeros(len(index), dtype=bool)
    for start, end in spec["segments"].values():
        in_scope |= (days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))
    selected = score.to_numpy() & in_scope
    x = features.loc[selected, spec["factor_ids"]].astype("float64")
    require(not x.empty and not np.isinf(x.to_numpy()).any(), "FINITE_CAUSAL_FEATURES")
    y = labels.reindex(x.index).astype("float64")
    endpoint = pd.to_datetime(endpoints.reindex(x.index))
    require(np.isfinite(y.dropna()).all(), "LABEL_VALUES")
    # A label at decision t must mature strictly after t and within the train range.
    start, end = spec["segments"]["train"]
    decision = x.index.get_level_values("datetime")
    fit_mask = (
        train.reindex(x.index).to_numpy()
        & (decision >= pd.Timestamp(start))
        & (decision <= pd.Timestamp(end))
        & endpoint.notna().to_numpy()
        & (endpoint.to_numpy() > decision.to_numpy())
        & (endpoint.to_numpy() <= pd.Timestamp(end).to_datetime64())
        & np.isfinite(y.to_numpy())
    )
    require(fit_mask.any(), "EMPTY_PURGED_TRAIN")
    learning_y = y.copy()
    learning_y.loc[~fit_mask] = np.nan
    frame = pd.concat({"feature": x, "label": learning_y.to_frame("LABEL0")}, axis=1)
    return {
        "frame": frame,
        "fit_frame": frame.loc[fit_mask],
        "raw_labels": y,
        "label_endpoints": endpoint,
        "score_index": x.index,
        "fit_index_sha256": library_models._index_hash(x.index[fit_mask]),
    }


def native_datasets(
    views: dict[str, Any], spec: dict[str, Any], restored: Path | None = None
) -> tuple[Any, Any, Any]:
    """Native processors fit only eligible purged train rows, never the infer panel."""
    import numpy as np

    handler_module = importlib.import_module("qlib.data.dataset.handler")
    processor = importlib.import_module("qlib.data.dataset.processor")
    Handler = handler_module.DataHandlerLP
    Loader = importlib.import_module("qlib.data.dataset.loader").StaticDataLoader
    Dataset = importlib.import_module("qlib.data.dataset").DatasetH
    start, end = spec["segments"]["train"]
    norm = processor.ZScoreNorm(fit_start_time=start, fit_end_time=end, fields_group="feature")
    if restored is None:
        norm.fit(views["fit_frame"])
    else:
        state = library_models._arrays(
            restored / "processor-state.npz", {"mean", "scale", "ignore"}
        )
        count = len(spec["factor_ids"])
        require(all(item.shape == (count,) for item in state.values()), "PROCESSOR_DIMENSIONS")
        require(
            np.isfinite(state["mean"]).all() and np.isfinite(state["scale"]).all(),
            "PROCESSOR_STATE",
        )
        norm.mean_train, norm.std_train, norm.ignore = (
            state["mean"],
            state["scale"],
            state["ignore"],
        )
        norm.cols = views["frame"]["feature"].columns.map(lambda name: ("feature", name))
    require(
        np.isfinite(norm.mean_train).all() and np.isfinite(norm.std_train).all(),
        "ALL_MISSING_TRAIN_FACTOR",
    )
    handler = Handler(
        data_loader=Loader(views["frame"]),
        init_data=False,
        infer_processors=[norm, processor.Fillna(fields_group="feature", fill_value=0)],
        learn_processors=[processor.DropnaLabel()],
    )
    with importlib.import_module("joblib").parallel_backend("sequential", n_jobs=1):
        handler.setup_data(init_type=Handler.IT_LS)
    inference = Dataset(handler=handler, segments=spec["segments"])
    training = Dataset(handler=handler, segments={"train": spec["segments"]["train"]})
    fit = training.prepare("train", col_set=["feature", "label"], data_key="learn")
    require(
        fit.index.equals(views["fit_frame"].index) and np.isfinite(fit.to_numpy()).all(),
        "NATIVE_TRAIN_GRID",
    )
    return inference, training, norm


def _reuse_identity(
    bundle: dict[str, Any],
    spec: dict[str, Any],
    views: dict[str, Any],
    runtime: dict[str, Any],
    sources: dict[str, str],
) -> dict[str, Any]:
    return {
        "dataset_id": spec["dataset_id"],
        "dataset_contract_sha256": spec["dataset_contract_sha256"],
        "factor_ids": spec["factor_ids"],
        "factor_refs": bundle["factor_refs"],
        "model_id": spec["model_id"],
        "configuration": library_models.configuration(spec["model_id"]),
        "segments": spec["segments"],
        "fit_index_sha256": views["fit_index_sha256"],
        "feature_values_sha256": bundle["feature_values_sha256"],
        "eligibility_labels_sha256": bundle["eligibility_labels_sha256"],
        "execution_status_sha256": bundle["execution_status_sha256"],
        "processor": "NATIVE_ZSCORE_PURGED_TRAIN_ONLY_ZERO_FILL_FEATURE_NAN_NOT_PRICE",
        "runtime": runtime,
        "numeric_startup_environment": _numeric_environment(),
        "source_sha256": sources,
    }


def _load_model(root: Path, algorithm: str, count: int) -> Any:
    if algorithm not in {"ridge", "elasticnet"}:
        return library_models._load_model(root, algorithm)
    state = library_models._arrays(root / "model-state.npz", {"coefficients", "intercept"})
    require(
        state["coefficients"].shape == (count,) and state["intercept"].shape == (),
        "MODEL_DIMENSIONS",
    )
    model = library_models._model(algorithm)
    model.coef_, model.intercept_ = state["coefficients"], float(state["intercept"])
    return model


def _verify_frozen(
    root: Path, identity: dict[str, Any], expected_id: str | None = None
) -> dict[str, Any]:
    frozen = _read(root / "frozen.json")
    require(
        frozen.get("schema_version") == MODEL_SCHEMA and frozen.get("identity") == identity,
        "FROZEN_IDENTITY",
    )
    body = {key: value for key, value in frozen.items() if key != "model_id"}
    require(
        frozen.get("model_id") == digest(body)
        and (expected_id is None or frozen["model_id"] == expected_id),
        "FROZEN_CONTENT_ID",
    )
    require(frozen["files"] == _inventory(root, {"frozen.json"}), "FROZEN_PHYSICAL_BYTES")
    return frozen


def diagnostics(scores: Any, labels: Any, endpoints: Any, spec: dict[str, Any]) -> dict[str, Any]:
    """Raw model score IC, endpoint purge, annual groups and label-return quintiles."""
    import numpy as np
    import pandas as pd

    report = {}
    for name, (start, end) in spec["segments"].items():
        days: list[dict[str, Any]] = []
        panel = scores.loc[
            (scores.index.get_level_values("datetime") >= pd.Timestamp(start))
            & (scores.index.get_level_values("datetime") <= pd.Timestamp(end))
        ]
        for day, values in panel.groupby(level="datetime"):
            target = labels.reindex(values.index)
            endpoint = pd.to_datetime(endpoints.reindex(values.index))
            finite = np.isfinite(target.to_numpy()) & endpoint.notna().to_numpy()
            finite &= endpoint.to_numpy() <= pd.Timestamp(end).to_datetime64()
            finite &= endpoint.to_numpy() > day.to_datetime64()
            paired = pd.concat([values.rename("score"), target.rename("label")], axis=1).loc[finite]
            reason = (
                "INSUFFICIENT_PAIRS"
                if len(paired) < 30
                else "CONSTANT_PREDICTION"
                if paired["score"].nunique() < 2
                else "CONSTANT_LABEL"
                if paired["label"].nunique() < 2
                else None
            )
            ic = float(paired["score"].corr(paired["label"])) if reason is None else None
            rank = (
                float(paired["score"].rank().corr(paired["label"].rank()))
                if reason is None
                else None
            )
            groups = []
            if reason is None:
                ordered = paired.sort_index().sort_values("score", kind="stable")
                groups = [
                    float(ordered.iloc[part]["label"].mean())
                    for part in np.array_split(np.arange(len(ordered)), 5)
                ]
            days.append(
                {
                    "session": str(day.date()),
                    "prediction_rows": len(values),
                    "valid_pairs": len(paired),
                    "reason": reason,
                    "ic": ic,
                    "rank_ic": rank,
                    "label_return_quintiles": groups,
                }
            )
        good = [row for row in days if row["reason"] is None]
        report[name] = {
            "minimum_pairs": 30,
            "prediction_rows": len(panel),
            "ic": sum(row["ic"] for row in good) / len(good) if good else None,
            "rank_ic": sum(row["rank_ic"] for row in good) / len(good) if good else None,
            "valid_days": len(good),
            "days": days,
            "groups_are_gross_label_returns_not_executable_portfolios": True,
        }
    return report


def load_bundle(
    dataset_root: Path, spec: dict[str, Any], output: Path, source_revision: str
) -> dict[str, Any]:
    """Concrete new-dataset loader is selected here, never through the old worker."""
    module = importlib.import_module("qtrade.research.combinatorial_data")
    return dict(module.load_combinatorial_bundle(dataset_root, spec, output, source_revision))


def _admit(dataset_root: Path, spec: dict[str, Any], bundle: dict[str, Any]) -> None:
    require(
        "dataset_contract_sha256" in spec
        and file_hash(dataset_root / "contract.json") == spec["dataset_contract_sha256"],
        "DATASET_PHYSICAL_PIN",
    )
    if spec["wiring_only"]:
        require(
            len(bundle["factors"]) <= 10000
            and len(bundle["factors"].index.get_level_values("instrument").unique()) <= 100,
            "WIRING_SCOPE",
        )
        return
    require("acceptance_sha256" in spec, "INDEPENDENT_ACCEPTANCE_REQUIRED")
    module = importlib.import_module("qtrade.research.research_dataset_acceptance")
    acceptance = module.require_acceptance(
        dataset_root, spec["acceptance_sha256"], spec["dataset_contract_sha256"]
    )
    require(acceptance.get("formal_experiments_allowed") is True, "INDEPENDENT_ACCEPTANCE_BLOCKED")


def _portfolio_result_state(rows: list[dict[str, Any]], spec: dict[str, Any]) -> str:
    require(
        [(row["segment"], row["policy_id"]) for row in rows]
        == [
            (segment, policy)
            for segment in spec["portfolio_segments"]
            for policy in spec["policy_ids"]
        ],
        "PORTFOLIO_MATRIX_COVERAGE",
    )
    for row in rows:
        require(row["state"] in {"COMPLETE_RESEARCH_ONLY", "REJECTED"}, "PORTFOLIO_OUTCOME")
        require(
            (row["state"] == "REJECTED" and row["metrics"] is None and row["accepted_nav"] is None)
            or (row["state"] == "COMPLETE_RESEARCH_ONLY" and type(row["metrics"]) is dict),
            "PORTFOLIO_OUTCOME_METRICS",
        )
    return (
        "COMPLETE_WITH_REJECTIONS"
        if any(row["state"] == "REJECTED" for row in rows)
        else "COMPLETE_RESEARCH_ONLY"
    )


def _fit_new_model(
    training: Any, spec: dict[str, Any], history: dict[str, Any], run_id: str
) -> Any:
    # Native LightGBM logs metrics through R and otherwise implicitly leaves a
    # recorder active. End it explicitly before native portfolio qlib.init calls.
    recorder = importlib.import_module("qlib.workflow").R
    with recorder.start(experiment_name="combinatorial-research", recorder_name=run_id):
        model = library_models._model(spec["model_id"])
        library_models._fit(model, training, spec["model_id"], history)
    return model


def execute_job(
    dataset_root: Path,
    spec: dict[str, Any],
    output_root: Path,
    source_revision: str,
    frozen_model_root: Path | None = None,
) -> dict[str, Any]:
    """One create-only attempt. Failures retain evidence and never get zero metrics."""
    spec = validate_selection(spec)
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION")
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    require(os.environ.get("PYTHONHASHSEED") == "0", "STARTUP_HASHSEED_ZERO")
    require(not output_root.exists(), "OUTPUT_MUST_BE_NEW")
    repo, root = Path(__file__).resolve().parents[3], output_root.resolve()
    require(
        not root.is_relative_to(dataset_root.resolve())
        and not root.is_relative_to(repo)
        and not dataset_root.resolve().is_relative_to(root)
        and not any(path.is_symlink() for path in (root, *root.parents)),
        "ISOLATED_OUTPUT",
    )
    root.mkdir(parents=True)
    run_id, started = "combinatorial-" + uuid4().hex, monotonic()
    stages: list[dict[str, Any]] = []

    def observe(stage: str) -> None:
        stages.append(
            {
                "stage": stage,
                "elapsed_seconds": monotonic() - started,
                "peak_rss_bytes": resources._peak_rss(),
                "observed_at": datetime.now(UTC).isoformat(),
            }
        )

    _write(root / "spec.json", spec)
    sources = _sources()
    _write(
        root / "attempt.json",
        {
            "run_id": run_id,
            "state": "ATTEMPTED",
            "source_revision": source_revision,
            "sources": sources,
            "spec_sha256": digest(spec),
            "started_at": datetime.now(UTC).isoformat(),
            "resource_policy": resource_policy(),
        },
    )
    try:
        require(
            "dataset_contract_sha256" in spec
            and file_hash(dataset_root / "contract.json") == spec["dataset_contract_sha256"],
            "DATASET_PHYSICAL_PIN",
        )
        if not spec["wiring_only"]:
            require("acceptance_sha256" in spec, "INDEPENDENT_ACCEPTANCE_REQUIRED")
            acceptance = importlib.import_module("qtrade.research.research_dataset_acceptance")
            acceptance.require_acceptance(
                dataset_root, spec["acceptance_sha256"], spec["dataset_contract_sha256"]
            )
        _numeric_environment()
        bundle = load_bundle(dataset_root, spec, root / "inputs", source_revision)
        observe("DYNAMIC_INPUTS_AND_NATIVE_FACTORS_MATERIALIZED")
        _admit(dataset_root, spec, bundle)
        views = prepare_views(bundle, spec)
        runtime = library_models._runtime(spec["model_id"])
        _guard(started)
        qlib = importlib.import_module("qlib")
        qlib.init(
            provider_uri=str(bundle["provider_root"]),
            region="cn",
            kernels=1,
            expression_cache=None,
            dataset_cache=None,
            joblib_backend="sequential",
            exp_manager={
                "class": "MLflowExpManager",
                "module_path": "qlib.workflow.expm",
                "kwargs": {
                    # Qlib 0.9.7 strips the leading slash from file:// lock
                    # paths. MLflow also accepts an absolute local directory.
                    "uri": str(root / "tracking"),
                    "default_exp_name": "combinatorial-research",
                },
            },
        )
        identity = _reuse_identity(bundle, spec, views, runtime, sources)
        model_root = root / "model"
        history: dict[str, Any] = {}
        if spec["model_mode"] == "REUSE_FROZEN":
            require(frozen_model_root is not None, "FROZEN_ROOT_REQUIRED")
            assert frozen_model_root is not None
            frozen = _verify_frozen(frozen_model_root, identity, spec["frozen_model_id"])
            shutil.copytree(frozen_model_root, model_root)
            _verify_frozen(model_root, identity, spec["frozen_model_id"])
            inference, training, norm = native_datasets(views, spec, model_root)
            model = _load_model(model_root, spec["model_id"], len(spec["factor_ids"]))
        else:
            require(frozen_model_root is None, "UNEXPECTED_FROZEN_ROOT")
            inference, training, norm = native_datasets(views, spec)
            model = _fit_new_model(training, spec, history, run_id)
        scores = library_models._predict(model, inference)
        _write(root / "numeric-runtime.json", _numeric_runtime())
        observe("MODEL_FIT_OR_NO_FIT_REUSE_AND_PREDICTION_COMPLETE")
        require(scores.index.equals(views["score_index"]), "PREDICTION_GRID")
        _guard(started)
        scores.to_frame().to_parquet(root / "scores.parquet")
        if spec["model_mode"] == "FIT_NEW":
            model_root.mkdir()
            structure = library_models._freeze(model, spec["model_id"], norm, model_root)
            _write(
                model_root / "processor.json",
                {
                    "feature_order": spec["factor_ids"],
                    "fit_rows": len(views["fit_frame"]),
                    "fit_index_sha256": views["fit_index_sha256"],
                    "validation_in_fit": False,
                },
            )
            body = {
                "schema_version": MODEL_SCHEMA,
                "identity": identity,
                "structure": structure,
                "files": _inventory(model_root, {"frozen.json"}),
            }
            frozen = {**body, "model_id": digest(body)}
            _write(model_root / "frozen.json", frozen)
        env = library_models._restore_environment(repo, runtime)
        with (root / "restore.log").open("xb") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "scripts.run_combinatorial_research",
                    "restore",
                    "--run-root",
                    str(root),
                    "--proof-output",
                    str(root / "restore-proof.json"),
                ],
                cwd=repo,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=_remaining_timeout(started),
            )
        proof = _read(root / "restore-proof.json")
        require(
            proof.get("model_id") == frozen["model_id"]
            and proof.get("fresh_process") is True
            and proof.get("fit_called") is False
            and proof.get("max_difference") == 0,
            "INDEPENDENT_NO_FIT_PARITY",
        )
        observe("FRESH_PROCESS_NO_FIT_RESTORE_COMPLETE")
        _write(root / "training-history.json", history)
        report = diagnostics(scores, views["raw_labels"], views["label_endpoints"], spec)
        _write(root / "diagnostics.json", report)
        native = importlib.import_module("qtrade.research.combinatorial_native")
        runs = []
        market_benchmarks = {}
        for segment in spec["portfolio_segments"]:
            benchmark = native.run_market_benchmark(
                bundle.get("market_benchmark"), spec, segment, root / "market-benchmarks" / segment
            )
            market_benchmarks[segment] = benchmark
            observe("MARKET_BENCHMARK_" + segment.upper())
            for policy in spec["policy_ids"]:
                _guard(started)
                portfolio = native.run_portfolio_attempt(
                    bundle,
                    spec,
                    scores,
                    segment,
                    policy,
                    root / "portfolios" / f"{segment}-{policy}",
                )
                portfolio["market_benchmark_state"] = benchmark["state"]
                portfolio["market_benchmark_sha256"] = digest(benchmark)
                portfolio["market_excess_total_return_net"] = (
                    portfolio["metrics"]["total_return_net"]
                    - benchmark["metrics"]["total_return_net"]
                    if benchmark["state"] == portfolio["state"] == "COMPLETE_RESEARCH_ONLY"
                    else None
                )
                portfolio["alpha"] = None
                runs.append(portfolio)
                observe("PORTFOLIO_" + segment.upper() + "_" + policy.upper())
        require(
            _sources() == sources
            and file_hash(dataset_root / "contract.json") == spec["dataset_contract_sha256"]
            and library_models._runtime(spec["model_id"]) == runtime,
            "INPUT_CHANGED",
        )
        _guard(started)
        _write(
            root / "resource-stages.json", {"stages": stages, "resource_policy": resource_policy()}
        )
        result = {
            "schema_version": RESULT_SCHEMA,
            "run_id": run_id,
            "state": _portfolio_result_state(runs, spec),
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
            "market_benchmarks": market_benchmarks,
            "diagnostics": report,
            "limitations": LIMITATIONS,
            "live_trading_enabled": False,
            "wiring_only": spec["wiring_only"],
            "valuation_policy": spec.get("valuation_policy", "STRICT_OBSERVED"),
            "files": _inventory(root, {"result.json"}),
            "resource_policy": resource_policy(),
            "elapsed_seconds": monotonic() - started,
            "peak_rss_bytes": resources._peak_rss(),
        }
        _write(root / "result.json", {**result, "result_sha256": digest(result)})
        return verify_result(root)
    except Exception as error:
        observe("FAILED")
        if not (root / "resource-stages.json").exists():
            _write(
                root / "resource-stages.json",
                {"stages": stages, "resource_policy": resource_policy()},
            )
        code = (
            str(error)
            if re.fullmatch(r"COMBINATORIAL_[A-Z0-9_]+", str(error))
            else "DEPENDENCY_OR_NATIVE_FAILURE"
        )
        _write(
            root / "failure.json",
            {
                "run_id": run_id,
                "state": "FAILED",
                "error_type": type(error).__name__,
                "error_code": code,
                "metrics": None,
                "accepted_nav": None,
                "automatic_retry": False,
            },
        )
        raise


def verify_result(root: Path) -> dict[str, Any]:
    require(not (root / "failure.json").exists(), "FAILED_ARCHIVE")
    result = _read(root / "result.json")
    body = {key: value for key, value in result.items() if key != "result_sha256"}
    require(
        result.get("schema_version") == RESULT_SCHEMA
        and result.get("state") in {"COMPLETE_RESEARCH_ONLY", "COMPLETE_WITH_REJECTIONS"}
        and result.get("live_trading_enabled") is False
        and result.get("result_sha256") == digest(body),
        "RESULT_CONTENT_ID",
    )
    require(result["files"] == _inventory(root, {"result.json"}), "RESULT_PHYSICAL_BYTES")
    spec = validate_selection(_read(root / "spec.json"))
    require(result["spec_sha256"] == digest(spec), "RESULT_SPEC")
    require(
        result.get("valuation_policy", "STRICT_OBSERVED")
        == spec.get("valuation_policy", "STRICT_OBSERVED"),
        "RESULT_VALUATION_POLICY",
    )
    require(
        result["state"] == _portfolio_result_state(result["portfolio_runs"], spec),
        "RESULT_OUTCOMES",
    )
    return result


def restore_probe(run_root: Path, proof_output: Path) -> dict[str, Any]:
    """Fresh CLI child reconstructs original fitted state with all fit calls forbidden."""
    import pandas as pd

    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    _numeric_environment()
    spec = validate_selection(_read(run_root / "spec.json"))
    frozen = _read(run_root / "model/frozen.json")
    identity = frozen["identity"]
    require(
        identity.get("numeric_startup_environment") == _numeric_environment(),
        "RESTORE_NUMERIC_ENVIRONMENT",
    )
    inputs = run_root / "inputs"
    require(_sources() == identity["source_sha256"], "RESTORE_SOURCE_IDENTITY")
    require(
        file_hash(inputs / "factors.parquet") == identity["feature_values_sha256"]
        and file_hash(inputs / "eligibility-labels.parquet")
        == identity["eligibility_labels_sha256"],
        "RESTORE_INPUT_BYTES",
    )
    if "execution_status_sha256" in identity:
        require(
            file_hash(inputs / "execution-status.parquet") == identity["execution_status_sha256"],
            "RESTORE_EXECUTION_STATUS_BYTES",
        )
    fields = pd.read_parquet(inputs / "eligibility-labels.parquet")
    bundle = {
        "factors": pd.read_parquet(inputs / "factors.parquet"),
        "labels": fields["label"],
        "label_endpoints": fields["label_endpoint"],
        "score_eligible": fields["score_eligible"],
        "train_eligible": fields["train_eligible"],
        "learning_eligible": fields["learning_eligible"]
        if "learning_eligible" in fields
        else fields["train_eligible"],
    }
    views = prepare_views(bundle, spec)
    require(views["fit_index_sha256"] == identity["fit_index_sha256"], "RESTORE_TRAIN_IDENTITY")
    runtime = library_models._runtime(spec["model_id"])
    require(runtime == identity["runtime"], "RESTORE_RUNTIME_IDENTITY")
    _verify_frozen(run_root / "model", identity, frozen["model_id"])
    importlib.import_module("qlib").init(
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
        joblib_backend="sequential",
        exp_manager={
            "class": "MLflowExpManager",
            "module_path": "qlib.workflow.expm",
            "kwargs": {
                "uri": str(run_root / "restore-tracking"),
                "default_exp_name": "combinatorial-no-fit-restore",
            },
        },
    )

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("COMBINATORIAL_RESTORE_FIT_FORBIDDEN")

    library_models._fit = forbidden
    importlib.import_module("qlib.data.dataset.processor").ZScoreNorm.fit = forbidden
    inference, _, _ = native_datasets(views, spec, run_root / "model")
    model = _load_model(run_root / "model", spec["model_id"], len(spec["factor_ids"]))
    model.fit = forbidden
    scores = library_models._predict(model, inference)
    expected = pd.read_parquet(run_root / "scores.parquet")["score"]
    require(
        scores.index.equals(expected.index) and (scores.to_numpy() == expected.to_numpy()).all(),
        "INDEPENDENT_NO_FIT_PARITY",
    )
    result = {
        "model_id": frozen["model_id"],
        "prediction_rows": len(scores),
        "max_difference": 0,
        "fresh_process": True,
        "fit_called": False,
        "numeric_runtime": _numeric_runtime(),
        "peak_rss_bytes": resources._peak_rss(),
    }
    _write(proof_output, result)
    return result
