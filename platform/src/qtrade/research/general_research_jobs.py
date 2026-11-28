"""Independent immutable research queue; no old-worker or account authority.

Reuse audit: existing canonical hashes, HMAC seals and authenticated HTTP session
policy are reused. vn.py execution/gateway components do not provide frozen
dataset/model provenance or research job orchestration. Native Qlib computation
uses the explicitly pinned Qlib core backend. Legacy profiles are read-only.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research.data_versions import file_hash
from qtrade.research.general_research_comparison import (
    archive_contracts,
    comparison_projection,
    display_numbers,
)
from qtrade.research.workflow import canonical, digest
from qtrade.research.workflow_queue import seal, unseal

PROFILE_SCHEMA = "qtrade.general-research-profile.v1"
NATIVE_PROFILE_SCHEMA = "qtrade.general-research-profile.v2"
LEGACY_BACKEND = "legacy_combinatorial"
NATIVE_BACKEND = "qlib_core"
QUARANTINED_NATIVE_POLICIES = {
    "turnover_target_10pct": "NATIVE_CASH_AUTHORITY_VIOLATION",
}
JOB_SCHEMA = "qtrade.general-research-job.v1"
SOURCE_FILES = (
    "src/qtrade/research/general_research_jobs.py",
    "src/qtrade/research/general_research_comparison.py",
    "src/qtrade/research/general_research_features.py",
    "src/qtrade/research/native_archive_import.py",
    "src/qtrade/research/combinatorial_execution.py",
    "src/qtrade/research/combinatorial_data.py",
    "src/qtrade/research/combinatorial_native.py",
    "src/qtrade/research_startup.py",
    "src/qtrade/research/dynamic_pool.py",
    "src/qtrade/research/research_dataset_acceptance.py",
    "src/qtrade/api/general_research.py",
    "src/qtrade/api/general_research_local.py",
    "src/qtrade/api/general_research_archive.py",
    "scripts/read_general_research_archive.py",
    "scripts/general_research_curve.py",
    "scripts/run_general_research.py",
    "scripts/run_combinatorial_research.py",
    "scripts/serve_general_research.py",
    "src/qtrade/research/general_research_analysis.py",
    "src/qtrade/research/research_analysis.py",
    "src/qtrade/research/combinatorial_diagnostics.py",
    "src/qtrade/research/combinatorial_factor_analysis.py",
    "src/qtrade/research/factor_evaluation.py",
    "src/qtrade/research/factor_library_evaluation.py",
    "src/qtrade/research/metrics.py",
    "src/qtrade/research/signal_baselines.py",
    "src/qtrade/research/workflow_queue.py",
    "scripts/audit_combinatorial_diagnostics.py",
    "scripts/audit_combinatorial_factors.py",
    "scripts/analyze_general_research.py",
)
ANALYSIS_ROOT_ENV = "QTRADE_GENERAL_RESEARCH_ANALYSIS_ROOT"
SPEC_FIELDS = {
    "dataset_id", "factor_ids", "model_id", "policy_ids", "segments",
    "portfolio_segments", "costs", "model_mode", "frozen_model_id",
}
TERMINAL = {"COMPLETE", "COMPLETE_WITH_REJECTIONS", "FAILED"}
PUBLIC_RESULT_FIELDS = (
    "run_id", "state", "model_ref", "prediction_rows", "portfolio_runs", "diagnostics",
    "limitations", "model_mode", "train_rows", "wiring_only", "market_benchmarks",
    "execution_engine", "execution_backend", "feature_set_id", "preparation_sha256",
    "recorder_id", "experiment_name", "task_sha256", "research_authority", "native_records",
    "feature_recipe", "feature_recipe_version", "feature_binding",
    "processor_recipe_id", "processor_recipe",
    "label_id", "label_recipe", "label_binding",
    "policy_parameters", "policy_parameter_bindings", "execution_alignment",
)


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("GENERAL_RESEARCH_" + code)


def disabled() -> None:
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")


def plain_path(value: Any, *, exists: bool = True) -> Path:
    require(type(value) is str and Path(value).is_absolute(), "ABSOLUTE_PRIVATE_PATH")
    path = Path(value)
    require(not any(p.is_symlink() for p in (path, *path.parents)), "PATH_ALIAS")
    require(not exists or path.exists(), "PATH_MISSING")
    return path.resolve()


def read_json(path: Path, bound: int = 4_000_000) -> dict[str, Any]:
    plain_path(str(path))
    require(path.is_file() and path.stat().st_size <= bound, "JSON_BOUND")

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        require(len(items) == len(dict(items)), "DUPLICATE_JSON_KEY")
        return dict(items)

    value = json.loads(path.read_bytes(), object_pairs_hook=pairs)
    require(type(value) is dict, "JSON_OBJECT")
    return dict(value)


def write_once(path: Path, value: dict[str, Any]) -> None:
    """Create-only durable documents; a partial write is never treated as success."""
    plain_path(str(path.parent))
    with path.open("xb") as handle:
        handle.write(canonical(value))
        handle.flush()
        os.fsync(handle.fileno())
    if sys.platform.startswith("linux"):
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def runtime_source_sha256(backend: str = LEGACY_BACKEND) -> str:
    root = Path(__file__).resolve().parents[3]
    inventory = sorted(set(SOURCE_FILES) | set(algorithm(backend).SOURCE_FILES))
    return digest({name: file_hash(root / name) for name in inventory})


def algorithm(backend: str = LEGACY_BACKEND) -> Any:
    """Operator profiles select a closed registry, never a request module path."""
    require(backend in {LEGACY_BACKEND, NATIVE_BACKEND}, "EXECUTION_BACKEND")
    module = {LEGACY_BACKEND: "qtrade.research.combinatorial_execution",
              NATIVE_BACKEND: "qtrade.research.qlib_core"}[backend]
    return importlib.import_module(module)


def safe_error(error: Exception) -> str:
    value = str(error)
    return value if re.fullmatch(r"[A-Z][A-Z0-9_]{1,160}", value) else "EXECUTION_FAILED"


class GeneralResearch:
    def __init__(self, profile: dict[str, Any]) -> None:
        disabled()
        require(profile.get("schema_version") in {PROFILE_SCHEMA, NATIVE_PROFILE_SCHEMA},
                "PROFILE_SCHEMA")
        native = profile["schema_version"] == NATIVE_PROFILE_SCHEMA
        fields = {"schema_version", "source_revision", "runtime_source_sha256", "spool_root",
                  "output_root", "python", "datasets", "frozen_models"}
        require(set(profile) == fields | ({"execution_backend"} if native else set()),
                "PROFILE_FIELDS")
        require(not native or profile["execution_backend"] == NATIVE_BACKEND,
                "EXECUTION_BACKEND")
        self.execution_backend = NATIVE_BACKEND if native else LEGACY_BACKEND
        self.submission_allowed = native
        require(re.fullmatch(r"[a-f0-9]{40}", profile["source_revision"]) is not None,
                "SOURCE_REVISION")
        self.profile = profile
        self.profile_sha256 = digest(profile)
        self.spool = plain_path(profile["spool_root"], exists=False)
        self.output = plain_path(profile["output_root"], exists=False)
        self.python = plain_path(profile["python"])
        repo = Path(__file__).resolve().parents[3]
        for left, right in ((self.spool, self.output), (self.spool, repo), (self.output, repo)):
            require(not left.is_relative_to(right) and not right.is_relative_to(left),
                    "PRIVATE_DISJOINT_STORAGE")
        require(type(profile["datasets"]) is list and len(profile["datasets"]) > 0,
                "DATASETS_REQUIRED")
        self.datasets: dict[str, dict[str, Any]] = {}
        for row in profile["datasets"]:
            require(type(row) is dict and set(row) == {
                "id", "label", "root", "manifest_sha256", "dataset_contract_sha256",
                "acceptance_sha256", "wiring_only",
            } | ({"preparation_root", "preparation_sha256"} if native else set()),
                    "DATASET_FIELDS")
            if native:
                plain_path(row["preparation_root"])
                require(type(row["preparation_sha256"]) is str
                        and re.fullmatch(r"[a-f0-9]{64}", row["preparation_sha256"]) is not None,
                        "PREPARATION_PIN")
            require(type(row["id"]) is str and re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", row["id"])
                    is not None and row["id"] not in self.datasets, "DATASET_ID")
            require(type(row["label"]) is str and 1 <= len(row["label"]) <= 160
                    and type(row["wiring_only"]) is bool, "DATASET_LABEL")
            plain_path(row["root"])
            for key in ("manifest_sha256", "dataset_contract_sha256"):
                require(type(row[key]) is str and re.fullmatch(r"[a-f0-9]{64}", row[key])
                        is not None, "DATASET_PIN")
            require(type(row["acceptance_sha256"]) is str
                    and re.fullmatch(r"[a-f0-9]{64}", row["acceptance_sha256"]) is not None,
                    "ACCEPTANCE_PIN_REQUIRED")
            self.datasets[row["id"]] = row
        require(type(profile["frozen_models"]) is list, "FROZEN_MODELS")
        self.frozen_models: dict[str, dict[str, Any]] = {}
        for row in profile["frozen_models"]:
            require(type(row) is dict and set(row) == {"id", "root", "frozen_sha256"}
                    and type(row["id"]) is str
                    and re.fullmatch(r"[a-f0-9]{64}", row["id"]) is not None
                    and row["id"] not in self.frozen_models, "FROZEN_MODEL_FIELDS")
            plain_path(row["root"])
            require(type(row["frozen_sha256"]) is str
                    and re.fullmatch(r"[a-f0-9]{64}", row["frozen_sha256"]) is not None,
                    "FROZEN_MODEL_PIN")
            self.frozen_models[row["id"]] = row
        self.source()

    def algorithm(self) -> Any:
        return algorithm(self.execution_backend)

    def require_write_backend(self) -> None:
        require(self.submission_allowed and self.execution_backend == NATIVE_BACKEND,
                "LEGACY_WRITE_PATH_RETIRED")

    def source(self) -> None:
        disabled()
        require(runtime_source_sha256(self.execution_backend)
                == self.profile["runtime_source_sha256"], "SOURCE_CHANGED")

    def models(self) -> dict[str, dict[str, Any]]:
        """Successfully verified research artifacts become reusable, never active."""
        result = dict(self.frozen_models)
        registry = self.spool / "frozen-models"
        if not registry.exists():
            return result
        secret = os.environ.get("QTRADE_GENERAL_RESEARCH_SECRET", "")
        require(len(secret) >= 32, "QUEUE_SECRET_REQUIRED")
        for path in registry.iterdir():
            require(re.fullmatch(r"[a-f0-9]{64}\.json", path.name) is not None,
                    "FROZEN_REGISTRY_NAME")
            entry = unseal(read_json(path), secret)
            require(entry["id"] + ".json" == path.name
                    and entry["profile_sha256"] == self.profile_sha256, "FROZEN_REGISTRY_IDENTITY")
            if not (self.spool / entry["job_id"] / "terminal.json").exists():
                continue
            completed = self.job(entry["job_id"], secret=secret)
            if completed["state"] not in {"COMPLETE", "COMPLETE_WITH_REJECTIONS"}:
                continue
            root = plain_path(entry["root"])
            require(root.is_relative_to(self.output)
                    and file_hash(root / "frozen.json") == entry["frozen_sha256"],
                    "FROZEN_REGISTRY_BYTES")
            result.setdefault(entry["id"], entry)
        return result

    def dataset(self, identity: str, *, verify_files: bool = True) -> dict[str, Any]:
        """Only directory reads may use metadata pins; admission checks all files."""
        row = self.datasets[identity]
        loader = importlib.import_module("qtrade.research.dynamic_pool")
        data: dict[str, Any] = loader.load_general_dataset(
            Path(row["root"]), expected_sha256=row["manifest_sha256"],
            verify_files=verify_files,
        )
        require(file_hash(Path(row["root"]) / "contract.json")
                == row["dataset_contract_sha256"], "CONTRACT_CHANGED")
        verifier = importlib.import_module("qtrade.research.research_dataset_acceptance")
        acceptance = verifier.verify_acceptance(
            Path(row["root"]), expected_sha256=row["acceptance_sha256"],
            expected_contract_sha256=row["dataset_contract_sha256"],
        )
        require(acceptance["dataset_id"] == data["dataset_id"]
                and acceptance["manifest_sha256"] == row["manifest_sha256"],
                "ACCEPTANCE_DATASET_BINDING")
        return {**data, "acceptance": acceptance}

    def preparation(self, identity: str, *, verify_files: bool) -> dict[str, Any]:
        """Server-owned immutable preparation; clients cannot choose artifact paths."""
        row = self.datasets[identity]
        require(self.execution_backend == NATIVE_BACKEND, "NATIVE_PREPARATION_REQUIRED")
        from qtrade.research.qlib_core.data import verify_preparation

        value = verify_preparation(
            Path(row["preparation_root"]), expected_sha256=row["preparation_sha256"],
            dataset_root=Path(row["root"]), verify_files=verify_files,
        )
        require(value["dataset"]["contract_sha256"] == row["dataset_contract_sha256"]
                and value["dataset"]["manifest_sha256"] == row["manifest_sha256"]
                and value["dataset"]["acceptance_sha256"] == row["acceptance_sha256"],
                "PREPARATION_DATASET_BINDING")
        return dict(value)

    def _model_reuse_binding(
        self, frozen: dict[str, Any], preparations: dict[str, dict[str, Any]] | None,
        *, parent_evidence: Any = None,
    ) -> dict[str, Any]:
        """Project matching metadata only; submission still verifies the native model.

        Alpha158 is checked against the pinned preparation's full descriptor,
        without importing Qlib into the separate API interpreter.
        """
        require(self.execution_backend == NATIVE_BACKEND
                and frozen.get("schema_version") == "qtrade.combinatorial-model.v1",
                "NATIVE_REUSE_METADATA_REQUIRED")
        identity = frozen["identity"]
        repository = Path(__file__).resolve().parents[3]
        native_sources = identity["source_sha256"]
        require(type(native_sources) is dict and all(
            native_sources.get(name) == file_hash(repository / name) for name in (
                "src/qtrade/research/qlib_core/runner.py",
                "src/qtrade/research/qlib_core/task.py",
                "src/qtrade/research/qlib_core/records.py",
            )), "NATIVE_REUSE_PROVENANCE_UNDETERMINED")
        model, feature_set = identity["model_id"], identity["feature_set_id"]
        require(model in self.algorithm().catalog()["model_ids"]
                and feature_set in {"legacy9", "native9", "alpha158", "composed_v1"},
                "NATIVE_REUSE_COMPONENT_METADATA")
        if feature_set == "composed_v1" or type(identity.get("processor")) is dict:
            require(all(native_sources.get(name) == file_hash(repository / name) for name in (
                "src/qtrade/research/qlib_core/feature_registry.py",
                "src/qtrade/research/qlib_core/processor_registry.py",
            )), "NATIVE_REUSE_RECIPE_PROVENANCE_UNDETERMINED")
        for name in ("dataset_id", "dataset_contract_sha256", "preparation_sha256",
                     "feature_values_sha256"):
            require(type(identity[name]) is str
                    and re.fullmatch(r"[a-f0-9]{64}", identity[name]) is not None,
                    "NATIVE_REUSE_PIN_METADATA")
        pin = identity["preparation_sha256"]
        if preparations is None:
            preparations = {
                row["preparation_sha256"]: self.preparation(alias, verify_files=False)
                for alias, row in self.datasets.items() if row.get("preparation_sha256") == pin
            }
        require(pin in preparations, "NATIVE_REUSE_PREPARATION_UNAVAILABLE")
        prepared = preparations[pin]
        require(prepared["dataset"]["dataset_id"] == identity["dataset_id"]
                and prepared["dataset"]["contract_sha256"] == identity["dataset_contract_sha256"],
                "NATIVE_REUSE_DATASET_BINDING")
        extra = {}
        from qtrade.research.qlib_core import label_registry

        selected_label = label_registry.label_id(identity)
        if selected_label != label_registry.DEFAULT:
            require(identity.get("label_recipe") == label_registry.descriptor(selected_label)
                    and identity.get("label_binding", {}).get("recipe")
                    == identity["label_recipe"]
                    and native_sources.get(label_registry.SOURCE_FILE)
                    == file_hash(repository / label_registry.SOURCE_FILE),
                    "NATIVE_REUSE_LABEL_PROVENANCE_UNDETERMINED")
            extra.update(label_id=selected_label, label_recipe=identity["label_recipe"])
        if feature_set == "composed_v1":
            from qtrade.research.general_research_features import (
                check_composed_identity,
                processor_metadata,
            )

            preparation_root = next(Path(row["preparation_root"])
                                    for row in self.datasets.values()
                                    if row.get("preparation_sha256") == pin)
            factors, definition = check_composed_identity(
                preparation_root, prepared, identity, parent_evidence=parent_evidence)
            processor = processor_metadata(identity)
            extra.update(feature_recipe=definition["feature_recipe"],
                         feature_recipe_version=definition["feature_version"],
                         processor_recipe_id=processor["id"], processor_recipe=processor)
        else:
            factors, original_extra = self._original_reuse_features(prepared, identity)
            extra.update(original_extra)
        if type(identity.get("processor")) is dict and not extra.get("processor_recipe"):
            from qtrade.research.general_research_features import processor_metadata

            processor = processor_metadata(identity)
            extra.update(processor_recipe_id=processor["id"], processor_recipe=processor)
        segments = identity["segments"]
        require(type(segments) is dict and set(segments) == {"train", "valid", "test"},
                "NATIVE_REUSE_ALL_SEGMENTS_REQUIRED")
        ordered = {}
        for name in ("train", "valid", "test"):
            bounds = segments[name]
            require(type(bounds) is list and len(bounds) == 2
                    and all(type(day) is str and date.fromisoformat(day).isoformat() == day
                            for day in bounds) and bounds[0] <= bounds[1],
                    "NATIVE_REUSE_SEGMENT_DATES")
            ordered[name] = list(bounds)
        require(ordered["train"][1] < ordered["valid"][0]
                and ordered["valid"][1] < ordered["test"][0], "NATIVE_REUSE_SEGMENT_OVERLAP")
        return {"state": "CHECKABLE", "dataset_id": identity["dataset_id"],
                "feature_set_id": feature_set, "factor_ids": list(factors), "segments": ordered,
                "preparation_sha256": pin, "model_id": model, "engine": "QLIB_TRAINER_R", **extra}

    @staticmethod
    def _original_reuse_features(prepared: dict[str, Any],
                                 identity: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
        """Preserve the pre-recipe metadata checks and old display fields."""
        feature_set = identity["feature_set_id"]
        definition = prepared["feature_sets"][feature_set]
        names, references = definition["factor_ids"], definition["factor_refs"]
        require(definition["id"] == feature_set and type(names) is list and bool(names)
                and all(type(name) is str for name in names) and len(names) == len(set(names))
                and type(references) is list and len(references) == len(names)
                and prepared["files"][definition["path"]]["sha256"]
                == identity["feature_values_sha256"], "NATIVE_REUSE_FEATURE_DESCRIPTOR")
        if feature_set == "alpha158":
            definition_body = {name: definition[name] for name in (
                "id", "factor_ids", "expressions", "native_expressions_before_field_alias",
                "input_field_aliases", "required_fields", "qlib_version", "numeric_policy",
                "label", "legacy_semantic_change", "future_label_validity_used_for_score_mask",
            )}
            version = digest(definition_body)
            expressions = definition["expressions"]
            require(len(names) == 158 and len(expressions) == 158
                    and definition["feature_version"] == version
                    and definition["qlib_version"] == "0.9.7"
                    and definition["future_label_validity_used_for_score_mask"] is False
                    and references == [
                        {"factor_id": "qtrade.qlib-core.alpha158." + name,
                         "factor_version": version,
                         "definition_sha256": digest({"definition": definition_body,
                                                      "name": name, "expression": expression})}
                        for name, expression in zip(names, expressions, strict=True)
                    ] and identity["factor_ids"] == names,
                    "NATIVE_REUSE_ALPHA158_COMPLETE_ORDERED_DESCRIPTOR")
            factors = ["Alpha158"]
        else:
            from qtrade.research.qlib_core.features import descriptor

            expected = descriptor(feature_set)  # legacy9/native9 are pure JSON.
            require(all(definition.get(key) == value for key, value in expected.items()),
                    "NATIVE_REUSE_REVIEWED_FACTOR_DESCRIPTOR")
            factors = identity["factor_ids"]
            require(type(factors) is list and bool(factors)
                    and all(type(name) is str and name in names for name in factors)
                    and len(factors) == len(set(factors)), "NATIVE_REUSE_FACTOR_ORDER")
        selected_names = names if feature_set == "alpha158" else factors
        require(identity["factor_refs"] == [references[names.index(name)]
                                            for name in selected_names],
                "NATIVE_REUSE_ORDERED_FACTOR_REFERENCES")
        return list(factors), {}

    def model_catalog_row(
        self, row: dict[str, Any], *, preparations: dict[str, dict[str, Any]] | None = None,
        parent_evidence: Any = None,
    ) -> dict[str, Any]:
        """Only pinned frozen metadata may describe a model; unknown stays absent."""
        result = {"id": row["id"], "frozen_sha256": row["frozen_sha256"],
                  "reuse_binding": {"state": "UNDETERMINED",
                                    "reasons": ["NATIVE_REUSE_METADATA_UNAVAILABLE"]}}
        try:
            path = plain_path(str(Path(row["root"]) / "frozen.json"))
            require(file_hash(path) == row["frozen_sha256"], "FROZEN_REGISTRY_BYTES")
            frozen = read_json(path)
            require(frozen["model_id"] == row["id"]
                    and digest({k: v for k, v in frozen.items() if k != "model_id"}) == row["id"],
                    "FROZEN_CONTENT_ID")
            identity = frozen["identity"]
            model = identity["model_id"]
            start, end = identity["segments"]["train"]
            require(type(model) is str and re.fullmatch(r"[a-z0-9_]{1,64}", model) is not None
                    and type(start) is str and type(end) is str
                    and date.fromisoformat(start).isoformat() == start
                    and date.fromisoformat(end).isoformat() == end and start <= end,
                    "FROZEN_DISPLAY_IDENTITY")
            result.update(model_id=model, train_start=start, train_end=end)
            result["reuse_binding"] = self._model_reuse_binding(
                frozen, preparations, parent_evidence=parent_evidence)
        except (ValueError, OSError, KeyError, TypeError, IndexError, StopIteration) as error:
            result["reuse_binding"] = {"state": "UNDETERMINED", "reasons": [safe_error(error)]}
        return result

    def catalog(self) -> dict[str, Any]:
        self.source()
        from qtrade.research.general_research_features import CatalogParentEvidence

        parent_evidence = CatalogParentEvidence()
        datasets, preparations = [], {}
        definitions = self.algorithm().catalog().get("feature_sets")
        selectable_sets = ({item["id"] for item in definitions}
                           if type(definitions) is list else None)
        for identity, row in self.datasets.items():
            try:
                data = self.dataset(identity, verify_files=False)
                quality = data["quality"]
                preparation = (self.preparation(identity, verify_files=False)
                               if self.execution_backend == NATIVE_BACKEND else None)
                if preparation is not None:
                    preparations[row["preparation_sha256"]] = preparation
                feature_options = {}
                if preparation is not None:
                    from qtrade.research.general_research_features import availability

                    feature_options = availability(Path(row["preparation_root"]), preparation,
                                                   parent_evidence=parent_evidence)
                decision_sessions = (preparation["scope"]["decision_sessions"]
                                     if preparation is not None else data["sessions"])
                allowed = ((row["wiring_only"] and data["acceptance"]["state"] == "WIRING_ONLY")
                           or not row["wiring_only"]
                           and data["acceptance"]["formal_experiments_allowed"] is True
                           and quality["large_run_allowed"] is True)
                datasets.append({
                    "id": identity, "label": row["label"], "dataset_id": data["dataset_id"],
                    "manifest_sha256": row["manifest_sha256"],
                    "dataset_contract_sha256": row["dataset_contract_sha256"],
                    "acceptance_sha256": row["acceptance_sha256"],
                    "wiring_only": row["wiring_only"],
                    "submittable": allowed and self.submission_allowed,
                    "data_start": data["sessions"][0], "data_end": data["sessions"][-1],
                    "sessions": decision_sessions,
                    "instrument_count": (len(preparation["scope"]["instruments"])
                                         if preparation is not None and "scope" in preparation
                                         else len(data["instruments"])),
                    "default_segments": ([{"name": name, "start": bounds[0], "end": bounds[1]}
                                          for name in ("train", "valid", "test")
                                          for bounds in [preparation["segments"][name]]]
                                         if preparation is not None else
                                         [{key: segment[key] for key in ("name", "start", "end")}
                                          for segment in data["contract"]["segments"]]),
                    **({"feature_set_ids": [name for name in preparation["feature_sets"]
                                          if selectable_sets is None or name in selectable_sets] + (
                            ["composed_v1"] if feature_options.get("ready_sets") else []),
                        "feature_recipe_availability": feature_options,
                        "preparation_sha256": row["preparation_sha256"],
                        "prepared_decision_start": decision_sessions[0],
                        "prepared_decision_end": decision_sessions[-1]}
                       if preparation is not None else {}),
                    "quality": {**quality, "acceptance_state": data["acceptance"]["state"],
                                "formal_experiments_allowed":
                                    data["acceptance"]["formal_experiments_allowed"]},
                })
            except (ValueError, OSError, KeyError, TypeError) as error:
                datasets.append({
                    "id": identity, "label": row["label"], "dataset_id": None,
                    "manifest_sha256": row["manifest_sha256"],
                    "dataset_contract_sha256": row["dataset_contract_sha256"],
                    "acceptance_sha256": row["acceptance_sha256"],
                    "wiring_only": row["wiring_only"], "submittable": False,
                    "sessions": [], "instrument_count": None,
                    "quality": {"state": "UNVERIFIED", "large_run_allowed": False,
                                "reasons": [safe_error(error)]},
                })
        algorithms = self.algorithm().catalog()
        if self.execution_backend == NATIVE_BACKEND:
            from qtrade.research.general_research_features import label_options

            algorithms = {**algorithms,
                          "policy_ids": [p for p in algorithms["policy_ids"]
                                         if p not in QUARANTINED_NATIVE_POLICIES],
                          "unavailable_policies": [
                              {"id": p, "state": "QUARANTINED", "reason": reason}
                              for p, reason in QUARANTINED_NATIVE_POLICIES.items()],
                          "label_options": label_options(),
                          "default_valuation_policy": "CONFIRMED_SUSPENSION_LAST_MARK"}
        body = {
            **AUTHORITY, "schema_version": "qtrade.general-research-catalog.v1", "enabled": True,
            "profile_sha256": self.profile_sha256, "algorithms": algorithms,
            "execution_backend": self.execution_backend,
            "submission_allowed": self.submission_allowed, "read_only": not self.submission_allowed,
            "datasets": datasets,
            "frozen_models": [self.model_catalog_row(row, preparations=preparations,
                                                     parent_evidence=parent_evidence)
                              for row in self.models().values()],
            "model_activation": False, "paper_admission": False,
        }
        parent_evidence.finish()
        body = display_numbers(body)
        return {**body, "catalog_sha256": digest(body)}

    def _require_native_reuse_selection(
        self, selected: dict[str, Any], identity: dict[str, Any], prepared: dict[str, Any],
        recipe: tuple[dict[str, Any], dict[str, Any]] | None,
    ) -> None:
        """Reject declared incompatibility before enqueue; native full verification remains.

        Reuse the already verified preparation and selected parent binding. This
        reads no model state and performs no second parent-table/grid scan.
        """
        from qtrade.research.general_research_features import processor_metadata
        from qtrade.research.qlib_core import processor_registry

        for key in ("dataset_id", "dataset_contract_sha256", "preparation_sha256",
                    "model_id", "feature_set_id", "segments"):
            require(identity.get(key) == selected[key], "FROZEN_MODEL_SELECTION_MISMATCH")
        require(processor_metadata(identity) == processor_registry.identity(selected),
                "FROZEN_MODEL_PROCESSOR_MISMATCH")
        if selected["feature_set_id"] == "composed_v1":
            require(recipe is not None, "FROZEN_MODEL_RECIPE_BINDING_REQUIRED")
            definition, binding = recipe
            require(
                identity.get("factor_ids") == selected["factor_ids"]
                and identity.get("factor_refs") == definition["factor_refs"]
                and identity.get("feature_recipe") == definition["feature_recipe"]
                and identity.get("feature_recipe_version") == definition["feature_version"]
                and identity.get("feature_values_sha256") == digest(binding)
                and identity.get("feature_values_digest_kind") == binding["digest_kind"],
                "FROZEN_MODEL_ORDERED_FEATURE_MISMATCH",
            )
        else:
            factors, _ = self._original_reuse_features(prepared, identity)
            require(factors == selected["factor_ids"], "FROZEN_MODEL_ORDERED_FEATURE_MISMATCH")

    def selection(self, spec: dict[str, Any]) -> tuple[dict[str, Any], Path | None]:
        require(type(spec) is dict and set(spec) >= SPEC_FIELDS
                and set(spec) <= SPEC_FIELDS | {"valuation_policy", "feature_set_id",
                                               "feature_recipe", "processor_recipe_id", "label_id",
                                               "policy_parameters"},
                "SELECTION_FIELDS")
        require(spec.get("valuation_policy", "STRICT_OBSERVED") in {
            "STRICT_OBSERVED", "CONFIRMED_SUSPENSION_LAST_MARK",
        }, "VALUATION_POLICY")
        if self.execution_backend == NATIVE_BACKEND:
            from qtrade.research.qlib_core import label_registry, policy_parameters

            label_registry.label_id(spec)
            policy_parameters.validate(spec)
            require(type(spec["policy_ids"]) is list
                    and all(type(p) is str and p not in QUARANTINED_NATIVE_POLICIES
                            for p in spec["policy_ids"]),
                    "POLICY_QUARANTINED_NATIVE_CASH_AUTHORITY")
        require(spec["dataset_id"] in self.datasets, "DATASET_NOT_CONFIGURED")
        row = self.datasets[spec["dataset_id"]]
        data = self.dataset(spec["dataset_id"])
        require((row["wiring_only"] and data["acceptance"]["state"] == "WIRING_ONLY")
                or not row["wiring_only"]
                and data["acceptance"]["formal_experiments_allowed"] is True
                and data["quality"]["large_run_allowed"] is True,
                "DATA_QUALITY_BLOCKS_LARGE_RUN")
        require(spec["model_mode"] in {"FIT_NEW", "REUSE_FROZEN"}, "MODEL_MODE")
        frozen = None
        if spec["model_mode"] == "REUSE_FROZEN":
            models = self.models()
            require(spec["frozen_model_id"] in models, "FROZEN_MODEL_NOT_CONFIGURED")
            model = models[spec["frozen_model_id"]]
            frozen = plain_path(model["root"])
            require(file_hash(frozen / "frozen.json") == model["frozen_sha256"],
                    "FROZEN_MODEL_CHANGED")
            if self.execution_backend == NATIVE_BACKEND:
                frozen_identity = read_json(frozen / "frozen.json")["identity"]
                require(label_registry.label_id(frozen_identity) == label_registry.label_id(spec),
                        "FROZEN_MODEL_LABEL_MISMATCH")
        else:
            require(spec["frozen_model_id"] is None, "FIT_NEW_WITH_FROZEN_ID")
        preparation_binding = {}
        recipe = None
        if self.execution_backend == NATIVE_BACKEND:
            prepared = self.preparation(spec["dataset_id"], verify_files=True)
            if spec.get("feature_set_id") == "composed_v1":
                from qtrade.research.general_research_features import prepared_binding

                recipe = prepared_binding(Path(row["preparation_root"]), prepared, spec)
            else:
                require(spec.get("feature_set_id", "legacy9") in prepared["feature_sets"],
                        "FEATURE_SET_NOT_PREPARED")
            decisions = set(prepared.get("scope", {}).get("decision_sessions", data["sessions"]))
            require(all(segment[edge] in decisions for segment in spec["segments"]
                        for edge in ("start", "end")), "PREPARATION_SEGMENTS")
            preparation = plain_path(row["preparation_root"])
            preparation_binding = {"preparation_root": str(preparation),
                                   "preparation_sha256": row["preparation_sha256"]}
        selected = {**spec, **preparation_binding, "dataset_id": data["dataset_id"],
                    "dataset_contract_sha256": row["dataset_contract_sha256"],
                    "acceptance_sha256": row["acceptance_sha256"],
                    "wiring_only": row["wiring_only"]}
        sessions = set(data["sessions"])
        segments = selected["segments"]
        require(type(segments) is list and [x["name"] for x in segments]
                == ["train", "valid", "test"], "SEGMENTS")
        previous = ""
        for segment in segments:
            require(set(segment) == {"name", "start", "end"}
                    and segment["start"] in sessions and segment["end"] in sessions
                    and previous < segment["start"] <= segment["end"], "SESSION_BOUNDARIES")
            previous = segment["end"]
        selected["segments"] = {row["name"]: [row["start"], row["end"]] for row in segments}
        selected = dict(self.algorithm().validate_selection(selected))
        if frozen is not None and self.execution_backend == NATIVE_BACKEND:
            self._require_native_reuse_selection(selected, frozen_identity, prepared, recipe)
        return selected, frozen

    def submit(self, body: dict[str, Any], *, actor: str, secret: str) -> dict[str, Any]:
        self.source()
        self.require_write_backend()
        require(set(body) == {"catalog_sha256", "job_id", "spec"}, "SUBMIT_FIELDS")
        identity = body["job_id"]
        require(type(identity) is str and re.fullmatch(r"[a-f0-9]{32}", identity) is not None,
                "JOB_ID")
        require(type(actor) is str and 1 <= len(actor) <= 100, "ACTOR")
        root = self.spool / identity
        if root.exists():
            old = self.request(identity, secret)
            require(old["profile_sha256"] == self.profile_sha256
                    and old["catalog_sha256"] == body["catalog_sha256"]
                    and old["actor"] == actor and old["spec"] == body["spec"],
                    "IDEMPOTENCY_CONFLICT")
            return self.job(identity, secret=secret)
        require(body["catalog_sha256"] == self.catalog()["catalog_sha256"], "STALE_CATALOG")
        selected, _ = self.selection(body["spec"])
        payload = {
            "schema_version": JOB_SCHEMA, "job_id": identity, "run_id": "general-" + identity,
            "profile_sha256": self.profile_sha256, "catalog_sha256": body["catalog_sha256"],
            "actor": actor, "spec": body["spec"], "selection": selected,
            "execution_backend": self.execution_backend,
        }
        self.spool.mkdir(parents=True, exist_ok=True)
        try:
            root.mkdir()
        except FileExistsError:
            require(False, "SUBMISSION_CONCURRENT_RETRY_SAME_ID")
        write_once(root / "request.json", seal({**payload,
                   "submitted_at": datetime.now(UTC).isoformat()}, secret))
        return self.job(identity, secret=secret)

    def request(self, identity: str, secret: str) -> dict[str, Any]:
        require(type(identity) is str and re.fullmatch(r"[a-f0-9]{32}", identity) is not None,
                "JOB_ID")
        value = unseal(read_json(self.spool / identity / "request.json"), secret)
        require(value["schema_version"] == JOB_SCHEMA and value["job_id"] == identity,
                "REQUEST_IDENTITY")
        return value

    def job(self, identity: str, *, secret: str) -> dict[str, Any]:
        request = self.request(identity, secret)
        root = self.spool / identity
        state, status = "QUEUED", None
        for name in ("terminal.json", "claim.json"):
            if (root / name).exists():
                value = unseal(read_json(root / name), secret)
                require(value["job_id"] == identity
                        and value["request_sha256"] == digest(request), "STATUS_IDENTITY")
                state = value["state"]
                status = {key: value[key] for key in (
                    "state", "error_class", "error_code", "completed_at", "result_sha256",
                    "claimed_at", "algorithm_run_id",
                    "analysis_state", "analysis_id", "analysis_file_sha256",
                    "analysis_receipt_sha256", "analysis_failure_sha256",
                    "analysis_error_class", "analysis_error_code",
                ) if key in value}
                break
        return {**AUTHORITY, "schema_version": JOB_SCHEMA, "job_id": identity,
                "run_id": request["run_id"], "state": state, "status": status,
                "submitted_at": request["submitted_at"], "spec": request["spec"],
                "profile_sha256": request["profile_sha256"],
                "catalog_sha256": request["catalog_sha256"],
                "model_activation": False, "paper_admission": False,
                **({"origin": request["origin"]} if "origin" in request else {})}

    def jobs(self, *, secret: str) -> list[dict[str, Any]]:
        if not self.spool.exists():
            return []
        rows = [self.job(path.name, secret=secret) for path in self.spool.iterdir()
                if re.fullmatch(r"[a-f0-9]{32}", path.name)]
        return sorted(rows, key=lambda row: row["submitted_at"], reverse=True)

    def result(self, identity: str, *, secret: str) -> dict[str, Any]:
        job = self.job(identity, secret=secret)
        require(job["state"] in TERMINAL - {"FAILED"}, "RESULT_NOT_COMPLETE")
        root = self.output / identity
        result = self.algorithm().verify_result(root)
        public = read_json(self.spool / identity / "queue-result.json", 16_000_000)
        require(digest(public) == job["status"]["result_sha256"], "RESULT_CHANGED")
        require(public["run_id"] == result["run_id"], "ALGORITHM_RUN_IDENTITY")
        return {**job, "result": public}

    def comparison(self, *, secret: str) -> dict[str, Any]:
        """Sealed completion projections; no archive scan on every page refresh."""
        rows = []
        for job in self.jobs(secret=secret):
            if job["state"] in TERMINAL - {"FAILED"}:
                public = read_json(self.spool / job["job_id"] / "queue-result.json", 16_000_000)
                require(digest(public) == job["status"]["result_sha256"], "RESULT_CHANGED")
                require(public["run_id"] == job["status"]["algorithm_run_id"],
                        "ALGORITHM_RUN_IDENTITY")
                job = {**job, "result": public}
            rows.append(job)
        return comparison_projection(rows)


def load_profile(path: Path) -> GeneralResearch:
    return GeneralResearch(read_json(path))


def configured_analysis_root(service: GeneralResearch, *,
                             protected_roots: tuple[Path, ...] = ()) -> Path | None:
    """Only an operator environment path enables analysis; no request path input."""
    value = os.environ.get(ANALYSIS_ROOT_ENV)
    if not value:
        return None
    from qtrade.research.general_research_analysis import validate_analysis_root

    preparation_roots = tuple(Path(row["preparation_root"])
                              for row in service.datasets.values()
                              if "preparation_root" in row)
    return Path(validate_analysis_root(service, plain_path(value, exists=False),
                                       protected_roots=(*protected_roots, *preparation_roots)))


def _completion_analysis(service: GeneralResearch, identity: str, public: dict[str, Any],
                         root: Path, binding: dict[str, Any], secret: str) -> dict[str, Any]:
    """Analysis owns separate evidence; it cannot turn a native success into failure."""
    try:
        from qtrade.research.general_research_analysis import analyze_claimed_job

        view = analyze_claimed_job(service, identity, public, root, secret=secret)
        require(view["job_id"] == identity and view["source_run_id"] == public["run_id"]
                and view["profile_sha256"] == service.profile_sha256, "ANALYSIS_IDENTITY")
        require(view["state"] in {"COMPLETE_RESEARCH_ANALYSIS", "FAILED",
                                  "INCOMPLETE_REQUIRES_RECONCILIATION"}, "ANALYSIS_STATE")
        service.source()
        status = {"analysis_state": view["state"]}
        for name in ("analysis_id", "analysis_file_sha256"):
            if view.get(name) is not None:
                status[name] = view[name]
        for source, target in (("receipt_sha256", "analysis_receipt_sha256"),
                               ("error_class", "analysis_error_class"),
                               ("error_code", "analysis_error_code")):
            if view.get(source) is not None:
                status[target] = view[source]
        return status
    except Exception as error:
        failure = {**binding, "schema_version": "qtrade.general-research-analysis-failure.v1",
            "profile_sha256": service.profile_sha256, "source_run_id": public["run_id"],
            "native_queue_result_sha256": digest(public), "state": "FAILED",
            "error_class": type(error).__name__, "error_code": safe_error(error),
            "metrics": None, "rank": None, "model_fit_performed": False,
            "prediction_performed": False, "portfolio_replay_performed": False,
            "automatic_retry": False, "observed_at": datetime.now(UTC).isoformat()}
        status = {"analysis_state": "FAILED", "analysis_error_class": type(error).__name__,
                  "analysis_error_code": safe_error(error)}
        try:
            failure["native_result_file_sha256"] = file_hash(
                service.output / identity / "result.json")
            path = service.spool / identity / "analysis-failure.json"
            write_once(path, seal(failure, secret))
            status["analysis_failure_sha256"] = file_hash(path)
        except Exception:
            # Never retry or replace an existing partial analysis/failure. Its
            # native archive remains intact and requires operator reconciliation.
            status["analysis_state"] = "INCOMPLETE_REQUIRES_RECONCILIATION"
        return status


def worker_once(service: GeneralResearch, *, secret: str) -> dict[str, Any] | None:
    """Claims are permanent, including crashes. Human reconciliation is required."""
    service.source()
    service.require_write_backend()
    analysis_root = configured_analysis_root(service)
    for job in reversed(service.jobs(secret=secret)):
        if job["state"] != "QUEUED":
            continue
        identity = job["job_id"]
        request = service.request(identity, secret)
        root = service.spool / identity
        binding = {"job_id": identity, "request_sha256": digest(request)}
        try:
            write_once(root / "claim.json", seal({**binding,
                       "state": "CLAIMED_REQUIRES_RECONCILIATION_IF_WORKER_EXITED",
                       "claimed_at": datetime.now(UTC).isoformat()}, secret))
        except FileExistsError:
            continue
        try:
            require(request["profile_sha256"] == service.profile_sha256, "PROFILE_CHANGED")
            require(request.get("execution_backend") == service.execution_backend,
                    "EXECUTION_BACKEND_CHANGED")
            selection, frozen = service.selection(request["spec"])
            require(selection == request["selection"], "SELECTION_CHANGED")
            data = service.datasets[request["spec"]["dataset_id"]]
            output = service.output / identity
            service.output.mkdir(parents=True, exist_ok=True)
            value = service.algorithm().execute_job(
                dataset_root=Path(data["root"]), spec=selection, output_root=output,
                source_revision=service.profile["source_revision"], frozen_model_root=frozen,
            )
            service.source()
            verified = service.algorithm().verify_result(output)
            require(value["run_id"] == verified["run_id"], "RESULT_RUN_ID")
            require(value["state"] in {"COMPLETE", "COMPLETE_WITH_REJECTIONS",
                                       "COMPLETE_RESEARCH_ONLY"}, "ALGORITHM_FAILED")
            public = {key: verified[key] for key in PUBLIC_RESULT_FIELDS if key in verified}
            public["comparison_contracts"] = archive_contracts(output, verified, selection)
            write_once(root / "queue-result.json", public)
            if public.get("model_ref") and frozen is None:
                model_id = public["model_ref"]
                require(type(model_id) is str and re.fullmatch(r"[a-f0-9]{64}", model_id)
                        is not None, "FROZEN_RESULT_ID")
                frozen_root = output / "model"
                frozen_sha256 = file_hash(frozen_root / "frozen.json")
                registry = service.spool / "frozen-models"
                registry.mkdir(exist_ok=True)
                entry = {"id": model_id, "root": str(frozen_root),
                         "frozen_sha256": frozen_sha256,
                         "job_id": identity,
                         "profile_sha256": service.profile_sha256}
                path = registry / (model_id + ".json")
                if not path.exists():
                    write_once(path, seal(entry, secret))
                else:
                    require(unseal(read_json(path), secret)["frozen_sha256"] == frozen_sha256,
                            "FROZEN_REGISTRY_CONFLICT")
            terminal = {**binding, "state": "COMPLETE" if public["state"]
                        == "COMPLETE_RESEARCH_ONLY" else public["state"],
                        "result_sha256": digest(public), "algorithm_run_id": public["run_id"]}
        except Exception as error:
            terminal = {**binding, "state": "FAILED", "error_class": type(error).__name__,
                        "error_code": safe_error(error)}
        if terminal["state"] != "FAILED" and analysis_root is not None:
            terminal.update(_completion_analysis(
                service, identity, public, analysis_root, binding, secret))
        write_once(root / "terminal.json", seal({**terminal,
                   "completed_at": datetime.now(UTC).isoformat()}, secret))
        return signed(service.job(identity, secret=secret))
    return None
