"""Opt-in local workbench jobs over the existing research experiment command.

Reuse/gap audit: READY and FactorRegistry own immutable inputs; the existing
orchestrator owns evaluation, fixed feature-Ridge and comparison. Workflow
actor/body and seal/unseal own authentication and request integrity. A separate
directory and exclusive claims fill the local submission gap; GitQueue and
production workers never see these jobs. vn.py has no research job runner.

Operator profiles are private files, not browser input. They pin actual runtime
bytes, exact READY bindings, approved requests/universes, reference settings,
stage budgets and hard process budgets. No profile is installed by default.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from qtrade.monitoring.data_freshness import AUTHORITY
from qtrade.research import daily_ridge_signal as frozen_ridge
from qtrade.research import execution_context, signal_portfolio
from qtrade.research import factor_evaluation as daily
from qtrade.research import factor_feature_model as model
from qtrade.research import factor_long_backtest as replay
from qtrade.research import factor_long_evaluation as archive
from qtrade.research import qlib_feature_model as qlib_model
from qtrade.research import research_experiment as experiment
from qtrade.research.data_versions import file_hash
from qtrade.research.experiment_comparison import verify_comparison_archive
from qtrade.research.factor_registry import FactorRegistry, validate_definition
from qtrade.research.factor_strategy_contract import validate_strategy
from qtrade.research.strategy_contract import ready_dataset, supported_universe
from qtrade.research.workflow import canonical, digest
from qtrade.research.workflow_queue import seal, unseal

SCHEMA = "qtrade.research-workbench-profile.v1"
JOB_SCHEMA = "qtrade.research-workbench-job.v1"
MODEL_IDS = {"factor-only": "FACTOR_ONLY", "factor-feature-ridge-alpha1": "RIDGE"}
ALPHA_MODEL_ID = "alpha158-lgbm-close1-pilot"
LIMITATIONS = [
    "POSTHOC_RESEARCH_NOT_UNSEEN_PERFORMANCE",
    "FIXED_FEATURE_RIDGE_ALPHA_1_NO_TUNING_NOT_ALPHA158",
    "FIXED_APPROVED_TOPK_COST_PROFILE_NO_PAPER_OR_LIVE_AUTHORITY",
    "POLLING_PROCESS_GROUP_RSS_TIME_OUTPUT_SUPERVISION",
    "CRASHED_RUNNING_JOBS_REQUIRE_HUMAN_RECONCILIATION_NO_AUTOMATIC_REPLAY",
    "SOURCE_REVISION_LABEL_WITH_EXACT_RUNTIME_BYTES_NOT_GIT_CERTIFICATION",
    "QUEUED_SUBMISSION_EXPIRES_AFTER_ONE_HOUR_NEW_ID_REQUIRED_AFTER_EXPIRY",
]
_PROFILE_FIELDS = {
    "schema_version",
    "profile_id",
    "enabled",
    "source_revision",
    "runtime_source_sha256",
    "data_database",
    "factor_database",
    "reference_definition",
    "research_python",
    "research_python_sha256",
    "spool_root",
    "output_root",
    "budgets",
    "hard_limits",
    "factor_refs",
    "datasets",
}
_DATASET_FIELDS = {
    "id",
    "label",
    "version_root",
    "data_binding",
    "request",
    "maturity_at",
    "parent",
    "instruments_sha256",
    "limitations",
}
_SPEC_FIELDS = {"data_id", "factor_ids", "model_id", "segments", "portfolio_segment"}
_HARD_FIELDS = {"seconds", "rss_bytes", "output_bytes", "minimum_free_bytes"}


def _public_template(template: dict[str, Any]) -> dict[str, Any]:
    reference = template["reference_definition"]
    return cast(dict[str, Any], daily._copy({"id": template["id"], "label": template["label"],
                **{key: reference[key] for key in ("strategy_id", "strategy_version",
                                                  "evidence_sha256", "portfolio", "execution")}}))


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("WORKBENCH_" + code)


def _id(value: Any) -> bool:
    return type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value) is not None


def runtime_source_sha256() -> str:
    """Pin actual release bytes; never normalize CRLF or trust a revision label."""
    root = Path(__file__).resolve().parents[3]
    names = {
        *("src/qtrade/" + name for name in daily._source_snapshot()),
        *experiment.SOURCES,
        *signal_portfolio.SOURCES,
        *qlib_model._sources(),
        execution_context.SOURCE,
        "src/qtrade/research/factor_long_evaluation.py",
        "src/qtrade/research/factor_strategy_contract.py",
        "src/qtrade/research/factor_strategy_backtest.py",
        "src/qtrade/research/signal_portfolio.py",
        "src/qtrade/research/experiment_comparison.py",
        "src/qtrade/research/workbench_jobs.py",
        "src/qtrade/research/workflow_queue.py",
        "scripts/run_research_workbench.py",
        "scripts/run_qlib_worker.py",
        "scripts/publish_research_snapshot.py",
        "src/qtrade/api/research_workbench.py",
        "src/qtrade/api/research_workflow.py",
    }
    return digest({name: file_hash(root / name) for name in sorted(names)})


def _path(value: Any, *, exists: bool = True, directory: bool = False) -> Path:
    require(type(value) is str and Path(value).is_absolute(), "ABSOLUTE_OPERATOR_PATH_REQUIRED")
    path = Path(value)
    require(not any(p.is_symlink() for p in (path, *path.parents)), "PATH_LINK_FORBIDDEN")
    if exists:
        require(path.is_dir() if directory else path.is_file(), "OPERATOR_PATH_MISSING")
        if not directory:
            require(path.stat().st_nlink == 1, "PATH_LINK_FORBIDDEN")
    return path.resolve()


def _write(path: Path, value: dict[str, Any]) -> None:
    """Create-only, flushed immutable evidence; no mutable state file is needed."""
    _path(str(path), exists=False)
    with path.open("xb") as handle:
        handle.write(canonical(value) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    if os.name == "posix":
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _read(path: Path, maximum: int = 1_000_000) -> dict[str, Any]:
    _path(str(path))
    result = archive._read_json(path, maximum)
    require(type(result) is dict, "OBJECT_REQUIRED")
    return result  # type: ignore[no-any-return]


def _disjoint(left: Path, right: Path) -> bool:
    return not (left == right or left.is_relative_to(right) or right.is_relative_to(left))


class Workbench:
    """One explicit operator profile. Its private paths never enter public responses."""

    def __init__(self, value: dict[str, Any]) -> None:
        daily._disabled()
        self.profile = daily._copy(value)
        require(
            _PROFILE_FIELDS <= set(value) <= _PROFILE_FIELDS
                | {"alpha158", "strategy_templates", "frozen_ridge_models"}
            and value["schema_version"] == SCHEMA, "PROFILE_FIELDS"
        )
        require(value["enabled"] is True and _id(value["profile_id"]), "PROFILE_DISABLED_OR_ID")
        require(
            type(value["source_revision"]) is str
            and re.fullmatch(r"[a-f0-9]{40}", value["source_revision"]) is not None,
            "SOURCE_REVISION",
        )
        self._source()
        self.data_db = _path(value["data_database"])
        self.factor_db = _path(value["factor_database"])
        self.python = self._python()
        self.spool = _path(value["spool_root"], exists=False, directory=True)
        self.output = _path(value["output_root"], exists=False, directory=True)
        protected = [
            Path(__file__).resolve().parents[3],
            self.data_db,
            self.factor_db,
            self.python,
            self.python.resolve(),
        ]
        require(
            type(value["datasets"]) is list and 1 <= len(value["datasets"]) <= 8, "DATASET_BOUND"
        )
        for row in value["datasets"]:
            require(type(row) is dict and set(row) == _DATASET_FIELDS, "DATASET_FIELDS")
            protected.append(_path(row["version_root"], directory=True))
            if row["parent"] is not None:
                require(
                    type(row["parent"]) is dict
                    and set(row["parent"]) == {"root", "specification_sha256"},
                    "PARENT_FIELDS",
                )
                protected.append(_path(row["parent"]["root"], directory=True))
        require(
            _disjoint(self.spool, self.output)
            and all(
                _disjoint(folder, source)
                for folder in (self.spool, self.output)
                for source in protected
            ),
            "STORAGE_OVERLAPS_PROTECTED_INPUT",
        )
        require(
            not any(
                part.casefold()
                in {
                    "production",
                    "prod",
                    "active",
                    "services",
                    "forward-paper",
                    "requests",
                }
                for folder in (self.spool, self.output)
                for part in folder.parts
            ),
            "ISOLATED_NONPRODUCTION_STORAGE_REQUIRED",
        )
        limits = value["budgets"]
        require(
            type(limits) is dict and set(limits) == {"evaluation", "model", "portfolio"},
            "STAGE_BUDGET_FIELDS",
        )
        archive._budgets(limits["evaluation"])
        model._budgets(limits["model"])
        replay._budgets(limits["portfolio"])
        hard = value["hard_limits"]
        require(
            type(hard) is dict
            and set(hard) == _HARD_FIELDS
            and all(type(number) is int and number > 0 for number in hard.values()),
            "HARD_BUDGETS_REQUIRED",
        )
        self.reference = validate_strategy(
            value["reference_definition"], verify_runtime_source=True
        )
        self.strategy_templates: dict[str, dict[str, Any]] = {}
        self.default_strategy_id: str | None = None
        if "strategy_templates" in value:
            templates = self.profile["strategy_templates"]
            require(type(templates) is list and 1 <= len(templates) <= 8,
                    "STRATEGY_TEMPLATE_BOUND")
            for template in templates:
                require(type(template) is dict
                        and set(template) == {"id", "label", "reference_definition"}
                        and _id(template["id"]) and template["id"] not in self.strategy_templates
                        and type(template["label"]) is str and 1 <= len(template["label"]) <= 100,
                        "STRATEGY_TEMPLATE_FIELDS")
                self.strategy_templates[template["id"]] = {
                    **template, "reference_definition": validate_strategy(
                        template["reference_definition"], verify_runtime_source=True)}
            require(len({template["reference_definition"]["evidence_sha256"]
                         for template in self.strategy_templates.values()}) == len(templates),
                    "STRATEGY_TEMPLATE_DUPLICATE_REFERENCE")
            defaults = [key for key, template in self.strategy_templates.items()
                        if template["reference_definition"] == self.reference]
            require(len(defaults) == 1, "STRATEGY_TEMPLATE_DEFAULT")
            self.default_strategy_id = defaults[0]
        registry = FactorRegistry(self.factor_db, read_only=True)
        refs = value["factor_refs"]
        require(
            type(refs) is list
            and 1 <= len(refs) <= 4
            and len({digest(ref) for ref in refs}) == len(refs),
            "FACTOR_REFS",
        )
        self.factors = {}
        for ref in refs:
            definition = validate_definition(registry.get(ref), verify_runtime_source=True)
            self.factors[definition["definition_sha256"]] = definition
        self.datasets: dict[str, dict[str, Any]] = {}
        for row in value["datasets"]:
            require(
                _id(row["id"])
                and row["id"] not in self.datasets
                and type(row["label"]) is str
                and 1 <= len(row["label"]) <= 100,
                "DATASET_ID_OR_LABEL",
            )
            maturity = daily._instant(row["maturity_at"])
            request = daily._request(row["request"], maturity)
            require(
                request["ordered_factor_refs"] == refs,
                "REQUEST_FACTOR_REFS",
            )
            require(
                row["instruments_sha256"] == digest(request["instruments"]),
                "APPROVED_UNIVERSE_HASH",
            )
            require(
                type(row["limitations"]) is list
                and 1 <= len(row["limitations"]) <= 32
                and all(type(item) is str and 1 <= len(item) <= 200 for item in row["limitations"]),
                "DATASET_LIMITATIONS_REQUIRED",
            )
            root = Path(row["version_root"])
            require(
                ready_dataset(root, self.data_db) == row["data_binding"], "READY_BINDING_CHANGED"
            )
            require(
                set(request["instruments"]) <= set(supported_universe(root)),
                "UNIVERSE_OUTSIDE_READY_SUPPORTED",
            )
            sessions = (root / "provider/calendars/day.txt").read_text().splitlines()
            require(
                all(
                    item["session"] in sessions
                    and row["data_binding"]["start"]
                    <= item["session"]
                    <= row["data_binding"]["actual_end"]
                    for item in request["decisions"]
                ),
                "DATES_OUTSIDE_READY",
            )
            self.datasets[row["id"]] = row
        self.frozen_models: dict[str, dict[str, Any]] = {}
        if "frozen_ridge_models" in value:
            models = value["frozen_ridge_models"]
            require(type(models) is list and 1 <= len(models) <= 8, "FROZEN_MODEL_BOUND")
            for item in models:
                require(type(item) is dict and set(item) == {"id", "label", "data_id", "root",
                    "specification_sha256", "manifest_sha256"} and _id(item["id"])
                    and item["id"] not in self.frozen_models and type(item["label"]) is str
                    and 1 <= len(item["label"]) <= 100 and item["data_id"] in self.datasets,
                    "FROZEN_MODEL_FIELDS")
                root = _path(item["root"], directory=True)
                require(all(_disjoint(root, folder) for folder in (self.spool, self.output)),
                        "FROZEN_MODEL_STORAGE_OVERLAP")
                _, spec = frozen_ridge._pinned_model(
                    root, item["specification_sha256"], item["manifest_sha256"])
                row = self.datasets[item["data_id"]]
                require(row["parent"] is not None and spec["data_binding"] == row["data_binding"]
                        and Path(spec["parent"]["root"]).resolve()
                            == Path(row["parent"]["root"]).resolve()
                        and spec["parent"]["specification_sha256"]
                            == row["parent"]["specification_sha256"]
                        and all(ref in refs for ref in spec["ordered_factor_refs"]),
                        "FROZEN_MODEL_DATASET_MISMATCH")
                self.frozen_models[item["id"]] = {
                    "private": {**daily._copy(item), "root": str(root)}, "public": {
                    **{key: item[key] for key in ("id", "label", "data_id",
                                                  "specification_sha256", "manifest_sha256")},
                    "model_id": spec["experiment_id"],
                    "ordered_factor_refs": spec["ordered_factor_refs"],
                    "segments": spec["segments"]}}
        self.alpha158 = self.profile.get("alpha158")
        if self.alpha158 is not None:
            require(type(self.alpha158) is dict
                    and set(self.alpha158) == {"dataset_ids", "budgets"}, "ALPHA_PROFILE_FIELDS")
            ids, budgets = self.alpha158["dataset_ids"], self.alpha158["budgets"]
            require(type(ids) is list and 1 <= len(ids) <= 8
                    and all(type(key) is str and key in self.datasets for key in ids)
                    and len(set(ids)) == len(ids), "ALPHA_APPROVED_DATASET_IDS")
            require(type(budgets) is dict and set(budgets) == {"model", "portfolio"},
                    "ALPHA_INDEPENDENT_BUDGETS")
            qlib_model._budgets(budgets["model"])
            replay._budgets(budgets["portfolio"])
            for key in ids:
                approved = self.datasets[key]
                experiment.alpha_request(
                    {"instruments": approved["request"]["instruments"],
                     "sessions": [item["session"] for item in approved["request"]["decisions"]]},
                    (Path(approved["version_root"]) / "provider/calendars/day.txt")
                    .read_text().splitlines(), approved["data_binding"])
        else:
            require("alpha158" not in value, "ALPHA_PROFILE_FIELDS")
        self.profile_sha256 = digest(value)

    def _source(self) -> None:
        daily._disabled()
        require(
            self.profile["runtime_source_sha256"] == runtime_source_sha256(),
            "RUNTIME_SOURCE_CHANGED",
        )

    def _python(self) -> Path:
        value = self.profile["research_python"]
        require(type(value) is str and Path(value).is_absolute(), "ABSOLUTE_RESEARCH_PYTHON")
        path = Path(value)
        # A standard venv interpreter is a leaf symlink. Preserve that argv path
        # (resolving it loses the venv); permit no symlink in its parent chain.
        require(
            not any(parent.is_symlink() for parent in path.parents)
            and path.is_file()
            and file_hash(path) == self.profile["research_python_sha256"],
            "RESEARCH_PYTHON_CHANGED",
        )
        return path

    def catalog(self) -> dict[str, Any]:
        self._source()
        models: list[dict[str, Any]] = [{"id": key, "mode": value}
                                       for key, value in MODEL_IDS.items()]
        if self.alpha158 is not None:
            models.append({"id": ALPHA_MODEL_ID, "mode": qlib_model.KIND,
                           "feature_set": "Alpha158", "feature_count": 158,
                           "label": {"kind": "RAW_CLOSE_TO_CLOSE", "horizon_sessions": 1,
                                     "formula": qlib_model.LABEL},
                           "recipe_sha256": digest({"official_recipe": qlib_model.OFFICIAL_RECIPE,
                                                     "recipe_overrides": qlib_model.OVERRIDES,
                                                     "model": qlib_model.MODEL,
                                                     "fit": qlib_model.FIT}),
                           "limits": {"max_instruments": 100, "max_sessions": 64},
                           "dataset_ids": self.alpha158["dataset_ids"],
                           "budgets": self.alpha158["budgets"],
                           "limitations": qlib_model.LIMITATIONS})
        body = {
            **AUTHORITY,
            "schema_version": "qtrade.research-workbench-catalog.v1",
            "enabled": True,
            "profile_id": self.profile["profile_id"],
            "worker_state": "UNKNOWN",
            "execution_mode": "MANUAL_ONCE",
            "profile_sha256": self.profile_sha256,
            "source_revision": self.profile["source_revision"],
            "runtime_source_sha256": self.profile["runtime_source_sha256"],
            "datasets": [
                {
                    "id": row["id"],
                    "label": row["label"],
                    "data_binding": row["data_binding"],
                    "sessions": [item["session"] for item in row["request"]["decisions"]],
                    "instrument_count": len(row["request"]["instruments"]),
                    "instruments_sha256": row["instruments_sha256"],
                    "evaluation_request_source_revision": row["request"]["source_revision"],
                    "limitations": row["limitations"],
                    "model_ids": [*MODEL_IDS, *([ALPHA_MODEL_ID] if self.alpha158 is not None
                                                and row["id"] in self.alpha158["dataset_ids"]
                                                else [])],
                }
                for row in self.datasets.values()
            ],
            "factors": [
                {
                    "id": identity,
                    "alias": value["alias"],
                    "formula": value["formula"],
                    "ref": {
                        key: value[key]
                        for key in ("factor_id", "factor_version", "definition_sha256")
                    },
                }
                for identity, value in self.factors.items()
            ],
            "models": models,
            "portfolio_segment_options": ["valid", "test"],
            "execution_profile": {
                key: self.reference[key] for key in ("evidence_sha256", "portfolio", "execution")
            },
            "budgets": self.profile["budgets"],
            "hard_limits": self.profile["hard_limits"],
            "limitations": (LIMITATIONS if self.alpha158 is None else
                            [*(item for item in LIMITATIONS if item
                               != "FIXED_FEATURE_RIDGE_ALPHA_1_NO_TUNING_NOT_ALPHA158"),
                             *qlib_model.LIMITATIONS]),
            "model_activation": False,
            "paper_admission": False,
            "active_model_mutation": False,
        }
        if self.strategy_templates:
            body.update(default_strategy_id=self.default_strategy_id,
                        strategy_templates=[_public_template(template)
                                            for template in self.strategy_templates.values()])
            body["limitations"] = [*body["limitations"],
                "APPROVED_STRATEGY_SETTINGS_ONLY_NOT_DATASET_SCOPE_OR_FORWARD_AUTHORITY"]
        if self.frozen_models:
            body["frozen_ridge_models"] = [value["public"] for value in self.frozen_models.values()]
        return {**body, "catalog_sha256": digest(body)}

    def _template(self, spec: dict[str, Any]) -> dict[str, Any] | None:
        if not self.strategy_templates:
            require("strategy_id" not in spec, "STRATEGY_TEMPLATES_NOT_CONFIGURED")
            return None
        identity = spec.get("strategy_id", self.default_strategy_id)
        require(type(identity) is str and identity in self.strategy_templates,
                "UNKNOWN_STRATEGY_ID")
        return self.strategy_templates[cast(str, identity)]

    def selection(self, spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        require(type(spec) is dict and _SPEC_FIELDS <= set(spec) <= _SPEC_FIELDS
                | {"strategy_id", "frozen_model_id"},
                "SPEC_FIELDS")
        require(
            type(spec["data_id"]) is str and spec["data_id"] in self.datasets, "UNKNOWN_DATA_ID"
        )
        template = self._template(spec)
        if template is not None:
            require(template["reference_definition"]["portfolio"]["topk"]
                    <= len(self.datasets[spec["data_id"]]["request"]["instruments"]),
                    "TOPK_EXCEEDS_APPROVED_UNIVERSE")
        require(type(spec["model_id"]) is str and (spec["model_id"] in MODEL_IDS
                or spec["model_id"] == ALPHA_MODEL_ID and self.alpha158 is not None),
                "UNKNOWN_MODEL_ID")
        if spec["model_id"] == ALPHA_MODEL_ID:
            require("frozen_model_id" not in spec, "FROZEN_MODEL_REQUIRES_RIDGE")
            return self._alpha_selection(spec)
        chosen = spec["factor_ids"]
        require(
            type(chosen) is list
            and 1 <= len(chosen) <= 4
            and all(type(identity) is str and identity in self.factors for identity in chosen)
            and len(set(chosen)) == len(chosen),
            "UNKNOWN_OR_DUPLICATE_FACTOR_ID",
        )
        row = self.datasets[spec["data_id"]]
        request = daily._copy(row["request"])
        request["ordered_factor_refs"] = [
            {
                key: self.factors[identity][key]
                for key in ("factor_id", "factor_version", "definition_sha256")
            }
            for identity in chosen
        ]
        segments = spec["segments"]
        require(
            type(segments) is list
            and len(segments) == 3
            and all(
                type(item) is dict
                and set(item) == {"name", "start", "end"}
                and all(type(value) is str for value in item.values())
                for item in segments
            ),
            "SEGMENT_FIELDS",
        )
        request["decisions"] = [
            item
            for item in request["decisions"]
            if segments[0]["start"] <= item["session"] <= segments[-1]["end"]
        ]
        request = daily._request(request, daily._instant(row["maturity_at"]))
        segments = model._segments(segments, {"request": request})
        if "frozen_model_id" in spec:
            require(spec["model_id"] == "factor-feature-ridge-alpha1"
                    and type(spec["frozen_model_id"]) is str
                    and spec["frozen_model_id"] in self.frozen_models,
                    "UNKNOWN_FROZEN_MODEL_ID")
            frozen = self.frozen_models[spec["frozen_model_id"]]["public"]
            require(frozen["data_id"] == spec["data_id"]
                    and frozen["ordered_factor_refs"] == request["ordered_factor_refs"]
                    and frozen["segments"] == segments, "FROZEN_MODEL_SELECTION_MISMATCH")
        require(spec["portfolio_segment"] in {"valid", "test"}, "PORTFOLIO_SEGMENT")
        limits = daily._copy(self.profile["budgets"])
        mode = MODEL_IDS[spec["model_id"]]
        if mode == "FACTOR_ONLY":
            limits["model"] = None
        return {
            "mode": mode,
            "request": request,
            "segments": segments,
            "portfolio_segment": spec["portfolio_segment"],
            "budgets": limits,
        }, row

    def _alpha_selection(self, spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        assert self.alpha158 is not None
        require(spec["factor_ids"] == [], "ALPHA_REGISTERED_FACTORS_NOT_USED")
        require(spec["data_id"] in self.alpha158["dataset_ids"], "ALPHA_DATASET_NOT_APPROVED")
        row = self.datasets[spec["data_id"]]
        approved = [item["session"] for item in row["request"]["decisions"]]
        segments = daily._copy(spec["segments"])
        days, _ = qlib_model._plan(segments, approved)
        require(spec["portfolio_segment"] in {"valid", "test"}, "PORTFOLIO_SEGMENT")
        require(len(days) * len(row["request"]["instruments"]) * 158
                <= self.alpha158["budgets"]["model"]["feature_cells"],
                "ALPHA_APPROVED_FEATURE_CELL_BUDGET")
        return {"mode": qlib_model.KIND,
                "request": {"instruments": row["request"]["instruments"], "sessions": days},
                "segments": segments, "portfolio_segment": spec["portfolio_segment"],
                "budgets": {"evaluation": None, **daily._copy(self.alpha158["budgets"])}}, row

    def submit(self, body: dict[str, Any], *, actor: str, secret: str) -> dict[str, Any]:
        require(set(body) == {"catalog_sha256", "job_id", "spec"}, "SUBMIT_FIELDS")
        require(body["catalog_sha256"] == self.catalog()["catalog_sha256"], "STALE_CATALOG")
        identity = body["job_id"]
        require(
            type(identity) is str and re.fullmatch(r"[a-f0-9]{32}", identity) is not None, "JOB_ID"
        )
        require(type(actor) is str and 1 <= len(actor) <= 100, "ACTOR")
        selection, row = self.selection(body["spec"])
        template = self._template(body["spec"])
        frozen = self.frozen_models.get(body["spec"].get("frozen_model_id"))
        payload = {
            "schema_version": JOB_SCHEMA,
            "profile_sha256": self.profile_sha256,
            "catalog_sha256": body["catalog_sha256"],
            "job_id": identity,
            "actor": actor,
            "spec": body["spec"],
            "selection": selection,
            **({"strategy_template": template} if template is not None else {}),
            **({"model_artifact": frozen} if frozen is not None else {}),
        }
        self.spool.mkdir(parents=True, exist_ok=True)
        job = self.spool / identity
        if job.exists():
            previous = unseal(_read(job / "request.json"), secret)
            require(
                {
                    key: value
                    for key, value in previous.items()
                    if key not in {"submitted_at", "expires_at"}
                }
                == payload,
                "IDEMPOTENCY_CONFLICT",
            )
            return self.job(identity, secret=secret)
        require(
            ready_dataset(Path(row["version_root"]), self.data_db) == row["data_binding"],
            "READY_BINDING_CHANGED",
        )
        submit_lock = self.spool / "submission-lock.json"
        _write(
            submit_lock, seal({"profile_sha256": self.profile_sha256, "pid": os.getpid()}, secret)
        )
        try:
            require(
                sum(
                    re.fullmatch(r"[a-f0-9]{32}", path.name) is not None
                    for path in self.spool.iterdir()
                )
                < 1000,
                "JOB_STORAGE_CAP_REACHED",
            )
            job.mkdir()
            now = datetime.now(UTC)
            _write(
                job / "request.json",
                seal(
                    {
                        **payload,
                        "submitted_at": now.isoformat(),
                        "expires_at": (now + timedelta(hours=1)).isoformat(),
                    },
                    secret,
                ),
            )
        finally:
            submit_lock.unlink()
        return self.job(identity, secret=secret)

    def job(self, identity: str, *, secret: str) -> dict[str, Any]:
        require(
            type(identity) is str and re.fullmatch(r"[a-f0-9]{32}", identity) is not None, "JOB_ID"
        )
        root = _path(str(self.spool / identity), directory=True)
        request = unseal(_read(root / "request.json"), secret)
        require(
            request.get("schema_version") == JOB_SCHEMA and request.get("job_id") == identity,
            "JOB_IDENTITY",
        )
        state = "QUEUED"
        status: dict[str, Any] | None = None
        if (root / "terminal.json").exists():
            status = unseal(_read(root / "terminal.json"), secret)
            require(
                status["job_id"] == identity and status["request_sha256"] == digest(request),
                "STATUS_IDENTITY",
            )
            state = status["state"]
            status = {
                key: status[key]
                for key in (
                    "state",
                    "error_class",
                    "error_code",
                    "summary_sha256",
                    "comparison_manifest_sha256",
                    "completed_at",
                )
                if key in status
            }
        elif (root / "claim.json").exists():
            claim = unseal(_read(root / "claim.json"), secret)
            require(
                claim["job_id"] == identity and claim["request_sha256"] == digest(request),
                "CLAIM_IDENTITY",
            )
            state = "RUNNING_REQUIRES_RECONCILIATION_IF_WORKER_EXITED"
        return {
            **AUTHORITY,
            "schema_version": JOB_SCHEMA,
            "job_id": identity,
            "state": state,
            "spec": request["spec"],
            "profile_sha256": request["profile_sha256"],
            "catalog_sha256": request["catalog_sha256"],
            "status": status,
            "model_activation": False,
            "paper_admission": False,
            "active_model_mutation": False,
            **({"strategy_template": _public_template(request["strategy_template"])}
               if "strategy_template" in request else {}),
            **({"model_artifact": request["model_artifact"]["public"]}
               if "model_artifact" in request else {}),
        }

    def jobs(self, *, secret: str) -> list[dict[str, Any]]:
        if not self.spool.exists():
            return []
        roots = sorted(
            (
                path
                for path in self.spool.iterdir()
                if re.fullmatch(r"[a-f0-9]{32}", path.name) is not None
            ),
            key=lambda path: path.name,
        )
        require(len(roots) <= 1000, "JOB_LIST_BOUND")
        return [
            self.job(root.name, secret=secret)
            for root in roots
            if re.fullmatch(r"[a-f0-9]{32}", root.name) is not None
        ]

    def result(self, identity: str, *, secret: str) -> dict[str, Any]:
        job = self.job(identity, secret=secret)
        require(job["state"] in {"COMPLETE", "COMPLETE_WITH_REJECTIONS"}, "RESULT_NOT_COMPLETE")
        status = job["status"]
        output = self.output / identity
        require(
            file_hash(output / "orchestration-summary.json") == status["summary_sha256"],
            "RESULT_SUMMARY_CHANGED",
        )
        require(
            file_hash(output / "comparison/manifest.json") == status["comparison_manifest_sha256"],
            "RESULT_COMPARISON_CHANGED",
        )
        comparison = verify_comparison_archive(output / "comparison")
        # Comparison contracts include private original archive roots. Only selected
        # result fields leave this API; raw logs/specifications remain operator-only.
        rows = [
            {
                key: row.get(key)
                for key in (
                    "row_id",
                    "state",
                    "archive_kind",
                    "signal_kind",
                    "factor_ref",
                    "metrics",
                    "fees_cny",
                    "benchmark",
                    "ic",
                    "performance_rank",
                    "net_group_id",
                    "ic_group_id",
                    "ic_sample_count",
                    "incompatibility_reasons",
                    "failure_reason",
                )
            } | {
                key: row[key] for key in ("model_ref", "feature_contract", "signal_diagnostics",
                                          "execution_context_policy", "execution_context")
                if key in row
            }
            for row in comparison["rows"]
        ]
        groups = [
            {
                "group_id": row["group_id"],
                "kind": row["kind"],
                "row_ids": row["row_ids"],
                "ranked": row["ranked"],
                "contract_sha256": digest(row["contract"]),
            }
            for row in comparison["groups"]
        ]
        return {
            **job,
            "comparison": {
                "comparison_id": comparison["comparison_id"],
                "rows": rows,
                "groups": groups,
            },
            "limitations": self.catalog()["limitations"]
                            + self.datasets[job["spec"]["data_id"]]["limitations"],
        }


def load_profile(path: Path) -> Workbench:
    return Workbench(_read(path))


def _rss_bytes(child: subprocess.Popen[Any]) -> int:
    """Linux process-group RSS, including any descendants still in this group."""
    require(sys.platform.startswith("linux"), "LINUX_HARD_RSS_SUPERVISOR_REQUIRED")
    total = 0
    for folder in Path("/proc").iterdir():
        if not folder.name.isdigit():
            continue
        try:
            stat = (folder / "stat").read_text().rsplit(")", 1)[1].split()
            if int(stat[2]) == child.pid:
                values = (folder / "status").read_text().splitlines()
                total += sum(
                    int(line.split()[1]) * 1024 for line in values if line.startswith("VmRSS:")
                )
        except (FileNotFoundError, ProcessLookupError):
            continue
    return total


def supervise(
    command: list[str], *, cwd: Path, log: Path, output: Path, limits: dict[str, int]
) -> dict[str, Any]:
    """Fixed argv, clean environment, isolated process group and external budgets."""
    from scripts.publish_research_snapshot import _cleanup_git_group

    require(sys.platform.startswith("linux"), "LINUX_HARD_RSS_SUPERVISOR_REQUIRED")
    require(
        set(limits) == _HARD_FIELDS
        and all(type(value) is int and value > 0 for value in limits.values()),
        "HARD_BUDGETS",
    )
    started, peak = time.monotonic(), 0
    error = None
    # Do not pass session keys, queue keys, cloud credentials or broker variables.
    environment = {
        key: os.environ[key]
        for key in ("PATH", "LANG", "LC_ALL", "TZ", "HOME")
        if key in os.environ
    }
    environment.update(
        {
            "LIVE_TRADING_ENABLED": "false",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(cwd / "src") + os.pathsep + str(cwd),
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "PYTHONHASHSEED": "0",
            execution_context.MARKER: execution_context.POLICY,
        }
    )
    with log.open("xb") as handle:
        child = subprocess.Popen(
            command,
            cwd=cwd,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while child.poll() is None:
                peak = max(peak, _rss_bytes(child))
                if time.monotonic() - started > limits["seconds"]:
                    error = "HARD_TIME_BUDGET_EXCEEDED"
                elif peak > limits["rss_bytes"]:
                    error = "HARD_RSS_BUDGET_EXCEEDED"
                elif (
                    log.stat().st_size + (archive._physical_usage(output) if output.exists() else 0)
                    > limits["output_bytes"]
                ):
                    error = "HARD_OUTPUT_BUDGET_EXCEEDED"
                elif shutil.disk_usage(log.parent).free < limits["minimum_free_bytes"]:
                    error = "HARD_FREE_SPACE_RESERVE_EXCEEDED"
                if error:
                    break
                time.sleep(0.05)
        finally:
            try:
                _cleanup_git_group(child)
            except Exception as cleanup_error:
                raise RuntimeError("WORKBENCH_CHILD_CLEANUP_UNCERTAIN") from cleanup_error
    # Fast successful exits can write their final bytes between polling samples.
    # Recheck terminal resource evidence before accepting any completion.
    if error is None:
        if time.monotonic() - started > limits["seconds"]:
            error = "HARD_TIME_BUDGET_EXCEEDED"
        elif (
            log.stat().st_size + (archive._physical_usage(output) if output.exists() else 0)
            > limits["output_bytes"]
        ):
            error = "HARD_OUTPUT_BUDGET_EXCEEDED"
        elif shutil.disk_usage(log.parent).free < limits["minimum_free_bytes"]:
            error = "HARD_FREE_SPACE_RESERVE_EXCEEDED"
    return {
        "returncode": child.returncode,
        "error": error,
        "peak_rss_bytes": peak,
        "elapsed_seconds": round(time.monotonic() - started, 6),
    }


def worker_once(workbench: Workbench, *, secret: str) -> dict[str, Any] | None:
    """One explicit serial run. Existing claim/terminal files are never replayed."""
    daily._disabled()
    # Enforce a single worker across this new profile. A crashed lock is retained:
    # only an operator may reconcile the child and remove this lock afterward.
    workbench.spool.mkdir(parents=True, exist_ok=True)
    lock = workbench.spool / "worker-lock.json"
    _write(
        lock,
        seal(
            {
                "profile_sha256": workbench.profile_sha256,
                "worker_id": uuid4().hex,
                "pid": os.getpid(),
            },
            secret,
        ),
    )
    release_lock = True
    try:
        for job in sorted(workbench.spool.iterdir()):
            if re.fullmatch(r"[a-f0-9]{32}", job.name) is None:
                continue
            if any(
                (job / name).exists()
                for name in ("claim.json", "terminal.json", "invalid-request.json")
            ):
                continue
            request: dict[str, Any] | None = None
            try:
                request = unseal(_read(job / "request.json"), secret)
                _write(
                    job / "claim.json",
                    seal(
                        {
                            "job_id": job.name,
                            "request_sha256": digest(request),
                            "claimed_at": datetime.now(UTC).isoformat(),
                        },
                        secret,
                    ),
                )
                require(
                    request["schema_version"] == JOB_SCHEMA
                    and request["job_id"] == job.name
                    and request["profile_sha256"] == workbench.profile_sha256,
                    "STALE_OR_INVALID_PROFILE",
                )
                submitted = daily._instant(request["submitted_at"])
                expires = datetime.fromisoformat(request["expires_at"])
                require(
                    expires == submitted + timedelta(hours=1) and expires > datetime.now(UTC),
                    "SUBMISSION_AUTHORIZATION_EXPIRED",
                )
                require(
                    request["catalog_sha256"] == workbench.catalog()["catalog_sha256"],
                    "STALE_CATALOG",
                )
                selection, row = workbench.selection(request["spec"])
                require(request["selection"] == selection, "SELECTION_CHANGED")
                template = workbench._template(request["spec"])
                require(request.get("strategy_template") == template, "STRATEGY_TEMPLATE_CHANGED")
                reference = template["reference_definition"] if template else workbench.reference
                frozen = workbench.frozen_models.get(request["spec"].get("frozen_model_id"))
                require(request.get("model_artifact") == frozen, "FROZEN_MODEL_CHANGED")
                require(
                    ready_dataset(Path(row["version_root"]), workbench.data_db)
                    == row["data_binding"],
                    "READY_BINDING_CHANGED",
                )
                _write(job / "selection.json", selection)
                _write(job / "reference-definition.json", reference)
                output = workbench.output / job.name
                require(not output.exists(), "OUTPUT_ALREADY_EXISTS")
                workbench.output.mkdir(parents=True, exist_ok=True)
                command = [
                    str(workbench.python),
                    "-B",
                    "-m",
                    "scripts.run_research_experiment",
                    "--version-root",
                    row["version_root"],
                    "--data-database",
                    str(workbench.data_db),
                    "--factor-database",
                    str(workbench.factor_db),
                    "--reference-definition",
                    str(job / "reference-definition.json"),
                    "--selection",
                    str(job / "selection.json"),
                    "--output-root",
                    str(output),
                    "--source-revision",
                    workbench.profile["source_revision"],
                    "--maturity-at",
                    row["maturity_at"],
                ]
                parent = row["parent"]
                if parent is not None and selection["mode"] != qlib_model.KIND:
                    original = _read(Path(parent["root"]) / "specification.json", 32_000_000)
                    if {
                        key: value
                        for key, value in selection["request"].items()
                        if key != "ordered_factor_refs"
                    } == {
                        key: value
                        for key, value in original["request"].items()
                        if key != "ordered_factor_refs"
                    } and all(
                        ref in original["request"]["ordered_factor_refs"]
                        for ref in selection["request"]["ordered_factor_refs"]
                    ):
                        command.extend(
                            [
                                "--parent-root",
                                parent["root"],
                                "--parent-specification-sha256",
                                parent["specification_sha256"],
                            ]
                        )
                workbench._source()
                workbench._python()
                if frozen is not None:
                    item = frozen["private"]
                    command.extend(["--frozen-model-root", item["root"],
                        "--frozen-model-specification-sha256", item["specification_sha256"],
                        "--frozen-model-manifest-sha256", item["manifest_sha256"]])
                outcome = supervise(
                    command,
                    cwd=Path(__file__).resolve().parents[3],
                    log=job / "runner.log",
                    output=output,
                    limits=workbench.profile["hard_limits"],
                )
                require(not outcome["error"], outcome["error"] or "HARD_BUDGET")
                require(outcome["returncode"] == 0, "RESEARCH_SUBPROCESS_FAILED")
                workbench._source()
                workbench._python()
                summary = _read(output / "orchestration-summary.json", 32_000_000)
                if frozen is not None:
                    model_stages = [stage for stage in summary["stages"]
                                    if stage["stage"] == "model"]
                    require(len(model_stages) == 1 and model_stages[0]["outcome"] == "REUSED"
                            and model_stages[0]["root"] == frozen["private"]["root"]
                            and model_stages[0]["specification_sha256"]
                                == frozen["private"]["specification_sha256"]
                            and model_stages[0]["manifest_sha256"]
                                == frozen["private"]["manifest_sha256"],
                            "FROZEN_MODEL_SUMMARY_MISMATCH")
                require(
                    summary["outcome"] in {"COMPLETE", "COMPLETE_WITH_REJECTIONS"}
                    and summary["selection"] == selection
                    and summary["source_revision"] == workbench.profile["source_revision"]
                    and summary["reference_settings_sha256"] == reference["evidence_sha256"],
                    "RESEARCH_SUMMARY_MISMATCH",
                )
                verify_comparison_archive(output / "comparison")
                status = {
                    "state": summary["outcome"],
                    "resources": outcome,
                    "summary_sha256": file_hash(output / "orchestration-summary.json"),
                    "comparison_manifest_sha256": file_hash(output / "comparison/manifest.json"),
                }
            except Exception as error:
                if str(error) == "WORKBENCH_CHILD_CLEANUP_UNCERTAIN":
                    release_lock = False
                # Original inputs, logs and failed outputs stay in place. Never expose
                # exception messages or private paths to browser users.
                status = {
                    "state": "FAILED",
                    "error_class": type(error).__name__,
                    "error_code": str(error) if re.fullmatch(r"[A-Z_0-9]+", str(error)) else None,
                }
            if request is None:
                # An invalid signature cannot become signed accepted job evidence.
                _write(
                    job / "invalid-request.json",
                    seal(
                        {
                            "state": "REJECTED_INVALID_REQUEST",
                            "request_file_sha256": file_hash(job / "request.json"),
                        },
                        secret,
                    ),
                )
                return {"job_id": job.name, "state": "REJECTED_INVALID_REQUEST"}
            _write(
                job / "terminal.json",
                seal(
                    {
                        **status,
                        "job_id": job.name,
                        "request_sha256": digest(request),
                        "completed_at": datetime.now(UTC).isoformat(),
                    },
                    secret,
                ),
            )
            return workbench.job(job.name, secret=secret)
        return None
    finally:
        if release_lock:
            lock.unlink()
