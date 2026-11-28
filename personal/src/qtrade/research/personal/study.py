"""Closed personal-study preflight, distinct from executable legacy Qlib tasks.

Compile source-bound economic requirements and explain blocking evidence. No
dictionary from this module can be passed to TrainerR, a queue or an API profile.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import execution_alignment, processor_registry
from qtrade.research.qlib_core.contract import plain_path, read_json
from qtrade.research.qlib_core.data import normalize_segments

from .contract import PersonalContract, digest
from .fees import FeeBand, FeeSchedule, number, require
from .risk import RiskPolicy
from .portfolio import THEME_BUDGET_MODES

SCHEMA = "qtrade.personal-study-proposal.v1"
PROPOSAL_FIELDS = {"schema_version", "purpose", "namespace", "comparison_id", "model_id",
                   "feature_set_id", "processor_recipe_id", "economics", "segments",
                   "data_root", "coverage_audit", "h5_audit", "theme_evidence", "theme_budget_mode"}


def economic_contract(value: dict[str, Any]) -> PersonalContract:
    require(type(value) is dict and set(value) == {f.name for f in fields(PersonalContract)}, "STUDY_ECONOMIC_FIELDS")
    require(type(value["fees"]) is dict and type(value["risk"]) is dict and
            value["fees"].get("status") == "RESEARCH_SCENARIO" and
            value["risk"].get("status") == "RESEARCH_SCENARIO", "STUDY_EXPLICIT_SCENARIOS_ONLY")
    fees = FeeSchedule(**{**value["fees"], "bands": tuple(FeeBand(**r) for r in value["fees"]["bands"])})
    return PersonalContract(**{**value, "fees": fees, "risk": RiskPolicy(**value["risk"])})


def _evidence(reference: Any, schema: str) -> tuple[Path, dict[str, Any]]:
    require(type(reference) is dict and set(reference) == {"path", "sha256"}, "STUDY_EVIDENCE_FIELDS")
    path = plain_path(Path(reference["path"]))
    require(file_hash(path) == reference["sha256"], "STUDY_EVIDENCE_PIN")
    value = read_json(path)
    require(value.get("schema_version") == schema and
            value.get("audit_id") == digest({k:v for k,v in value.items() if k != "audit_id"}),
            "STUDY_EVIDENCE_SEAL")
    root = Path(__file__).resolve().parents[4]
    source = value.get("source_sha256")
    require(type(source) is dict and source, "STUDY_EVIDENCE_SOURCE_PINS")
    for name, pin in source.items():
        p = plain_path(root / name)
        require(p.is_relative_to(root) and file_hash(p) == pin, "STUDY_EVIDENCE_SOURCE_CHANGED")
    return path, value


def preflight(value: dict[str, Any]) -> dict[str, Any]:
    require(type(value) is dict and set(value) == PROPOSAL_FIELDS and value["schema_version"] == SCHEMA and
            value["purpose"] == "PREDECLARED_OBSERVED_HISTORY_RESEARCH_SCENARIO" and
            value["namespace"] == "personal-30k-five-stock" and value["comparison_id"] in {"C0", "C1"},
            "STUDY_PROPOSAL_FIELDS")
    require(value["model_id"] == "ridge" and value["feature_set_id"] == "native9" and
            value["processor_recipe_id"] == "zscore_train_cs_rank_label_v1", "STUDY_FIRST_BATCH_RECIPE")
    require(value["theme_budget_mode"] in THEME_BUDGET_MODES and
            (value["comparison_id"] == "C0" or value["theme_budget_mode"] == "STRICT_ASOF_THEME_EVIDENCE"),
            "STUDY_THEME_SCOPE")
    contract = economic_contract(value["economics"])
    segments = normalize_segments(value["segments"])
    coverage_path, coverage = _evidence(value["coverage_audit"], "qtrade.personal-data-audit.v1")
    h5_path, h5 = _evidence(value["h5_audit"], "qtrade.personal-h5-label-audit.v1")
    require(coverage["status"] == "RETROSPECTIVE_COVERAGE_MEASURED_NOT_ADMITTED" and
            h5["status"] == "H5_ENDPOINT_COVERAGE_MEASURED_NOT_ADMITTED" and
            h5["base_audit_sha256"] == value["coverage_audit"]["sha256"] and
            h5["base_audit_id"] == coverage["audit_id"] and h5["snapshot_pins"] == coverage["snapshot_pins"] and
            h5["segments"] == segments and
            coverage["mainboard_stock_instruments"] == h5["mainboard_stock_instruments"] and
            value["data_root"] == coverage["dataset_root"] == h5["request"]["dataset_root"],
            "STUDY_DATA_AND_LABEL_BINDING")
    require(contract.label_id == "hfq_next_open_5session_v1" and contract.topk == 5, "STUDY_INITIAL_TOP5_H5")
    # Validate explicit fees on every declared research session, including gaps in
    # date-effective bands. No unknown personal fee term becomes a verified fact.
    sessions = [r["date"] for r in coverage["daily_counts"]]
    for day in sessions:
        if any(start <= day <= end for start, end in segments.values()):
            contract.fees.calculate("0", 1, day)
    require(value["theme_evidence"] is None, "STUDY_THEME_ADMISSION_NOT_IMPLEMENTED")
    blockers = [
        "REAL_ACTION_INPUT_COVERAGE_AND_ALLOTMENT_NOT_CERTIFIED",
        "HELD_DELISTING_SETTLEMENT_OR_SUPPORTED_VALUATION_NOT_VERIFIED",
        "REAL_SOURCE_PHYSICAL_PREPARATION_AND_RECORDER_NOT_ADMITTED",
        "REAL_MARKET_TASK_ADMISSION_AND_DISPATCH_NOT_IMPLEMENTED",
    ]
    if value["theme_budget_mode"] == "STRICT_ASOF_THEME_EVIDENCE":
        blockers.append("HISTORICAL_THEME_MEMBERS_AND_CORRELATION_GROUPS_NOT_CERTIFIED")
    if any(h5["segment_counts"][name]["learning_rows_after_endpoint_purge"] == 0 for name in segments):
        blockers.append("EMPTY_H5_SEGMENT")
    root = Path(__file__).resolve().parents[4]
    names = ["src/qtrade/research/personal/study.py", "src/qtrade/research/personal/preparation.py",
             "src/qtrade/research/personal/corporate_actions.py", "src/qtrade/research/personal/holdings.py",
             "src/qtrade/research/personal/contract.py", "src/qtrade/research/personal/fees.py",
             "src/qtrade/research/personal/risk.py", "src/qtrade/research/personal/exchange.py",
             "src/qtrade/research/personal/portfolio.py", "scripts/preflight_personal_study.py"]
    names.append("src/qtrade/research/personal/native_actions.py")
    names.append("src/qtrade/research/personal/observed_sources.py")
    names.append("src/qtrade/research/personal/source_controls.py")
    names.append("src/qtrade/research/personal/prepared_storage.py")
    names.append("src/qtrade/research/personal/delisting.py")
    names.extend(("src/qtrade/research/personal/tasks.py","src/qtrade/research/personal/jobs.py",
                  "scripts/run_personal_worker.py","plans/personal/PERSONAL_HOLDING_EXPIRY_SPEC_20261106.json"))
    body = {"schema_version": "qtrade.personal-study-preflight.v1", "status": "BLOCKED_BEFORE_PREPARATION_AND_SUBMISSION",
            "proposal": value, "economics_contract_id": contract.identity, "capital_cny": "30000",
            "max_positive_positions": 5, "topk": 5, "model_id": value["model_id"],
            "training_scope": "FIXED_MAINBOARD_PANEL_NOT_TOP5_TRAINING",
            "theme_budget_mode": value["theme_budget_mode"],
            "effective_total_equity_cap_scenario": str(min(number(contract.risk.gross_equity_cap,"GROSS"),
                number(contract.risk.correlated_theme_cap,"THEME"))) if
                value["theme_budget_mode"] == "C0_UNKNOWN_ALL_NAMES_CORRELATED" else contract.risk.gross_equity_cap,
            "label": execution_alignment.label_descriptor(contract.label_id),
            "processor": processor_registry.descriptor(value["processor_recipe_id"]),
            "segments": segments, "h5_segment_counts": h5["segment_counts"],
            "fee_status": "RESEARCH_SCENARIO_NOT_VERIFIED_PERSONAL", "risk_status": "RESEARCH_SCENARIO_NOT_USER_APPROVED",
            "historical_information_mode": "RETROSPECTIVE_PREVIOUSLY_OBSERVED_HISTORY_NOT_PIT_CERTIFIED",
            "economic_gate_blockers": blockers, "read_evidence": [str(coverage_path), str(h5_path)],
            "source_sha256": {p:file_hash(root/p) for p in names},
            "research_submission_allowed": False, "trainer_task_emitted": False,
            "personal_economic_admission": False, "paper_admission": False, "live_trading_enabled": False}
    require(file_hash(coverage_path) == value["coverage_audit"]["sha256"] and
            file_hash(h5_path) == value["h5_audit"]["sha256"], "STUDY_EVIDENCE_CHANGED_DURING_READ")
    return {**body, "preflight_id": digest(body)}


def require_submission(report: dict[str, Any]) -> None:
    # There is deliberately no executable path until the native action/preparation
    # and economic dispatcher implementations have independent acceptance.
    require(report.get("preflight_id") == digest({k:v for k,v in report.items() if k != "preflight_id"}),
            "STUDY_PREFLIGHT_SEAL")
    raise ValueError("PERSONAL_STUDY_BLOCKED_NO_ECONOMIC_DISPATCH_IMPLEMENTATION")
