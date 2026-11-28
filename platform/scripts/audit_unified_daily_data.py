"""Independently accept one unified daily successor, without changing a head."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from qtrade.research import dynamic_pool as pool
from qtrade.research import research_dataset_acceptance as acceptance
from qtrade.research import unified_daily_data as daily
from scripts.atomic_json import write_json_immutable
from scripts.step_unified_daily_data import service_catalog, version_root


def verify_scoped_master(root: Path, members: list[str]) -> None:
    """Rebuild the metadata table from complete, physically pinned exact queries."""
    master = pool.read_json(root / "master.json")
    if master.get("assembly") != "ALL_EXPLICIT_UNIFIED_MEMBERS_COMPLETE_INDIVIDUAL_RESPONSES":
        raise ValueError("UNIFIED_AUDIT_SCOPED_MASTER_PROOF_REQUIRED")
    manifest = pool.read_json(root / "manifest.json")
    fragments = master.get("fragments", [])
    expected = [*members, "sh.510300"]
    if [fragment.get("code") for fragment in fragments] != expected:
        raise ValueError("UNIFIED_AUDIT_SCOPED_MASTER_MEMBERS_CHANGED")
    rebuilt = []
    for fragment in fragments:
        code = fragment["code"]
        name = f"metadata/stock-basic/{code}.json"
        path = root / name
        physical = {key: fragment[key] for key in ("bytes", "sha256")}
        if (fragment.get("path") != name or manifest["files"].get(name) != physical
                or daily.pin(path) != physical):
            raise ValueError("UNIFIED_AUDIT_MASTER_FRAGMENT_PIN_CHANGED")
        record = pool.read_json(path)
        daily._observed_reference(record)
        if (record.get("request") != {"code": code} or len(record.get("rows", [])) != 1
                or record["rows"][0].get("code") != code
                or type(record.get("sdk_terminal_page_rows")) is not int
                or type(record.get("sdk_page_size")) is not int
                or not 0 <= record["sdk_terminal_page_rows"] < record["sdk_page_size"]):
            raise ValueError("UNIFIED_AUDIT_MASTER_FRAGMENT_NOT_COMPLETE")
        rebuilt.append(record["rows"][0])
    if rebuilt != master.get("rows"):
        raise ValueError("UNIFIED_AUDIT_MASTER_ASSEMBLY_CHANGED_ROWS")


def current_session_quality(root: Path, members: list[str], target_day: str,
                            minimum_fraction: float = 0.99) -> dict[str, Any]:
    """Measure source observations separately from tradability and model scores.

    The fixed minimum prevents a stale vendor response for almost the whole
    market from passing just because one stock and the ETF have a new row.
    Individual unresolved rows remain excluded, with their identities disclosed.
    """
    if not math.isfinite(minimum_fraction) or not 0.99 <= minimum_fraction <= 1:
        raise ValueError("UNIFIED_AUDIT_CURRENT_COVERAGE_POLICY_INVALID")
    active = observed = resolved = suspended = 0
    missing_status, missing_basis = [], []
    for code in members:
        table = pq.read_table(root / "daily" / (code + ".parquet"), columns=[
            "date", "candidate", "tradestatus", "raw_valid", "adjustment_valid",
        ])
        if not table.num_rows:
            raise ValueError("UNIFIED_AUDIT_TARGET_ROW_MISSING")
        row = table.slice(table.num_rows - 1, 1).to_pylist()[0]
        if str(row["date"]) != target_day:
            raise ValueError("UNIFIED_AUDIT_TARGET_ROW_MISSING")
        if not row["candidate"]:
            continue
        active += 1
        if row["tradestatus"] in {"0", "1"}:
            observed += 1
        else:
            missing_status.append(code)
        if row["tradestatus"] == "0":
            suspended += 1
            resolved += 1
        elif row["raw_valid"] and row["adjustment_valid"]:
            resolved += 1
        else:
            missing_basis.append(code)
    observation_fraction = observed / active if active else 0.0
    price_fraction = resolved / active if active else 0.0
    return {
        "target_day": target_day, "candidate_count": active,
        "source_status_observed_count": observed, "suspended_count": suspended,
        "price_pair_or_confirmed_suspension_count": resolved,
        "source_status_observation_fraction": observation_fraction,
        "price_pair_or_suspension_fraction": price_fraction,
        "minimum_fraction": minimum_fraction, "missing_status_symbols": missing_status,
        "missing_price_basis_symbols": missing_basis,
        "passed": bool(active and observation_fraction >= minimum_fraction
                       and price_fraction >= minimum_fraction),
        "classification": "FULL_REQUEST_COVERAGE_WITH_EXPLICIT_DAY_LOCAL_EXCLUSIONS",
    }


def audit_version(service_root: Path, target_day: str, attempt_id: str) -> dict[str, Any]:
    if os.environ.get("LIVE_TRADING_ENABLED", "false").lower() != "false":
        raise ValueError("UNIFIED_SERVICE_LIVE_MUST_REMAIN_FALSE")
    root = version_root(service_root, target_day)
    members = daily.validate_extension_membership(root)
    contract = pool.read_json(root / "contract.json")
    if contract["end"] != target_day:
        raise ValueError("UNIFIED_AUDIT_DATE_MISMATCH")
    verify_scoped_master(root, members)
    accepted_path = root / "quality-acceptance.json"
    if accepted_path.exists():
        # A crash after acceptance, before the scheduler's publication commit,
        # must not force a second vendor download or overwrite the first audit.
        strict = acceptance.require_acceptance(
            root, pool.file_hash(accepted_path), pool.file_hash(root / "contract.json")
        )
        if (strict.get("selection_verifier_source_sha256") != pool.file_hash(Path(daily.__file__))
                or strict.get("extension_plan_sha256")
                != pool.file_hash(root / "extension-plan.json")
                or strict.get("union_members_sha256") != pool.digest(members)):
            raise ValueError("UNIFIED_AUDIT_PRIOR_ACCEPTANCE_BINDING_CHANGED")
        return qualified_result(service_root, root, target_day, members, strict)
    strict_path = service_root / "audit-attempts" / attempt_id / "strict-result.json"
    strict = acceptance.audit_dataset(
        root, output_path=strict_path, minimum_instruments=len(members),
        allow_unified_extension=True,
    )
    if strict["state"] != "PASSED":
        return {"status": "BLOCKED", "target_day": target_day,
                "error_code": "UNIFIED_INDEPENDENT_DATA_AUDIT_BLOCKED",
                "audit_receipt": str(strict_path), "reasons": strict["reasons"]}
    final_counts = strict["daily_counts"][-1]
    # A successful query for old data alone is not evidence of today's market.
    # Missing individual rows remain explicitly excluded by the original audit.
    benchmark = strict["market_benchmark"]
    benchmark_tail = pq.read_table(root / "benchmark/sh.510300.parquet").to_pylist()[-1]
    if (final_counts["date"] != target_day or final_counts["score_eligible"] < 1
            or benchmark.get("state") != "SOURCE_RECONSTRUCTION_PASSED"
            or benchmark_tail["date"] != target_day or not benchmark_tail["raw_valid"]
            or not benchmark_tail["adjustment_valid"]):
        raise ValueError("UNIFIED_AUDIT_CURRENT_SESSION_NOT_OBSERVED")
    config = pool.read_json(service_root / "config.json")
    coverage = current_session_quality(
        root, members, target_day,
        float(config.get("minimum_current_observation_fraction", 0.99)),
    )
    if not coverage["passed"]:
        pool.write_json(strict_path.parent / "current-session-coverage.json", coverage)
        return {"status": "BLOCKED", "target_day": target_day,
                "error_code": "UNIFIED_CURRENT_SESSION_COVERAGE_INCOMPLETE",
                "current_session_quality": coverage}
    value = {k: v for k, v in strict.items() if k not in {"acceptance_sha256", "evidence_sha256"}}
    value.update({
        "selection_verifier_source_sha256": pool.file_hash(Path(daily.__file__)),
        "extension_plan_sha256": pool.file_hash(root / "extension-plan.json"),
        "independent_audit_path": str(strict_path.resolve()),
        "independent_audit_sha256": pool.file_hash(strict_path),
        "union_members_sha256": pool.digest(members),
        "audit_wrapper_source_sha256": pool.file_hash(Path(__file__)),
        "current_session_quality": coverage,
    })
    value["evidence_sha256"] = pool.digest(value)
    write_json_immutable(accepted_path, value)
    physical = pool.file_hash(accepted_path)
    acceptance.verify_acceptance(root, physical, pool.file_hash(root / "contract.json"))
    return qualified_result(service_root, root, target_day, members, value)


def qualified_result(service_root: Path, root: Path, target_day: str,
                     members: list[str], accepted: dict[str, Any]) -> dict[str, Any]:
    contract = pool.read_json(root / "contract.json")
    accepted_path = root / "quality-acceptance.json"
    plan = pool.read_json(root / "extension-plan.json")
    catalog = service_catalog(plan["catalog"], Path(plan["legacy_catalogue"]["path"]))
    current = {
        "version_id": contract["dataset_id"], "dataset_root": str(root.resolve()),
        "data_end": target_day, "universe_count": len(members),
        "manifest_path": str((root / "manifest.json").resolve()),
        "manifest_sha256": pool.file_hash(root / "manifest.json"),
        "contract_path": str((root / "contract.json").resolve()),
        "contract_sha256": pool.file_hash(root / "contract.json"),
        "acceptance_path": str(accepted_path.resolve()),
        "acceptance_sha256": pool.file_hash(accepted_path),
        "qualified_at": accepted["observed_at"], "daily_counts": accepted["daily_counts"][-1],
        "current_session_quality": accepted["current_session_quality"],
        "historical_pit_certified": False, "live_trading_enabled": False,
    }
    return {"status": "QUALIFIED", "target_day": target_day, "current": current,
            "catalog": catalog, "progress": {"completed": len(members) + 1,
            "total": len(members) + 1, "failed": 0, "phase": "QUALIFIED"}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-root", type=Path, required=True)
    parser.add_argument("--target-day", required=True)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    result = audit_version(args.service_root.resolve(), args.target_day, args.attempt_id)
    pool.write_json(args.result, result)
    print(json.dumps({k: v for k, v in result.items() if k not in {"current", "catalog"}},
                     sort_keys=True))


if __name__ == "__main__":
    main()
