"""Explicit saved-source repair for two exhausted Nov6 symbols.

This library opens no vendor session, admits no DATA window and changes no
numbered attempt. The caller must hold the admitted writer lease and supply a
fresh CAS/deadline check for every commit. Native materialization, collection,
checkpoint validation and full independent audit remain the authority.
"""

from __future__ import annotations

import copy
import os
import re
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import MethodType

from qtrade.research import dynamic_pool as pool
from qtrade.research import research_dataset_acceptance as audit
from qtrade.research import unified_daily_data as daily
from scripts import diagnose_saved_daily_pairs_20261109 as assembly

SYMBOLS = ("sz.002433", "sz.002464")
TARGET = "2026-11-06"
SCHEMA = "qtrade.saved-daily-resolution.v1"
POLICY_SCHEMA = "qtrade.saved-daily-resolution-policy.v1"
NATIVE_PROGRESS = daily.extension_progress
NATIVE_EXTEND = daily.extend_symbol


def require(condition, code):
    if not condition:
        raise ValueError("SAVED_RESOLUTION_" + code)


def read(path):
    return audit._read(path)


def sha(path):
    return daily.pin(path)["sha256"]


def proof_path(code):
    require(code in SYMBOLS, "SYMBOL_NOT_AUTHORIZED")
    return Path("saved-source-resolutions") / (code + ".json")


def source_pins():
    from scripts import audit_unified_daily_data, run_unified_daily_service, step_unified_daily_data

    return {
        name: sha(Path(module.__file__))
        for name, module in (
            ("pool", pool),
            ("daily", daily),
            ("audit", audit),
            ("assembly", assembly),
            ("audit_wrapper", audit_unified_daily_data),
            ("scheduler", run_unified_daily_service),
            ("step", step_unified_daily_data),
        )
    } | {"resolution": sha(Path(__file__))}


def policy_for(root, path, expected):
    root = Path(root)
    require(sha(path) == expected, "POLICY_PIN_CHANGED")
    policy = read(path)
    require(
        policy.get("schema") == POLICY_SCHEMA
        and policy.get("state") == "FROZEN_SAVED_SOURCE_RESOLUTION_POLICY"
        and policy.get("target_day") == TARGET
        and Path(policy["dataset_root"]) == root.resolve()
        and set(policy.get("symbols", {})) == set(SYMBOLS)
        and policy.get("new_vendor_queries") == 0
        and policy.get("live_trading_enabled") is False
        and policy.get("historical_pit_certified") is False,
        "POLICY_SCOPE_CHANGED",
    )
    require(policy.get("source_pins") == source_pins(), "IMPLEMENTATION_CHANGED")
    require(not any(p.is_symlink() for p in (root, *root.parents)), "ROOT_ALIAS")
    for name, pin in policy["references"].items():
        require(
            name in {"contract.json", "master.json", "calendar.json"}
            and daily.pin(root / name) == pin,
            "REFERENCE_CHANGED",
        )
    require(
        set(policy["references"]) == {"contract.json", "master.json", "calendar.json"},
        "REFERENCES_INCOMPLETE",
    )
    contract = read(root / "contract.json")
    require(
        contract["end"] == TARGET
        and contract["sessions"][-1] == TARGET
        and set(SYMBOLS).issubset(contract["instruments"])
        and contract["dataset_id"] == policy["dataset_id"]
        and pool.digest({k: v for k, v in contract.items() if k != "dataset_id"})
        == contract["dataset_id"],
        "CONTRACT_CHANGED",
    )
    for code in SYMBOLS:
        symbol = policy["symbols"][code]
        paths = daily._receipts(root, code)
        expected_names = [f"symbol-attempts/{code}/{n:03d}.json" for n in (1, 2, 3)]
        require(
            [p.relative_to(root).as_posix() for p in paths] == expected_names
            and set(symbol["failed_receipts"]) == set(expected_names),
            "OLD_ATTEMPT_SET_CHANGED",
        )
        for number, receipt in enumerate(paths, 1):
            value = read(receipt)
            require(
                sha(receipt) == symbol["failed_receipts"][receipt.relative_to(root).as_posix()]
                and value.get("state") == "FAILED"
                and value.get("code") == code
                and value.get("attempt") == number,
                "OLD_FAILURE_CHANGED",
            )
        for kind in ("raw", "hfq"):
            selections = symbol["selections"][kind]
            years = range(int(contract["start"][:4]), int(TARGET[:4]) + 1)
            require(len(selections) == len(years), "ANNUAL_WINDOWS_INCOMPLETE")
            for year, selection in zip(years, selections, strict=True):
                name = selection["original_path"]
                require(
                    re.fullmatch(
                        rf"candidates/{re.escape(code)}/00[123]/(?:overlap|full-history)/"
                        rf"fragments/{re.escape(code)}/{kind}/{year}\.json",
                        name,
                    )
                    is not None,
                    "CAPTURE_PATH_OUTSIDE_POLICY",
                )
                require(sha(root / name) == selection["sha256"], "CAPTURE_CHANGED")
    require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").strip().lower() == "false",
        "LIVE_DISABLED_REQUIRED",
    )
    return policy


def validate_pair(root, code, proof):
    """Re-read annual transports and compare every materialized field/null."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    contract = read(root / "contract.json")
    security = next(row for row in read(root / "master.json")["rows"] if row["code"] == code)
    rows = pq.read_table(root / "daily" / (code + ".parquet"))
    raw_record, hfq_record = [
        read(root / "raw" / code / (kind + ".json")) for kind in ("raw", "hfq")
    ]
    expected = pa.Table.from_pylist(
        pool.build_daily(contract, security, raw_record, hfq_record), schema=pool.parquet_schema()
    )
    require(rows.equals(expected), "MATERIALIZED_FIELDS_CHANGED")
    now = datetime.now(UTC)
    raw, hfq = [audit._source_rows(root, code, kind, now) for kind in ("raw", "hfq")]
    assembly.verify_daily_rows(rows.to_pylist(), raw, hfq, security, contract)
    require(proof["source_rows"] == {"raw": len(raw), "hfq": len(hfq)}, "SOURCE_COUNT_CHANGED")
    require(
        proof.get("new_vendor_queries") == 0
        and proof.get("empty_anchor_verified") is False
        and proof.get("formal_experiments_allowed") is False
        and proof.get("historical_pit_certified") is False
        and proof.get("live_trading_enabled") is False,
        "PROOF_AUTHORITY_CHANGED",
    )


def prepare(root, case, policy_path, policy_sha256):
    """Create a new candidate from original captures, never promote a diagnostic run."""
    root, case = Path(root), Path(case)
    policy = policy_for(root, policy_path, policy_sha256)
    require(not (root / "manifest.json").exists(), "SEALED_ROOT")
    require(
        not case.exists()
        and not case.resolve().is_relative_to(root.resolve())
        and not root.resolve().is_relative_to(case.resolve()),
        "NEW_DISTINCT_CASE_REQUIRED",
    )
    require(not any((root / proof_path(code)).exists() for code in SYMBOLS), "ALREADY_RESOLVED")
    case.mkdir(parents=True)
    daily._write_receipt(
        case / "intent.json",
        {
            "schema": SCHEMA,
            "policy_sha256": policy_sha256,
            "dataset_root": str(root.resolve()),
            "created_at": datetime.now(UTC).isoformat(),
            "new_vendor_queries": 0,
            "production_modified": False,
        },
    )
    candidate = case / "candidate"
    for name, pin in policy["references"].items():
        daily.copy_exact(root / name, candidate / name, pin)
    for code in SYMBOLS:
        for kind in ("raw", "hfq"):
            selections = [
                {**row, "input_path": row["original_path"]}
                for row in policy["symbols"][code]["selections"][kind]
            ]
            value = assembly.assemble_saved_basis(
                root, case / "assembly", code, kind, read(root / "contract.json"), selections
            )
            provenance = value.pop("diagnostic_reconstruction")["original_source_provenance"]
            value["source"] = (
                "BaoStock previously observed complete annual captures; "
                "explicit saved-source resolution"
            )
            value["saved_source_resolution"] = {
                "policy_sha256": policy_sha256,
                "new_vendor_queries": 0,
                "empty_anchor_verified": False,
                "original_source_provenance": provenance,
            }
            for fragment in value["fragments"]:
                name = fragment["path"]
                daily.copy_exact(
                    case / "assembly" / name, candidate / name, daily.pin(case / "assembly" / name)
                )
            daily._write_receipt(candidate / "raw" / code / (kind + ".json"), value)
        pool.materialize_symbol(candidate, code)
        files = {
            p.relative_to(candidate).as_posix(): daily.pin(p)
            for folder in (candidate / "fragments" / code, candidate / "raw" / code)
            for p in sorted(folder.rglob("*.json"))
        }
        name = f"daily/{code}.parquet"
        files[name] = daily.pin(candidate / name)
        proof = {
            "schema": SCHEMA,
            "state": "SAVED_SOURCES_RECONSTRUCTED_PENDING_FULL_DATASET_AUDIT",
            "code": code,
            "dataset_id": policy["dataset_id"],
            "target_day": TARGET,
            "policy_sha256": policy_sha256,
            "references": policy["references"],
            "failed_receipts": policy["symbols"][code]["failed_receipts"],
            "selections": policy["symbols"][code]["selections"],
            "files": files,
            "source_rows": {
                kind: len(read(candidate / "raw" / code / (kind + ".json"))["rows"])
                for kind in ("raw", "hfq")
            },
            "new_vendor_queries": 0,
            "empty_anchor_verified": False,
            "formal_experiments_allowed": False,
            "historical_pit_certified": False,
            "live_trading_enabled": False,
            "created_at": datetime.now(UTC).isoformat(),
        }
        validate_pair(candidate, code, proof)
        daily._write_receipt(candidate / proof_path(code), proof)
    files = {
        p.relative_to(candidate).as_posix(): daily.pin(p)
        for p in sorted(candidate.rglob("*"))
        if p.is_file()
    }
    daily._write_receipt(
        case / "prepared.json",
        {
            "schema": SCHEMA,
            "state": "PREPARED_NOT_COMMITTED",
            "policy_sha256": policy_sha256,
            "dataset_root": str(root.resolve()),
            "files": files,
            "new_vendor_queries": 0,
        },
    )
    return files


def verify_resolution(root, code, policy_path, policy_sha256, *, candidate_root=None):
    root = Path(root)
    policy = policy_for(root, policy_path, policy_sha256)
    output = Path(candidate_root) if candidate_root is not None else root
    for name, pin in policy["references"].items():
        require(daily.pin(output / name) == pin, "CANDIDATE_REFERENCE_CHANGED")
    proof = read(output / proof_path(code))
    symbol = policy["symbols"][code]
    require(
        proof.get("schema") == SCHEMA
        and proof.get("code") == code
        and proof.get("state") == "SAVED_SOURCES_RECONSTRUCTED_PENDING_FULL_DATASET_AUDIT"
        and proof.get("dataset_id") == policy["dataset_id"]
        and proof.get("target_day") == TARGET
        and proof.get("policy_sha256") == policy_sha256
        and proof.get("references") == policy["references"]
        and proof.get("failed_receipts") == symbol["failed_receipts"]
        and proof.get("selections") == symbol["selections"],
        "PROOF_BINDING_CHANGED",
    )
    contract = read(root / "contract.json")
    expected_files = {
        f"fragments/{code}/{kind}/{year}.json"
        for kind in ("raw", "hfq")
        for year in range(int(contract["start"][:4]), int(TARGET[:4]) + 1)
    }
    expected_files.update({f"raw/{code}/raw.json", f"raw/{code}/hfq.json", f"daily/{code}.parquet"})
    require(set(proof["files"]) == expected_files, "PROOF_FILE_SET_CHANGED")
    for name, pin in proof["files"].items():
        require(daily.pin(output / name) == pin, "RESOLVED_FILE_CHANGED")
    for kind in ("raw", "hfq"):
        value = read(output / "raw" / code / (kind + ".json"))
        provenance = value.get("saved_source_resolution", {})
        require(
            provenance.get("policy_sha256") == policy_sha256
            and provenance.get("new_vendor_queries") == 0
            and provenance.get("empty_anchor_verified") is False,
            "SOURCE_PROVENANCE_CHANGED",
        )
        expected_rows = []
        for selection in symbol["selections"][kind]:
            capture = read(root / selection["original_path"])
            name = f"fragments/{code}/{kind}/{capture['request']['start_date'][:4]}.json"
            require(
                sha(output / name) == selection["sha256"], "FINAL_FRAGMENT_NOT_ORIGINAL_CAPTURE"
            )
            expected_rows.extend(capture["rows"])
        require(value["rows"] == expected_rows, "SOURCE_CAPTURE_ROWS_CHANGED")
        captures = [read(root / row["original_path"]) for row in symbol["selections"][kind]]
        require(
            value["observed_at"] == max(v["observed_at"] for v in captures)
            and value["query_started_at"] == min(v["query_started_at"] for v in captures),
            "SOURCE_CLOCK_CHANGED",
        )
        expected_provenance = [
            {
                "original_path": selection["original_path"],
                "sha256": selection["sha256"],
                "matches_accepted_base_fragment_bytes": selection.get(
                    "matches_accepted_base_fragment_bytes"
                ),
                "query_started_at": capture["query_started_at"],
                "observed_at": capture["observed_at"],
            }
            for selection, capture in zip(symbol["selections"][kind], captures, strict=True)
        ]
        require(
            provenance.get("original_source_provenance") == expected_provenance,
            "ORIGINAL_PROVENANCE_CHANGED",
        )
    validate_pair(output, code, proof)
    return proof


def commit(root, case, policy_path, policy_sha256, *, assert_admission, resume=False):
    """Same-case explicit resume only; no overwrite and no automatic retry.

    assert_admission must check the caller's live leases, new admitted window,
    deadline and original state/CURRENT CAS. This function admits none of them.
    """
    root, case = Path(root), Path(case)
    policy = policy_for(root, policy_path, policy_sha256)
    require(
        not case.resolve().is_relative_to(root.resolve())
        and not root.resolve().is_relative_to(case.resolve()),
        "DISTINCT_CASE_REQUIRED",
    )
    assert_admission()
    require(not (root / "manifest.json").exists(), "SEALED_ROOT")
    require(not (case / "committed.json").exists(), "ALREADY_COMMITTED")
    prepared = read(case / "prepared.json")
    require(
        prepared["policy_sha256"] == policy_sha256
        and prepared["dataset_root"] == str(root.resolve()),
        "PREPARED_BINDING_CHANGED",
    )
    expected_files = set(policy["references"])
    for code in SYMBOLS:
        proof = verify_resolution(
            root, code, policy_path, policy_sha256, candidate_root=case / "candidate"
        )
        expected_files.update(proof["files"])
        expected_files.add(proof_path(code).as_posix())
    require(set(prepared["files"]) == expected_files, "PREPARED_FILE_SET_CHANGED")
    for name, pin in prepared["files"].items():
        require(daily.pin(case / "candidate" / name) == pin, "CANDIDATE_CHANGED")
    intent = {
        "policy_sha256": policy_sha256,
        "prepared_sha256": sha(case / "prepared.json"),
        "dataset_root": str(root.resolve()),
    }
    intent_path = case / "commit-intent.json"
    if resume:
        require(
            intent_path.is_file() and read(intent_path) == intent,
            "EXPLICIT_SAME_CASE_RESUME_REQUIRED",
        )
    else:
        require(not intent_path.exists(), "COMMIT_INTENT_EXISTS_USE_EXPLICIT_RESUME")
        require(not any((root / proof_path(code)).exists() for code in SYMBOLS), "ALREADY_RESOLVED")
        for name in prepared["files"]:
            if name not in {"contract.json", "master.json", "calendar.json"}:
                require(not (root / name).exists(), "TARGET_ALREADY_EXISTS")
        daily._write_receipt(intent_path, intent)
    for code in SYMBOLS:
        proof_name = proof_path(code).as_posix()
        proof = read(case / "candidate" / proof_name)
        for name in [*proof["files"], proof_name]:
            assert_admission()
            policy_for(root, policy_path, policy_sha256)
            pin = prepared["files"][name]
            if (root / name).exists():
                require(resume and daily.pin(root / name) == pin, "COMMIT_CONFLICT")
            else:
                daily.copy_exact(case / "candidate" / name, root / name, pin)
        verify_resolution(root, code, policy_path, policy_sha256)
    assert_admission()
    daily._write_receipt(
        case / "committed.json",
        {
            "state": "SAVED_SOURCES_COMMITTED_PENDING_FULL_DATASET_AUDIT",
            **intent,
            "source_resolution_count": len(SYMBOLS),
            "new_vendor_queries": 0,
            "numbered_attempts_added": 0,
            "failed_receipts_relabelled": 0,
        },
    )


def resolved_proofs(root, policy_path, policy_sha256):
    root = Path(root)
    policy_for(root, policy_path, policy_sha256)
    folder = root / "saved-source-resolutions"
    if folder.exists():
        require(
            {p.name for p in folder.iterdir()} <= {code + ".json" for code in SYMBOLS},
            "UNAUTHORIZED_RESOLUTION",
        )
    proofs = {}
    for code in SYMBOLS:
        path = root / proof_path(code)
        if path.exists():
            proofs[code] = verify_resolution(root, code, policy_path, policy_sha256)
        else:
            require(
                not any(
                    (root / name).exists()
                    for name in (f"raw/{code}", f"fragments/{code}", f"daily/{code}.parquet")
                ),
                "PARTIAL_COMMIT_REQUIRES_EXPLICIT_RECONCILIATION",
            )
    return proofs


def progress(root, policy_path, policy_sha256, *, maximum_attempts=3):
    require(maximum_attempts == 3, "ORIGINAL_ATTEMPT_LIMIT_REQUIRED")
    proofs = resolved_proofs(root, policy_path, policy_sha256)
    result = copy.deepcopy(NATIVE_PROGRESS(root, maximum_attempts=maximum_attempts))
    result["failed_symbols"] = [c for c in result["failed_symbols"] if c not in proofs]
    result["pending_symbols"] = [c for c in result["pending_symbols"] if c not in proofs]
    status = (
        "IN_PROGRESS"
        if result["pending_symbols"]
        else "BLOCKED"
        if result["failed_symbols"]
        else "READY_FOR_AUDIT"
        if (Path(root) / "manifest.json").exists()
        else "READY_FOR_SEAL"
    )
    result["status"] = status
    result["source_resolution_counts"] = {
        "saved_source_resolutions": len(proofs),
        "native_successful_receipts": result["progress"]["completed"],
        "new_vendor_queries": 0,
    }
    result["progress"].update(
        completed=result["progress"]["completed"] + len(proofs),
        failed=len(result["failed_symbols"]),
        phase=status,
    )
    return result


@contextmanager
def collector_context(root, policy_path, policy_sha256):
    """Explicit process-local Nov6 adapter, always removed on exit."""
    root = Path(root).resolve()
    policy_for(root, policy_path, policy_sha256)
    require(
        daily.extension_progress is NATIVE_PROGRESS and daily.extend_symbol is NATIVE_EXTEND,
        "COLLECTOR_ALREADY_ADAPTED",
    )

    def read_progress(path, *, maximum_attempts=1):
        return (
            progress(path, policy_path, policy_sha256, maximum_attempts=maximum_attempts)
            if Path(path).resolve() == root
            else NATIVE_PROGRESS(path, maximum_attempts=maximum_attempts)
        )

    def extend(path, code, **kwargs):
        if Path(path).resolve() == root and code in SYMBOLS:
            raise ValueError("SAVED_RESOLUTION_EXHAUSTED_SYMBOL_QUERY_FORBIDDEN")
        return NATIVE_EXTEND(path, code, **kwargs)

    daily.extension_progress, daily.extend_symbol = read_progress, extend
    try:
        yield
    finally:
        daily.extension_progress, daily.extend_symbol = NATIVE_PROGRESS, NATIVE_EXTEND


@contextmanager
def checkpoint_context(service, policy_path, policy_sha256):
    """Adapt physical receipt counting; preserve native checkpoint_progress."""
    native = service.collection_checkpoint
    require("collection_checkpoint" not in vars(service), "CHECKPOINT_ALREADY_ADAPTED")

    def checkpoint(instance, target):
        if target != TARGET:
            return native(target)
        root = instance.root / "versions" / target
        proofs = resolved_proofs(root, policy_path, policy_sha256)
        shadow = copy.copy(instance)
        shadow.state = copy.deepcopy(instance.state)
        shadow.state["targets"][target].pop("symbol_checkpoint", None)
        result = native.__func__(shadow, target)
        require(not (set(result["completed"]) & set(proofs)), "DUPLICATE_NATIVE_AND_SAVED_SUCCESS")
        for code in proofs:
            name = proof_path(code)
            result["completed"][code] = {"path": name.as_posix(), "sha256": sha(root / name)}
        result["failed"] -= len(proofs)
        require(result["failed"] >= 0, "NATIVE_FAILURE_COUNT_CHANGED")
        saved = instance.state["targets"][target].get("symbol_checkpoint")
        if saved:
            require(
                all(
                    saved[k] == result[k]
                    for k in ("target_day", "dataset_id", "contract_sha256", "total")
                )
                and (
                    saved["completed"] < len(result["completed"])
                    or saved["completed"] == len(result["completed"])
                    and saved["receipts_sha256"] == pool.digest(result["completed"])
                ),
                "PERSISTED_CHECKPOINT_REGRESSION",
            )
        return result

    service.collection_checkpoint = MethodType(checkpoint, service)
    try:
        yield service
    finally:
        del service.collection_checkpoint


def audit_version(service_root, target, attempt_id, policy_path, policy_sha256):
    """Supplement with explicit repair checks, then run the entire original audit."""
    from scripts import audit_unified_daily_data as original

    require(target == TARGET, "AUDIT_TARGET_CHANGED")
    root = Path(service_root) / "versions" / target
    proofs = resolved_proofs(root, policy_path, policy_sha256)
    require(set(proofs) == set(SYMBOLS), "AUDIT_RESOLUTIONS_INCOMPLETE")
    manifest = read(root / "manifest.json")
    for code, proof in proofs.items():
        for name in [*proof["files"], proof_path(code).as_posix()]:
            require(
                manifest["files"].get(name) == daily.pin(root / name), "AUDIT_RESOLUTION_NOT_SEALED"
            )
    result = original.audit_version(service_root, target, attempt_id)
    require(
        resolved_proofs(root, policy_path, policy_sha256) == proofs,
        "RESOLUTION_CHANGED_DURING_AUDIT",
    )
    return result


def collect_step(service_root, target, batch_size, attempt_id, policy_path, policy_sha256):
    from scripts import step_unified_daily_data as original

    require(target == TARGET, "COLLECTION_TARGET_CHANGED")
    root = Path(service_root) / "versions" / target
    with collector_context(root, policy_path, policy_sha256):
        return original.run_step(service_root, target, batch_size, attempt_id)
