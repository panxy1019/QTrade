"""Fixed Nov16/sh.600068 source resolution after a policy-admission defect.

The three failed numbered receipts remain unchanged. A separately identified,
bounded capture supplies the missing fresh annual windows. Native capture,
materialization, physical checkpoint checks and the full auditor remain in use.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import MethodType

from qtrade.research import dynamic_pool as pool
from qtrade.research import research_dataset_acceptance as acceptance
from qtrade.research import retired_daily_extension_20261109 as retired
from qtrade.research import unified_daily_data as daily

DAY = "2026-11-16"
CODE = "sh.600068"
SCHEMA = "qtrade.p08-policy-source-resolution.v1"
PROOF = Path("policy-source-resolutions") / (CODE + ".json")
NATIVE_PROGRESS = daily.extension_progress
RETIRED_COLLECTOR = retired.collector_context
RETIRED_CHECKPOINT = retired.checkpoint_context
RETIRED_VERIFY = retired.verify_version


def require(condition, code):
    if not condition:
        raise ValueError("POLICY_RESOLUTION_" + code)


def checked_inputs(root, specification):
    root = Path(root)
    require(
        root.resolve() == Path(specification["dataset_root"]).resolve()
        and specification["target_day"] == DAY
        and specification["code"] == CODE
        and specification["maximum_capture_attempts"] == 3,
        "SCOPE",
    )
    require(not (root / "manifest.json").exists(), "SEALED_ROOT")
    for name, pin in specification["references"].items():
        require(daily.pin(root / name) == pin, "REFERENCE_CHANGED")
    paths = daily._receipts(root, CODE)
    require([path.name for path in paths] == ["001.json", "002.json", "003.json"], "ATTEMPT_SET")
    for number, path in enumerate(paths, 1):
        row = pool.read_json(path)
        require(
            daily.pin(path) == specification["failed_receipts"][path.relative_to(root).as_posix()]
            and row["attempt"] == number
            and row["code"] == CODE
            and row["state"] == "FAILED"
            and row["error_code"] == "RETIRED_FORWARD_BASE_ORDER",
            "FAILED_RECEIPT_CHANGED",
        )
    return root


def begin_capture(root, capture_case, policy_path, policy_pin, specification, *, assert_admission):
    """Consume a durable bounded intent before login or any fresh source send."""
    root = checked_inputs(root, specification)
    policy = retired.read_policy(policy_path, policy_pin)
    retired.eligible_base(root, CODE, policy)
    assert_admission()
    case = Path(capture_case)
    intents = sorted((case / "intents").glob("[0-9][0-9][0-9].json"))
    require(len(intents) < specification["maximum_capture_attempts"], "CAPTURE_ATTEMPTS_EXHAUSTED")
    require(
        [path.stem for path in intents]
        == [f"{number:03d}" for number in range(1, len(intents) + 1)],
        "CAPTURE_INTENT_SEQUENCE",
    )
    number = len(intents) + 1
    daily._write_receipt(
        case / "intents" / f"{number:03d}.json",
        {
            "schema": SCHEMA,
            "capture_attempt": number,
            "target_day": DAY,
            "code": CODE,
            "policy_sha256": policy_pin,
            "specification_sha256": pool.digest(specification),
            "started_at": datetime.now(UTC).isoformat(),
            "state": "STARTED_OUTCOME_MAY_BE_UNKNOWN",
            "ordinary_numbered_attempts_added": 0,
        },
    )
    return number


def verify_materialization(folder, info, proof):
    """Reuse the original annual-source reader and exact Arrow reconstruction."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw, hfq = (pool.read_json(folder / "raw" / CODE / (kind + ".json")) for kind in ("raw", "hfq"))
    retired.validate_capture(folder, CODE, info, {"raw": raw, "hfq": hfq}, 2026)
    security = next(
        row for row in pool.read_json(folder / "master.json")["rows"] if row["code"] == CODE
    )
    expected = pa.Table.from_pylist(
        pool.build_daily(info["contract"], security, raw, hfq), schema=pool.parquet_schema()
    )
    require(
        pq.read_table(folder / "daily" / (CODE + ".parquet")).equals(expected),
        "MATERIALIZATION_CHANGED",
    )
    for kind in ("raw", "hfq"):
        rows = acceptance._source_rows(folder, CODE, kind, datetime.now(UTC))
        require(len(rows) == proof["source_rows"][kind], "SOURCE_COUNT_CHANGED")


def verify_candidate(root, folder, policy_path, policy_pin, specification):
    """Validate a complete candidate before any destination file is committed."""
    root, folder = Path(root), Path(folder)
    proof = pool.read_json(folder / PROOF)
    policy = retired.read_policy(policy_path, policy_pin)
    info = retired.eligible_base(root, CODE, policy)
    require(
        proof["schema"] == SCHEMA
        and proof["code"] == CODE
        and proof["target_day"] == DAY
        and proof["dataset_id"] == info["contract"]["dataset_id"]
        and proof["policy_sha256"] == policy_pin
        and proof["failed_receipts"] == specification["failed_receipts"]
        and proof["references"] == specification["references"]
        and proof["numbered_attempts_added"] == 0
        and proof["failed_receipts_relabelled"] == 0,
        "PROOF_IDENTITY",
    )
    for name, pin in specification["references"].items():
        require(daily.pin(folder / name) == pin, "CANDIDATE_REFERENCE_CHANGED")
    files = {
        f"fragments/{CODE}/{kind}/{year}.json"
        for kind in ("raw", "hfq")
        for year in range(int(info["contract"]["start"][:4]), 2027)
    }
    files.update({f"raw/{CODE}/raw.json", f"raw/{CODE}/hfq.json", f"daily/{CODE}.parquet"})
    require(set(proof["files"]) == files, "CANDIDATE_FILE_SET")
    for name, pin in proof["files"].items():
        require(daily.pin(folder / name) == pin, "RESOLVED_FILE_CHANGED")
    pair = {
        kind: pool.read_json(folder / "raw" / CODE / (kind + ".json")) for kind in ("raw", "hfq")
    }
    require(
        proof["retired_history_reuse_proof"] == retired.proof(info, pair, policy, policy_pin),
        "RETIRED_PROOF_CHANGED",
    )
    verify_materialization(folder, info, proof)
    return proof


def verify(root, policy_path, policy_pin, specification):
    root = Path(root)
    path = root / PROOF
    if not path.exists():
        return None
    # Sealing is allowed after commit. Inputs and failed numbered receipts stay pinned.
    for name, pin in specification["references"].items():
        require(daily.pin(root / name) == pin, "REFERENCE_CHANGED")
    for name, pin in specification["failed_receipts"].items():
        require(
            daily.pin(root / name) == pin and pool.read_json(root / name)["state"] == "FAILED",
            "FAILED_RECEIPT_CHANGED",
        )
    return verify_candidate(root, root, policy_path, policy_pin, specification)


def capture_candidate(
    root,
    capture_case,
    policy_path,
    policy_pin,
    specification,
    *,
    vendor,
    capture_partitioned,
    assert_admission,
    capture_attempt=None,
):
    root = checked_inputs(root, specification)
    policy = retired.read_policy(policy_path, policy_pin)
    info = retired.eligible_base(root, CODE, policy)
    assert_admission()
    capture_case = Path(capture_case)
    number = capture_attempt
    if number is None:
        number = begin_capture(
            root,
            capture_case,
            policy_path,
            policy_pin,
            specification,
            assert_admission=assert_admission,
        )
    require(
        type(number) is int and 1 <= number <= specification["maximum_capture_attempts"],
        "CAPTURE_INTENT_IDENTITY",
    )
    intent = pool.read_json(capture_case / "intents" / f"{number:03d}.json")
    require(
        intent["capture_attempt"] == number
        and intent["policy_sha256"] == policy_pin
        and intent["specification_sha256"] == pool.digest(specification)
        and not (capture_case / "attempts" / f"{number:03d}.json").exists(),
        "CAPTURE_INTENT_IDENTITY",
    )
    candidate = capture_case / "candidate"
    candidate.mkdir(parents=True, exist_ok=True)
    for name, pin in specification["references"].items():
        if (candidate / name).exists():
            require(daily.pin(candidate / name) == pin, "CANDIDATE_REFERENCE_CHANGED")
        else:
            daily.copy_exact(root / name, candidate / name, pin)
    for ref in info["reused"]:
        if (candidate / ref["path"]).exists():
            require(
                daily.pin(candidate / ref["path"])
                == {key: ref[key] for key in ("bytes", "sha256")},
                "HISTORY_CHANGED",
            )
        else:
            daily.copy_exact(
                info["base"] / ref["path"],
                candidate / ref["path"],
                {key: ref[key] for key in ("bytes", "sha256")},
            )
    attempt = {
        "schema": SCHEMA,
        "capture_attempt": number,
        "started_at": datetime.now(UTC).isoformat(),
        "target_day": DAY,
        "code": CODE,
        "policy_sha256": policy_pin,
        "ordinary_numbered_attempts_added": 0,
        "state": "FAILED",
    }
    try:
        captured = {}
        for kind, flag in daily.KINDS:
            assert_admission()
            request = {
                "code": CODE,
                "fields": pool.FIELDS,
                "start_date": info["contract"]["start"],
                "end_date": DAY,
                "frequency": "d",
                "adjustflag": flag,
            }
            captured[kind] = capture_partitioned(vendor, request, root=candidate, basis=kind)
        retired.validate_capture(candidate, CODE, info, captured, 2026)
        for kind, row in captured.items():
            pool.write_json(candidate / "raw" / CODE / (kind + ".json"), row)
        pool.materialize_symbol(candidate, CODE)
        files = {
            path.relative_to(candidate).as_posix(): daily.pin(path)
            for folder in (candidate / "fragments" / CODE, candidate / "raw" / CODE)
            for path in sorted(folder.rglob("*.json"))
        }
        name = "daily/" + CODE + ".parquet"
        files[name] = daily.pin(candidate / name)
        proof = {
            "schema": SCHEMA,
            "state": "EXPLICIT_SOURCE_RESOLUTION_PENDING_FULL_QA",
            "code": CODE,
            "target_day": DAY,
            "dataset_id": info["contract"]["dataset_id"],
            "policy_sha256": policy_pin,
            "failed_receipts": specification["failed_receipts"],
            "references": specification["references"],
            "files": files,
            "source_rows": {kind: len(row["rows"]) for kind, row in captured.items()},
            "retired_history_reuse_proof": retired.proof(info, captured, policy, policy_pin),
            "capture_case": str(capture_case),
            "capture_attempt": number,
            "new_annual_query_windows": ["RAW_2026_THROUGH_NOV16", "HFQ_2026_THROUGH_NOV16"],
            "numbered_attempts_added": 0,
            "failed_receipts_relabelled": 0,
            "historical_pit_certified": False,
            "live_trading_enabled": False,
        }
        verify_materialization(candidate, info, proof)
        proof_path = candidate / PROOF
        if proof_path.exists():
            require(pool.read_json(proof_path) == proof, "CANDIDATE_PROOF_CONFLICT")
        else:
            daily._write_receipt(proof_path, proof)
        attempt["state"] = "CAPTURED_MATERIALIZED_PENDING_COMMIT"
        return proof
    finally:
        attempt["finished_at"] = datetime.now(UTC).isoformat()
        daily._write_receipt(capture_case / "attempts" / f"{number:03d}.json", attempt)


def commit(root, capture_case, policy_path, policy_pin, specification, *, assert_admission):
    root = checked_inputs(root, specification)
    candidate = Path(capture_case) / "candidate"
    proof = pool.read_json(candidate / PROOF)
    assert_admission()
    require(
        proof["policy_sha256"] == policy_pin
        and proof["failed_receipts"] == specification["failed_receipts"],
        "CANDIDATE_PROOF_CONFLICT",
    )
    verify_candidate(root, candidate, policy_path, policy_pin, specification)
    for name in [*proof["files"], PROOF.as_posix()]:
        assert_admission()
        checked_inputs(root, specification)
        source = candidate / name
        expected = daily.pin(source)
        if (root / name).exists():
            require(daily.pin(root / name) == expected, "COMMIT_CONFLICT")
        else:
            daily.copy_exact(source, root / name, expected)
    verify(root, policy_path, policy_pin, specification)
    return proof


def progress(root, policy_path, policy_pin, specification, *, maximum_attempts=3):
    value = copy.deepcopy(NATIVE_PROGRESS(root, maximum_attempts=maximum_attempts))
    if verify(root, policy_path, policy_pin, specification) is None:
        return value
    require(CODE in value["failed_symbols"] and maximum_attempts == 3, "ORIGINAL_ATTEMPT_STATE")
    value["failed_symbols"].remove(CODE)
    value["progress"]["completed"] += 1
    value["progress"]["failed"] -= 1
    value["status"] = (
        "IN_PROGRESS"
        if value["pending_symbols"]
        else "BLOCKED"
        if value["failed_symbols"]
        else "READY_FOR_AUDIT"
        if (Path(root) / "manifest.json").exists()
        else "READY_FOR_SEAL"
    )
    value["progress"]["phase"] = value["status"]
    value["explicit_source_resolution_count"] = 1
    return value


@contextmanager
def collector_context(root, policy_path, policy_pin, specification):
    root = Path(root).resolve()
    with RETIRED_COLLECTOR(root, policy_path, policy_pin):
        original_extend = daily.extend_symbol

        def extended(path, code, **kwargs):
            require(
                not (Path(path).resolve() == root and code == CODE),
                "EXHAUSTED_ORDINARY_QUERY_FORBIDDEN",
            )
            return original_extend(path, code, **kwargs)

        def read_progress(path, *, maximum_attempts=3):
            if Path(path).resolve() == root:
                return progress(
                    path, policy_path, policy_pin, specification, maximum_attempts=maximum_attempts
                )
            return NATIVE_PROGRESS(path, maximum_attempts=maximum_attempts)

        daily.extend_symbol, daily.extension_progress = extended, read_progress
        try:
            yield
        finally:
            daily.extend_symbol, daily.extension_progress = original_extend, NATIVE_PROGRESS


@contextmanager
def checkpoint_context(service, policy_path, policy_pin, specification):
    with RETIRED_CHECKPOINT(service, policy_path, policy_pin):
        native = service.collection_checkpoint

        def checkpoint(instance, target):
            if target != DAY:
                return native.__func__(instance, target)
            shadow = copy.copy(instance)
            shadow.state = copy.deepcopy(instance.state)
            shadow.state["targets"][target].pop("symbol_checkpoint", None)
            value = native.__func__(shadow, target)
            proof = verify(
                instance.root / "versions" / target, policy_path, policy_pin, specification
            )
            if proof:
                value["completed"][CODE] = {
                    "path": PROOF.as_posix(),
                    "sha256": pool.file_hash(instance.root / "versions" / target / PROOF),
                }
                value["failed"] -= 1
            saved = instance.state["targets"][target].get("symbol_checkpoint")
            if saved:
                require(
                    all(
                        saved[key] == value[key]
                        for key in ("target_day", "dataset_id", "contract_sha256", "total")
                    )
                    and (
                        saved["completed"] < len(value["completed"])
                        or saved["completed"] == len(value["completed"])
                        and saved["receipts_sha256"] == pool.digest(value["completed"])
                    ),
                    "CHECKPOINT_REGRESSION",
                )
            return value

        service.collection_checkpoint = MethodType(checkpoint, service)
        try:
            yield
        finally:
            service.collection_checkpoint = native


def verify_version(root, policy_path, policy_pin, specification):
    root = Path(root)
    policy = retired.read_policy(policy_path, policy_pin)
    require(
        verify(root, policy_path, policy_pin, specification) is not None, "RESOLUTION_INCOMPLETE"
    )
    verified = [CODE]
    for code in policy["retired_metadata"]:
        if code == CODE:
            continue
        receipts = daily._receipts(root, code)
        require(len(receipts) <= 3, "ATTEMPT_BOUND")
        successes = [
            pool.read_json(path)
            for path in receipts
            if pool.read_json(path)["state"] == "SUCCEEDED"
        ]
        require(len(successes) == 1, "RETIRED_SOURCE_INCOMPLETE")
        receipt = successes[0]
        info = retired.eligible_base(root, code, policy)
        pair = {
            kind: pool.read_json(root / "raw" / code / (kind + ".json")) for kind in ("raw", "hfq")
        }
        retired.validate_capture(root, code, info, pair, policy["refresh_year"])
        require(
            receipt.get("source_policy") == retired.POLICY
            and receipt.get("empty_anchor_verified") is False
            and receipt.get("overlap_exact") is False
            and receipt["retired_history_reuse_proof"]
            == retired.proof(info, pair, policy, policy_pin)
            and receipt["reused_fragments"] == info["reused"],
            "RETIRED_PROOF_CHANGED",
        )
        verified.append(code)
    manifest = pool.read_json(root / "manifest.json")
    proof = pool.read_json(root / PROOF)
    for name in [*proof["files"], PROOF.as_posix()]:
        require(manifest["files"].get(name) == daily.pin(root / name), "RESOLUTION_NOT_SEALED")
    return {
        "state": "RETIRED_REUSE_WITH_EXPLICIT_SOURCE_RESOLUTION_VERIFIED_FULL_AUDIT_REQUIRED",
        "codes": verified,
        "full_qa_accepted": False,
        "live_trading_enabled": False,
    }
