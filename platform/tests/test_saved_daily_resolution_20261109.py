"""Synthetic protocol/CAS tests; no fixture is a vendor or dataset acceptance."""

from __future__ import annotations

import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

import copy

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from qtrade.research import dynamic_pool as pool
from qtrade.research import saved_daily_resolution_20261109 as repair
from qtrade.research import unified_daily_data as daily
from scripts import audit_unified_daily_data as original_audit
from scripts import run_unified_daily_service as scheduler

CLOCK = "2026-11-07T10:00:00+00:00"


def write(path, value):
    scheduler.write_json(path, value)


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    root = tmp_path / "data" / "versions" / repair.TARGET
    master = {
        "rows": [
            {"code": code, "ipoDate": "2010-01-01", "outDate": repair.TARGET}
            for code in repair.SYMBOLS
        ]
    }
    write(root / "master.json", master)
    write(root / "calendar.json", {"rows": [], "synthetic": True})
    contract = pool.build_contract(
        master_sha256=repair.sha(root / "master.json"),
        calendar_sha256=repair.sha(root / "calendar.json"),
        instruments=list(repair.SYMBOLS),
        sessions=["2026-11-05", repair.TARGET],
        start="2026-11-05",
        end=repair.TARGET,
    )
    write(root / "contract.json", contract)
    write(root / "extension-plan.json", {"catalog": {}})
    symbols = {}
    for code in repair.SYMBOLS:
        failures = {}
        for attempt in (1, 2, 3):
            name = f"symbol-attempts/{code}/{attempt:03d}.json"
            write(
                root / name,
                {
                    "code": code,
                    "attempt": attempt,
                    "state": "FAILED",
                    "source_policy": "FULL_HISTORY_PAIR",
                    "synthetic": True,
                },
            )
            failures[name] = repair.sha(root / name)
        selections = {}
        for kind, flag in (("raw", "3"), ("hfq", "1")):
            price = "10" if kind == "raw" else "20"
            row = dict(
                zip(
                    pool.FIELDS.split(","),
                    [
                        "2026-11-05",
                        code,
                        price,
                        price,
                        price,
                        price,
                        price,
                        "100",
                        "1000",
                        flag,
                        "1",
                        "0",
                    ],
                    strict=True,
                )
            )
            name = f"candidates/{code}/001/full-history/fragments/{code}/{kind}/2026.json"
            write(
                root / name,
                {
                    "request": {
                        "code": code,
                        "fields": pool.FIELDS,
                        "start_date": contract["start"],
                        "end_date": contract["end"],
                        "frequency": "d",
                        "adjustflag": flag,
                    },
                    "fields": pool.FIELDS.split(","),
                    "rows": [row],
                    "query_started_at": CLOCK,
                    "observed_at": CLOCK,
                    "historical_available_at": None,
                    "historical_pit_certified": False,
                    "sdk_error_code": "0",
                    "body_complete": True,
                    "transport_diagnostics": "",
                    "sdk_terminal_page_rows": 1,
                    "sdk_page_size": 1000,
                },
            )
            selections[kind] = [
                {
                    "original_path": name,
                    "sha256": repair.sha(root / name),
                    "matches_accepted_base_fragment_bytes": False,
                }
            ]
        symbols[code] = {"failed_receipts": failures, "selections": selections}
    policy = {
        "schema": repair.POLICY_SCHEMA,
        "state": "FROZEN_SAVED_SOURCE_RESOLUTION_POLICY",
        "target_day": repair.TARGET,
        "dataset_root": str(root.resolve()),
        "dataset_id": contract["dataset_id"],
        "symbols": symbols,
        "references": {
            n: daily.pin(root / n) for n in ("contract.json", "master.json", "calendar.json")
        },
        "source_pins": repair.source_pins(),
        "new_vendor_queries": 0,
        "live_trading_enabled": False,
        "historical_pit_certified": False,
    }
    path = tmp_path / "frozen-policy.json"
    write(path, policy)
    return root, tmp_path / "new-case", path, repair.sha(path), policy


def prepare(case):
    root, output, path, pin, _ = case
    repair.prepare(root, output, path, pin)


def commit(case, **kwargs):
    root, output, path, pin, _ = case
    return repair.commit(root, output, path, pin, assert_admission=lambda: None, **kwargs)


def failures(case):
    root = case[0]
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.glob("symbol-attempts/*/*.json")
    }


def change_candidate(case, name, transform):
    _, output, _, _, _ = case
    path = output / "candidate" / name
    transform(path)
    code = next(c for c in repair.SYMBOLS if c in name)
    proof_path = output / "candidate" / repair.proof_path(code)
    proof = repair.read(proof_path)
    proof["files"][name] = daily.pin(path)
    write(proof_path, proof)
    prepared = repair.read(output / "prepared.json")
    prepared["files"][name] = daily.pin(path)
    prepared["files"][repair.proof_path(code).as_posix()] = daily.pin(proof_path)
    write(output / "prepared.json", prepared)


def test_saved_source_completion_preserves_failures_clocks_and_nulls(case):
    root, output, path, pin, _ = case
    before = failures(case)
    prepare(case)
    assert repair.NATIVE_PROGRESS(root, maximum_attempts=3)["progress"]["completed"] == 0
    commit(case)
    result = repair.progress(root, path, pin)
    assert result["source_resolution_counts"] == {
        "saved_source_resolutions": 2,
        "native_successful_receipts": 0,
        "new_vendor_queries": 0,
    }
    assert result["progress"]["completed"] == 2 and result["progress"]["failed"] == 0
    assert failures(case) == before
    assert len(list(root.glob("symbol-attempts/*/*.json"))) == 6
    assert not (root / "manifest.json").exists()
    for code in repair.SYMBOLS:
        repair.verify_resolution(root, code, path, pin)
        rows = pq.read_table(root / "daily" / (code + ".parquet")).to_pylist()
        assert rows[-1]["open"] is None and rows[-1]["candidate"] is False
        assert rows[0]["source_observed_at"] == CLOCK
    assert repair.read(output / "committed.json")["numbered_attempts_added"] == 0


@pytest.mark.parametrize("kind", ["capture", "failure", "contract", "implementation", "policy"])
def test_changed_frozen_inputs_fail_before_creating_candidate(case, kind):
    root, output, path, pin, policy = case
    if kind == "capture":
        (
            root / policy["symbols"][repair.SYMBOLS[0]]["selections"]["raw"][0]["original_path"]
        ).write_bytes(b"{}")
    elif kind == "failure":
        (root / f"symbol-attempts/{repair.SYMBOLS[0]}/001.json").write_bytes(b"{}")
    elif kind == "contract":
        (root / "contract.json").write_bytes(b"{}")
    else:
        altered = copy.deepcopy(policy)
        if kind == "implementation":
            altered["source_pins"]["resolution"] = "0" * 64
            write(path, altered)
            pin = repair.sha(path)
        else:
            altered["target_day"] = "2026-11-09"
            write(path, altered)
    with pytest.raises(ValueError):
        repair.prepare(root, output, path, pin)
    assert not output.exists()


@pytest.mark.parametrize(
    "field,value",
    [("open", 10.0), ("candidate", True), ("score_eligible", True), ("execution_admitted", True)],
)
def test_materialized_price_eligibility_or_authority_tampering_is_rejected(case, field, value):
    prepare(case)
    code = repair.SYMBOLS[0]

    def change(path):
        table = pq.read_table(path)
        rows = table.to_pylist()
        rows[-1][field] = value
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)

    change_candidate(case, f"daily/{code}.parquet", change)
    with pytest.raises(ValueError, match="MATERIALIZED_FIELDS_CHANGED"):
        commit(case)
    assert not (case[1] / "commit-intent.json").exists()


def test_fragment_clock_cannot_be_rewritten_with_matching_new_proof_pin(case):
    prepare(case)
    code = repair.SYMBOLS[0]
    name = f"fragments/{code}/raw/2026.json"

    def change(path):
        value = repair.read(path)
        value["observed_at"] = "2026-11-08T10:00:00+00:00"
        write(path, value)

    change_candidate(case, name, change)
    with pytest.raises(ValueError, match="FINAL_FRAGMENT_NOT_ORIGINAL_CAPTURE"):
        commit(case)


def test_aggregate_source_clock_cannot_be_redated(case):
    prepare(case)
    code = repair.SYMBOLS[0]

    def change(path):
        value = repair.read(path)
        value["observed_at"] = "2026-11-08T10:00:00+00:00"
        write(path, value)

    change_candidate(case, f"raw/{code}/raw.json", change)
    with pytest.raises(ValueError, match="SOURCE_CLOCK_CHANGED"):
        commit(case)


def test_missing_lease_or_state_cas_denies_commit_before_any_output(case):
    prepare(case)
    root, output, path, pin, _ = case

    def denied():
        raise ValueError("SYNTHETIC_WRITER_LEASE_OR_CAS_DENIED")

    with pytest.raises(ValueError, match="LEASE_OR_CAS_DENIED"):
        repair.commit(root, output, path, pin, assert_admission=denied)
    assert not (output / "commit-intent.json").exists()
    assert not (root / "raw").exists()


def test_interruption_needs_explicit_same_case_resume_and_never_new_attempt(case):
    prepare(case)
    root, output, path, pin, _ = case
    before = failures(case)
    calls = 0

    def interrupted():
        nonlocal calls
        calls += 1
        if calls == 4:
            raise ValueError("SYNTHETIC_LEASE_OR_DEADLINE_CHANGED")

    with pytest.raises(ValueError, match="DEADLINE_CHANGED"):
        repair.commit(root, output, path, pin, assert_admission=interrupted)
    with pytest.raises(ValueError, match="PARTIAL_COMMIT_REQUIRES_EXPLICIT_RECONCILIATION"):
        repair.progress(root, path, pin)
    with pytest.raises(ValueError, match="COMMIT_INTENT_EXISTS"):
        commit(case)
    commit(case, resume=True)
    assert failures(case) == before
    assert repair.progress(root, path, pin)["progress"]["completed"] == 2


def test_conflicting_destination_is_preserved_and_duplicate_commit_refused(case):
    prepare(case)
    root, _, _, _, _ = case
    path = root / f"daily/{repair.SYMBOLS[0]}.parquet"
    path.parent.mkdir()
    path.write_bytes(b"PRESERVED_CONFLICT")
    with pytest.raises(ValueError, match="TARGET_ALREADY_EXISTS"):
        commit(case)
    assert path.read_bytes() == b"PRESERVED_CONFLICT"


def test_repeated_completed_commit_and_unrequested_resume_are_rejected(case):
    prepare(case)
    with pytest.raises(ValueError, match="EXPLICIT_SAME_CASE_RESUME_REQUIRED"):
        commit(case, resume=True)
    commit(case)
    before = failures(case)
    with pytest.raises(ValueError, match="ALREADY_COMMITTED"):
        commit(case)
    assert failures(case) == before


def test_unbound_prepared_path_cannot_write_outside_dataset(case):
    prepare(case)
    _, output, _, _, _ = case
    prepared = repair.read(output / "prepared.json")
    prepared["files"]["../outside.json"] = {"sha256": "0" * 64, "bytes": 0}
    write(output / "prepared.json", prepared)
    with pytest.raises(ValueError, match="PREPARED_FILE_SET_CHANGED"):
        commit(case)
    assert not (case[0].parent / "outside.json").exists()


def test_collector_blocks_exhausted_symbol_queries_and_restores_native_functions(case):
    prepare(case)
    commit(case)
    root, _, path, pin, _ = case
    with (
        pytest.raises(RuntimeError, match="synthetic exit"),
        repair.collector_context(root, path, pin),
    ):
        assert daily.extension_progress(root, maximum_attempts=3)["progress"]["completed"] == 2
        with pytest.raises(ValueError, match="EXHAUSTED_SYMBOL_QUERY_FORBIDDEN"):
            daily.extend_symbol(
                root,
                repair.SYMBOLS[0],
                vendor=object(),
                capture_partitioned=lambda *a, **k: pytest.fail("query forbidden"),
                maximum_attempts=3,
            )
        raise RuntimeError("synthetic exit")
    assert daily.extension_progress is repair.NATIVE_PROGRESS
    assert daily.extend_symbol is repair.NATIVE_EXTEND


def test_native_checkpoint_progress_credits_physical_resolution_without_erasing_failures(case):
    root, _, path, pin, _ = case
    instance = object.__new__(scheduler.Service)
    instance.root, instance.config = root.parents[1], {"max_attempts_per_symbol": 3}
    record = {"failure_events_since_progress_fix": 59, "failures": 3, "blocked": True}
    instance.state = {"targets": {repair.TARGET: record}}
    before = instance.collection_checkpoint(repair.TARGET)
    prepare(case)
    commit(case)
    with repair.checkpoint_context(instance, path, pin):
        after = instance.collection_checkpoint(repair.TARGET)
        result = repair.progress(root, path, pin)
        result["target_day"] = repair.TARGET
        assert instance.checkpoint_progress(repair.TARGET, before, after, result) is True
        assert instance.collection_checkpoint(repair.TARGET) == after
    assert record["failure_events_since_progress_fix"] == 59
    assert record["failures"] == 3 and record["blocked"] is True
    assert record["symbol_checkpoint"]["completed"] == 2
    assert "collection_checkpoint" not in vars(instance)


def test_unauthorized_resolution_and_fourth_numbered_receipt_are_rejected(case):
    prepare(case)
    commit(case)
    root, _, path, pin, _ = case
    write(root / "saved-source-resolutions/sz.000001.json", {})
    with pytest.raises(ValueError, match="UNAUTHORIZED_RESOLUTION"):
        repair.progress(root, path, pin)
    (root / "saved-source-resolutions/sz.000001.json").unlink()
    write(root / f"symbol-attempts/{repair.SYMBOLS[0]}/004.json", {"state": "SUCCEEDED"})
    with pytest.raises(ValueError, match="OLD_ATTEMPT_SET_CHANGED"):
        repair.progress(root, path, pin)


def test_audit_preserves_original_negative_result_and_requires_all_proofs_sealed(case, monkeypatch):
    prepare(case)
    commit(case)
    root, _, path, pin, _ = case
    pool.seal_manifest(root, manifest_writer=daily._write_receipt)
    calls = []

    def original(*args):
        calls.append(args)
        return {"status": "BLOCKED", "error_code": "SYNTHETIC_NATIVE_AUDIT_REFUSAL"}

    monkeypatch.setattr(original_audit, "audit_version", original)
    result = repair.audit_version(root.parents[1], repair.TARGET, "synthetic", path, pin)
    assert result["status"] == "BLOCKED" and len(calls) == 1
    manifest = repair.read(root / "manifest.json")
    manifest["files"].pop(repair.proof_path(repair.SYMBOLS[0]).as_posix())
    write(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="AUDIT_RESOLUTION_NOT_SEALED"):
        repair.audit_version(root.parents[1], repair.TARGET, "synthetic2", path, pin)
    assert len(calls) == 1
