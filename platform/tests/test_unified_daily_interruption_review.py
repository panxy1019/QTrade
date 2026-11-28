"""Offline crash recovery regressions; fixtures never represent real collection."""

from __future__ import annotations

import json
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path

import pytest
from test_unified_daily_data import NEW_DAYS, case, vendor

from qtrade.research import dynamic_pool as pool
from qtrade.research import unified_daily_data as daily
from qtrade.research.research_dataset_acceptance import audit_dataset
from scripts import extend_dynamic_pool as extension
from scripts import step_unified_daily_data as step

# Pytest registers the existing independent physical-file fixture on import.
review_case = case


def metadata_setup(tmp_path):
    base, service_root = tmp_path / "base", tmp_path / "service"
    pool.write_json(base / "contract.json", {"instruments": ["sh.600000"]})
    legacy = tmp_path / "legacy.json"
    pool.write_json(legacy, {"securities": [
        {"code": "sz.000001", "security_type": "STOCK", "in_target": True},
    ]})
    requested = ["sh.600000", "sz.000001", "sh.510300"]
    observed_day = datetime.now(UTC).astimezone(step.ZoneInfo("Asia/Shanghai")).date().isoformat()
    accepted = (service_root / "reference-cache" / observed_day / pool.digest(requested)
                / requested[0] / "accepted.json")
    return base, service_root, legacy, requested, accepted


def metadata_record(code):
    clock = datetime.now(UTC).isoformat()
    return {"request": {"code": code}, "rows": [{"code": code, "status": "1"}],
            "historical_available_at": None, "historical_pit_certified": False,
            "sdk_error_code": "0", "body_complete": True, "transport_diagnostics": "",
            "query_started_at": clock, "observed_at": clock, "system_available_at": clock,
            "sdk_terminal_page_rows": 1, "sdk_page_size": 200}


def test_interrupted_legacy_metadata_cache_is_retained_and_bounded_query_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    base, service_root, legacy, requested, accepted = metadata_setup(tmp_path)
    accepted.parent.mkdir(parents=True)
    # Simulate SIGKILL while copy_exact is writing its final 'xb' destination.
    accepted.write_bytes(b'{"request":{"code":"sh.600000"},"rows":[')
    original = accepted.read_bytes()
    vendor_calls = []
    monkeypatch.setattr(step, "data_vendor_session", lambda *a, **k: nullcontext())

    def capture(_vendor, *, operation, request, evidence_root):
        vendor_calls.append(request["code"])
        record = metadata_record(request["code"])
        pool.write_json(evidence_root / (operation + ".json"), record)
        return record

    monkeypatch.setattr(step, "capture_reference", capture)
    result, progress = step.scoped_metadata_batch(service_root, base, legacy, object(),
                                                 tmp_path / "lease", 1)
    assert result is None and progress["progress"]["completed"] == 1
    assert vendor_calls == requested[:1]
    retained = list(accepted.parent.glob("recovery/*/accepted.partial.json"))
    assert len(retained) == 1 and retained[0].read_bytes() == original
    receipt = pool.read_json(retained[0].parent / "recovery.json")
    assert receipt["original_pin"] == daily.pin(retained[0])
    assert pool.read_json(accepted)["rows"] == [{"code": requested[0], "status": "1"}]
    result, _ = step.scoped_metadata_batch(service_root, base, legacy, object(),
                                          tmp_path / "lease", 2)
    assert result is not None and vendor_calls == requested


def test_complete_but_invalid_metadata_remains_fail_closed_without_requery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    base, service_root, legacy, _, accepted = metadata_setup(tmp_path)
    pool.write_json(accepted, metadata_record("sz.000002"))
    original = accepted.read_bytes()
    calls = []
    monkeypatch.setattr(step, "data_vendor_session", lambda *a, **k: nullcontext())
    monkeypatch.setattr(step, "capture_reference", lambda *a, **k: calls.append(k))
    with pytest.raises(ValueError, match="SCOPED_MASTER_CACHE_INVALID"):
        step.scoped_metadata_batch(service_root, base, legacy, object(), tmp_path / "lease", 20)
    assert calls == [] and accepted.read_bytes() == original
    assert not (accepted.parent / "recovery").exists()


def test_copy_crash_never_exposes_partial_final_and_retry_is_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, target = tmp_path / "source.json", tmp_path / "cache/accepted.json"
    source.write_bytes(b'{"complete":true,"rows":[1,2,3]}')
    expected = daily.pin(source)
    original_link = daily.os.link

    def interrupted_link(temporary, final):
        assert final == target
        assert daily.pin(temporary) == expected
        assert not final.exists()
        raise SystemExit("offline crash before atomic commit")

    with monkeypatch.context() as patch:
        patch.setattr(daily.os, "link", interrupted_link)
        with pytest.raises(SystemExit):
            daily.copy_exact(source, target, expected)
    assert not target.exists()
    assert daily.os.link is original_link
    daily.copy_exact(source, target, expected)
    assert target.read_bytes() == source.read_bytes()
    with pytest.raises(FileExistsError):
        daily.copy_exact(source, target, expected)


def test_manifest_interruption_retries_and_independent_audit_passes(
    review_case: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    daily.initialize_extension(**review_case)
    root = review_case["output_root"]
    extension.collect_extension_batch(root, vendor(NEW_DAYS), batch_size=3)
    assert daily.extension_progress(root)["status"] == "READY_FOR_SEAL"
    original_link = daily.os.link

    def interrupted_link(temporary, target):
        if target == root / "manifest.json":
            assert json.loads(temporary.read_bytes())["coverage"]["expected_instruments"] == 2
            assert not target.exists()
            raise SystemExit("offline crash before atomic manifest commit")
        return original_link(temporary, target)

    with monkeypatch.context() as patch:
        patch.setattr(daily.os, "link", interrupted_link)
        with pytest.raises(SystemExit):
            daily.seal_extension(root)
    assert not (root / "manifest.json").exists()
    assert daily.extension_progress(root)["status"] == "READY_FOR_SEAL"
    # A real SIGKILL can leave a temporary inode. The unchanged builder excludes it.
    (root / ".manifest.json.orphan.tmp").write_bytes(b'{"incomplete":')
    sealed = daily.seal_extension(root)
    assert sealed["status"] == "READY_FOR_AUDIT"
    accepted = audit_dataset(root, minimum_instruments=1, allow_unified_extension=True)
    assert accepted["state"] == "PASSED"
    assert ".manifest.json.orphan.tmp" not in pool.read_json(root / "manifest.json")["files"]


def test_manifest_writer_extension_keeps_default_shape_and_default_create_only(
    review_case: dict,
) -> None:
    """Default callers retain the same builder and existing immutable writer."""
    daily.initialize_extension(**review_case)
    root = review_case["output_root"]
    extension.collect_extension_batch(root, vendor(NEW_DAYS), batch_size=3)
    default = pool.seal_manifest(root)
    raw = (root / "manifest.json").read_bytes()
    assert pool.read_json(root / "manifest.json") == default
    captured = []

    def capture_only_final(path, value):
        assert path == root / "manifest.json"
        captured.append(value)

    returned = pool.seal_manifest(root, manifest_writer=capture_only_final)
    assert captured == [returned]
    assert {k: v for k, v in returned.items() if k != "sealed_at"} == {
        k: v for k, v in default.items() if k != "sealed_at"}
    assert (root / "manifest.json").read_bytes() == raw
    assert returned["state"] == "PHYSICAL_COMPLETE_PENDING_INDEPENDENT_ACCEPTANCE"
    with pytest.raises(FileExistsError):
        pool.seal_manifest(root)
    assert (root / "manifest.json").read_bytes() == raw
