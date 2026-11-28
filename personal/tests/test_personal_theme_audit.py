"""Synthetic evidence only: offset invariance must not manufacture PIT knowledge."""

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.personal.data_audit import ThemeEvidence
from qtrade.research.personal.theme_audit import (
    REQUEST_SCHEMA, SESSION_TIMEZONE, StrictThemeEvidence, audit_theme_queries,
    create_theme_report, shanghai_decision, verify_theme_report,
)

UTC = "2025-01-02T20:00:00+00:00"
SHANGHAI = "2025-01-03T04:00:00+08:00"
SOURCE = Path(__file__).resolve().parents[1]


def put(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    root = tmp_path / "synthetic-themes"
    shutil.copytree(SOURCE / "tests/fixtures/personal_theme_clock", root)
    return root


def reader(root):
    return StrictThemeEvidence(root, file_hash(root / "theme-evidence.json"))


def request(root, *, session="2025-01-03", decisions=(UTC, SHANGHAI)):
    return dict(schema_version=REQUEST_SCHEMA, session_timezone=SESSION_TIMEZONE,
        theme_evidence_root=str(root), theme_evidence_sha256=file_hash(root / "theme-evidence.json"),
        queries=[dict(instrument="SH600000", session=session, decision_at=clock) for clock in decisions])


def rewrite(root, records):
    path = root / "theme-evidence.json"
    value = json.loads(path.read_bytes())
    value["records"] = records
    put(path, value)


def record(root):
    return json.loads((root / "theme-evidence.json").read_bytes())["records"][0]


def cli(*args):
    env = {**os.environ, "PYTHONPATH": str(SOURCE / "src"),
           "LIVE_TRADING_ENABLED": "false", "PYTHONDONTWRITEBYTECODE": "1"}
    # The Windows native test interpreter uses ._pth isolation and ignores
    # PYTHONPATH. Bootstrap only this checkout, without changing that runtime.
    bootstrap = ("import runpy,sys;sys.path.insert(0,sys.argv[1]);"
                 "script=sys.argv[2];sys.argv=sys.argv[2:];runpy.run_path(script,run_name='__main__')")
    return subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", bootstrap,
        str(SOURCE / "src"), str(SOURCE / "scripts/audit_personal_theme_evidence.py"), *map(str, args)],
        cwd=SOURCE, env=env, capture_output=True, text=True, encoding="utf-8", timeout=30)


def test_sealed_same_instant_counterexample_is_closed_only_at_v2(evidence):
    assert datetime.fromisoformat(UTC) == datetime.fromisoformat(SHANGHAI)
    legacy = ThemeEvidence(evidence)
    assert legacy.labels_at("SH600000", "2025-01-02", UTC) == ["半导体"]
    with pytest.raises(ValueError, match="AUDIT_DECISION_SESSION"):
        legacy.labels_at("SH600000", "2025-01-02", SHANGHAI)
    strict = reader(evidence)
    for clock in [UTC, SHANGHAI]:
        with pytest.raises(ValueError, match="THEME_AUDIT_DECISION_SESSION"):
            strict.labels_at("SH600000", "2025-01-02", clock)
        assert strict.labels_at("SH600000", "2025-01-03", clock) == ["半导体"]
    report = audit_theme_queries(request(evidence))
    assert [r["shanghai_decision_at"] for r in report["rows"]] == [SHANGHAI, SHANGHAI]
    assert [r["labels"] for r in report["rows"]] == [["半导体"], ["半导体"]]
    assert report["historical_pit_certified"] is report["personal_economic_admission"] is False
    assert report["market_model_called"] is report["research_submission_allowed"] is False


@pytest.mark.parametrize("clock", ["2025-01-02T20:00:00Z", "2025-01-02T15:00:00-05:00",
    "2025-01-03T09:00:00+13:00", "2025-01-03T01:30:00+05:30"])
def test_same_instant_is_accepted_across_legal_offsets(evidence, clock):
    assert shanghai_decision("2025-01-03", clock) == SHANGHAI
    assert reader(evidence).labels_at("SH600000", "2025-01-03", clock) == ["半导体"]


@pytest.mark.parametrize("session,clock", [
    ("20250103", SHANGHAI), ("2025-02-30", SHANGHAI), (None, SHANGHAI),
    ("2025-01-03", "2025-01-03T04:00:00"), ("2025-01-03", "2025-01-03"),
    ("2025-01-03", "2025-01-03 04:00:00+08:00"), ("2025-01-03", "invalid"),
    ("2025-01-03", None), ("2025-01-03", "2025-01-03T04:00:00.0000001+08:00"),
    ("2025-01-03", "2025-01-03T04:00:00+99:00"),
    ("2099-01-03", "2099-01-03T04:00:00+08:00"),
    ("2025-01-03", "2025-01-03T23:59:59-12:00"),
])
def test_invalid_naive_future_or_cross_session_decisions_reject(evidence, session, clock):
    with pytest.raises(ValueError):
        reader(evidence).labels_at("SH600000", session, clock)


def test_unobserved_then_observed_records_empty_unknown_and_retraction(evidence):
    first = record(evidence)
    negative = {**first, "revision": 2, "labels": [],
        "first_public_at": "2025-01-03T05:00:00+08:00",
        "vendor_published_at": "2025-01-03T05:01:00+08:00",
        "system_observed_at": "2025-01-03T05:02:00+08:00"}
    retracted = {**negative, "revision": 3, "action": "RETRACT",
        "first_public_at": "2025-01-03T06:00:00+08:00",
        "vendor_published_at": "2025-01-03T06:01:00+08:00",
        "system_observed_at": "2025-01-03T06:02:00+08:00"}
    rewrite(evidence, [first, negative, retracted])
    report = audit_theme_queries(request(evidence, decisions=("2025-01-02T18:30:00Z", UTC,
        "2025-01-02T21:03:00Z", "2025-01-02T22:03:00Z")))
    assert [r["labels"] for r in report["rows"]] == [None, ["半导体"], [], None]
    assert [r["knowledge"] for r in report["rows"]] == [
        "UNKNOWN", "LABELS_AVAILABLE_UNCERTIFIED", "EXPLICIT_EMPTY", "UNKNOWN"]
    assert reader(evidence).labels_at("SH600001", "2025-01-03", UTC) is None
    assert reader(evidence).labels_at("SH600000", "2025-01-04", "2025-01-04T04:00:00+08:00") is None


def test_late_observation_never_backfills_history_and_overlap_stays_unknown(evidence):
    first = record(evidence)
    rewrite(evidence, [{**first, "system_observed_at": datetime.now(timezone.utc).isoformat()}])
    assert reader(evidence).labels_at("SH600000", "2025-01-03", UTC) is None
    rewrite(evidence, [first, {**first, "event_id": "other-event"}])
    assert reader(evidence).labels_at("SH600000", "2025-01-03", UTC) is None


@pytest.mark.parametrize("change", [dict(first_public_at=None), dict(first_public_at="2025-01-03"),
    dict(system_observed_at="2025-01-03T03:00:00"), dict(system_observed_at="2099-01-03T03:00:00+08:00"),
    dict(vendor_published_at="2025-01-03T04:00:00+08:00"), dict(revision=2),
    dict(labels=["半导体", "半导体"]), dict(source="../source.txt")])
def test_v2_keeps_existing_provenance_rejections(evidence, change):
    rewrite(evidence, [{**record(evidence), **change}])
    with pytest.raises(ValueError):
        audit_theme_queries(request(evidence))


@pytest.mark.parametrize("instrument", ["600000", "sh.600000", "SH688001", "SZ300001", "BJ430001", None])
def test_only_canonical_mainboard_queries_can_enter(evidence, instrument):
    with pytest.raises(ValueError, match="THEME_AUDIT_MAINBOARD_INSTRUMENT"):
        reader(evidence).labels_at(instrument, "2025-01-03", UTC)


@pytest.mark.parametrize("change", [dict(schema_version="qtrade.personal-data-audit-request.v1"),
    dict(session_timezone="UTC"), dict(queries=[]), dict(queries={}), dict(extra="ignored?"),
    dict(theme_evidence_sha256="0" * 64), dict(theme_evidence_sha256=None), dict(theme_evidence_root="relative")])
def test_closed_request_version_timezone_and_evidence_pins(evidence, change):
    with pytest.raises(ValueError):
        audit_theme_queries({**request(evidence), **change})


def test_query_fields_are_closed_and_inputs_never_mutate(evidence):
    value = request(evidence)
    original = deepcopy(value)
    before = {p.name: p.read_bytes() for p in evidence.iterdir()}
    audit_theme_queries(value)
    assert value == original and before == {p.name: p.read_bytes() for p in evidence.iterdir()}
    value["queries"][0]["ignored"] = True
    with pytest.raises(ValueError, match="THEME_AUDIT_QUERY"):
        audit_theme_queries(value)


@pytest.mark.parametrize("target", ["source.txt", "theme-evidence.json"])
def test_reused_reader_rejects_file_change(evidence, target):
    strict = reader(evidence)
    path = evidence / target
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        strict.labels_at("SH600000", "2025-01-03", UTC)


def test_in_memory_reader_mutation_is_rejected(evidence):
    strict = reader(evidence)
    strict._reader.events["SH600000"]["synthetic-clock-boundary"][0]["labels"] = []
    with pytest.raises(ValueError, match="THEME_AUDIT_READER_CHANGED"):
        strict.labels_at("SH600000", "2025-01-03", UTC)


def test_source_change_during_query_cannot_return_a_result(evidence, monkeypatch):
    original = ThemeEvidence.labels_at

    def changed(self, *args):
        value = original(self, *args)
        (evidence / "source.txt").write_bytes(b"CHANGED_DURING_READ")
        return value

    monkeypatch.setattr(ThemeEvidence, "labels_at", changed)
    with pytest.raises(ValueError):
        reader(evidence).labels_at("SH600000", "2025-01-03", UTC)


def test_create_only_report_reproduces_and_pins_inputs(evidence, tmp_path):
    input_path, output = tmp_path / "request.json", tmp_path / "audit.json"
    put(input_path, request(evidence))
    report = create_theme_report(input_path, output)
    assert verify_theme_report(output, file_hash(output)) == report
    with pytest.raises(FileExistsError):
        create_theme_report(input_path, output)
    with pytest.raises(ValueError, match="OUTPUT_OVERLAPS_INPUT"):
        create_theme_report(input_path, evidence / "forbidden.json")
    assert not (evidence / "forbidden.json").exists()
    with pytest.raises(ValueError, match="REPORT_PIN"):
        verify_theme_report(output, "0" * 64)
    input_path.write_bytes(input_path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="REQUEST_FILE_PIN"):
        verify_theme_report(output, file_hash(output))


def test_resealed_forged_report_is_rejected_by_full_reproduction(evidence, tmp_path):
    input_path, output = tmp_path / "request.json", tmp_path / "audit.json"
    put(input_path, request(evidence))
    report = create_theme_report(input_path, output)
    report["rows"][0]["labels"] = ["黄金"]
    report["audit_id"] = digest({k: v for k, v in report.items() if k != "audit_id"})
    put(output, report)
    with pytest.raises(ValueError, match="REPORT_REPRODUCTION"):
        verify_theme_report(output, file_hash(output))


def test_dedicated_cli_uses_strict_date_contract_and_verifies_output_pin(evidence, tmp_path):
    input_path, output = tmp_path / "request.json", tmp_path / "audit.json"
    put(input_path, request(evidence, session="2025-01-02", decisions=(UTC,)))
    failed = cli("create", "--request", input_path, "--output", output)
    assert failed.returncode != 0 and "THEME_AUDIT_DECISION_SESSION" in failed.stderr
    assert not output.exists()
    put(input_path, request(evidence))
    created = cli("create", "--request", input_path, "--output", output)
    assert created.returncode == 0, created.stderr
    receipt = json.loads(created.stdout)
    assert receipt["query_count"] == 2 and receipt["report_sha256"] == file_hash(output)
    checked = cli("verify", "--report", output, "--sha256", receipt["report_sha256"])
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout)["audit_id"] == receipt["audit_id"]
    repeated = cli("create", "--request", input_path, "--output", output)
    assert repeated.returncode != 0 and "FileExistsError" in repeated.stderr


def test_live_enabled_environment_is_not_accepted(evidence, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="THEME_AUDIT_LIVE_DISABLED"):
        audit_theme_queries(request(evidence))
