"""Synthetic alternate-vendor transport acceptance; genuine probes are separate."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, timedelta

import pytest
import test_forward_constraints as legacy

from qtrade.research import forward_constraints as constraint
from qtrade.research.data_versions import file_hash

inputs = legacy.inputs
CLOCK, DAY = legacy.CLOCK, legacy.DAY
_capture, _overlay = legacy._capture, legacy._overlay


def _tencent(inputs, tmp_path, monkeypatch, *, change=None, failures=(), http_attempts=1,
             calls=None):
    legacy, _ = _capture(inputs, tmp_path, monkeypatch)
    fields = [""] * 50
    for index, value in {
        0: "1", 1: "测试", 2: "600000", 3: "10.10", 4: "10.00", 5: "10.00",
        30: "20261030150000", 47: "11.00", 48: "9.00",
    }.items():
        fields[index] = value
    if change:
        change(fields)
    body = ('v_sh600000="' + "~".join(fields) + '";\n').encode("gbk")
    requests = constraint._requests("SH600000", DAY, date(2026, 10, 29), quote_source="tencent")
    call_list = [] if calls is None else calls

    def fetch(method, url):
        kind = next(key for key, request in requests.items() if request == (method, url))
        ordinal = call_list.count(kind)
        call_list.append(kind)
        raw = body if kind == "quote" else (legacy / ("SH600000-" + kind + ".body")).read_bytes()
        status, error = 200, None
        if kind == "rights" and ordinal < len(failures):
            status, error, raw = failures[ordinal]
        return raw, {
            "method": method, "url": url, "requested_at": CLOCK.isoformat(),
            "observed_at": CLOCK.isoformat(), "http_status": status, "error_type": error,
            "account_credentials_used": False,
        }

    monkeypatch.setattr(constraint, "_fetch", fetch)
    root = tmp_path / "tencent"
    manifest = constraint.collect_constraints(
        instruments=["SH600000"], session=DAY, calendar=inputs[0], output_root=root,
        quote_source="tencent", http_attempts=http_attempts,
    )
    return legacy, root, manifest, body


def test_real_byte_format_stays_vendor_specific_and_old_admission_rejects_new_source(
    inputs, tmp_path, monkeypatch,
):
    legacy, root, manifest, body = _tencent(inputs, tmp_path, monkeypatch)
    assert manifest["schema_version"] == constraint.TENCENT_SCHEMA
    assert manifest["quote_source"] == "tencent"
    assert (root / "SH600000-quote.body").read_bytes() == body
    before = {path: path.read_bytes() for path in root.iterdir()}
    with pytest.raises(ValueError, match="PILOT_SESSION_OR_SCOPE_MISMATCH"):
        _overlay(inputs, root)  # Existing accounts retain their default source.
    current, evidence = _overlay(inputs, root, quote_source="tencent")
    original, _ = _overlay(inputs, legacy)
    previous = original.securities["SH600000"]
    assert current.securities["SH600000"].block_reason() is None
    assert replace(current.securities["SH600000"], evidence_id=previous.evidence_id) == previous
    assert evidence["quote_source"] == "tencent" and evidence["account_started"] is False
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize(("field", "value", "error"), [
    (2, "600004", "TENCENT_FIELDS_IDENTITY_OR_TIME"),
    (30, "20261029150000", "QUOTE_EXECUTION_SESSION_MISMATCH"),
    (47, "", "TENCENT_EXPLICIT_CENT_PRICES_REQUIRED"),
    (48, "0.00", "TENCENT_EXPLICIT_CENT_PRICES_REQUIRED"),
    (3, "10.20", "RAW_PRICE_OR_STATE_SOURCE_CONFLICT"),
])
def test_alternate_vendor_never_fills_or_ignores_missing_stale_or_conflicting_facts(
    inputs, tmp_path, monkeypatch, field, value, error,
):
    _, root, _, _ = _tencent(inputs, tmp_path, monkeypatch,
                             change=lambda fields: fields.__setitem__(field, value))
    with pytest.raises(ValueError, match=error):
        _overlay(inputs, root, quote_source="tencent")


def test_vendor_wrapper_is_not_executed_and_no_arbitrary_source_is_allowed():
    with pytest.raises(ValueError, match="TENCENT_SINGLE_EXACT_SYMBOL_WRAPPER"):
        constraint._quote_value(b'v_sh600000="invalid";other_call();', "SH600000", "tencent")
    with pytest.raises(ValueError, match="EXPLICIT_QUOTE_SOURCE_REQUIRED"):
        constraint._requests("SH600000", DAY, date(2026, 10, 29), quote_source="anything")


@pytest.mark.parametrize(("status", "error", "body"), [
    (None, "URLError", b""), (None, "RemoteDisconnected", b""),
    (502, "HTTPError", b"bad gateway"), (503, "HTTPError", b"unavailable"),
    (504, "HTTPError", b"gateway timeout"),
])
def test_explicit_two_transports_retain_failure_then_select_actual_success(
    inputs, tmp_path, monkeypatch, status, error, body,
):
    calls = []
    old, root, manifest, _ = _tencent(inputs, tmp_path, monkeypatch,
        failures=[(status, error, body)], http_attempts=2, calls=calls)
    assert calls == ["quote", "dividend", "share_changes", "rights", "rights"]
    assert manifest["http_attempts"] == 2 and len(manifest["transport_attempts"]) == 4
    refs = manifest["transport_attempts"]["SH600000-rights"]
    assert len(refs) == 2
    first, last = [json.loads((root / ref["path"]).read_bytes()) for ref in refs]
    assert first["error_type"] == error and first["http_status"] == status
    assert (root / first["body"]["path"]).read_bytes() == body
    assert last["http_status"] == 200 and last["error_type"] is None
    assert (root / "SH600000-rights.body").read_bytes() == (
        old / "SH600000-rights.body").read_bytes()
    value, _ = _overlay(inputs, root, quote_source="tencent")
    assert value.securities["SH600000"].block_reason() is None


@pytest.mark.parametrize(("status", "error", "body"), [
    (403, "HTTPError", b"forbidden"), (401, "HTTPError", b"unauthorized"),
    (429, "HTTPError", b"rate limited"), (500, "HTTPError", b"server error"),
    (502, "HTTPError", b"captcha required"),
    (503, "HTTPError", "请输入验证码".encode("gb18030")),
    (200, None, b"<html>captcha required</html>"),
    (None, "SSLCertVerificationError", b""),
])
def test_forbidden_challenge_and_nontransient_errors_are_never_retried(
    inputs, tmp_path, monkeypatch, status, error, body,
):
    calls = []
    _, root, manifest, _ = _tencent(inputs, tmp_path, monkeypatch,
        failures=[(status, error, body)], http_attempts=2, calls=calls)
    assert calls == ["quote", "dividend", "share_changes", "rights"]
    assert len(manifest["transport_attempts"]["SH600000-rights"]) == 1
    assert (root / "SH600000-rights.body").read_bytes() == body
    with pytest.raises(ValueError):
        _overlay(inputs, root, quote_source="tencent")


def test_two_failed_transports_stop_and_default_tencent_still_has_one(
    inputs, tmp_path, monkeypatch,
):
    calls = []
    _, root, manifest, _ = _tencent(inputs, tmp_path, monkeypatch,
        failures=[(None, "URLError", b"")] * 3, http_attempts=2, calls=calls)
    assert calls.count("rights") == 2
    assert len(manifest["transport_attempts"]["SH600000-rights"]) == 2
    with pytest.raises(ValueError, match="SOURCE_RECEIPT_REQUEST_STATUS_OR_CLOCK_INVALID"):
        _overlay(inputs, root, quote_source="tencent")


def test_default_one_and_legacy_source_never_gain_transport_retry(inputs, tmp_path, monkeypatch):
    calls = []
    _, root, manifest, _ = _tencent(inputs, tmp_path, monkeypatch,
        failures=[(None, "URLError", b"")], calls=calls)
    assert calls.count("rights") == 1 and "transport_attempts" not in manifest
    assert "http_attempts" not in manifest and not list(root.glob("*.attempt-*"))
    with pytest.raises(ValueError, match="TENCENT_ONLY_ONE_OR_TWO_HTTP_ATTEMPTS"):
        constraint.collect_constraints(instruments=["SH600000"], session=DAY,
            calendar=inputs[0], output_root=tmp_path / "never-created", http_attempts=2)
    assert not (tmp_path / "never-created").exists()


@pytest.mark.parametrize("change", ["failed_body", "clock", "ineligible", "selected", "third"])
def test_overlay_reverifies_all_attempt_bytes_and_selection_lineage(
    inputs, tmp_path, monkeypatch, change,
):
    _, root, manifest, _ = _tencent(inputs, tmp_path, monkeypatch,
        failures=[(None, "URLError", b"")], http_attempts=2)
    refs = manifest["transport_attempts"]["SH600000-rights"]
    path = root / refs[0]["path"]
    receipt = json.loads(path.read_bytes())
    if change == "failed_body":
        (root / receipt["body"]["path"]).write_bytes(b"changed failure bytes")
    elif change == "third":
        refs.append(refs[-1])
    elif change == "selected":
        path = root / "SH600000-rights.json"
        receipt = json.loads(path.read_bytes())
        receipt["requested_at"] = (CLOCK + timedelta(seconds=1)).isoformat()
        path.write_text(json.dumps(receipt))
        ref = next(row for row in manifest["receipts"] if row["path"] == path.name)
        ref.update(sha256=file_hash(path), bytes=path.stat().st_size)
    else:
        if change == "clock":
            receipt["observed_at"] = (CLOCK + timedelta(hours=1)).isoformat()
        else:
            receipt["http_status"] = 403
        path.write_text(json.dumps(receipt))
        refs[0].update(sha256=file_hash(path), bytes=path.stat().st_size)
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="PINNED_RECEIPT|HTTP_ATTEMPT|HTTP_SELECTED"):
        _overlay(inputs, root, quote_source="tencent")
