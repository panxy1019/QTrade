import json
import subprocess
import sys

import pytest

from scripts.diagnose_baostock_transport import MARKER, response_summary, write_new_json


def test_summary_distinguishes_silent_server_from_newline_and_marker():
    empty = response_summary(b"")
    assert empty["received_bytes"] == 0
    assert empty["ends_with_sdk_marker"] is False
    frame = b"00.9.30\x0101\x0100000000330\x01success\x01login\x01anonymous\n"
    summary = response_summary(frame)
    assert summary["server_error_code"] == "0"
    assert summary["message_type"] == "01"
    assert summary["ends_with_newline"] is True
    assert summary["ends_with_sdk_marker"] is False
    assert response_summary(frame + MARKER)["ends_with_sdk_marker"] is True
    assert "anonymous" not in json.dumps(summary)


def test_summary_does_not_disclose_malformed_header_or_vendor_text():
    secret = b"untrusted-server-message-with-private-value"
    assert "private-value" not in json.dumps(response_summary(secret))
    compressed = b"00.9.30\x0196\x0100000000020\x01private-value"
    assert "server_error_code" not in response_summary(compressed)


def test_receipts_are_create_only(tmp_path):
    path = tmp_path / "diagnostic.json"
    write_new_json(path, {"first": True})
    with pytest.raises(FileExistsError):
        write_new_json(path, {"first": False})
    assert json.loads(path.read_text()) == {"first": True}


def test_outer_hard_deadline_preserves_failure_without_retry(tmp_path, monkeypatch):
    from scripts import diagnose_baostock_transport as diagnostic

    calls = []

    def timed_out(command, **kwargs):
        calls.append((command, kwargs))
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    output = tmp_path / "probe"
    monkeypatch.setattr(subprocess, "run", timed_out)
    monkeypatch.setattr(sys, "argv", ["diagnostic", "--output", str(output), "--deadline", "5"])
    diagnostic.main()
    assert len(calls) == 1
    record = json.loads((output / "diagnostic.json").read_text())
    assert record["hard_deadline_expired"] is True
    assert record["owner_handover_authorized"] is False
    assert not (output / "worker.json").exists()
    with pytest.raises(FileExistsError):
        diagnostic.main()
    assert len(calls) == 1
