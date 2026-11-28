"""One isolated anonymous BaoStock session with bounded, redacted wire evidence.

This never changes a service, retry budget, dataset or credentials. A successful
diagnostic is not permission to recover an owner or publish a dataset.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import io
import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MARKER = b"<![CDATA[]]>\n"
MAX_RESPONSE_BYTES = 1024 * 1024


def response_summary(response: bytes) -> dict[str, Any]:
    """Expose framing and numeric error code only, never a response body."""
    summary: dict[str, Any] = {
        "received_bytes": len(response),
        "received_sha256": hashlib.sha256(response).hexdigest(),
        "ends_with_sdk_marker": response.endswith(MARKER),
        "ends_with_newline": response.endswith(b"\n"),
    }
    header = response[:21].split(b"\x01")
    if len(header) == 3 and re.fullmatch(rb"[0-9.]{7}", header[0]) and (
        re.fullmatch(rb"[0-9A-F]{2}", header[1])
        and re.fullmatch(rb"[0-9]{10}", header[2])
    ):
        summary.update(protocol_version=header[0].decode("ascii"),
                       message_type=header[1].decode("ascii"),
                       declared_body_bytes=int(header[2]))
        code = response[21:].split(b"\x01", 1)[0]
        if header[1] not in (b"96", b"99", b"9B", b"9D") and re.fullmatch(
            rb"[0-9]{1,12}", code
        ):
            summary["server_error_code"] = code.decode("ascii")
    return summary


def write_new_json(path: Path, record: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def worker(sdk_path: Path | None, timeout: float, code: str) -> dict[str, Any]:
    if sdk_path is not None:
        sys.path.insert(0, str(sdk_path.resolve(strict=True)))
    started = time.monotonic()
    record: dict[str, Any] = {
        "started_at": datetime.now(UTC).isoformat(),
        "mode": "ONE_ANONYMOUS_SESSION_NO_RETRIES",
        "socket_timeout_seconds": timeout,
        "sdk_files": {}, "connections": [], "operations": [],
        "credentials_supplied": False, "dataset_or_service_changed": False,
    }
    original_socket = socket.socket
    socket.setdefaulttimeout(timeout)
    active: list[Any] = []

    class TracedSocket(original_socket):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.evidence: dict[str, Any] = {
                "send_calls": 0, "sent_bytes": 0, "receive_calls": 0,
                "eof_seen": False, "receive_error_type": None,
            }
            self.response = bytearray()
            record["connections"].append(self.evidence)
            active.append(self)

        def connect(self, address: Any) -> None:
            # Never turn this diagnostic into a configurable endpoint scanner.
            if address != ("public-api.baostock.com", 10030):
                raise ValueError("DIAGNOSTIC_PUBLIC_ENDPOINT_REQUIRED")
            tick = time.monotonic()
            try:
                super().connect(address)
                self.evidence["connected"] = True
            finally:
                self.evidence["connect_elapsed_seconds"] = time.monotonic() - tick

        def send(self, data: bytes, *args: Any, **kwargs: Any) -> int:
            # Bytes sent contain the public anonymous login defaults. Record only
            # lengths, so this tracing code cannot accidentally persist a key.
            sent = super().send(data, *args, **kwargs)
            self.evidence["send_calls"] += 1
            self.evidence["sent_bytes"] += sent
            self.evidence["partial_send_seen"] = sent != len(data)
            return sent

        def recv(self, *args: Any, **kwargs: Any) -> bytes:
            self.evidence["receive_calls"] += 1
            try:
                received = super().recv(*args, **kwargs)
            except OSError as error:
                self.evidence["receive_error_type"] = type(error).__name__
                raise
            if not received:
                self.evidence["eof_seen"] = True
                # The SDK loops forever on EOF. Stop only this diagnostic's
                # socket; retain the EOF observation rather than burning CPU.
                raise ConnectionError("DIAGNOSTIC_EOF")
            if len(self.response) + len(received) > MAX_RESPONSE_BYTES:
                raise ValueError("DIAGNOSTIC_RESPONSE_BOUND")
            self.response.extend(received)
            return received

    socket.socket = TracedSocket
    diagnostics = io.StringIO()
    try:
        with contextlib.redirect_stdout(diagnostics), contextlib.redirect_stderr(diagnostics):
            vendor = importlib.import_module("baostock")
            constants = importlib.import_module("baostock.common.contants")
            context = importlib.import_module("baostock.common.context")
            if hasattr(context, "apiKey"):
                raise ValueError("DIAGNOSTIC_FRESH_ANONYMOUS_CONTEXT_REQUIRED")
            for name in ("baostock", "baostock.login.loginout", "baostock.util.socketutil",
                         "baostock.common.contants", "baostock.data.resultset"):
                module_path = Path(importlib.import_module(name).__file__).resolve()
                record["sdk_files"][name] = {
                    "path": str(module_path),
                    "sha256": hashlib.sha256(module_path.read_bytes()).hexdigest(),
                }
            record["client_version"] = constants.BAOSTOCK_CLIENT_VERSION
            record["endpoint"] = [constants.BAOSTOCK_SERVER_IP, constants.BAOSTOCK_SERVER_PORT]
            login = vendor.login()
            record["operations"].append({"operation": "ANONYMOUS_LOGIN",
                                         "error_code": login.error_code})
            record["state"] = "LOGIN_FAILED"
            if login.error_code == "0":
                result = vendor.query_stock_basic(code=code)
                rows = []
                while result.error_code == "0" and result.next():
                    rows.append(dict(zip(result.fields, result.get_row_data(), strict=True)))
                    if len(rows) > 1:
                        raise ValueError("DIAGNOSTIC_EXACT_CODE_QUERY_ROW_BOUND")
                complete = (
                    result.error_code == "0" and len(rows) == 1
                    and rows[0].get("code") == code
                    and len(result.data) < int(result.per_page_count)
                )
                record["operations"].append({"operation": "query_stock_basic", "code": code,
                                             "error_code": result.error_code,
                                             "rows": len(rows), "complete": complete})
                record["state"] = "EXACT_METADATA_SUCCEEDED" if complete else "QUERY_FAILED"
                logout = vendor.logout()
                record["operations"].append({"operation": "LOGOUT",
                                             "error_code": getattr(logout, "error_code", None)})
    except Exception as error:
        record.update(state="DIAGNOSTIC_ERROR", error_type=type(error).__name__)
    finally:
        socket.socket = original_socket
        for traced in active:
            traced.evidence.update(response_summary(bytes(traced.response)))
            traced.close()
        # SDK output is not persisted: only its hash/length can contain variable
        # vendor text. Login status and transport cause are explicit above.
        captured = diagnostics.getvalue().encode("utf-8")
        record.update(sdk_output_bytes=len(captured),
                      sdk_output_sha256=hashlib.sha256(captured).hexdigest(),
                      elapsed_seconds=time.monotonic() - started,
                      observed_at=datetime.now(UTC).isoformat())
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sdk-path", type=Path)
    parser.add_argument("--socket-timeout", type=float, default=10)
    parser.add_argument("--deadline", type=float, default=40)
    parser.add_argument("--query-code", default="sh.600981")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (1 <= args.socket_timeout <= 15 and 5 <= args.deadline <= 50):
        parser.error("socket timeout must be 1..15s and deadline 5..50s")
    if not re.fullmatch(r"(?:sh|sz)\.[0-9]{6}", args.query_code):
        parser.error("an exact public security code is required")
    if os.environ.get("LIVE_TRADING_ENABLED", "false").lower() != "false":
        parser.error("LIVE_TRADING_ENABLED must remain false")
    if args.worker:
        write_new_json(args.output / "worker.json", worker(
            args.sdk_path, args.socket_timeout, args.query_code))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, str(Path(__file__).resolve()), "--worker",
               "--output", str(args.output.resolve()), "--socket-timeout",
               str(args.socket_timeout), "--deadline", str(args.deadline),
               "--query-code", args.query_code]
    if args.sdk_path is not None:
        command.extend(["--sdk-path", str(args.sdk_path.resolve())])
    outer = {"schema_version": "qtrade.baostock-transport-diagnostic.v1",
             "started_at": datetime.now(UTC).isoformat(),
             "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "one_session_only": True, "owner_handover_authorized": False}
    try:
        child = subprocess.run(command, capture_output=True, timeout=args.deadline, check=False)
        outer.update(returncode=child.returncode, hard_deadline_expired=False)
        for name, value in (("stdout", child.stdout), ("stderr", child.stderr)):
            outer[name + "_bytes"] = len(value)
            outer[name + "_sha256"] = hashlib.sha256(value).hexdigest()
    except subprocess.TimeoutExpired:
        outer.update(returncode=None, hard_deadline_expired=True)
    if (args.output / "worker.json").exists():
        outer["result"] = json.loads((args.output / "worker.json").read_text(encoding="utf-8"))
    outer["observed_at"] = datetime.now(UTC).isoformat()
    write_new_json(args.output / "diagnostic.json", outer)
    print(json.dumps(outer, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
