"""Verify P3 close snapshots against their original RAW and HFQ captures."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path

import pandas as pd

from build_h10_panel import RAW_PROBE_COLUMNS
from qtrade.research import dynamic_pool as pool
from qtrade.research.personal_source_observations import safe_path
from validate_forward_pair import decode_json, instant, local_time, require, seal


COMPARABLE = ("candidate", "list_state", "tradestatus", "is_st", "raw_valid", "adjustment_valid", "factor",
              "open", "high", "low", "close", "preclose", "volume", "amount", "limit_up", "limit_down",
              "buy_eligible", "sell_eligible", "hfq_open", "hfq_high", "hfq_low", "hfq_close", "source_observed_at")
FIELDS = tuple(dict.fromkeys([*RAW_PROBE_COLUMNS, *COMPARABLE]))
MANIFEST_SCHEMA = "qtrade.personal-p3-forward-raw-inputs.v1"


class PinnedInputs:
    """Capture byte pins on first read and verify them again before publication."""

    def __init__(self):
        self.files = {}

    def file(self, path, expected=None, size=None):
        path = safe_path(Path(path))
        require(path.is_file() and (size is None or path.stat().st_size == size), f"LABEL_INPUT_FILE:{path.name}")
        with path.open("rb") as stream:
            pin = file_digest(stream, "sha256").hexdigest()
        self.remember(path, pin, expected)
        return path, pin

    def document(self, path, expected=None):
        path = safe_path(Path(path))
        require(path.is_file(), f"LABEL_INPUT_FILE:{path.name}")
        data = path.read_bytes()
        pin = sha256(data).hexdigest()
        self.remember(path, pin, expected)
        return decode_json(data), pin

    def remember(self, path, pin, expected):
        name = str(path)
        require((expected is None or pin == seal(expected)) and self.files.get(name, pin) == pin,
                f"LABEL_INPUT_PIN:{path.name}")
        self.files[name] = pin

    def verify(self):
        for path, pin in self.files.items():
            self.file(path, pin)


@dataclass(frozen=True)
class Observation:
    row: dict | None
    observed_at: str | None
    reason: str | None = None
    capture_path: str | None = None
    raw: bool = False
    hfq: bool = False


class Market:
    def __init__(self, manifest_ref, collection_root, calendar, now, inputs):
        self.inputs = inputs
        self.path = safe_path(Path(manifest_ref["path"]))
        self.manifest, self.pin = inputs.document(self.path, manifest_ref["sha256"])
        self.collection = safe_path(Path(collection_root))
        listing = self.manifest["sessions"]
        require(self.manifest["schema_version"] == MANIFEST_SCHEMA
                and self.manifest["live_trading_enabled"] is False and type(listing) is list and bool(listing)
                and listing[0] in calendar, "LABEL_MARKET_MANIFEST_SCHEMA")
        offset = calendar.index(listing[0])
        require(listing == calendar[offset:offset + len(listing)], "LABEL_MARKET_CALENDAR_PREFIX")
        self.through = listing[-1]
        self.observed_at = self.manifest["observed_at"]
        self.clock = instant(self.observed_at)
        require(local_time(self.through, 15) <= self.clock <= now, "LABEL_MARKET_ACTUAL_CLOSE_CLOCK")
        self.frames = {}
        self.rows = {}
        self.session_proofs = {}

    def session_proof(self, day):
        """Prove a real market date even when the day's frozen cohort is empty."""
        if day not in self.session_proofs:
            self.session_proofs[day] = self._session_proof(day)
        return self.session_proofs[day]

    def _session_proof(self, day):
        if day is None or day not in self.manifest["sessions"]:
            return {"state": "NOMINAL_SESSION_NOT_OBSERVED", "session": day}
        vendor = "sh.510300"
        path = self.collection / day / (vendor + ".json")
        if not path.is_file():
            return {"state": "NOMINAL_MARKET_OPEN_CAPTURE_UNAVAILABLE", "session": day}
        record, pin = self.inputs.document(path)
        require(record["instrument"] == vendor and record["session"] == day, "LABEL_NOMINAL_MARKET_CAPTURE_IDENTITY")
        raw = record.get("observations", {}).get("raw")
        if raw is None:
            return {"state": "NOMINAL_MARKET_RAW_UNAVAILABLE", "session": day, "source_sha256": pin}
        clock, present, reason = self._capture(path, vendor, day, "raw", "3", raw)
        if not present or reason or not instant(clock) <= instant(record["observed_at"]) <= self.clock:
            return {"state": reason or "NOMINAL_MARKET_RAW_UNAVAILABLE", "session": day, "source_sha256": pin}
        row = raw["rows"][0]
        if row["tradestatus"] != "1" or not pool.valid_bar(row):
            return {"state": "NOMINAL_MARKET_OPEN_INVALID", "session": day, "source_sha256": pin}
        return {"state": "OBSERVED", "session": day, "observed_at": record["observed_at"],
                "source_path": str(path), "source_sha256": pin}

    def sheet(self, code):
        if code not in self.frames:
            name = self.manifest["daily_files"].get(code)
            if name is None:
                return None
            require(name == f"daily/{code}.parquet", "LABEL_NATIVE_SHEET_NAME")
            reference = self.manifest["files"][name]
            path, pin = self.inputs.file(self.path.parent / name, reference["sha256"], reference["bytes"])
            values = pd.read_parquet(path, columns=list(FIELDS))
            require(values["date"].tolist() == self.manifest["sessions"]
                    and set(values["instrument"]) == {vendor_code(code)}, "LABEL_NATIVE_SHEET_GRID")
            self.frames[code] = (values.set_index("date"), pin)
        return self.frames[code]

    def quote(self, code, day):
        key = (code, day)
        if key not in self.rows:
            self.rows[key] = self._quote(code, day)
        return self.rows[key]

    def _quote(self, code, day):
        if day not in self.manifest["sessions"]:
            return Observation(None, None, "SESSION_OUTSIDE_PINNED_MARKET")
        frame = self.sheet(code)
        if frame is None:
            return Observation(None, None, "SECURITY_MISSING_FROM_PINNED_MARKET")
        vendor = vendor_code(code)
        path = self.collection / day / (vendor + ".json")
        if not path.is_file():
            return Observation(None, None, "RAW_HFQ_CAPTURE_FILE_UNAVAILABLE")
        record, _ = self.inputs.document(path)
        require(record["session"] == day and record["instrument"] == vendor
                and record["state"] in {"OBSERVED", "UNKNOWN"}, "LABEL_NATIVE_CAPTURE_IDENTITY")
        captured = record.get("observations", {})
        clocks, row_present = {}, {}
        native_payloads = dict(captured)
        for kind, flag in (("raw", "3"), ("hfq", "1")):
            payload = captured.get(kind)
            if payload is None:
                continue
            clock, present, reason = self._capture(path, vendor, day, kind, flag, payload)
            if reason:
                raw_row = captured.get("raw", {}).get("rows", [])
                if kind == "hfq" and "raw" in clocks and raw_row and raw_row[0]["tradestatus"] == "0":
                    native_payloads.pop("hfq", None)
                    continue
                return Observation(None, clock, reason, str(path))
            clocks[kind] = clock
            row_present[kind] = present
        if "raw" not in clocks:
            return Observation(None, None, "RAW_CAPTURE_ROW_UNAVAILABLE", str(path))
        seen = max(clocks.values(), key=instant)
        record_clock = instant(record["observed_at"])
        if not instant(seen) <= record_clock <= self.clock:
            return Observation(None, record["observed_at"], "CAPTURE_AFTER_PINNED_MARKET", str(path))

        # Reapply the actual daily collector's native price, status and limit projection.
        contract = {"start": day, "end": day, "sessions": [day], "feature_lookback_sessions": 0,
                    "segments": [{"name": "train", "start": day, "end": day}]}
        native = pool.build_daily(contract, self.manifest["master"][code], native_payloads.get("raw"), native_payloads.get("hfq"))[0]
        stored = {key: scalar(val) for key, val in frame[0].loc[day].items()}
        if any(stored[key] != native[key] for key in COMPARABLE):
            return Observation(None, record["observed_at"], "CAPTURE_CONFLICTS_WITH_PINNED_MARKET", str(path))
        stored["source_observed_at"] = record["observed_at"]
        if not row_present["raw"] and stored["list_state"] != "DELISTED":
            return Observation(None, record["observed_at"], "RAW_CAPTURE_ROW_UNAVAILABLE", str(path))
        return Observation(stored, record["observed_at"], None, str(path), raw=True, hfq=row_present.get("hfq", False))

    def _capture(self, record_path, vendor, day, kind, flag, payload):
        require(payload["schema_version"] == "qtrade.dynamic-pool-source.v1"
                and payload["source"] == "BaoStock query_history_k_data_plus", "LABEL_BAOSTOCK_CAPTURE_SCHEMA")
        rows = pool._source_rows(payload, code=vendor, start=day, end=day, adjustflag=flag)
        capture_id = payload["attempt_id"]
        require(type(capture_id) is str and len(capture_id) == 32
                and all(c in "0123456789abcdef" for c in capture_id), "LABEL_CAPTURE_ATTEMPT_ID")
        receipt_path = record_path.parent / "captures" / vendor / kind / "attempts" / (capture_id + ".receipt.json")
        if not receipt_path.is_file():
            return payload["observed_at"], False, "CAPTURE_SUCCESS_RECEIPT_UNAVAILABLE"
        witness, _ = self.inputs.document(receipt_path)
        require(witness["attempt_id"] == capture_id and witness["request"] == payload["request"]
                and witness["state"] == "SUCCEEDED" and witness["rows"] == len(rows)
                and witness["source_content_sha256"] == pool.digest(payload), "LABEL_CAPTURE_SUCCESS_BINDING")
        if not (local_time(day, 9, 30) <= instant(payload["query_started_at"]) <= instant(payload["observed_at"])
                <= instant(payload["system_available_at"]) <= instant(witness["finished_at"]) <= self.clock):
            return witness["finished_at"], False, "CAPTURE_CLOCK_OUTSIDE_POST_OPEN_OBSERVED_WINDOW"
        return witness["finished_at"], day in rows, None


def vendor_code(code):
    return code[:2].lower() + "." + code[2:]


def scalar(value):
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value
