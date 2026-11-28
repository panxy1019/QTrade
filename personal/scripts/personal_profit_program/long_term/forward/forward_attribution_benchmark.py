"""Obtain same-clock SH510300 HFQ openings from pinned original captures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from label_endpoint_market import Market, PinnedInputs
from validate_forward_pair import SESSIONS, instant, read_json, require, seal

from qtrade.research import dynamic_pool as pool
from qtrade.research.personal_source_observations import publish_once, safe_path


SCHEMA = "qtrade.personal-forward-etf-source.v1"
INSTRUMENT = "SH510300"
VENDOR = "sh.510300"


def attempt_path(path, day, kind, attempt):
    require(type(attempt) is str and len(attempt) == 32 and all(char in "0123456789abcdef" for char in attempt),
            f"FORWARD_ATTRIBUTION_ETF_ATTEMPT_ID:{day}:{kind}")
    return path.parent / "captures" / VENDOR / kind / "attempts" / (attempt + ".receipt.json")


def captured_bar(market, path, record, day, kind, expected_receipt):
    payload = record.get("observations", {}).get(kind)
    if payload is None:
        require(expected_receipt is None, f"FORWARD_ATTRIBUTION_ETF_RECEIPT_WITHOUT_CAPTURE:{day}:{kind}")
        return None, None, f"ETF_{kind.upper()}_OBSERVATION_UNAVAILABLE"
    if expected_receipt is None:
        return None, None, f"ETF_{kind.upper()}_SUCCESS_RECEIPT_NOT_RETAINED"
    witness = attempt_path(path, day, kind, payload["attempt_id"])
    market.inputs.document(witness, expected_receipt)
    flag = "3" if kind == "raw" else "1"
    clock, present, reason = market._capture(path, VENDOR, day, kind, flag, payload)
    if reason or not present:
        return None, clock, reason or f"ETF_{kind.upper()}_NO_PRICE_ROW"
    row = pool._source_rows(payload, code=VENDOR, start=day, end=day, adjustflag=flag)[day]
    if row["adjustflag"] != flag:
        return None, clock, "ETF_HFQ_ADJUSTMENT_UNVERIFIED"
    if row["tradestatus"] != "1" or not pool.valid_bar(row):
        return None, clock, f"ETF_{kind.upper()}_NO_VALID_TRADED_OPEN"
    return row, clock, None


def benchmark_openings(path, checksum, registration, calendar, days, request, joint, now):
    """Bind declared coverage and successful observations to the original economic close."""
    inputs = PinnedInputs()
    source, source_pin = inputs.document(Path(path), checksum)
    protocol = registration["protocol"]
    market_pin = seal(joint["market_snapshot_sha256"])
    require(source["schema_version"] == SCHEMA and source["evidence_kind"] == protocol["evidence_kind"]
            and source["protocol_sha256"] == registration["protocol_sha256"] and source["instrument"] == INSTRUMENT
            and source["market_snapshot_sha256"] == market_pin and set(source["sessions"]) == set(days),
            "FORWARD_ATTRIBUTION_ETF_SOURCE_OR_WINDOW_BINDING")
    native = request["native_request"]
    reference = native["source_manifest"]
    manifest = Path(native["source_root"]) / reference["path"]
    market = Market({"path": str(manifest), "sha256": market_pin}, source["collection_root"], calendar, now, inputs)
    require(market.through == days[-1] and market.manifest["sessions"][1:] == days
            and market.clock <= instant(joint["market_observed_at"]), "FORWARD_ATTRIBUTION_ETF_MARKET_CLOCK")
    openings, receipt = {}, {}
    for day in days:
        stated = source["sessions"][day]
        if stated is None:
            receipt[day] = {"state": "UNAVAILABLE", "reason": "ETF_DAILY_CAPTURE_NOT_RETAINED"}
            continue
        require(set(stated) == {"capture_sha256", "raw_success_sha256", "hfq_success_sha256"},
                "FORWARD_ATTRIBUTION_ETF_DAILY_REFERENCE")
        capture = market.collection / day / (VENDOR + ".json")
        record, pin = inputs.document(capture, seal(stated["capture_sha256"]))
        require(record["instrument"] == VENDOR and record["session"] == day and record["state"] in {"OBSERVED", "UNKNOWN"},
                "FORWARD_ATTRIBUTION_ETF_DAILY_IDENTITY")
        pair = {kind: captured_bar(market, capture, record, day, kind, stated[kind + "_success_sha256"])
                for kind in ("raw", "hfq")}
        capture_clock = instant(record["observed_at"])
        reasons = [values[2] for values in pair.values() if values[2]]
        if capture_clock > market.clock or any(instant(values[1]) > capture_clock for values in pair.values() if values[1]):
            reasons.append("ETF_CAPTURE_OUTSIDE_COMMITTED_OBSERVATION_CLOCK")
        entry = {"capture_sha256": pin, "raw_success_sha256": stated["raw_success_sha256"],
                 "hfq_success_sha256": stated["hfq_success_sha256"], "observed_at": record["observed_at"]}
        if reasons:
            receipt[day] = {**entry, "state": "UNAVAILABLE", "reason": "+".join(reasons)}
            continue
        openings[day] = pair["hfq"][0]["open"]
        receipt[day] = {**entry, "state": "OBSERVED", "hfq_open": openings[day]}
    inputs.verify()
    proof = {"schema_version": "qtrade.personal-forward-etf-observations.v1", "instrument": INSTRUMENT,
             "evidence_kind": protocol["evidence_kind"], "benchmark_source_sha256": source_pin,
             "mode": "BAOSTOCK_HFQ_OPEN_SAME_NATIVE_SESSIONS", "market_snapshot_sha256": market_pin,
             "market_observed_at": market.observed_at, "sessions": receipt}
    return openings, proof, inputs


def prepare_benchmark_source(pair_root, window_request, collection_root, output):
    """Archive the actual available ETF files for a previously committed window."""
    from prove_terminal_disposition import committed_request
    from run_forward_pair import _control

    collection = safe_path(collection_root)
    target = Path(output).absolute()
    with _control(pair_root, read_only=True) as (root, connection):
        from qtrade.research import personal_p3_paper as paper

        registration = paper._document(connection, "pair", "registration")
        candidate, _ = read_json(window_request)
        days = candidate["native_request"]["execution_sessions"]
        require(len(days) == SESSIONS and days == sorted(set(days)), "ETF_PREPARE_FIXED_60_REQUIRED")
        final = paper._document(connection, "joint-settlement", days[-1])
        require(registration is not None and final is not None and final["state"] == "SETTLED"
                and final["completed_sessions"] == days
                and registration["protocol"]["start_session"] == days[0], "ETF_PREPARE_JOINT_WINDOW_REQUIRED")
        accepted = committed_request(window_request, days, final)
    source = Path(accepted["native_request"]["source_root"]).resolve()
    require(target == target.resolve() and not target.exists()
            and all(not target.is_relative_to(path) for path in (root, source, collection))
            and not any((parent / "account.sqlite3").is_file() for parent in target.parents),
            "ETF_PREPARE_ISOLATED_OUTPUT_REQUIRED")
    pins = PinnedInputs()
    retained = {}
    for day in days:
        capture = collection / day / (VENDOR + ".json")
        if not capture.is_file():
            retained[day] = None
            continue
        record, capture_pin = pins.document(capture)
        require(record["instrument"] == VENDOR and record["session"] == day
                and record["state"] in {"OBSERVED", "UNKNOWN"}, "ETF_PREPARE_CAPTURE_SCOPE")
        retained[day] = {"capture_sha256": capture_pin}
        for kind in ("raw", "hfq"):
            observation = record.get("observations", {}).get(kind)
            witness = None if observation is None else attempt_path(capture, day, kind, observation["attempt_id"])
            retained[day][kind + "_success_sha256"] = pins.file(witness)[1] if witness is not None and witness.is_file() else None
    pins.verify()
    result = {"schema_version": SCHEMA, "instrument": INSTRUMENT,
              "evidence_kind": registration["protocol"]["evidence_kind"],
              "protocol_sha256": registration["protocol_sha256"],
              "market_snapshot_sha256": final["market_snapshot_sha256"],
              "collection_root": str(collection), "sessions": retained}
    require(publish_once(target, result) == result, "ETF_PREPARE_CONCURRENT_OUTPUT_CHANGED")
    return {"state": "PINNED", "evidence_kind": result["evidence_kind"], "benchmark_source_sha256": read_json(target)[1],
            "sessions": len(retained), "captures_retained": sum(value is not None for value in retained.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "window-request", "collection-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    report = prepare_benchmark_source(args.root, args.window_request, args.collection_root, args.output)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
