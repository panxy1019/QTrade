"""Bind day-60 FIFO and rights disposition to four native histories and ledger bytes."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from export_forward_pair_ledgers import (
    RECEIVABLE_FIELDS, base_lane, canonical_bytes, control_records, currency, native_documents,
    pinned_json, pressure_lane, read_only_book,
)
from forward_pair_seal import read_seal, require_research
from terminal_fifo import evaluate_native_disposition
from validate_forward_pair import BASE_ROLES, PRESSURE_ROLES, ROLES, SESSIONS, instant, local_time, require, seal, validate_pair

from qtrade.research import personal_p3_paper as paper
from qtrade.research.personal.contract import digest
from qtrade.research.personal.data_audit import _relative
from qtrade.research.personal.observed_sources import ObservedPublicationEvidence
from qtrade.research.unified_research_data import _pinned


SCHEMA = "qtrade.personal-forward-terminal-disposition.v1"
RECEIPT_SCHEMA = "qtrade.personal-forward-terminal-disposition-receipt.v1"
WINDOW_PRESSURE = "qtrade.personal-forward-pressure.v1"
TAIL_PRESSURE = "qtrade.personal-forward-pressure-tail.v1"


def file_pin(data):
    return hashlib.sha256(data).hexdigest()


def committed_request(path, days, joint):
    request = json.loads(path.read_bytes().decode("utf-8-sig"))
    source = request["native_request"]
    require(request["schema_version"] == "qtrade.personal-p3-paper-settlement-request.v1"
            and source["kind"] == "DAILY_FORWARD_RAW" and source["execution_sessions"] == days
            and digest(request) == joint["settlement_request_sha256"]
            and seal(source["source_manifest"]["sha256"]) == joint["market_snapshot_sha256"]
            and instant(request["market_observed_at"]) == instant(joint["market_observed_at"]),
            "TERMINAL_COMMITTED_REQUEST_MISMATCH")
    reference = source["source_manifest"]
    _relative(reference["path"])
    archive = pinned_json(Path(source["source_root"]).resolve() / reference["path"], reference["sha256"])
    require(archive["schema_version"] == "qtrade.personal-p3-forward-raw-inputs.v1"
            and archive["sessions"][1:] == days
            and local_time(days[-1], 15) <= instant(archive["observed_at"]) <= instant(joint["market_observed_at"]),
            "TERMINAL_COMMITTED_MARKET_MANIFEST_MISMATCH")
    return request


def tail_controls(root, days, calendar_pin, registration, original_days, original_calendar, joint, seals, now):
    protocol, protocol_pin = registration["protocol"], registration["protocol_sha256"]
    with read_only_book(root / "control") as connection:
        entries = [registration["initial_calendar"]]
        for (key,) in connection.execute("SELECT key FROM documents WHERE kind='calendar-append' ORDER BY key"):
            entries.append(paper._document(connection, "calendar-append", key))
        calendars = [entry["sessions"] for entry in entries if entry["calendar_sha256"] == calendar_pin]
        require(len(calendars) == 1, "TERMINAL_TAIL_APPROVED_CALENDAR_REQUIRED")
        calendar = calendars[0]
        start = calendar.index(protocol["start_session"])
        require(calendar[:len(original_calendar)] == original_calendar and len(days) > SESSIONS
                and days[:SESSIONS] == original_days and days == calendar[start:start + len(days)],
                "TERMINAL_TAIL_MUST_EXTEND_FIXED_WINDOW")
        joint, seals = dict(joint), dict(seals)
        for index in range(SESSIONS, len(days)):
            day = days[index]
            close = paper._document(connection, "joint-settlement", day)
            reservation = paper._document(connection, "settlement-request", day)
            saved = read_seal(root / "seals", day, protocol_pin=protocol_pin)
            require(close is not None and reservation is not None and saved is not None and close["state"] == "SETTLED"
                    and close["evidence_kind"] == saved["evidence_kind"] == protocol["evidence_kind"]
                    and close["completed_sessions"] == reservation["execution_sessions"] == days[:index + 1]
                    and set(close["native_settlement_sha256"]) == set(BASE_ROLES)
                    and all(close[field] == reservation[field] for field in
                            ("settlement_request_sha256", "market_snapshot_sha256", "market_observed_at"))
                    and close["joint_seal_sha256"] == saved["joint_seal_sha256"]
                    and local_time(day, 15) <= instant(close["market_observed_at"]) <= instant(close["committed_at"]) <= now,
                    f"TERMINAL_TAIL_JOINT_CLOSE_REQUIRED:{day}")
            seals[day] = saved
            require(reservation["joint_seal_ids"] == {session: value["joint_seal_sha256"] for session, value in seals.items()},
                    f"TERMINAL_TAIL_SEAL_PREFIX_CHANGED:{day}")
            joint[day] = close
    return calendar, joint, seals


def pressure_views(path, pressure, days, protocol, base):
    views = {}
    for original, role in zip(BASE_ROLES, PRESSURE_ROLES, strict=True):
        line, economics = pressure_lane(path, pressure, role, original, protocol["account_ids"][role],
                                        base[original], days, protocol["matching_terms_sha256"])
        native = native_documents(path.parent / role, line["native_file_sha256"])
        views[role] = (native, economics)
    return views


def base_view(root, role, record):
    receipt = record["receipt"]
    path = root / role / receipt["native_output_relative"]
    return native_documents(path, receipt["native_file_pins"])


def check_native_prefix(original, later, days):
    old_summary, new_summary = original["summary"], later["summary"]
    old_guard, new_guard = (summary.get("regulatory_guard_id") for summary in (old_summary, new_summary))
    guards = None
    if old_guard != new_guard:
        require(seal(old_guard) and seal(new_guard) and old_summary["regulatory_checks_reconciled"] is True
                and new_summary["regulatory_checks_reconciled"] is True
                and old_summary["regulatory_research_spec_sha256"] == new_summary["regulatory_research_spec_sha256"],
                "TERMINAL_NATIVE_PREFIX_REGULATORY_SCOPE")
        guards = (dict.fromkeys(days, old_guard), new_guard)
    paper._check_prefix(original, later, days[-1], guards)


def read_closed_events(request, native, days, *, cancellation=False):
    if cancellation:
        key, name, pin_field, scope_field, dated = ("delisting_settlements", "delisting-settlements.json",
            "settlement_evidence_sha256", "settlement_scope", "conversion_session")
    else:
        key, name, pin_field, scope_field, dated = ("corporate_actions", "corporate-actions.json",
            "cash_action_evidence_sha256", "corporate_action_scope", "record_session")
    summary = native["summary"]
    reference = request["native_request"].get(key)
    if reference is None and pin_field not in summary:
        require(cancellation, "TERMINAL_COMMITTED_CORPORATE_ACTION_SOURCE_REQUIRED")
        return {}, None
    if cancellation and reference is None:
        return {}, None
    require(reference is not None and seal(reference["sha256"]) == summary[pin_field], "TERMINAL_NATIVE_ACTION_PIN_MISMATCH")
    archive_root = Path(reference["root"]).resolve()
    document = pinned_json(archive_root / name, reference["sha256"])
    require(type(document["events"]) is list and len({row["event_id"] for row in document["events"]}) == len(document["events"]),
            "TERMINAL_ACTION_EVENT_IDS")
    for name in document["files"]:
        _relative(name)
        _pinned(archive_root, name, document["files"])
    if "publication_evidence" in document:
        publication = document["publication_evidence"]
        _relative(publication["root"])
        ObservedPublicationEvidence(archive_root / publication["root"], publication["sha256"]).verify_unchanged()
    events = {row["event_id"]: row for row in document["events"] if days[0] <= row[dated] <= days[-1]}
    scope = summary.get(scope_field)
    if scope is not None:
        require(scope["scope_id"] == digest({field: value for field, value in scope.items() if field != "scope_id"})
                and scope["original_document_sha256"] == reference["sha256"] and scope["execution_sessions"] == days
                and scope["included_event_ids"] == sorted(events), "TERMINAL_NATIVE_ACTION_SCOPE_MISMATCH")
    return events, reference["sha256"]


def verify_economic_export(root, export_pin, protocol, protocol_pin, calendar, days, pressure, pressure_pin,
                           bases, pressures, joint, seals, now):
    export = pinned_json(root / "export.json", export_pin)
    require(export["state"] == "PROJECTED" and export["protocol_sha256"] == protocol_pin
            and export["evidence_kind"] == protocol["evidence_kind"] and export["execution_sessions"] == days
            and export["pressure_manifest_sha256"] == pressure_pin
            and export["calendar_proof_sha256"] == pressure["calendar_proof_sha256"], "TERMINAL_ECONOMIC_EXPORT_BINDING")
    ledgers, pins, terminal_artifacts = {}, {}, {}
    for role in ROLES:
        ledger_relative = f"{role}.json"
        pins[role] = export["files_sha256"][ledger_relative]
        ledger = pinned_json(root / ledger_relative, pins[role])
        require([row["session"] for row in ledger["rows"]] == days, "TERMINAL_ECONOMIC_LEDGER_WINDOW")
        is_stress = role in PRESSURE_ROLES
        source_role = role.removeprefix("stress_")
        base = bases[source_role]
        for row in ledger["rows"]:
            day = row["session"]
            item, saved, close = base[day], seals[day], joint[day]
            relative = f"settlements/{role}/{day}.json"
            expected_pin = seal(export["files_sha256"][relative])
            actual = pinned_json(root / relative, expected_pin)
            expected_economics = pressures[role][1][day] if is_stress else item["economics"]
            ready = max(instant(saved["source_ready_at"]),
                        *(instant(signal["decision_available_at"]) for signal in saved["signals"].values()),
                        *(instant(signal["risk_observation"]["available_at"]) for signal in saved["signals"].values()))
            require(all(row[key] == value for key, value in expected_economics.items())
                    and row["settlement_sha256"] == expected_pin and row["settlement_receipt_relative"] == relative
                    and row["intent_sha256"] == item["intent"]["intent_id"] and row["intent_frozen_at"] == item["intent"]["frozen_at"]
                    and row["joint_seal_sha256"] == saved["joint_seal_sha256"] and row["signal_session"] == saved["signal_session"]
                    and instant(row["decision_ready_at"]) == ready and row["decision_snapshot_sha256"] == saved["source_data_pin"]
                    and row["market_snapshot_sha256"] == close["market_snapshot_sha256"]
                    and row["market_observed_at"] == close["market_observed_at"], f"TERMINAL_ECONOMIC_ROW_CHANGED:{role}:{day}")
            if is_stress:
                source = pressure["roles"][role]
                require(row["settled_at"] == actual["replayed_at"] == pressure["replayed_at"]
                        and actual["pressure_manifest_sha256"] == pressure_pin and actual["protocol_sha256"] == protocol_pin
                        and actual["account_id"] == protocol["account_ids"][role] and actual["execution_session"] == day
                        and actual["evidence_kind"] == protocol["evidence_kind"] and actual["source_role"] == source_role
                        and actual["calendar_proof_sha256"] == pressure["calendar_proof_sha256"]
                        and actual["source_request_sha256"] == pressure["source_request_sha256"]
                        and actual["joint_seal_sha256"] == saved["joint_seal_sha256"]
                        and actual["market_snapshot_sha256"] == close["market_snapshot_sha256"]
                        and actual["market_observed_at"] == close["market_observed_at"]
                        and actual["original_intent_id"] == source["original_intent_ids"][day]
                        and actual["native_input_id"] == source["native_input_ids"][day]
                        and actual["base_settlement_sha256"] == source["base_settlement_sha256"][day]
                        and actual["native_file_sha256"] == source["native_file_sha256"], "TERMINAL_ECONOMIC_PRESSURE_RECEIPT")
            else:
                require(actual == item["receipt"] and expected_pin == digest(actual)
                        and row["settled_at"] == actual["ledger_calculated_at"], "TERMINAL_ECONOMIC_NATIVE_RECEIPT")
            if day == days[-1]:
                terminal_artifacts[role] = (root / relative).read_bytes()
                require(file_pin(terminal_artifacts[role]) == expected_pin, "TERMINAL_ECONOMIC_RECEIPT_CHANGED")
        ledgers[role] = ledger
    validate_pair(protocol, protocol_pin, calendar, ledgers, now=now)
    return ledgers, pins, terminal_artifacts


def build_terminal_disposition(pair_root, economic_export, economic_export_sha256, economic_pressure_manifest,
                               economic_pressure_sha256, window_request, *, tail_request=None,
                               tail_calendar_proof_sha256=None, tail_pressure_manifest=None, tail_pressure_sha256=None):
    """Recompute the mergeable account entries and all retained artifact bytes without writing."""
    require_research()
    root, export_dir, window_path, window_request = (
        Path(path).resolve() for path in (pair_root, economic_export, economic_pressure_manifest, window_request))
    tail_path = None if tail_pressure_manifest is None else Path(tail_pressure_manifest).resolve()
    require((tail_request is None) == (tail_calendar_proof_sha256 is None)
            and (tail_path is None) == (tail_pressure_sha256 is None)
            and (tail_path is None or tail_request is not None), "TERMINAL_TAIL_ARGUMENTS_MUST_BE_COMPLETE")
    now = datetime.now(timezone.utc)
    window_pressure = pinned_json(window_path, economic_pressure_sha256)
    days = window_pressure["execution_sessions"]
    require(window_pressure["schema_version"] == WINDOW_PRESSURE and window_pressure["slippage_bps_per_side"] == 10
            and len(days) == SESSIONS and set(window_pressure["roles"]) == set(PRESSURE_ROLES), "TERMINAL_FIXED_60_REQUIRED")
    registration, calendar, joint, seals = control_records(root, window_pressure, now)
    protocol, protocol_pin = registration["protocol"], registration["protocol_sha256"]
    boundary = days[-1]
    window_close = committed_request(window_request, days, joint[boundary])
    end_days, end_calendar, end_joint, end_seals, end_close = days, calendar, joint, seals, window_close
    end_calendar_pin = window_pressure["calendar_proof_sha256"]
    if tail_request is not None:
        tail_request = Path(tail_request).resolve()
        end_days = json.loads(tail_request.read_bytes().decode("utf-8-sig"))["native_request"]["execution_sessions"]
        end_calendar_pin = seal(tail_calendar_proof_sha256)
        end_calendar, end_joint, end_seals = tail_controls(root, end_days, end_calendar_pin, registration,
                                                          days, calendar, joint, seals, now)
        end_close = committed_request(tail_request, end_days, end_joint[end_days[-1]])

    base = {role: base_lane(root / role, registration, role, end_days, end_calendar, end_joint, end_seals) for role in BASE_ROLES}
    window_base = {role: {day: base[role][day] for day in days} for role in BASE_ROLES}
    require(all(base[role][boundary]["receipt"]["paired_calendar"] == calendar
                and base[role][end_days[-1]]["receipt"]["paired_calendar"] == end_calendar for role in BASE_ROLES),
            "TERMINAL_NATIVE_SETTLEMENT_CALENDAR_BINDING")
    pressure = pressure_views(window_path, window_pressure, days, protocol, window_base)
    ledgers, pins, boundary_artifacts = verify_economic_export(export_dir, economic_export_sha256, protocol, protocol_pin,
        calendar, days, window_pressure, economic_pressure_sha256, window_base, pressure, joint, seals, now)
    replay = None
    end_pressure = pressure
    if tail_path is not None:
        replay = pinned_json(tail_path, tail_pressure_sha256)
        last_joint = end_joint[end_days[-1]]
        require(replay["schema_version"] == TAIL_PRESSURE and replay["evidence_kind"] == protocol["evidence_kind"]
                and replay["protocol_sha256"] == protocol_pin and replay["window_pressure_sha256"] == economic_pressure_sha256
                and replay["window_prefix_native_reconciled"] is True
                and replay["calendar_proof_sha256"] == end_calendar_pin and replay["execution_sessions"] == end_days
                and replay["source_request_sha256"] == last_joint["settlement_request_sha256"]
                and replay["slippage_bps_per_side"] == 10 and set(replay["roles"]) == set(PRESSURE_ROLES)
                and max(instant(last_joint["committed_at"]), instant(window_pressure["replayed_at"]))
                <= instant(replay["replayed_at"]) <= now, "TERMINAL_PRESSURE_TAIL_BINDING")
        end_pressure = pressure_views(tail_path, replay, end_days, protocol, base)

    accounts, files = {}, {}
    for role in ROLES:
        stressed = role in PRESSURE_ROLES
        start_native = pressure[role][0] if stressed else base_view(root, role, base[role][boundary])
        terminal = ledgers[role]["rows"][-1]
        settled_days = days if stressed and replay is None else end_days
        through = settled_days[-1]
        observed, native_pin = terminal["settled_at"], terminal["settlement_sha256"]
        last_native = start_native
        if through != boundary:
            if stressed:
                last_native = end_pressure[role][0]
                observed, native_pin = replay["replayed_at"], tail_pressure_sha256
            else:
                item = base[role][through]
                last_native, observed, native_pin = base_view(root, role, item), item["receipt"]["ledger_calculated_at"], digest(item["receipt"])
            check_native_prefix(start_native, last_native, days)
        role_close = window_close if through == boundary else end_close
        original_actions, original_actions_pin = read_closed_events(window_close, start_native, days)
        actions, actions_pin = read_closed_events(role_close, last_native, settled_days)
        original_cancels, original_cancel_pin = read_closed_events(window_close, start_native, days, cancellation=True)
        cancellations, cancel_pin = read_closed_events(role_close, last_native, settled_days, cancellation=True)
        require(original_actions == {key: value for key, value in actions.items() if value["record_session"] <= boundary}
                and original_cancels == {key: value for key, value in cancellations.items() if value["conversion_session"] <= boundary},
                "TERMINAL_BOUNDARY_ACTIONS_CHANGED")
        detail = evaluate_native_disposition(start_native, last_native, actions, cancellations=cancellations)
        require(terminal["holdings_count"] == len(start_native["positions"][-1]["holdings"])
                and currency(terminal["receivables_cny"], "terminal_receivables") == sum(
                    currency(start_native["positions"][-1][name], name) for name in RECEIVABLE_FIELDS), "TERMINAL_BOUNDARY_ASSET_BINDING")
        entry = {"account_id": protocol["account_ids"][role], "ledger_sha256": pins[role],
                 "terminal_settlement_sha256": terminal["settlement_sha256"],
                 "terminal_open_positions": terminal["holdings_count"], "terminal_receivables_cny": terminal["receivables_cny"]}
        role_calendar_pin = window_pressure["calendar_proof_sha256"] if through == boundary else end_calendar_pin
        audit = {"schema_version": RECEIPT_SCHEMA, "evidence_kind": protocol["evidence_kind"], "protocol_sha256": protocol_pin,
                 "account_role": role, **entry, "window_sessions": days, "boundary_intent_sha256": terminal["intent_sha256"],
                 "economic_terminal_nav_cny": terminal["nav_cny"],
                 "boundary_joint_seal_sha256": terminal["joint_seal_sha256"], "economic_export_sha256": economic_export_sha256,
                 "window_pressure_sha256": economic_pressure_sha256, "settled_through_session": through, "observed_at": observed,
                 "tail_joint_sha256": digest(end_joint[through]), "tail_joint_seal_sha256": end_seals[through]["joint_seal_sha256"],
                 "tail_source_request_sha256": end_joint[through]["settlement_request_sha256"],
                 "tail_market_snapshot_sha256": end_joint[through]["market_snapshot_sha256"], "calendar_proof_sha256": role_calendar_pin,
                 "tail_market_observed_at": end_joint[through]["market_observed_at"],
                 "native_settlement_or_replay_sha256": native_pin, "native_fifo_sha256": digest(last_native["fifo"]),
                 "window_action_source_sha256": original_actions_pin, "tail_action_source_sha256": actions_pin,
                 "window_cancellation_source_sha256": original_cancel_pin, "tail_cancellation_source_sha256": cancel_pin, **detail}
        audit_path = f"audits/terminal/{role}.json"
        artifact = f"receipts/terminal/{role}.json"
        files[audit_path] = canonical_bytes(audit)
        files[artifact] = boundary_artifacts[role] if through == boundary else files[audit_path]
        entry["terminal_disposition"] = {key: detail[key] for key in
            ("unresolved_boundary_positions", "unresolved_boundary_receivables_cny", "reconciled")}
        entry["terminal_disposition"].update({"settled_through_session": through, "observed_at": observed,
            "settlement_path": artifact, "settlement_sha256": file_pin(files[artifact])})
        accounts[role] = entry
    complete = all(value["terminal_disposition"]["reconciled"]
                   and not value["terminal_disposition"]["unresolved_boundary_positions"]
                   and not currency(value["terminal_disposition"]["unresolved_boundary_receivables_cny"], "terminal_outstanding")
                   for value in accounts.values())
    result = {"schema_version": SCHEMA, "evidence_kind": protocol["evidence_kind"], "protocol_sha256": protocol_pin,
              "state": "DISPOSED" if complete else "WAITING", "window_sessions": days, "economic_export_sha256": economic_export_sha256,
              "tail_pressure_sha256": tail_pressure_sha256, "evaluation_through_session": end_days[-1],
              "calendar_proof_sha256": end_calendar_pin, "accounts": accounts,
              "files_sha256": {name: file_pin(data) for name, data in files.items()}}
    return result, {**files, "terminal-disposition.json": canonical_bytes(result)}


def prove_terminal_disposition(pair_root, economic_export, economic_export_sha256, economic_pressure_manifest,
                               economic_pressure_sha256, window_request, output, **tail):
    """Write the proof to a fresh standalone directory."""
    output = Path(output).absolute()
    source_roots = [Path(pair_root), Path(economic_export), Path(economic_pressure_manifest).parent]
    if tail.get("tail_pressure_manifest") is not None:
        source_roots.append(Path(tail["tail_pressure_manifest"]).parent)
    require(output.resolve() == output and not output.exists()
            and not any((parent / "account.sqlite3").is_file() for parent in output.parents)
            and all(not output.is_relative_to(path) and not path.is_relative_to(output)
                    for path in (source.resolve() for source in source_roots)),
            "TERMINAL_FRESH_DISJOINT_OUTPUT_REQUIRED")
    result, files = build_terminal_disposition(pair_root, economic_export, economic_export_sha256,
        economic_pressure_manifest, economic_pressure_sha256, window_request, **tail)
    output.mkdir(exist_ok=False)
    for name, data in files.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
    return result


def verify_terminal_disposition(pair_root, economic_export, economic_export_sha256, economic_pressure_manifest,
                                economic_pressure_sha256, window_request, directory, report_sha256, **tail):
    """Recompute every proof artifact from pinned sources and check exact retained bytes."""
    result, files = build_terminal_disposition(pair_root, economic_export, economic_export_sha256,
        economic_pressure_manifest, economic_pressure_sha256, window_request, **tail)
    require(file_pin(files["terminal-disposition.json"]) == seal(report_sha256), "TERMINAL_REPORT_PIN_MISMATCH")
    directory = Path(directory).resolve()
    for name, data in files.items():
        path = directory / name
        require(path.resolve() == path and path.is_file() and path.stat().st_nlink == 1 and path.read_bytes() == data,
                f"TERMINAL_PROOF_ARTIFACT_CHANGED:{name}")
    return result


def main():
    CLI = argparse.ArgumentParser(description=__doc__)
    for name in ("pair-root", "economic-export", "economic-pressure-manifest", "window-request", "output"):
        CLI.add_argument(f"--{name}", required=True, type=Path)
    for name in ("economic-export-sha256", "economic-pressure-sha256"):
        CLI.add_argument(f"--{name}", required=True)
    for name in ("tail-request", "tail-pressure-manifest"):
        CLI.add_argument(f"--{name}", type=Path)
    for name in ("tail-calendar-proof-sha256", "tail-pressure-sha256"):
        CLI.add_argument(f"--{name}")
    CLI.add_argument("--verify-report-sha256", help="Recompute and check the existing proof at --output.")
    arguments = vars(CLI.parse_args())
    verify_pin = arguments.pop("verify_report_sha256")
    if verify_pin is None:
        result = prove_terminal_disposition(**arguments)
    else:
        result = verify_terminal_disposition(directory=arguments.pop("output"), report_sha256=verify_pin, **arguments)
    print(json.dumps({key: result[key] for key in ("state", "evidence_kind", "evaluation_through_session")}, sort_keys=True))


if __name__ == "__main__":
    main()
