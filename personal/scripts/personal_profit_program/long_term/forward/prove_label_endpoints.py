"""Read the four frozen PAPER lanes and prove their prospective label endpoints."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


REQUEST_SCHEMA = "qtrade.personal-profit-forward.label-endpoint-inputs.v1"
REPORT_SCHEMA = "qtrade.personal-profit-forward.label-endpoints.v1"
ROLE_SCHEMA = "qtrade.personal-profit-forward.label-role-receipt.v1"


def action_source(reference, calendar, kind, inputs):
    from qtrade.research.personal.corporate_actions import ActionEvidence
    from validate_forward_pair import require, seal

    if reference is None:
        return None
    root = Path(reference["root"])
    pin = seal(reference["sha256"])
    path, _ = inputs.file(root / "corporate-actions.json", pin)
    actions = ActionEvidence(path.parent, pin, calendar)
    require((kind == "REAL") == (actions.publications is not None), "LABEL_ACTION_EVIDENCE_KIND")
    for name, ref in actions.files.items():
        inputs.file(path.parent / name, ref["sha256"], ref["bytes"])
    return actions


def native_lanes(request, protocol, protocol_pin, proof, axis, now, inputs):
    from export_forward_pair_ledgers import (PRESSURE_SCHEMA, base_lane, control_records, native_documents,
                                             pressure_lane, read_only_book)
    from qtrade.research import personal_p3_paper as paper
    from qtrade.research.personal_source_observations import safe_path
    from validate_forward_pair import BASE_ROLES, PRESSURE_ROLES, ROLES, require
    from forward_pair_seal import digest

    pair = safe_path(Path(request["pair_root"]))
    pressure_ref = request["pressure_manifest"]
    path = safe_path(Path(pressure_ref["path"]))
    pressure, pressure_pin = inputs.document(path, pressure_ref["sha256"])
    require(pressure["schema_version"] == PRESSURE_SCHEMA
            and pressure["evidence_kind"] == protocol["evidence_kind"]
            and pressure["protocol_sha256"] == protocol_pin and pressure["execution_sessions"] == axis
            and pressure["slippage_bps_per_side"] == 10 and set(pressure["roles"]) == set(PRESSURE_ROLES),
            "LABEL_FROZEN_NATIVE_PRESSURE_WINDOW")
    export_ref = request["ledger_export"]
    export_path = safe_path(Path(export_ref["path"]))
    export, _ = inputs.document(export_path, export_ref["sha256"])
    require(export["state"] == "PROJECTED" and export["protocol_sha256"] == protocol_pin
            and export["evidence_kind"] == protocol["evidence_kind"] and export["execution_sessions"] == axis
            and export["pressure_manifest_sha256"] == pressure_pin
            and export["calendar_proof_sha256"] == pressure["calendar_proof_sha256"],
            "LABEL_FROZEN_NATIVE_LEDGER_EXPORT")
    registered, original_calendar, settled, saved = control_records(pair, pressure, now)
    require(registered["protocol"] == protocol and registered["protocol_sha256"] == protocol_pin
            and tuple(original_calendar) == proof.sessions[:len(original_calendar)], "LABEL_REGISTERED_PROOF_PREFIX")
    terms = protocol["matching_terms_sha256"]
    ledgers, contracts, lanes = {}, [], {}
    for source_role, stress_role in zip(BASE_ROLES, PRESSURE_ROLES, strict=True):
        root = pair / source_role
        records = base_lane(root, registered, source_role, axis, original_calendar, settled, saved)
        last = records[axis[-1]]["receipt"]
        base_root = root / last["native_output_relative"]
        with read_only_book(root) as connection:
            config = paper._configuration(connection)
            contracts.append(config["execution_contract"])
        stress, _ = pressure_lane(path, pressure, stress_role, source_role, protocol["account_ids"][stress_role],
                                  records, axis, terms)
        for role, location, pins in ((source_role, base_root, last["native_file_pins"]),
                                     (stress_role, path.parent / stress_role, stress["native_file_sha256"])):
            for name in ("decisions.json", "execution-orders.json"):
                inputs.file(location / name, pins[name])
            lanes[role] = native_documents(location, pins)
    require(contracts[0] == contracts[1] and digest(contracts[0]) == terms
            and contracts[0]["live_trading_enabled"] is False, "LABEL_SAME_FROZEN_NATIVE_FEE_TERMS")
    for role in ROLES:
        name = role + ".json"
        value, pin = inputs.document(export_path.parent / name, export["files_sha256"][name])
        require(value["protocol_sha256"] == protocol_pin and value["matching_terms_sha256"] == terms
                and value["account_id"] == protocol["account_ids"][role]
                and [row["session"] for row in value["rows"]] == axis
                and all(row["joint_seal_sha256"] == saved[day]["joint_seal_sha256"]
                        for day, row in zip(axis, value["rows"], strict=True)), "LABEL_NATIVE_LEDGER_SIGNAL_BINDING")
        ledgers[role] = pin
    return saved, lanes, contracts[0], ledgers


def frozen_cohort(role, lane, saved, protocol, calendar, axis, inputs):
    from forward_pair_seal import validate_signal
    from label_endpoint_market import MANIFEST_SCHEMA
    from label_endpoint_values import H5_ID, members
    from score_h10_forward import LABEL_CONTRACT
    from validate_forward_pair import instant, local_time, require
    from forward_pair_seal import digest

    source_role = role.removeprefix("stress_")
    horizon = 5 if source_role == "baseline" else 10
    kind = protocol["evidence_kind"]
    orders = defaultdict(list)
    for row in lane["orders"]:
        orders[row["session"]].append(row)
    lookup = {day: index for index, day in enumerate(calendar)}
    cohorts, work = [], {}
    for day, native in zip(axis, lane["decisions"], strict=True):
        offset = lookup[day]
        prior = calendar[offset - 1]
        item = saved[day]
        signal = item["signals"][source_role]
        valid = validate_signal(signal, prior, day, calendar[offset - 60:offset], kind)
        frozen = instant(item["cohort_sealed_at"])
        require(native["session"] == day and native["signal_session"] == prior
                and len(native["orders"]) == len(orders[day])
                and set(native["orders"]) == {row["order_id"] for row in orders[day]}
                and item["signal_session"] == prior and item["calendar_prefix_sha256"] == digest(calendar[:offset + 1])
                and max(valid["decision_available_at"], valid["risk_available_at"]) <= frozen < local_time(day, 9, 15),
                "LABEL_NATIVE_DECISION_OR_SOURCE_CLOCK")
        label = signal["label"]
        nominal = calendar[offset + horizon] if offset + horizon < len(calendar) else None
        require(label["entry_session"] == day and label["values"] is None and label["state"] == "WAITING_MATURITY"
                and label["endpoint_session"] in {None, nominal}
                and (label["id"] == H5_ID if horizon == 5 else
                     all(label[k] == v for k, v in LABEL_CONTRACT.items())
                     and label["label_version"] == digest(LABEL_CONTRACT)), "LABEL_FROZEN_DEFINITION_OR_CLOCK")
        if kind == "REAL":
            frozen_path = Path(signal["source"]["data_root"]) / "manifest.json"
            manifest, _ = inputs.document(frozen_path, valid["data_pin"])
            require(manifest["schema_version"] == MANIFEST_SCHEMA and manifest["sessions"][-1] == prior
                    and manifest["live_trading_enabled"] is False
                    and local_time(prior, 15) <= instant(manifest["observed_at"]) <= valid["ready_at"],
                    "LABEL_ORIGINAL_SIGNAL_MANIFEST_CLOCK")
        relevant, counts = members(signal, set(native.get("score_selected_before_affordability", [])), orders[day])
        cohorts.append({"signal_session": prior, "entry_session": day, "nominal_endpoint_session": nominal,
                        "signal_content_sha256": signal["content_hash"], "joint_seal_sha256": item["joint_seal_sha256"],
                        "frozen_at": item["cohort_sealed_at"], "counts": counts})
        for code, membership in relevant.items():
            row = membership["prediction"]
            work[(day, code)] = {"instrument": code, "rank": row["rank"], "membership": membership["membership"],
                                 "signal_session": prior, "entry_session": day, "nominal_endpoint_session": nominal,
                                 "frozen_raw_close": row["raw_close"], "frozen_source_ready_at": signal["source"]["ready_at"]}
    return horizon, cohorts, work


def compute(request_path, expected_request_sha256, *, now=None):
    from build_h10_panel import Fees
    from forward_day_input_pins import load_calendar_proof
    from forward_pair_seal import digest, require_research
    from h10_deferred_disposition import (PENDING_NOMINAL_STATES, READY, SCHEMA as DEFERRED_SCHEMA,
                                          reconcile_deferred_slot, settlement_evidence)
    from label_endpoint_market import Market, PinnedInputs
    from label_endpoint_values import FORMAL_COHORT, h5_value, h10_values
    from qtrade.research.personal import fees as native_fees
    from qtrade.research.personal_source_observations import canonical
    from validate_forward_pair import PROTOCOL_SCHEMA, ROLES, SESSIONS, axis_for, require, seal
    from decimal import Decimal

    require_research()
    inputs = PinnedInputs()
    request, request_pin = inputs.document(request_path, expected_request_sha256)
    require(request["schema_version"] == REQUEST_SCHEMA, "LABEL_REQUEST_SCHEMA")
    proto_ref = request["protocol"]
    protocol, protocol_pin = inputs.document(proto_ref["path"], seal(proto_ref["sha256"]))
    kind = protocol["evidence_kind"]
    require(protocol["schema_version"] == PROTOCOL_SCHEMA and kind in {"REAL", "SYNTHETIC"}
            and protocol["candidate_label_horizon_sessions"] == 10
            and protocol["label_scope_sha256"] == digest(FORMAL_COHORT)
            and (now is None or kind == "SYNTHETIC" and now.utcoffset() is not None),
            "LABEL_SCOPE_MUST_BE_FROZEN_IN_THE_PROSPECTIVE_PROTOCOL")
    now = datetime.now(timezone.utc) if now is None else now
    cal_ref = request["calendar_proof"]
    cal_path = Path(cal_ref["path"])
    cal_doc, cal_pin = inputs.document(cal_path, seal(cal_ref["sha256"]))
    proof = load_calendar_proof(cal_path, cal_pin, synthetic=kind == "SYNTHETIC")
    for name, pin in cal_doc["output_sha256"].items():
        inputs.file(cal_path.parent / name, pin)
    calendar = list(proof.sessions)
    _, axis = axis_for(calendar, protocol["start_session"])
    require(len(axis) == SESSIONS, "LABEL_CALENDAR_SHORT_OF_FIXED_60")
    market = Market(request["market_manifest"], request["collection_root"], calendar, now, inputs)
    require(market.through >= axis[-1], "LABEL_MARKET_BEFORE_ECONOMIC_WINDOW_END")
    saved, lanes, contract, ledgers = native_lanes(request, protocol, protocol_pin, proof, axis, now, inputs)
    actions = action_source(request.get("action_evidence"), calendar, kind, inputs)
    final_cash = settlement_evidence(request.get("deferred_final_cash_evidence"), calendar, kind, inputs)
    fees = Fees(contract["fees"], calendar, native_fees)
    gap = Decimal(contract["max_buy_gap_fraction"])
    cutoff = calendar.index(axis[-1])
    last_signal = calendar[cutoff - 1]
    reports, reports_bytes = {}, {}
    for role in ROLES:
        horizon, cohorts, work = frozen_cohort(role, lanes[role], saved, protocol, calendar, axis, inputs)
        nominal = calendar[cutoff + horizon] if cutoff + horizon < len(calendar) else None
        for (_, code), row in work.items():
            endpoint = row["nominal_endpoint_session"]
            if endpoint is None:
                row.update(state="WAITING_APPROVED_CALENDAR_ENDPOINT", value=None)
            elif endpoint > market.through:
                row.update(state="WAITING_UNOBSERVED_NOMINAL_ENDPOINT", value=None)
            elif horizon == 5:
                row.update(h5_value(market, code, row["entry_session"], endpoint))
        if horizon == 10:
            h10_values(market, work, calendar, fees, gap, actions)
            for row in work.values():
                if row["state"] in PENDING_NOMINAL_STATES and row["entered_shares"] > 0:
                    row["deferred_disposition"] = reconcile_deferred_slot(
                        market, calendar, fees, gap, actions, row, kind=kind, final_settlement=final_cash,
                    )
        nominal_witness = market.session_proof(nominal)
        nominal_resolved = [row for row in work.values() if row.get("value") is not None or row["state"] == "OBSERVED_UNDEFINED_H5"]
        deferred_results = [row["deferred_disposition"] for row in work.values() if "deferred_disposition" in row]
        reconciled = [record for record in deferred_results if record["state"] == READY]
        observed = len(nominal_resolved) + len(reconciled)
        complete = nominal_witness["state"] == "OBSERVED" and observed == len(work)
        reason = Counter(row["state"] for row in work.values())
        counts = dict(sum((Counter(row["counts"]) for row in cohorts), Counter()))
        counts.update(observed_rows=observed, unresolved_rows=len(work) - observed,
                      nominal_resolved_rows=len(nominal_resolved), deferred_reconciled_rows=len(reconciled),
                      deferred_pending_rows=len(deferred_results) - len(reconciled))
        observed_dates = [row["nominal_endpoint_session"] for row in nominal_resolved]
        observed_dates.extend(record["resolved_through_session"] for record in reconciled)
        if nominal_witness["state"] == "OBSERVED":
            observed_dates.append(nominal)
        fields = {"through_signal_session": last_signal, "last_observed_endpoint_session": max(observed_dates, default=None),
                  "observed_at": market.observed_at, "complete": complete}
        body = {"schema_version": ROLE_SCHEMA, "role": role, "evidence_kind": kind,
                "account_id": protocol["account_ids"][role], "ledger_sha256": ledgers[role],
                "protocol_sha256": protocol_pin, "calendar_proof_sha256": cal_pin, "request_sha256": request_pin,
                "scope_sha256": protocol["label_scope_sha256"], "market_manifest_sha256": market.pin,
                "window_sessions": axis, "horizon_sessions": horizon, "required_last_nominal_endpoint": nominal,
                "nominal_endpoint_market_witness": nominal_witness, "state_counts": dict(sorted(reason.items())),
                "deferred_state_counts": dict(sorted(Counter(row["state"] for row in deferred_results).items())), "counts": counts,
                "cohorts": cohorts, "rows": list(work.values()), **fields}
        relative = f"receipts/labels/{role}.json"
        data = canonical(body) + b"\n"
        reports_bytes[relative] = data
        reports[role] = {"account_id": protocol["account_ids"][role], "ledger_sha256": ledgers[role],
                         "labels": {**fields, "receipt_path": relative, "receipt_sha256": sha256(data).hexdigest()},
                         "counts": counts, "state_counts": body["state_counts"], "deferred_state_counts": body["deferred_state_counts"],
                         "nominal_endpoint_market_witness": nominal_witness}
    if actions is not None:
        actions.verify_unchanged()
    if final_cash is not None:
        final_cash.verify_unchanged()
    inputs.verify()
    body = {"schema_version": REPORT_SCHEMA, "evidence_kind": kind, "request_sha256": request_pin,
            "scope_contract": FORMAL_COHORT, "scope_sha256": protocol["label_scope_sha256"],
            "protocol_sha256": protocol_pin, "calendar_proof_sha256": cal_pin, "window_sessions": axis,
            "evaluation_through_session": market.through, "evaluation_market_observed_at": market.observed_at,
            "evaluation_market_sha256": market.pin, "evaluation_market_source_path": str(market.path),
            "deferred_reference_slot_schema": DEFERRED_SCHEMA,
            "state": "MATURE" if all(entry["labels"]["complete"] for entry in reports.values()) else "WAITING",
            "accounts": reports, "inputs_sha256": inputs.files,
            "fit_count": 0, "live_trading_enabled": False, "rolling_enabled": False}
    reports_bytes["label-endpoints.json"] = canonical(body) + b"\n"
    return body, reports_bytes


def verify_label_endpoints(request_path, request_sha256, directory, report_sha256, *, now=None):
    """Recompute maturity and compare the report plus all four receipt byte streams."""
    from qtrade.research.personal_source_observations import safe_path
    from validate_forward_pair import require, seal

    directory = safe_path(Path(directory))
    report = safe_path(directory / "label-endpoints.json")
    require(sha256(report.read_bytes()).hexdigest() == seal(report_sha256), "LABEL_REPORT_PIN")
    body, reports = compute(request_path, request_sha256, now=now)
    for relative, data in reports.items():
        require(safe_path(directory / relative).read_bytes() == data, f"LABEL_RECOMPUTED_BYTES_DIFFER:{relative}")
    return body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "study-scripts", "request", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--verify-report-sha256")
    args = parser.parse_args()
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(args.repo.resolve() / "src"),
                    str(args.study_scripts.resolve()), str(args.study_scripts.resolve() / "forward")]
    from qtrade.research.personal_source_observations import read_pinned, safe_path
    from validate_forward_pair import require, seal

    output = safe_path(args.output)
    if args.verify_report_sha256 is not None:
        body = verify_label_endpoints(args.request, args.request_sha256, output, args.verify_report_sha256)
    else:
        body, reports = compute(args.request, seal(args.request_sha256))
        request, _ = read_pinned(args.request, args.request_sha256)
        src = [args.repo, args.study_scripts, Path(request["pair_root"]), Path(request["collection_root"])]
        src += [Path(request[name]["path"]).parent for name in ("calendar_proof", "pressure_manifest", "ledger_export", "market_manifest")]
        if request.get("action_evidence"):
            src.append(Path(request["action_evidence"]["root"]))
        if request.get("deferred_final_cash_evidence"):
            src.append(Path(request["deferred_final_cash_evidence"]["root"]))
        protected = [safe_path(path) for path in src]
        require(not output.exists() and not any(output.is_relative_to(path) for path in protected)
                and not any((path / "account.sqlite3").exists() for path in output.parents), "LABEL_FRESH_ISOLATED_OUTPUT")
        output.mkdir(parents=True, exist_ok=False)
        for relative, data in reports.items():
            path = output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
    pin = sha256((output / "label-endpoints.json").read_bytes()).hexdigest()
    print(json.dumps({"state": body["state"], "evidence_kind": body["evidence_kind"], "sha256": pin,
                      "accounts": {role: entry["counts"] for role, entry in body["accounts"].items()}}))


if __name__ == "__main__":
    main()
