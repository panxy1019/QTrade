"""Build the final endpoint proof from native label and disposition evidence."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from export_forward_pair_ledgers import canonical_bytes
from forward_day_input_pins import load_calendar_proof
from forward_pair_seal import require_research
from prove_label_endpoints import compute as compute_label_endpoints
from prove_terminal_disposition import build_terminal_disposition
from validate_forward_pair import ENDPOINT_SCHEMA, ROLES, SESSIONS, read_json, require, seal, validate_pair


def _pinned(path, expected):
    document, observed = read_json(path)
    require(observed == seal(expected), "FORWARD_ENDPOINT_COMPONENT_INPUT_CHANGED")
    return document


def assemble(label_request, label_request_sha256, window_request, output, *, tail_request=None,
             tail_calendar_proof_sha256=None, tail_pressure_manifest=None, tail_pressure_sha256=None,
             benchmark_source=None, benchmark_sha256=None):
    """Compute both proofs against the same sources and write one immutable result."""
    require_research()
    request = _pinned(label_request, label_request_sha256)
    protocol_input, calendar_input = request["protocol"], request["calendar_proof"]
    export_input, stress = request["ledger_export"], request["pressure_manifest"]
    export_path, stress_path = Path(export_input["path"]).absolute(), Path(stress["path"]).absolute()
    pair_root = Path(request["pair_root"]).absolute()
    market_source = Path(request["market_manifest"]["path"]).absolute()
    destination = output.absolute()
    roots = [pair_root, export_path.parent, stress_path.parent, market_source.parent,
             Path(request["collection_root"]).absolute()]
    if tail_pressure_manifest is not None:
        roots.append(tail_pressure_manifest.absolute().parent)
    if benchmark_source is not None:
        roots.append(benchmark_source.absolute().parent)
    require(destination.resolve() == destination and not destination.exists()
            and not any((parent / "account.sqlite3").is_file() for parent in destination.parents)
            and all(not destination.is_relative_to(root.resolve()) and not root.resolve().is_relative_to(destination)
                    for root in roots), "FORWARD_ENDPOINT_FRESH_OUTPUT_REQUIRED")

    protocol_pin = protocol_input["sha256"]
    protocol = _pinned(Path(protocol_input["path"]), protocol_pin)
    require((benchmark_source is None) == (benchmark_sha256 is None)
            and (protocol["evidence_kind"] == "SYNTHETIC" or benchmark_source is not None),
            "FORWARD_ENDPOINT_ATTRIBUTION_SOURCE_REQUIRED")
    proof = load_calendar_proof(Path(calendar_input["path"]), calendar_input["sha256"],
                                synthetic=protocol["evidence_kind"] == "SYNTHETIC")
    labels, label_files = compute_label_endpoints(label_request, label_request_sha256)
    terminal, terminal_files = build_terminal_disposition(
        pair_root, export_path.parent, export_input["sha256"], stress_path, stress["sha256"], window_request,
        tail_request=tail_request, tail_calendar_proof_sha256=tail_calendar_proof_sha256,
        tail_pressure_manifest=tail_pressure_manifest, tail_pressure_sha256=tail_pressure_sha256,
    )
    require(labels["window_sessions"] == terminal["window_sessions"]
            and len(labels["window_sessions"]) == SESSIONS
            and labels["evidence_kind"] == terminal["evidence_kind"] == protocol["evidence_kind"]
            and labels["protocol_sha256"] == terminal["protocol_sha256"] == protocol_pin
            and labels["calendar_proof_sha256"] == proof.proof_sha256
            and terminal["economic_export_sha256"] == export_input["sha256"],
            "FORWARD_ENDPOINT_NO_COMMON_FIXED_WINDOW")
    evaluation = labels["evaluation_through_session"]
    calendar = list(proof.sessions)
    require(evaluation in calendar and terminal["evaluation_through_session"] <= evaluation,
            "FORWARD_ENDPOINT_MARKET_MUST_COVER_TAIL")
    boundary = calendar.index(labels["window_sessions"][-1])
    accounts = {}
    for role in ROLES:
        first, latter = labels["accounts"][role], terminal["accounts"][role]
        require(first["account_id"] == latter["account_id"] == protocol["account_ids"][role]
                and first["ledger_sha256"] == latter["ledger_sha256"], "FORWARD_ENDPOINT_LEDGER_COMPONENT_MISMATCH")
        accounts[role] = {**latter, "labels": first["labels"]}
    market_raw = market_source.read_bytes()
    market_pin = sha256(market_raw).hexdigest()
    require(market_source.resolve() == market_source
            and market_pin == labels["evaluation_market_sha256"],
            "FORWARD_ENDPOINT_EVALUATION_MARKET_CHANGED")
    require(not (set(label_files) & set(terminal_files)), "FORWARD_ENDPOINT_COMPONENT_PATH_COLLISION")
    files = {**label_files, **terminal_files, "market/evaluation-manifest.json": market_raw}
    components = {}
    attribution = None
    for role, name in (("labels", "label-endpoints.json"), ("terminal", "terminal-disposition.json")):
        components[role] = {"path": name, "sha256": sha256(files[name]).hexdigest()}
    if benchmark_source is not None:
        from attribute_forward_window import build_forward_attribution

        attribution, economic_files = build_forward_attribution(
            pair_root, export_path.parent, export_input["sha256"], stress_path, stress["sha256"],
            window_request, benchmark_source, benchmark_sha256)
        files.update({f"attribution/{name}": content for name, content in economic_files.items()})
        name = "attribution/forward-attribution.json"
        components["attribution"] = {"path": name, "sha256": sha256(files[name]).hexdigest()}
    evaluated_at = datetime.now(timezone.utc)
    endpoint = {
        "schema_version": ENDPOINT_SCHEMA, "evidence_kind": protocol["evidence_kind"],
        "protocol_sha256": protocol_pin, "window_sessions": labels["window_sessions"],
        "evaluation_through_session": evaluation,
        "evaluation_tail_sessions": calendar[boundary + 1:calendar.index(evaluation) + 1],
        "evaluation_market_path": "market/evaluation-manifest.json", "evaluation_market_sha256": market_pin,
        "evaluation_market_observed_at": labels["evaluation_market_observed_at"],
        "evaluated_at": evaluated_at.isoformat(), "components": components, "accounts": accounts,
    }
    data = canonical_bytes(endpoint)
    checksum = sha256(data).hexdigest()
    files["endpoint-proof.json"] = data
    export = _pinned(export_path, export_input["sha256"])
    ledger_pins = {role: export["files_sha256"][role + ".json"] for role in ROLES}
    ledgers = {role: _pinned(export_path.parent / (role + ".json"), ledger_pins[role]) for role in ROLES}

    destination.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(content)
    report = validate_pair(protocol, protocol_pin, calendar, ledgers, endpoint_receipt=(data, checksum),
                           ledger_pins=ledger_pins, endpoint_artifact_root=destination, now=evaluated_at)
    report.update(endpoint_proof_sha256=checksum, economic_export_sha256=export_input["sha256"])
    if attribution is not None:
        report["economic_attribution"] = {
            **components["attribution"],
            **{field: attribution[field] for field in ("benchmark_coverage_state", "benchmark_observed_sessions",
                                                       "paired_differences")},
        }
    with (destination / "evaluation-result.json").open("x", encoding="utf8") as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, default=str, allow_nan=False)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("label-request", "window-request", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("tail-request", "tail-pressure-manifest", "benchmark-source"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--label-request-sha256", required=True)
    parser.add_argument("--tail-calendar-proof-sha256")
    parser.add_argument("--tail-pressure-sha256")
    parser.add_argument("--benchmark-sha256")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    result = assemble(**vars(parser.parse_args()))
    print(json.dumps({"state": result["state"], "evidence_kind": result["evidence_kind"],
                      "endpoint_proof_sha256": result["endpoint_proof_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
