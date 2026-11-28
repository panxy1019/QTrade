"""Synthetic 60-session integration of the two endpoint proof contracts."""

import json
import sys
from decimal import Decimal
from hashlib import sha256
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/personal_profit_program/long_term/forward"))
import assemble_forward_endpoints as assembly
from prove_forward_calendar import BASE_FILE, PROOF_FILE, prove
from test_validate_forward_pair import endpoint_document, ledger, nav_path, synthetic_calendar, synthetic_protocol
from validate_forward_pair import FORMAL_LABEL_SCOPE_SHA256, ROLES, WINDOW_ATTRIBUTION_SCHEMA, validate_pair


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(document, sort_keys=True).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def test_assembled_endpoints_use_fixed_economics_and_reject_caller_modified_labels(tmp_path, monkeypatch):
    calendar = synthetic_calendar()
    source = tmp_path / "calendar-source" / BASE_FILE
    calendar_pin = write_json(source, {
        "valid_from": calendar[0], "valid_through": calendar[-1], "timezone": "Asia/Shanghai",
        "sources": ["https://www.sse.com.cn/synthetic", "https://www.szse.cn/synthetic"],
        "weekday_closures": [], "limitation": "SYNTHETIC SOFTWARE TEST",
    })
    calendar_dir = tmp_path / "calendar-proof"
    prove(source, calendar_pin, calendar_dir, synthetic=True)
    approval = calendar_dir / PROOF_FILE
    approval_pin = sha256(approval.read_bytes()).hexdigest()
    protocol = {**synthetic_protocol(calendar), "candidate_label_horizon_sessions": 10,
                "label_scope_sha256": FORMAL_LABEL_SCOPE_SHA256}
    protocol_path = tmp_path / "protocol.json"
    protocol_pin = write_json(protocol_path, protocol)
    ledgers = {role: ledger(protocol, protocol_pin, calendar, role,
                            nav_path(30020, 30040, 30060) if role.endswith("baseline")
                            else nav_path(30120, 30240, 30360)) for role in ROLES}
    export_root = tmp_path / "economic-window"
    ledger_pins = {role: write_json(export_root / (role + ".json"), value) for role, value in ledgers.items()}
    export_path = export_root / "export.json"
    export_pin = write_json(export_path, {"files_sha256": {role + ".json": pin for role, pin in ledger_pins.items()}})

    # These two component reports are simulated. Other tests derive them from
    # native Qlib artifacts and market fixtures without replacing builders.
    source_proof = endpoint_document(protocol, protocol_pin, calendar, ledgers)
    scope = {key: source_proof[key] for key in ("evidence_kind", "protocol_sha256", "window_sessions",
                                               "evaluation_through_session")}
    market = tmp_path / "market" / "manifest.json"
    market_pin = write_json(market, {"fixture": "SYNTHETIC", "observed": source_proof["evaluation_through_session"]})
    labels = {"schema_version": "qtrade.personal-profit-forward.label-endpoints.v1", **scope,
              "scope_sha256": FORMAL_LABEL_SCOPE_SHA256, "calendar_proof_sha256": approval_pin,
              "evaluation_market_sha256": market_pin,
              "evaluation_market_observed_at": source_proof["evaluation_market_observed_at"], "accounts": {}}
    terminal = {"schema_version": "qtrade.personal-forward-terminal-disposition.v1", **scope,
                "economic_export_sha256": export_pin, "accounts": {}}
    attribution = {"schema_version": WINDOW_ATTRIBUTION_SCHEMA, **scope, "state": "ATTRIBUTED",
                   "accounting_bridge_reconciled": True, "economic_export_sha256": export_pin,
                   "economic_cutoff_session": source_proof["window_sessions"][-1],
                   "benchmark_coverage_state": "PARTIAL", "benchmark_observed_sessions": 4,
                   "paired_differences": {scope: {"native_net_candidate_less_baseline_cny": "300",
                                                   "contributions_to_native_net_difference_cny": {"stock": "300"}}
                                          for scope in ("base", "stress")},
                   "benchmark_receipt_path": "benchmark-receipt.json", "accounts": {}}
    label_files, terminal_files = {}, {}
    attribution_files = {"benchmark-receipt.json": b'{"fixture":"SYNTHETIC_ETF"}'}
    for role, entry in source_proof["accounts"].items():
        receipt = f"receipts/labels/{role}.json"
        settlement = f"receipts/terminal/{role}.json"
        label_files[receipt] = json.dumps({"fixture": "SYNTHETIC", "label_role": role}).encode()
        terminal_files[settlement] = json.dumps({"fixture": "SYNTHETIC", "terminal_role": role}).encode()
        labels["accounts"][role] = {
            "account_id": entry["account_id"], "ledger_sha256": ledger_pins[role],
            "labels": {**entry["labels"], "receipt_path": receipt,
                       "receipt_sha256": sha256(label_files[receipt]).hexdigest()},
        }
        terminal["accounts"][role] = {
            **{key: value for key, value in entry.items() if key != "labels"},
            "ledger_sha256": ledger_pins[role],
            "terminal_disposition": {**entry["terminal_disposition"], "settlement_path": settlement,
                                     "settlement_sha256": sha256(terminal_files[settlement]).hexdigest()},
        }
        last = ledgers[role]["rows"][-1]
        economic_receipt = f"receipts/attribution/{role}.json"
        attribution_files[economic_receipt] = json.dumps({"fixture": "SYNTHETIC", "role": role}).encode()
        attribution["accounts"][role] = {
            "account_id": entry["account_id"], "ledger_sha256": ledger_pins[role],
            "terminal_settlement_sha256": last["settlement_sha256"], "last_intent_sha256": last["intent_sha256"],
            "whole_account": {"terminal_nav_cny": last["nav_cny"],
                              "native_net_cny": str(Decimal(last["nav_cny"]) - 30000)},
            "receipt_path": economic_receipt, "receipt_sha256": sha256(attribution_files[economic_receipt]).hexdigest(),
        }
    label_files["label-endpoints.json"] = json.dumps(labels).encode()
    terminal_files["terminal-disposition.json"] = json.dumps(terminal).encode()
    monkeypatch.setattr(assembly, "compute_label_endpoints", lambda *args: (labels, label_files))
    monkeypatch.setattr(assembly, "build_terminal_disposition", lambda *a, **kw: (terminal, terminal_files))
    attribution["files_sha256"] = {name: sha256(data).hexdigest() for name, data in attribution_files.items()}
    attribution_files["forward-attribution.json"] = json.dumps(attribution).encode()
    monkeypatch.setattr("attribute_forward_window.build_forward_attribution",
                        lambda *args: (attribution, attribution_files))
    label_request = tmp_path / "label-request.json"
    pin = write_json(label_request, {
        "protocol": {"path": str(protocol_path), "sha256": protocol_pin},
        "calendar_proof": {"path": str(approval), "sha256": approval_pin},
        "ledger_export": {"path": str(export_path), "sha256": export_pin},
        "pressure_manifest": {"path": str(tmp_path / "pressure/pressure-replay.json"), "sha256": "1" * 64},
        "pair_root": str(tmp_path / "pair"), "collection_root": str(tmp_path / "collection"),
        "market_manifest": {"path": str(market), "sha256": market_pin},
    })
    destination = tmp_path / "endpoint-proof"
    etf = tmp_path / "benchmark" / "openings.json"
    etf_pin = write_json(etf, {"fixture": "SYNTHETIC_ETF"})
    report = assembly.assemble(label_request, pin, tmp_path / "window-request.json", destination,
                               benchmark_source=etf, benchmark_sha256=etf_pin)
    assert report["state"] == "PASS" and report["evidence_kind"] == "SYNTHETIC"
    assert report["base_5bp_per_side"]["candidate"]["net_profit_cny"] == 360
    assert report["economic_attribution"]["benchmark_coverage_state"] == "PARTIAL"
    stored = (destination / "endpoint-proof.json").read_bytes()
    assert sha256(stored).hexdigest() == report["endpoint_proof_sha256"]
    proof = json.loads(stored)
    assert proof["components"]["attribution"]["path"] == "attribution/forward-attribution.json"
    assert len(proof["window_sessions"]) == 60 and len(proof["evaluation_tail_sessions"]) == 10
    assert json.loads((destination / "evaluation-result.json").read_bytes())["state"] == "PASS"

    proof["accounts"]["candidate"]["labels"]["complete"] = False
    changed = json.dumps(proof).encode()
    checked = validate_pair(protocol, protocol_pin, calendar, ledgers,
                            endpoint_receipt=(changed, sha256(changed).hexdigest()), ledger_pins=ledger_pins,
                            endpoint_artifact_root=destination)
    assert checked["state"] == "WAITING"
    assert "ENDPOINT_COMPONENT_LEDGER_OR_ROLE_MISMATCH:candidate" in checked["waiting_reasons"]
    (destination / "attribution/receipts/attribution/candidate.json").write_bytes(b'{"changed":true}')
    changed_evidence = validate_pair(protocol, protocol_pin, calendar, ledgers,
                                      endpoint_receipt=(stored, sha256(stored).hexdigest()), ledger_pins=ledger_pins,
                                      endpoint_artifact_root=destination)
    assert changed_evidence["state"] == "WAITING"
    assert "ENDPOINT_ARTIFACT_PIN_MISMATCH:attribution:receipts/attribution/candidate.json" in changed_evidence["waiting_reasons"]
