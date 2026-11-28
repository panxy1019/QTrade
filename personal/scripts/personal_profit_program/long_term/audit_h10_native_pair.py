"""Reconcile the frozen H10 historical pair and its same-source M4 reference."""

import argparse
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path

from assemble_h10_native_pair import ARMS, CHANGED_REQUEST_FIELDS, FIRST, LAST, read_json, require, sha256, write_json


POLICY = "S1"
CAPITAL = Decimal("30000")
DRAWDOWN_LIMIT = Decimal("0.10")


def native_lane(root, request, slippage_bps=5):
    from qtrade.research.personal.contract import digest
    from qtrade.research.personal.fees import FeeBand, FeeSchedule
    from qtrade.research.personal_native_comparison import FILES, _pin, _segment
    from qtrade.research.personal_p3_execution import checkpoint, path_metrics

    local_request = root / "request.json"
    request_pin = sha256(local_request)
    acceptance_path = root / "acceptance.json"
    acceptance_pin = sha256(acceptance_path)
    require(read_json(local_request, request_pin) == request, f"NATIVE_REQUEST_DIFFERS:{root}")
    acceptance = read_json(acceptance_path, acceptance_pin)
    require(
        acceptance["result_id"] == digest({k: v for k, v in acceptance.items() if k != "result_id"})
        and acceptance["schema_version"] == "qtrade.personal-p3-portfolios.v1"
        and acceptance["state"] == "COMPLETED"
        and acceptance["model_id"] == request["model_id"]
        and acceptance["prediction_sha256"] == request["prediction_sha256"]
        and acceptance["engine_account_initializations_per_path"] == 1
        and acceptance["continuous_account"] is True
        and acceptance["live_trading_enabled"] is False
        and acceptance["broker_orders_enabled"] is False
        and set(acceptance["policies"]) == {POLICY},
        f"NATIVE_COMPLETED_SINGLE_RESEARCH_PATH_REQUIRED:{root}",
    )
    policy = acceptance["policies"][POLICY]
    source = root / POLICY
    recorder = policy["recorder"]
    require(recorder["native_recorder_roundtrip_verified"] is True, f"NATIVE_RECORDER_REQUIRED:{root}")
    files = recorder["artifact_sha256"]
    needed = {*FILES, "p3-summary.json", "summary.json", "contract.json", "decisions.json",
              "checkpoint.json", "fifo.json", "regulatory-risk-reconciliation.json", "valuation-audit.json"}
    pins = {name: _pin(source / name) for name in sorted(needed)}
    require(all(pin["sha256"] == files.get(name) for name, pin in pins.items()), f"NATIVE_ARTIFACT_PIN:{root}")

    component = read_json(source / "summary.json")
    contract = read_json(source / "contract.json")
    require(
        component == policy["component"]
        and component["cash_action_evidence_sha256"] == request["corporate_actions"]["sha256"]
        and component["regulatory_evidence_sha256"] == request["regulatory_risk"]["sha256"]
        and component["contract_id"] == contract["contract_id"]
        and component["account_or_live_authority"] is False
        and component["live_trading_enabled"] is False
        and component["engine_account_initializations"] == 1
        and all(component[key] is True for key in (
            "cash_shares_nav_cost_turnover_reconciled", "source_raw_cent_prices_and_notional_verified",
            "source_raw_share_mapping_verified", "held_source_checks_reconciled", "regulatory_checks_reconciled",
        )),
        f"NATIVE_ECONOMIC_SOURCE_RECEIPT:{root}",
    )
    require(
        Decimal(contract["initial_cash_cny"]) == CAPITAL and contract["max_positive_positions"] <= 5
        and 5 <= contract["normal_min_holding_sessions"] <= contract["normal_max_holding_sessions"] <= 20
        and Decimal(contract["risk"]["drawdown_budget"]) == DRAWDOWN_LIMIT,
        f"NATIVE_RESEARCH_CONTRACT:{root}",
    )
    require(checkpoint(source) == read_json(source / "checkpoint.json"), f"NATIVE_CHECKPOINT_DIFFERS:{root}")
    checked = _segment(root, POLICY, {f"{POLICY}/{name}": pins[name] for name in FILES}, role="parent")
    require([row["session"] for row in checked["rows"]] == request["execution_sessions"],
            f"NATIVE_EXECUTION_SESSION_PREFIX:{root}")
    positions = read_json(source / "positions.json")["positions"]
    for row, position in zip(checked["rows"], positions, strict=True):
        value = Decimal(row["market_value_cny"]) + Decimal(str(position["bonus_receivable_value_cny"]))
        row["stock_exposure_fraction"] = str(value / Decimal(row["nav_cny"]))
    expected = {
        **checked["summary"], **path_metrics(source, checked), "policy_id": POLICY,
        "model_id": request["model_id"],
        "budget_exceeded": Decimal(checked["summary"]["maximum_drawdown"]) >= DRAWDOWN_LIMIT,
    }
    require(expected == policy["summary"] == read_json(source / "p3-summary.json"), f"NATIVE_SUMMARY_DIFFERS:{root}")
    fee_terms = contract["fees"]
    fees = FeeSchedule(**{**fee_terms, "bands": tuple(FeeBand(**row) for row in fee_terms["bands"])})
    orders = read_json(source / "execution-orders.json", pins["execution-orders.json"]["sha256"])["orders"]
    for order in orders:
        require(
            fees.calculate(str(order["trade_value"]), order["direction"], order["session"])
            == {name: Decimal(cost) for name, cost in order["fee_components"].items()}
            and (not order["raw_shares"] or Decimal(str(order["slippage_bps_per_side"])) == slippage_bps),
            f"NATIVE_EXECUTION_COST_DIFFERS:{root}",
        )
    accounting = read_json(source / "accounting.json", pins["accounting.json"]["sha256"])
    for name, pin in pins.items():
        require(_pin(source / name) == pin, f"NATIVE_ARTIFACT_CHANGED_DURING_READ:{root}/{name}")
    require(sha256(local_request) == request_pin and sha256(acceptance_path) == acceptance_pin,
            f"NATIVE_RECEIPT_CHANGED_DURING_READ:{root}")
    return {
        "root": str(root), "result_id": acceptance["result_id"], "request_sha256": request_pin,
        "acceptance_sha256": acceptance_pin, "summary": expected, "contract": contract,
        "native_source_sha256": component["native_source_sha256"],
        "personal_source_sha256": component["personal_source_sha256"],
        "dividend_cash_credit_cny": str(accounting["total_cash_dividend_credits"]),
        "final_settlement_cash_credit_cny": str(accounting["total_final_settlement_cash_credits"]),
        "verified_artifacts_sha256": {name: pin["sha256"] for name, pin in pins.items()},
        "rows": checked["rows"], "orders": orders,
    }


def comparison(candidate, reference):
    gains = defaultdict(Decimal)
    prior_difference = Decimal(0)
    daily = []
    for b, a in zip(candidate["rows"], reference["rows"], strict=True):
        require(a["session"] == b["session"], "COMPARISON_SESSION_MISMATCH")
        difference = Decimal(b["nav_cny"]) - Decimal(a["nav_cny"])
        change = difference - prior_difference
        gains[b["session"][:4]] += change
        daily.append((b["session"], change))
        prior_difference = difference
    largest = max(daily, key=lambda item: item[1])
    return {
        "terminal_nav_difference_cny": str(prior_difference),
        "calendar_year_relative_pnl_cny": {year: str(value) for year, value in sorted(gains.items())},
        "largest_relative_nav_change": {"session": largest[0], "cny": str(largest[1])},
        "relative_pnl_without_largest_change_cny": str(prior_difference - largest[1]),
    }


def historical_gate(candidate, references):
    profit = Decimal(candidate["net_profit_cny"])
    reasons = []
    if profit <= 0:
        reasons.append("CANDIDATE_NET_NOT_ABOVE_CASH")
    if Decimal(candidate["maximum_drawdown"]) > DRAWDOWN_LIMIT:
        reasons.append("CANDIDATE_DRAWDOWN_ABOVE_10_PERCENT")
    for name, reference in references.items():
        if profit <= Decimal(reference["net_profit_cny"]):
            reasons.append(f"CANDIDATE_NET_NOT_ABOVE_{name.upper()}")
    return reasons


def attribute_lane(root, request, lane, benchmark, actions=None):
    from attribute_native_s1 import close, compute

    root = root.resolve()
    if actions is None and request.get("corporate_actions") is not None:
        actions = Path(request["corporate_actions"]["root"]) / "corporate-actions.json"
    report, _ = compute(root, *benchmark, actions)
    pins = report["inputs_sha256"]
    require(report["native_result_id"] == lane["result_id"]
            and pins[str(root / "acceptance.json")] == lane["acceptance_sha256"]
            and pins[str(root / "request.json")] == lane["request_sha256"]
            and report["sessions"] == len(lane["rows"]),
            f"HISTORICAL_ATTRIBUTION_NATIVE_RECEIPT_DIFFERS:{root}")
    close(report["whole_account"]["native_net_cny"], lane["summary"]["net_profit_cny"],
          f"HISTORICAL_ATTRIBUTION_NATIVE_PNL_DIFFERS:{root}")
    return report


def attribution_difference(candidate, reference):
    """Decompose relative P&L when both complete accounts support an ETF match."""
    c, r = (item["whole_account"] for item in (candidate, reference))
    net = c["native_net_cny"] - r["native_net_cny"]
    c_active, r_active = (item["native_net_less_closed_etf_cny"] for item in (c, r))
    active = None if c_active is None or r_active is None else c_active - r_active
    return {
        "native_net_difference_cny": net,
        "matched_etf_gross_difference_cny": None if active is None else net - active,
        "native_net_less_matched_etf_difference_cny": active,
        "paid_dividend_difference_cny": c["native_paid_dividend_cny"] - r["native_paid_dividend_cny"],
        "brokerage_fee_difference_cny": c["native_brokerage_fee_cny"] - r["native_brokerage_fee_cny"],
        "recorded_slippage_difference_cny": c["native_slippage_as_recorded_cny"] - r["native_slippage_as_recorded_cny"],
    }


def audit(assembly, assembly_sha, roots, stress_roots=None, *, benchmark=None, archived_actions=None):
    from pressure_repricing import reprice_pressure
    from qtrade.research.personal.contract import digest

    all_roots = [*roots.values(), *(stress_roots or {}).values()]
    require(len(set(all_roots)) == len(all_roots)
            and not any(a != b and a.is_relative_to(b) for a in all_roots for b in all_roots),
            "SEPARATE_NATIVE_RESULT_ROOTS_REQUIRED")
    manifest = read_json(assembly, assembly_sha)
    sessions = manifest["execution_sessions"]
    require(manifest["state"] == "READY_NATIVE_REQUESTS" and len(sessions) == 440
            and sessions == sorted(set(sessions)) and (sessions[0], sessions[-1]) == (FIRST, LAST)
            and manifest["live_trading_enabled"] is False and manifest["online_auto_retraining"] is False,
            "FROZEN_440_SESSION_ASSEMBLY_REQUIRED")
    descriptors = {**manifest["arms"], "matched_m4": manifest["matched_m4"],
                   "archived_m4": manifest["reference_m4"]}
    requests = {
        name: read_json(Path(entry["request_path"]), entry["request_sha256"])
        for name, entry in descriptors.items()
    }
    base = requests["archived_m4"]
    terms = {name: value for name, value in base.items() if name not in CHANGED_REQUEST_FIELDS}
    actions = {field: manifest["corporate_actions"][field] for field in ("root", "sha256")}
    require(digest(terms) == manifest["economic_terms_sha256"] and base["model_id"] == "M4"
            and base["policy_ids"] == [POLICY] and base["market_filter"] is True,
            "ARCHIVED_M4_ECONOMIC_TERMS")
    require(requests["matched_m4"] == {**base, "corporate_actions": actions},
            "MATCHED_M4_MUST_KEEP_ARCHIVED_SCORES")
    for arm, (model, _, _) in ARMS.items():
        request = requests[arm]
        require(request["model_id"] == model and request["corporate_actions"] == actions
                and request["prediction_sha256"] == descriptors[arm]["predictions_sha256"]
                and {k: v for k, v in request.items() if k not in CHANGED_REQUEST_FIELDS} == terms,
                f"UNMATCHED_HISTORICAL_TERMS:{arm}")
    require(terms["execution_sessions"] == sessions, "ASSEMBLY_EXECUTION_SESSION_MISMATCH")
    lanes = {name: native_lane(roots[name], request) for name, request in requests.items()}
    matched = lanes["matched_m4"]
    for arm in ARMS:
        require(all(lanes[arm][key] == matched[key] for key in (
            "contract", "native_source_sha256", "personal_source_sha256",
        )), f"NATIVE_ENGINE_OR_CONTRACT_DIFFERS:{arm}")
    candidate = lanes["h10"]
    references = {name: lanes[name] for name in ("h5", "matched_m4", "archived_m4")}
    reasons = historical_gate(candidate["summary"], {name: row["summary"] for name, row in references.items()})
    exclude = {"rows", "orders", "contract", "native_source_sha256", "personal_source_sha256"}
    result = {
        "schema_version": "qtrade.personal-h10-historical-economics.v1",
        "state": "HISTORICAL_REJECT" if reasons else "HISTORICAL_PASS_PENDING_STRESS_AND_FORWARD",
        "reasons": reasons, "scope": "ARCHIVED_OBSERVED_HISTORY_ONLY", "historical_pit_certified": False,
        "assembly_sha256": assembly_sha, "sessions": len(sessions), "live_trading_enabled": False,
        "forward_admitted": False,
        "candidate_training_id": manifest["common_fit_fingerprints"][-1]["training_ids"]["h10"],
        "lanes": {name: {k: v for k, v in row.items() if k not in exclude} for name, row in lanes.items()},
        "h10_relative": {name: comparison(candidate, row) for name, row in references.items()},
        "m4_same_source_vs_archived": comparison(matched, lanes["archived_m4"]),
    }
    stressed, stress_requests = {}, {}
    if stress_roots:
        for name, root in stress_roots.items():
            descriptor = manifest["pressure_requests"][name]
            request = read_json(Path(descriptor["request_path"]), descriptor["request_sha256"])
            stress_requests[name] = request
            require(request == {**requests[name], "extra_slippage_bps_per_side": 5},
                    f"UNMATCHED_EXTRA_SLIPPAGE_REQUEST:{name}")
            stressed[name] = native_lane(root, request, slippage_bps=10)
            require(all(stressed[name][key] == lanes[name][key] for key in (
                "contract", "native_source_sha256", "personal_source_sha256",
            )), f"STRESS_CHANGED_ENGINE_OR_TERMS:{name}")
        repricing = {name: reprice_pressure(
            lanes[name]["orders"], lane["orders"], lanes[name]["contract"]["fees"], 5, 10,
            Decimal(lane["summary"]["net_profit_cny"]) - Decimal(lanes[name]["summary"]["net_profit_cny"]),
        ) for name, lane in stressed.items()}
        result["pressure"] = {
            "slippage_bps_per_side": 10,
            "lanes": {name: {k: v for k, v in row.items() if k not in exclude} for name, row in stressed.items()},
            "h10_relative": comparison(stressed["h10"], stressed["matched_m4"]),
            "repricing": json.loads(json.dumps(repricing, default=str, allow_nan=False)),
        }
        if not reasons:
            result["state"] = "HISTORICAL_PASS_PRESSURE_MEASURED_PENDING_FORWARD"
    if benchmark is not None:
        attributed = {
            name: attribute_lane(root, requests[name], lanes[name], benchmark,
                                 archived_actions if name == "archived_m4" else None)
            for name, root in roots.items()
        }
        stress_attributed = {name: attribute_lane(root, stress_requests[name], stressed[name], benchmark)
                             for name, root in (stress_roots or {}).items()}
        attribution = {
            "benchmark_sha256": benchmark[1],
            "lanes": attributed,
            "h10_relative": {name: attribution_difference(attributed["h10"], attributed[name]) for name in references},
            "pressure_lanes": stress_attributed,
            "pressure_h10_relative_to_matched_m4": (
                attribution_difference(stress_attributed["h10"], stress_attributed["matched_m4"])
                if stress_attributed else None
            ),
        }
        result["entry_batch_attribution"] = json.loads(json.dumps(attribution, default=str, allow_nan=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assembly-sha256", required=True)
    for name in ("assembly", "h5", "h10", "matched-m4", "archived-m4", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stress-h10", type=Path)
    parser.add_argument("--stress-m4", type=Path)
    parser.add_argument("--benchmark-hfq", type=Path)
    parser.add_argument("--benchmark-sha256")
    parser.add_argument("--archived-actions", type=Path)
    args = parser.parse_args()
    require((args.stress_h10 is None) == (args.stress_m4 is None), "PRESSURE_REQUIRES_BOTH_NATIVE_PATHS")
    stress_roots = None if args.stress_h10 is None else {
        "h10": args.stress_h10.resolve(strict=True), "matched_m4": args.stress_m4.resolve(strict=True),
    }
    roots = {name: getattr(args, name).resolve(strict=True) for name in ("h5", "h10", "matched_m4", "archived_m4")}
    require((args.benchmark_hfq is None) == (args.benchmark_sha256 is None)
            and (args.archived_actions is None or args.benchmark_hfq is not None),
            "ATTRIBUTION_REQUIRES_PINNED_ETF_BENCHMARK")
    benchmark = None if args.benchmark_hfq is None else (args.benchmark_hfq.resolve(strict=True), args.benchmark_sha256)
    destination = args.output.resolve()
    require(not any(destination.is_relative_to(root) for root in [*roots.values(), *(stress_roots or {}).values()])
            and not destination.is_relative_to(args.assembly.resolve().parent), "AUDIT_OUTPUT_MUST_BE_ISOLATED")
    result = audit(args.assembly, args.assembly_sha256, roots, stress_roots, benchmark=benchmark,
                   archived_actions=args.archived_actions)
    write_json(destination, result)
    print(result["state"])


if __name__ == "__main__":
    main()
