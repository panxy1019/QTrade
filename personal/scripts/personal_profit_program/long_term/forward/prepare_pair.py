"""Read-only REAL launch checks for the independent QTrade PAPER pair."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import os
from pathlib import Path
import re
import sys


FILE_REFS = (
    "calendar_proof", "historical_economics", "historical_assembly", "common_folds",
    "shared_close_bundle", "baseline_signal", "candidate_signal", "protocol", "parent_contract",
)
PATHS = ("first_fit_root", "remaining_fit_root", "pair_root")
SCHEMA = "qtrade.personal-real-pair-preflight.v1"
# Original P4 terms accepted in docs/evidence/personal-p4-20261116/actual/daily-config-v1.json.
P4_PARENT_SHA256 = "210edd66dbed12ce14386d12dfac7f2618e14555bf93984900cbc177a1f2f2ea"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def path_of(value):
    path = Path(value)
    require(path.is_absolute() and path == path.resolve(), "PREFLIGHT_ABSOLUTE_PHYSICAL_PATH_REQUIRED")
    return path


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def now_utc():
    return datetime.now(timezone.utc)


def next_window(sessions, now):
    from validate_forward_pair import local_time

    require(now.utcoffset() is not None, "PREFLIGHT_AWARE_CLOCK_REQUIRED")
    for offset, day in enumerate(sessions[1:], 1):
        deadline = local_time(day, 9, 15)
        if now >= deadline:
            continue
        prior = sessions[offset - 1]
        has_next = offset + 1 < len(sessions)
        return {
            "state": "WINDOW_OPEN" if has_next and now >= local_time(prior, 15) else
                     "WAITING_PREVIOUS_CLOSE" if has_next else "WAITING_NEXT_APPROVED_SESSION",
            "execution_session": day, "signal_session": prior,
            "previous_close_at": local_time(prior, 15).isoformat(),
            "seal_deadline_at": deadline.isoformat(),
            "next_approved_session": sessions[offset + 1] if has_next else None,
        }
    return {"state": "WAITING_APPROVED_CALENDAR", "execution_session": None}


def read_ref(ref):
    from qtrade.research.personal_source_observations import read_pinned
    from validate_forward_pair import seal

    require(type(ref) is dict and set(ref) == {"path", "sha256"}, "PREFLIGHT_PINNED_FILE_REFERENCE_REQUIRED")
    return read_pinned(path_of(ref["path"]), seal(ref["sha256"]))[0]


def verify_shared_close(bundle, bundle_path, source_root, prior, context, now):
    from qtrade.research.personal_source_observations import read_pinned
    from validate_forward_pair import instant, local_time

    root = path_of(bundle["root"])
    require(bundle_path == root / "bundle.json" and root == path_of(source_root)
            and bundle["manifest_pin"] == context["data_pin"],
            "PREFLIGHT_SHARED_BUNDLE_BINDING")
    manifest, _ = read_pinned(root / "manifest.json", bundle["manifest_pin"])
    observed = instant(bundle["observed_at"])
    require(manifest["schema_version"] == "qtrade.personal-p3-forward-raw-inputs.v1"
            and manifest["live_trading_enabled"] is False and manifest["historical_pit_certified"] is False
            and manifest["sessions"][-1] == prior and manifest["observed_at"] == bundle["observed_at"]
            and local_time(prior, 15) <= observed <= context["ready_at"] <= now,
            "PREFLIGHT_SHARED_CLOSE_CLOCK_OR_SESSION")
    daily, files = manifest["daily_files"], manifest["files"]
    require(sorted(daily) == manifest["instruments"] and bool(daily)
            and len(set(daily.values())) == len(daily) and set(daily.values()) <= files.keys(),
            "PREFLIGHT_SHARED_RAW_FILESET")
    for name, pin in files.items():
        candidate = root / name
        require(candidate.resolve() == candidate and candidate.is_relative_to(root)
                and candidate.stat().st_size == pin["bytes"] and sha256(candidate) == pin["sha256"],
                f"PREFLIGHT_SHARED_RAW_FILE_CHANGED:{name}")
    observed_names, expected_names = manifest["actual_observed_symbols"], manifest["expected_symbols"]
    require(type(observed_names) is type(expected_names) is int and 0 < observed_names <= expected_names,
            "PREFLIGHT_SHARED_COVERAGE_COUNTERS")
    return {"manifest_sha256": bundle["manifest_pin"], "raw_files_verified": len(files),
            "session": prior, "observed_at": bundle["observed_at"],
            "observed_symbols": observed_names, "expected_symbols": expected_names}


def verify_fit_prefix(assembly, common, common_pin, roots):
    from assemble_h10_native_pair import FOLDS, paired_models
    from qtrade.research.personal.contract import digest
    from qtrade.research.personal_source_observations import read_pinned

    archived = assembly["reference_m4"]
    base, _ = read_pinned(path_of(archived["request_path"]), archived["request_sha256"])
    prep, _ = read_pinned(path_of(base["preparation_root"]) / "market-preparation.json", base["preparation_sha256"])
    day_axis = prep["calendar"]
    sessions = assembly["execution_sessions"]
    first = day_axis.index(sessions[0])
    require(first > 0 and sessions == day_axis[first:first + 440], "PREFLIGHT_ORIGINAL_HISTORICAL_AXIS")
    paths, receipts, order = paired_models(common, common_pin, day_axis, *roots, digest)
    require(receipts == assembly["common_fit_fingerprints"] and order == assembly["feature_order"],
            "PREFLIGHT_NATIVE_FIT_RECEIPTS_DIFFER_FROM_ASSEMBLY")
    for arm, directories in paths.items():
        for fold, directory, row in zip(FOLDS, directories, receipts, strict=True):
            folder = path_of(directory)
            fit, _ = read_pinned(folder / "result.json", row["fit_result_sha256"][arm])
            require(sha256(folder / "model/model.txt") == fit["model_sha256"]
                    and sha256(folder / "predictions.parquet") == fit["predictions_sha256"],
                    f"PREFLIGHT_FIT_PAYLOAD_CHANGED:{fold}:{arm}")
    return receipts


def verify_same_inputs(first, second):
    common = ("data_pin", "ready_at", "candidate_input_sha256", "eligibility_sha256",
              "market_sha256", "risk_context_sha256", "risk_source_sha256", "risk_available_at")
    require(all(first[key] == second[key] for key in common), "PREFLIGHT_SIGNALS_HAVE_DIFFERENT_SHARED_INPUTS")


def verify_predictions(signal, scored, *, reason="PREFLIGHT_FROZEN_H10_PREDICTIONS_CHANGED"):
    eligible = sorted((row for row in scored if row["state"] == "ELIGIBLE"),
                      key=lambda row: (-row["score"], row["instrument"]))
    ranks = {row["instrument"]: index for index, row in enumerate(eligible, 1)}
    predictions = [{**row, "rank": ranks.get(row["instrument"])} for row in scored]
    require(signal["predictions"] == predictions, reason)


def verify_m4_predictions(signal, candidates):
    from qtrade.research import personal_p4_forward as p4

    request = {"model": signal["model"], "features": signal["feature_input"], "source": signal["source"]}
    verify_predictions(signal, p4.predict_frozen(request, candidates), reason="PREFLIGHT_FROZEN_M4_PREDICTIONS_CHANGED")


def verify_registration(protocol, protocol_pin, parent, proof, signals, window, admission, admission_pin, now):
    from qtrade.research import personal_p3_paper as paper
    from qtrade.research.personal.contract import digest
    from run_forward_pair import POLICY, _require_admission, require_frozen_real_drawdown
    from validate_forward_pair import BASE_ROLES, FORMAL_LABEL_SCOPE_SHA256, PROTOCOL_SCHEMA, ROLES, instant

    execution = window["execution_session"]
    require(protocol["schema_version"] == PROTOCOL_SCHEMA and protocol["evidence_kind"] == proof.evidence_kind == "REAL"
            and protocol["start_session"] == execution and instant(protocol["frozen_at"]) <= now
            and protocol["label_scope_sha256"] == FORMAL_LABEL_SCOPE_SHA256,
            "PREFLIGHT_FROZEN_REAL_PROTOCOL")
    account_ids = protocol["account_ids"]
    require(set(account_ids) == set(ROLES) and len(set(account_ids.values())) == len(ROLES)
            and all(isinstance(value, str) and value.strip() for value in account_ids.values())
            and all(re.fullmatch(r"personal-long-term-[a-z0-9-]{4,68}", account_ids[role]) for role in BASE_ROLES),
            "PREFLIGHT_DISTINCT_INDEPENDENT_ACCOUNT_IDENTITIES")
    terms = paper.make_execution_contract(parent, policy=POLICY).descriptor()
    terms_pin = digest(terms)
    require(protocol["matching_terms_sha256"] == terms_pin and protocol["max_positions"] == POLICY.slots
            and terms["initial_cash_cny"] == "30000"
            and terms["max_positive_positions"] == POLICY.slots
            and terms["rebalance_sessions"] == POLICY.review_interval_sessions
            and terms["risk"]["drawdown_budget"] == "0.10", "PREFLIGHT_FROZEN_EXECUTION_TERMS")
    require_frozen_real_drawdown(terms["risk"])
    models = {role: paper._public_model(signal) for role, signal in signals.items()}
    require(models["baseline"] != models["candidate"], "PREFLIGHT_MODELS_MUST_DIFFER")
    for role, model in models.items():
        require(protocol[f"{role}_strategy_sha256"] == digest({"model": model, "policy": POLICY.descriptor()}),
                f"PREFLIGHT_FROZEN_MODEL_STRATEGY:{role}")
    _require_admission(protocol, models, admission, admission_pin)
    return {"protocol_sha256": protocol_pin, "execution_contract_sha256": terms_pin,
            "account_ids": account_ids, "model_training_ids": {role: m["training_id"] for role, m in models.items()}}


def inspect_request(request, request_pin, *, reserved_root=None):
    """Return the read-only report and the exact validated inputs for registration."""
    from forward_day_input_pins import load_calendar_proof
    from forward_pair_seal import validate_signal
    from forward_regulatory_schedule import regulatory_schedule
    from score_h10_forward import POLICY_ID, _pending_label, _qualify_baseline, bind_model, predict_saved
    from qtrade.research import personal_forward_signals as forward
    from qtrade.research.personal.contract import digest
    from qtrade.research.personal.regulatory_risk import RegulatoryGuard
    from validate_forward_pair import instant, seal

    require(request["schema_version"] == SCHEMA and set(request) == {"schema_version", *FILE_REFS, *PATHS},
            "PREFLIGHT_REQUEST_FIELDS")
    references = {}
    for ref_name in FILE_REFS:
        ref = request[ref_name]
        require(type(ref) is dict and set(ref) == {"path", "sha256"}, "PREFLIGHT_PINNED_FILE_REFERENCE_REQUIRED")
        references[ref_name] = (path_of(ref["path"]), seal(ref["sha256"]))
    roots = {name: path_of(request[name]) for name in PATHS}
    proof_path, proof_pin = references["calendar_proof"]
    proof = load_calendar_proof(proof_path, proof_pin)
    window = next_window(proof.sessions, now_utc())
    window_binding = {"window": window, "request_sha256": request_pin, "calendar_proof_sha256": proof.proof_sha256}
    if window["state"] != "WINDOW_OPEN":
        return {"state": window["state"], **window_binding}, None
    missing = [{"input": name, "path": str(path), "expected_sha256": pin}
               for name, (path, pin) in references.items() if not path.is_file()]
    for name in ("first_fit_root", "remaining_fit_root"):
        if not roots[name].is_dir():
            missing.append({"input": name, "path": str(roots[name]), "expected_sha256": None})
    if missing:
        return {"state": "WAITING_REAL_INPUTS", **window_binding, "missing": missing}, None

    require(references["parent_contract"][1] == P4_PARENT_SHA256, "PREFLIGHT_FROZEN_P4_PARENT_CONTRACT_REQUIRED")
    pair_root = roots["pair_root"]
    require((not pair_root.exists() or pair_root == reserved_root)
            and not any((parent / "account.sqlite3").exists() for parent in pair_root.parents),
            "PREFLIGHT_NEW_INDEPENDENT_PAIR_ROOT_REQUIRED")
    require(all(not roots["pair_root"].is_relative_to(root) and not root.is_relative_to(roots["pair_root"])
                for root in (roots["first_fit_root"], roots["remaining_fit_root"],
                             references["shared_close_bundle"][0].parent)), "PREFLIGHT_PAIR_ROOT_INPUT_OVERLAP")
    baseline = read_ref(request["baseline_signal"])
    candidate = read_ref(request["candidate_signal"])
    calendar = list(proof.sessions)
    execution, prior = window["execution_session"], window["signal_session"]
    decision_calendar = forward.calendar_sessions(read_ref(baseline["calendar_input"]))
    require(decision_calendar == calendar[:len(decision_calendar)] and execution in decision_calendar,
            "PREFLIGHT_ORIGINAL_SIGNAL_CALENDAR_PREFIX")
    offset = calendar.index(execution)
    first, numeric_runtime = _qualify_baseline(baseline, decision_calendar)
    second = validate_signal(candidate, prior, execution, calendar[max(0, offset - 60):offset], "REAL")
    require(baseline["effective_session"] == execution and baseline["source"]["last_expected_close"] == prior,
            "PREFLIGHT_BASELINE_IS_NOT_THE_NEXT_PROSPECTIVE_WINDOW")
    verify_same_inputs(first, second)
    require(candidate["source"] == baseline["source"], "PREFLIGHT_SIGNALS_HAVE_DIFFERENT_SHARED_INPUTS")
    for name, pin in baseline["source"]["used_inputs"].items():
        require(sha256(path_of(name)) == pin, "PREFLIGHT_PINNED_SIGNAL_SOURCE_CHANGED")
    shared = verify_shared_close(read_ref(request["shared_close_bundle"]), references["shared_close_bundle"][0],
                                 baseline["source"]["data_root"], prior, first, now_utc())
    schedule = regulatory_schedule({execution: baseline["risk_observation"]}, "REAL")
    guard = RegulatoryGuard(schedule, calendar, [execution])

    admission = read_ref(request["historical_economics"])
    common = read_ref(request["common_folds"])
    assembly = read_ref(request["historical_assembly"])
    model, fit = bind_model(*references["historical_economics"], references["historical_assembly"][0],
                            references["common_folds"][0], roots["remaining_fit_root"] / "2026Q4-h10/result.json",
                            baseline["model"]["feature_definition"])
    model_receipts = verify_fit_prefix(assembly, common, references["common_folds"][1],
                                     (roots["first_fit_root"], roots["remaining_fit_root"]))
    native_request = {
        "schema_version": forward.SCHEMA, "policy_id": POLICY_ID, "decision_session": execution, "model": model,
        "features": baseline["feature_input"], "candidates": baseline["candidate_input"],
        "calendar": baseline["calendar_input"], "source": baseline["source"],
        "paired_baseline_sha256": references["baseline_signal"][1],
    }
    require(candidate["evidence_kind"] == "REAL" and candidate["key"]["policy_id"] == POLICY_ID
            and candidate["request_binding"] == digest(native_request)
            and candidate["model"] == model and candidate["label"] == _pending_label(decision_calendar, prior, execution)
            and all(candidate[key] == baseline[key] for key in
                    ("calendar_input", "feature_input", "candidate_input", "risk_observation", "market_filter_observation")),
            "PREFLIGHT_CANDIDATE_IS_NOT_FROZEN_H10_SIGNAL")
    candidates = read_ref(native_request["candidates"])
    verify_m4_predictions(baseline, candidates)
    verify_predictions(candidate, predict_saved(native_request, candidates, fit, numeric_runtime))

    protocol = read_ref(request["protocol"])
    parent = read_ref(request["parent_contract"])
    signals = {"baseline": baseline, "candidate": candidate}
    registration = verify_registration(protocol, references["protocol"][1], parent, proof, signals,
                                       window, admission, references["historical_economics"][1], now_utc())
    finished = now_utc()
    deadline = instant(window["seal_deadline_at"])
    require(max(first["decision_available_at"], second["decision_available_at"], first["risk_available_at"])
            <= finished < deadline and next_window(proof.sessions, finished) == window,
            "PREFLIGHT_PAST_PROSPECTIVE_JOINT_CUTOFF")
    return {
        "state": "PREFLIGHT_PASS", **window_binding, "verified_at": finished.isoformat(),
        "inputs": {name: request[name] for name in FILE_REFS},
        "pair_root": str(roots["pair_root"]), "shared_close": shared,
        "historical_fit_receipts_verified": 2 * len(model_receipts), "h10_training_id": fit["training_id"],
        "frozen_m4_scores_verified": len(baseline["predictions"]),
        "frozen_h10_scores_verified": len(candidate["predictions"]),
        "risk_archive_sha256": first["risk_source_sha256"], "prospective_regulatory_guard_id": guard.identity,
        "registration_descriptor": registration,
    }, {"proof": proof, "protocol": protocol, "parent": parent, "signals": signals, "admission": admission}


def verify_request(request, request_pin):
    return inspect_request(request, request_pin)[0]


def activate_repo(repo):
    source = path_of(str(repo))
    study = source / "scripts/personal_profit_program/long_term"
    require((study / "audit_h10_native_pair.py").is_file() and (study / "forward/run_forward_pair.py").is_file(),
            "PREFLIGHT_QTRADE_STUDY_SOURCE_REQUIRED")
    paths = [str(study / "forward"), str(study), str(source / "src"), str(source)]
    sys.path[:0] = [value for value in paths if value not in sys.path]


def write_receipt(output, result):
    from qtrade.research.personal_source_observations import publish_once

    receipt = {"schema_version": SCHEMA, "observed_at": now_utc().isoformat(), "evidence_kind": "REAL",
               **result, "accounts_initialized": False, "joint_seal_created": False,
               "new_model_fit_count": 0, "live_trading_enabled": False}
    require(output.parent.is_dir() and not output.exists()
            and not any((parent / "account.sqlite3").is_file() for parent in output.parents),
            "PREFLIGHT_NEW_RECEIPT_REQUIRED")
    require(publish_once(output, receipt) == receipt, "PREFLIGHT_RECEIPT_NAME_CONFLICT")
    print(receipt["state"], output)
    return {"PREFLIGHT_PASS": 0, "PREFLIGHT_REJECTED": 2}.get(receipt["state"], 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    activate_repo(args.repo)
    output = path_of(str(args.output))
    require(not output.exists(), "PREFLIGHT_NEW_RECEIPT_REQUIRED")
    try:
        require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE_REQUIRED")
        request = read_ref({"path": str(args.request), "sha256": args.request_sha256})
        result = verify_request(request, args.request_sha256)
    except (OSError, ValueError, KeyError, TypeError, IndexError, ImportError, ArithmeticError, RuntimeError) as error:
        result = {"state": "PREFLIGHT_REJECTED", "reason": str(error)}
    return write_receipt(output, result)


if __name__ == "__main__":
    raise SystemExit(main())
