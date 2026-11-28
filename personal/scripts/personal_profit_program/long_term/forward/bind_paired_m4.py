"""Bind a published P4 M4 decision and actual regulatory evidence for joint PAPER use."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def bind(args):
    from score_h10_forward import _qualify_baseline, load_actual_risk
    from validate_forward_pair import seal
    from qtrade.research import personal_forward_signals as forward
    from qtrade.research.personal_source_observations import clock_now, digest, publish_once, read_pinned, require, safe_path

    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")
    native_path = safe_path(args.p4_decision)
    native, _ = read_pinned(native_path, seal(args.p4_decision_sha256))
    require(native.get("schema_version") == forward.SCHEMA and native.get("state") == "READY"
            and native.get("market_filter_observation") is not None
            and all(native.get(key) is None for key in ("evidence_kind", "risk_observation", "paired_baseline_source"))
            and native["content_hash"] == digest({key: value for key, value in native.items() if key != "content_hash"}),
            "H10_PUBLISHED_P4_DECISION_REQUIRED")
    calendar = native["calendar_input"]
    sessions = forward.calendar_sessions(read_pinned(Path(calendar["path"]), calendar["sha256"])[0])
    deadline = forward.session_time(native["effective_session"], 9, 15)
    original = {"path": str(native_path), "sha256": args.p4_decision_sha256}
    output = safe_path(args.output)
    risk_root = safe_path(args.risk_root)
    protected = (args.repo, args.study_scripts, native_path.parent, risk_root, Path(native["source"]["data_root"]))
    require(not any(output.is_relative_to(path.resolve()) for path in protected), "H10_OUTPUT_MUST_BE_ISOLATED")

    def validate(record):
        _qualify_baseline(record, sessions)
        risk = record["risk_observation"]
        require(record["paired_baseline_source"] == original
                and risk["sha256"] == args.risk_sha256
                and Path(risk["source_path"]).parent == risk_root
                and forward.timestamp(record["decision_available_at"]) < deadline, "H10_PAIRED_BASELINE_RETRY_BINDING")
        return record

    if output.exists():
        return validate(read_pinned(output)[0])
    require(clock_now() < deadline, "H10_JOINT_SEAL_DEADLINE")
    evidence = load_actual_risk(risk_root, args.risk_sha256)
    observed_at = clock_now().isoformat()
    body = {**native, "evidence_kind": "REAL", "paired_baseline_source": original,
            "decision_available_at": observed_at,
            "risk_observation": {"signal_session": native["source"]["last_expected_close"],
                                 "available_at": observed_at, "sha256": evidence.expected_sha256,
                                 "source_path": str(evidence.path), "evidence_id": evidence.identity}}
    body.pop("content_hash")
    record = validate({**body, "content_hash": digest(body)})
    require(clock_now() < deadline, "H10_JOINT_SEAL_DEADLINE")
    return validate(publish_once(output, record))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "study-scripts", "p4-decision", "risk-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("p4-decision", "risk"):
        parser.add_argument("--" + name + "-sha256", required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(args.repo.resolve() / "src"),
                    str(args.study_scripts.resolve() / "forward")]
    try:
        result = bind(args)
    except (OSError, KeyError, TypeError, ValueError, IndexError, ArithmeticError, ImportError) as error:
        parser.exit(2, str(error) + "\n")
    from qtrade.research.personal_source_observations import read_pinned

    _, pin = read_pinned(args.output)
    print(json.dumps({"state": result["state"], "path": str(args.output.resolve()), "sha256": pin,
                      "effective_session": result["effective_session"], "content_hash": result["content_hash"]}))


if __name__ == "__main__":
    main()
