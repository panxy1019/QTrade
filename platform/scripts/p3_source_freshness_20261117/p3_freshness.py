"""P08 source-only adapter around the frozen P3 daily tick.

Reuse audit: source-v9 owns collection, per-security UNKNOWN, materialization,
inference and settlement. DATA v4 owns the existing one-symbol RAW readiness
probe. This adapter reads its accepted evidence and performs no vendor probe.
The readiness predicate is adapted from natural_daily_window_20261109's
classify_readiness using the source-v9 dynamic_pool primitives already present.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from hashlib import sha256
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def pin(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def require(condition, code):
    if not condition:
        raise ValueError(code)


def aware(value):
    result = datetime.fromisoformat(value)
    require(result.tzinfo is not None, "P3_READINESS_AWARE_CLOCK")
    return result


def verify_accepted(path, plan, day, now, pool):
    """Verify the immutable DATA acceptance chain for this exact session."""
    accepted = read(path)
    expected = plan["data_plan_sha256"]
    require(accepted["plan_sha256"] == expected and accepted["target_day"] == day,
            "P3_READINESS_ACCEPTED_BINDING")
    result_path = Path(accepted["probe_result"])
    folder = result_path.parent
    require(result_path.name == "result.json" and folder.parent == path.parent
            and folder.name.isdigit(), "P3_READINESS_RESULT_PATH")
    outcome_path = folder / "outcome.json"
    source_path = folder / "source.json"
    grant_path = folder / "vendor-grants/001.json"
    require(pin(result_path) == accepted["probe_result_sha256"]
            and pin(outcome_path) == accepted["outcome_sha256"],
            "P3_READINESS_RESULT_PIN")
    result, outcome, source, grant = (read(item) for item in
                                    (result_path, outcome_path, source_path, grant_path))
    require(result["state"] == "FRESH_TARGET_DAY_SOURCE_READY"
            and result["plan_sha256"] == expected and result["target_day"] == day
            and result["slot"] == int(folder.name), "P3_READINESS_RESULT_BINDING")
    require(pin(source_path) == accepted["source_sha256"] == result["source_sha256"],
            "P3_READINESS_SOURCE_PIN")
    require(outcome["state"] == "COMPLETED" and outcome["returncode"] == 0
            and outcome["live_group"] == [], "P3_READINESS_OUTCOME")
    require(pin(grant_path) == outcome["vendor_grant_sha256"]
            == result["vendor_grant_sha256"], "P3_READINESS_GRANT_PIN")
    require(grant["schema"] == "qtrade.data-vendor-queue-grant.v1"
            and grant["state"] == "VENDOR_LEASE_GRANTED" and grant["phase"] == "READINESS"
            and grant["plan_sha256"] == expected and grant["target_day"] == day
            and grant["vendor_calls_before_grant"] == 0, "P3_READINESS_GRANT_BINDING")
    closed = aware(day + "T16:30:00+08:00")
    require(closed <= aware(grant["granted_at"]) <= aware(source["query_started_at"])
            <= aware(source["observed_at"]) <= aware(outcome["observed_at"]) <= now,
            "P3_READINESS_CLOCK_ORDER")
    pool.verify_fragments(folder, source)
    pool._source_rows(source, code="sh.600000", start=day, end=day, adjustflag="3")
    require(len(source["rows"]) == 1 and source["rows"][0]["date"] == day
            and pool.valid_bar(source["rows"][0]), "P3_READINESS_FRESH_BAR")
    return {
        "state": "FRESH_TARGET_DAY_SOURCE_READY", "target_day": day,
        "plan_sha256": expected, "source_observed_at": source["observed_at"],
        "accepted": str(path), "accepted_sha256": pin(path),
        "probe_result_sha256": pin(result_path), "source_sha256": pin(source_path),
        "outcome_sha256": pin(outcome_path), "vendor_grant_sha256": pin(grant_path),
    }


def readiness(plan, day, now, pool):
    """Accept exact-day evidence across DATA restarts under the frozen plan."""
    case = Path(plan["data_case"])
    require(pin(case / "plan.json") == plan["data_plan_sha256"], "P3_DATA_PLAN_PIN")
    candidates = sorted((case / "generations").glob("*/readiness/" + day + "/accepted.json"))
    failures = []
    for path in reversed(candidates):
        try:
            return verify_accepted(path, plan, day, now, pool)
        except (OSError, ValueError, KeyError, TypeError) as error:
            failures.append({"accepted": str(path), "error_type": type(error).__name__})
    return {"state": "WAITING_SOURCE", "target_day": day,
            "reason": "DATA_FRESH_TARGET_DAY_ACCEPTANCE_PENDING",
            "rejected_acceptances": failures}


class SourceWaiting(ValueError):
    pass


def retain_unknown_records(root, evidence_root, day):
    """Keep the exact previous UNKNOWN bytes before the original collector retries."""
    for path in (root / "collection" / day).glob("*.json"):
        data = path.read_bytes()
        if json.loads(data)["state"] != "UNKNOWN":
            continue
        digest = sha256(data).hexdigest()
        target = Path(evidence_root) / day / "unknown-records" / path.stem / (digest + ".json")
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with target.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError:
            require(target.read_bytes() == data, "P3_UNKNOWN_ARCHIVE_PIN")


def tick(config, plan, daily, pool, *, collector=None, **tick_options):
    """Keep the original tick and gate its source collector before vendor use."""
    blocked = []
    collect = collector or daily.collect_batch

    def collect_ready(config, root, bootstrap, day):
        if day >= plan["effective_session"]:
            proof = readiness(plan, day, daily.clock_now(), pool)
            if proof["state"] != "FRESH_TARGET_DAY_SOURCE_READY":
                blocked.append(proof)
                raise SourceWaiting("P3_FRESH_TARGET_SOURCE_NOT_READY")
            evidence = Path(plan["evidence_root"]) / day / "readiness-used.json"
            if not evidence.exists():
                daily.publish_once(evidence, proof)
            retain_unknown_records(root, plan["evidence_root"], day)
        progress = collect(config, root, bootstrap, day)
        if day < plan["effective_session"]:
            return progress
        stock_observed = sum(progress["records"].get(code, {}).get("state") == "OBSERVED"
                             for code in bootstrap["instruments"])
        if stock_observed == 0:
            blocked.append({"state": "WAITING_SOURCE", "target_day": day,
                            "reason": "P3_CURRENT_DAY_RAW_HFQ_OBSERVATIONS_PENDING",
                            "attempted_symbols": progress["attempted"],
                            "observed_symbols": progress["observed"],
                            "observed_stock_symbols": 0, "total_symbols": progress["total"]})
            raise SourceWaiting("P3_CURRENT_DAY_OBSERVATIONS_NOT_READY")
        return progress

    result = daily.tick(config, collector=collect_ready, **tick_options)
    if blocked:
        result.update(state="WAITING_SOURCE", reason=blocked[-1]["reason"],
                      source_readiness=blocked[-1])
        result.pop("error_type", None)
        for name in ("attempted_symbols", "observed_symbols", "total_symbols"):
            if name in blocked[-1]:
                result[name] = blocked[-1][name]
        daily._write(Path(config["runtime_root"]) / "status.json", result)
        daily._write(Path(plan["evidence_root"]) / blocked[-1]["target_day"]
                     / "waiting-status.json", result)
    return result
