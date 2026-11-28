"""Read-only forward cross-sectional Rank IC from frozen personal PAPER intents.

Reuse audit. The observation reader supplies digest-checked SQLite snapshots and
the original HFQ endpoint reader. The daily reader selects the already published
shared bundle. This module aggregates frozen cohorts and writes an independent
research report without invoking training, collection or portfolio execution.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Any

from qtrade.research.personal.contract import digest
from qtrade.research.personal_p3_daily import last_closed
from qtrade.research.personal_p3_paper import ACCOUNT_ID, CANDIDATE_ACCOUNT_ID
from qtrade.research.personal_p4_daily import load_config, shared_bundle
from qtrade.research.personal_p4_observation import _mature_label, account_read_only
from qtrade.research.personal_source_observations import clock_now, read_pinned, require, safe_path

SCHEMA = "qtrade.personal-p4-forward-signal-diagnostics.v1"
FIELDS = (
    "account_id", "account_config_id", "intent_id", "signal_session", "execution_session",
    "entry_session", "endpoint_session", "evaluation_asof", "cohort",
    "risk_accepts_new_at_decision", "risk_group", "cohort_count", "valid_pairs",
    "missing_label_count", "not_matured_label_count", "invalid_score_count",
    "rank_ic", "rank_ic_reason", "missing_label_reasons", "history_sha256",
)


def _finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _rank_ic(pairs: list[tuple[float, float]]) -> tuple[float | None, str | None]:
    import pandas as pd

    if len(pairs) < 2:
        return None, "INSUFFICIENT_VALID_PAIRS"
    frame = pd.DataFrame(pairs, columns=["score", "label"])
    if frame["score"].nunique() < 2:
        return None, "CONSTANT_SCORES"
    if frame["label"].nunique() < 2:
        return None, "CONSTANT_LABELS"
    ranked = frame.rank(method="average")
    value = float(ranked["score"].corr(ranked["label"]))
    return (value, None) if math.isfinite(value) else (None, "RANK_CORRELATION_UNDEFINED")


def diagnose_snapshot(
    snapshot: dict[str, Any], history_files: dict[str, Any], as_of: str,
    *, history_cache: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Freeze cohort membership before requesting any mature endpoint prices."""
    require(date.fromisoformat(as_of).isoformat() == as_of, "P4_SIGNAL_DIAGNOSTIC_ASOF")
    cache = {} if history_cache is None else history_cache
    config = snapshot["config"]
    calendar = config["calendar"]
    offsets = {day: index for index, day in enumerate(calendar)}
    decisions = {row["session"]: row for row in
                 (snapshot["state"].get("checkpoint") or {}).get("decisions", [])}
    rows = []
    for intent in sorted(snapshot["intents"], key=lambda value: value["signal_session"]):
        signal = intent["signal_session"]
        if signal > as_of:
            continue
        require(signal in offsets, "P4_SIGNAL_DIAGNOSTIC_SIGNAL_CALENDAR")
        predictions = intent["predictions"]
        scores = {row["instrument"]: row for row in predictions}
        eligible = intent["ranked_eligible_instruments"]
        require(len(scores) == len(predictions) and len(eligible) == len(set(eligible))
                and set(eligible) <= set(scores), "P4_SIGNAL_DIAGNOSTIC_FROZEN_COHORT")
        cohorts = (("ALL_SCORED", list(scores)), ("FROZEN_ELIGIBLE", list(eligible)))
        offset = offsets[signal]
        entry = calendar[offset + 1] if offset + 1 < len(calendar) else None
        endpoint = calendar[offset + 6] if offset + 6 < len(calendar) else None
        maturity_reason = ("CALENDAR_ENDPOINT_UNKNOWN" if endpoint is None
                           else "ENDPOINT_NOT_OBSERVED" if endpoint > as_of else None)
        labels = {}
        if maturity_reason is None:
            for code in scores:
                try:
                    labels[code] = _mature_label(code, entry, endpoint, history_files, cache)
                except FileNotFoundError:
                    labels[code] = {"gross_h5_return": None,
                                    "unavailable_reason": "HISTORY_FILE_UNAVAILABLE"}
        risk = decisions.get(intent["execution_session"], {}).get("risk_accepts_new")
        risk_group = ("ACCEPTS_NEW_RISK" if risk is True else
                      "BLOCKS_NEW_RISK" if risk is False else "DECISION_UNOBSERVED")
        for cohort, members in cohorts:
            pairs, pins = [], {}
            missing, invalid_scores = Counter(), 0
            for code in members:
                score = _finite(scores[code].get("score"))
                invalid_scores += score is None
                label = labels.get(code, {})
                gross = _finite(label.get("gross_h5_return"))
                if label.get("history_sha256") is not None:
                    pins[code] = label["history_sha256"]
                if gross is None:
                    missing[maturity_reason or label.get("unavailable_reason")
                            or "NONFINITE_GROSS_RETURN"] += 1
                if score is not None and gross is not None:
                    pairs.append((score, gross))
            ic, reason = _rank_ic(pairs)
            if not members:
                reason = "EMPTY_COHORT"
            elif maturity_reason is not None:
                reason = maturity_reason
            rows.append({
                "account_id": config["account_id"], "account_config_id": digest(config),
                "intent_id": intent["intent_id"], "signal_session": signal,
                "execution_session": intent["execution_session"], "entry_session": entry,
                "endpoint_session": endpoint, "evaluation_asof": as_of, "cohort": cohort,
                "risk_accepts_new_at_decision": risk, "risk_group": risk_group,
                "cohort_count": len(members), "valid_pairs": len(pairs),
                "missing_label_count": sum(missing.values()),
                "not_matured_label_count": len(members)
                if maturity_reason == "ENDPOINT_NOT_OBSERVED" else 0,
                "invalid_score_count": invalid_scores, "rank_ic": ic, "rank_ic_reason": reason,
                "missing_label_reasons": dict(missing), "history_sha256": pins,
            })
    require(len({(row["signal_session"], row["cohort"]) for row in rows}) == len(rows),
            "P4_SIGNAL_DIAGNOSTIC_DUPLICATE_SIGNAL")
    return rows


def _summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["account_id"], row["cohort"], row["risk_group"])].append(row)
    result = []
    for (account, cohort, risk), group in sorted(grouped.items()):
        values = [row["rank_ic"] for row in group if row["rank_ic"] is not None]
        result.append({
            "account_id": account, "cohort": cohort, "risk_group": risk,
            "signal_days": len(group), "defined_ic_days": len(values),
            "valid_pairs": sum(row["valid_pairs"] for row in group),
            "missing_label_count": sum(row["missing_label_count"] for row in group),
            "mean_daily_rank_ic": math.fsum(values) / len(values) if values else None,
        })
    return result


def analyze_forward(config_path: Path, config_sha256: str, output: Path) -> dict[str, Any]:
    """Analyze both accounts against the latest actually closed shared snapshot."""
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")
    _, config_pin = read_pinned(config_path, config_sha256)
    config = load_config(config_path)
    source = safe_path(Path(config["source_daily_root"]))
    source_state, state_pin = read_pinned(source / "state.json")
    as_of = source_state["last_session"]
    closed = last_closed(config["sessions"], clock_now())
    require(as_of in config["sessions"] and closed is not None and as_of <= closed,
            "P4_SIGNAL_DIAGNOSTIC_FUTURE_SOURCE")
    bundle = shared_bundle(source, as_of)
    manifest_path = Path(bundle["root"]) / "manifest.json"
    read_pinned(manifest_path, bundle["manifest_pin"])
    files = {code.replace(".", "").upper(): path
             for code, path in bundle["history_files"].items()}
    require(len(files) == len(bundle["history_files"]), "P4_SIGNAL_DIAGNOSTIC_HISTORY_SYMBOLS")
    output = safe_path(output)
    roots = [source, Path(config["control_paper_root"]).resolve(),
             Path(config["paper_root"]).resolve()]
    require(not output.exists() and all(not output.is_relative_to(root) for root in roots),
            "P4_SIGNAL_DIAGNOSTIC_NEW_DISJOINT_OUTPUT")
    rows, cache, snapshots = [], {}, {}
    for expected, root in ((ACCOUNT_ID, roots[1]), (CANDIDATE_ACCOUNT_ID, roots[2])):
        snapshot = account_read_only(root)
        require(snapshot["config"]["account_id"] == expected, "P4_SIGNAL_DIAGNOSTIC_ACCOUNT_ID")
        snapshots[expected] = {"snapshot_sha256": digest(snapshot),
                               "account_config_id": digest(snapshot["config"]),
                               "checkpoint_id": snapshot["state"].get("checkpoint_id")}
        rows.extend(diagnose_snapshot(snapshot, files, as_of, history_cache=cache))
    used = {code: {"path": str(files[code]), "sha256": values[1]}
            for code, values in sorted(cache.items())}
    for reference in used.values():
        require(sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"],
                "P4_SIGNAL_DIAGNOSTIC_HISTORY_CHANGED")
    read_pinned(config_path, config_pin)
    read_pinned(manifest_path, bundle["manifest_pin"])
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()
    for row in rows:
        writer.writerow({**row, **{key: json.dumps(row[key], sort_keys=True, separators=(",", ":"))
                                  for key in ("missing_label_reasons", "history_sha256")}})
    content = stream.getvalue().encode("utf-8")
    body = {
        "schema_version": SCHEMA, "state": "COMPLETED", "evaluation_asof": as_of,
        "source_available_at": bundle["observed_at"],
        "config": {"path": str(config_path.resolve()), "sha256": config_pin},
        "source_state_sha256": state_pin, "source_manifest_sha256": bundle["manifest_pin"],
        "account_snapshots": snapshots, "rows": rows, "summary": _summary(rows),
        "history_inputs": used, "csv_sha256": sha256(content).hexdigest(),
        "label": "HFQ_OPEN(t+6)/HFQ_OPEN(t+1)-1",
        "correlation": "SPEARMAN_AVERAGE_TIES_MINIMUM_TWO_NONCONSTANT_VALID_PAIRS",
        "aggregation": "DAILY_EQUAL_MEAN_OVERLAPPING_H5_WINDOWS",
        "model_fit_count": 0, "processor_fit_count": 0, "new_economic_paths": 0,
        "live_trading_enabled": False, "broker_orders_enabled": False,
        "online_auto_retraining": False,
    }
    result = {**body, "analysis_id": digest(body)}
    output.mkdir(parents=True)
    (output / "rank-ic-daily.csv").write_bytes(content)
    (output / "result.json").write_text(
        json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result
