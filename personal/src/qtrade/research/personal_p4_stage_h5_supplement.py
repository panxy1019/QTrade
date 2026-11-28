"""Evaluate pending H5 endpoints for one published P4 twenty-session report."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

from qtrade.research.personal.contract import digest
from qtrade.research.personal_forward_signals import session_time
from qtrade.research.personal_p3_paper import ACCOUNT_ID, CANDIDATE_ACCOUNT_ID
from qtrade.research.personal_p4_daily import load_config, shared_bundle
from qtrade.research.personal_p4_observation import _daily, _signals, account_read_only
from qtrade.research.personal_p4_signal_diagnostics import _summary, diagnose_snapshot
from qtrade.research.personal_p4_stage_report import SCHEMA as STAGE_SCHEMA
from qtrade.research.personal_p4_stage_report import _add_benchmark, _heads, _risk_group
from qtrade.research.personal_source_observations import clock_now, read_pinned, require, safe_path

SCHEMA = "qtrade.personal-p4-stage-h5-supplement.v1"
WAITING = "ENDPOINT_NOT_OBSERVED"
HEAD_ID = ("account_id", "intent_id", "top_n", "rank", "instrument")
HEAD_LABEL = (
    "maturity",
    "unavailable_reason",
    "entry_hfq_open",
    "endpoint_hfq_open",
    "gross_h5_return",
    "history_sha256",
)
BENCHMARK_LABEL = ("benchmark_h5_status", "benchmark_gross_h5", "head_minus_benchmark_gross_h5")
IC_ID = ("account_id", "intent_id", "cohort")
IC_LABEL = (
    "valid_pairs",
    "missing_label_count",
    "not_matured_label_count",
    "rank_ic",
    "rank_ic_reason",
    "missing_label_reasons",
    "history_sha256",
)
ACCOUNTS = {ACCOUNT_ID: "control_paper_root", CANDIDATE_ACCOUNT_ID: "paper_root"}


def _index(
    rows: list[dict[str, Any]], fields: tuple[str, ...]
) -> dict[tuple[Any, ...], dict[str, Any]]:
    result = {tuple(row[field] for field in fields): row for row in rows}
    require(len(result) == len(rows), "P4_H5_SUPPLEMENT_DUPLICATE_ROWS")
    return result


def _validate_prefix(base: dict[str, Any], snapshots: dict[str, Any], sessions: list[str]) -> None:
    start, end = base["candidate_start_session"], base["candidate_stage_end"]
    candidate_days = snapshots[CANDIDATE_ACCOUNT_ID]["state"]["completed_sessions"][:20]
    require(
        start in sessions
        and end in sessions
        and candidate_days == sessions[sessions.index(start) : sessions.index(end) + 1]
        and len(candidate_days) == 20,
        "P4_H5_SUPPLEMENT_CONFIRMED_PREFIX",
    )
    original = _index(base["daily_sessions"], ("account_id", "session"))
    require(
        set(original) == {(account, day) for account in ACCOUNTS for day in candidate_days},
        "P4_H5_SUPPLEMENT_PUBLISHED_PREFIX_GRID",
    )
    for account, snapshot in snapshots.items():
        daily = {row["session"]: row for row in _daily(snapshot, end)}
        for day in candidate_days:
            row = original[account, day]
            if row["settlement_state"] == "PENDING" and account == ACCOUNT_ID:
                continue
            require(
                row["settlement_state"] == "SETTLED"
                and day in daily
                and all(row.get(key) == value and key in row for key, value in daily[day].items()),
                "P4_H5_SUPPLEMENT_PUBLISHED_PREFIX_DRIFT",
            )


def _frozen_views(base: dict[str, Any], snapshots: dict[str, Any]) -> dict[str, Any]:
    """Use the original risk classifications and only the published intent identities."""
    start, end = base["candidate_start_session"], base["candidate_stage_end"]
    expected_ic = _index(base["rank_ic_daily"], IC_ID)
    expected_heads = _index(base["head_daily"], HEAD_ID)
    published_risk = {
        (row["account_id"], row["session"]): row["risk_accepts_new_at_decision"]
        for row in base["daily_sessions"]
        if row["settlement_state"] == "SETTLED"
    }
    views = {}
    for account, snapshot in snapshots.items():
        config = snapshot["config"]
        config_id = digest(config)
        calendar = config["calendar"]
        active = {row["intent_id"]: row for row in snapshot["intents"]}
        by_intent: dict[str, set[str]] = defaultdict(set)
        decisions: dict[str, Any] = {}
        for (row_account, intent_id, cohort), row in expected_ic.items():
            if row_account != account:
                continue
            require(
                intent_id in active and row["account_config_id"] == config_id,
                "P4_H5_SUPPLEMENT_PUBLISHED_INTENT_UNAVAILABLE",
            )
            intent = active[intent_id]
            signal, execution = intent["signal_session"], intent["execution_session"]
            require(
                signal in calendar
                and execution in calendar
                and signal < execution
                and signal <= end
                and execution >= start,
                "P4_H5_SUPPLEMENT_SIGNAL_WINDOW",
            )
            offset = calendar.index(signal)
            entry = calendar[offset + 1] if offset + 1 < len(calendar) else None
            endpoint = calendar[offset + 6] if offset + 6 < len(calendar) else None
            require(
                "risk_accepts_new_at_decision" in row, "P4_H5_SUPPLEMENT_PUBLISHED_RISK_MISSING"
            )
            risk = row["risk_accepts_new_at_decision"]
            members = {item["instrument"] for item in intent["predictions"]}
            eligible = intent["ranked_eligible_instruments"]
            counts = {"ALL_SCORED": len(members), "FROZEN_ELIGIBLE": len(eligible)}
            require(
                len(members) == len(intent["predictions"])
                and len(set(eligible)) == len(eligible)
                and set(eligible) <= members
                and cohort in counts
                and row["cohort_count"] == counts[cohort],
                "P4_H5_SUPPLEMENT_PUBLISHED_COHORT_COUNT",
            )
            require(
                row["signal_session"] == signal
                and row["execution_session"] == execution
                and row["entry_session"] == entry
                and row["endpoint_session"] == endpoint
                and row["evaluation_asof"] == end
                and (risk is None or type(risk) is bool)
                and risk is published_risk.get((account, execution))
                and row["risk_group"] == _risk_group(risk)
                and (execution not in decisions or decisions[execution] is risk),
                "P4_H5_SUPPLEMENT_PUBLISHED_DECISION_OR_WINDOW",
            )
            decisions[execution] = risk
            by_intent[intent_id].add(cohort)
        require(
            all(cohorts == {"ALL_SCORED", "FROZEN_ELIGIBLE"} for cohorts in by_intent.values()),
            "P4_H5_SUPPLEMENT_PUBLISHED_COHORTS",
        )
        views[account] = {
            "config": config,
            "state": {
                "checkpoint": {
                    "decisions": [
                        {"session": day, "risk_accepts_new": risk}
                        for day, risk in decisions.items()
                    ]
                }
            },
            "intents": [intent for identity, intent in active.items() if identity in by_intent],
        }
    require(all(key[0] in views for key in expected_ic), "P4_H5_SUPPLEMENT_PUBLISHED_ACCOUNT")
    # Recreate the ranking and H5 clock from the original IDs without opening any prices.
    frozen_heads = _index(
        [row for view in views.values() for row in _signals(view, {}, None, {})], HEAD_ID
    )
    require(frozen_heads.keys() == expected_heads.keys(), "P4_H5_SUPPLEMENT_PUBLISHED_HEAD_MEMBERS")
    for identity, original in expected_heads.items():
        require(
            original["evaluation_asof"] == end
            and all(
                original[key] == value
                for key, value in frozen_heads[identity].items()
                if key not in (*HEAD_LABEL, "evaluation_asof")
            ),
            "P4_H5_SUPPLEMENT_PUBLISHED_HEAD_DRIFT",
        )
    return views


def _due(row: dict[str, Any], status: str | None, stage_end: str, as_of: str) -> bool:
    if status != WAITING:
        return False
    endpoint = cast(str, row["endpoint_session"])
    require(isinstance(endpoint, str) and endpoint > stage_end, "P4_H5_SUPPLEMENT_PENDING_ENDPOINT")
    return endpoint <= as_of


def _evaluate(
    base: dict[str, Any],
    views: dict[str, Any],
    files: dict[str, Path],
    as_of: str,
    source: Path,
    candidate: dict[str, Any],
) -> dict[str, Any]:
    stage_end = base["candidate_stage_end"]
    heads = _index([dict(row) for row in base["head_daily"]], HEAD_ID)
    ic = _index([dict(row) for row in base["rank_ic_daily"]], IC_ID)
    stock_due = [
        key for key, row in heads.items() if _due(row, row["unavailable_reason"], stage_end, as_of)
    ]
    bench_due = [
        key for key, row in heads.items() if _due(row, row["benchmark_h5_status"], stage_end, as_of)
    ]
    ic_due = [key for key, row in ic.items() if _due(row, row["rank_ic_reason"], stage_end, as_of)]
    cache: dict[str, Any] = {}
    for account, view in views.items():
        stock_ids = {key[1] for key in stock_due if key[0] == account}
        ic_ids = {key[1] for key in ic_due if key[0] == account}
        stock_view = {
            **view,
            "intents": [row for row in view["intents"] if row["intent_id"] in stock_ids],
        }
        ic_view = {
            **view,
            "intents": [row for row in view["intents"] if row["intent_id"] in ic_ids],
        }
        new_heads = _index(_signals(stock_view, files, as_of, cache), HEAD_ID)
        new_ic = _index(diagnose_snapshot(ic_view, files, as_of, history_cache=cache), IC_ID)
        for key in stock_due:
            if key[0] == account:
                heads[key].update({field: new_heads[key][field] for field in HEAD_LABEL})
                heads[key]["evaluation_asof"] = as_of
        for key in ic_due:
            if key[0] == account:
                ic[key].update({field: new_ic[key][field] for field in IC_LABEL})
                ic[key]["evaluation_asof"] = as_of
    # Later intents act solely as evidence for the specific open prices requested here.
    benchmark = _add_benchmark([heads[key] for key in bench_due], source, as_of, candidate)
    for key in bench_due:
        heads[key]["evaluation_asof"] = as_of
    return {
        "heads": list(heads.values()),
        "ic": list(ic.values()),
        "benchmark": benchmark,
        "history_inputs": {
            code: {"path": str(files[code]), "sha256": value[1]}
            for code, value in sorted(cache.items())
        },
        "newly_evaluated_rows": {
            "head_stock": len(stock_due),
            "head_etf": len(bench_due),
            "rank_ic": len(ic_due),
        },
    }


def supplement_stage(
    config_path: Path, config_sha256: str, stage_result: Path, stage_sha256: str, output: Path
) -> dict[str, Any]:
    """Fill only pending labels, retaining the original report as immutable evidence."""
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")
    config_path, stage_result, output = map(safe_path, (config_path, stage_result, output))
    raw, config_pin = read_pinned(config_path, config_sha256)
    base, base_pin = read_pinned(stage_result, stage_sha256)
    stage_end = base.get("candidate_stage_end")
    require(
        base.get("schema_version") == STAGE_SCHEMA
        and base.get("state") == "COMPLETED"
        and base.get("target_sessions") == base.get("report_sessions") == 20
        and stage_end is not None
        and base["evaluation_asof"] == stage_end
        and base["signal_window"]["signal_session_through"] == stage_end
        and base["signal_window"]["execution_session_from"] == base["candidate_start_session"]
        and base["report_id"]
        == digest({key: value for key, value in base.items() if key != "report_id"}),
        "P4_H5_SUPPLEMENT_BASE_STAGE",
    )
    roots = {account: safe_path(Path(raw[key])) for account, key in ACCOUNTS.items()}
    source = safe_path(Path(raw["source_daily_root"]))
    input_pins = {config_path: config_pin, stage_result: base_pin}
    stage_config_pins = {str(config_path): config_pin}
    for key in ("calendar", "parent_contract", "benchmark_result"):
        ref = raw[key]
        path = safe_path(Path(ref["path"]))
        _, pin = read_pinned(path, ref["sha256"])
        input_pins[path] = pin
        stage_config_pins[str(path)] = pin
    require(stage_config_pins == base["config_inputs"], "P4_H5_SUPPLEMENT_CONFIG_BINDING")
    require(
        not output.exists()
        and all(
            not output.is_relative_to(path) and not path.is_relative_to(output)
            for path in (source, *roots.values(), *input_pins)
        ),
        "P4_H5_SUPPLEMENT_DISJOINT_OUTPUT",
    )
    config = load_config(config_path)
    state_path = source / "state.json"
    source_state, input_pins[state_path] = read_pinned(state_path)
    latest = source_state["last_session"]
    require(
        latest in config["sessions"]
        and stage_end <= latest
        and session_time(latest, 16, 30) <= clock_now(),
        "P4_H5_SUPPLEMENT_SOURCE_CLOCK",
    )
    snapshots = {account: account_read_only(root) for account, root in roots.items()}
    for account, snapshot in snapshots.items():
        original = base["account_snapshots"][account]
        require(
            original["root"] == str(roots[account])
            and snapshot["config"]["account_id"] == account
            and digest(snapshot["config"]) == original["account_config_id"]
            and snapshot["config"]["calendar"] == config["sessions"]
            and original["analysis_decisions_through"] == stage_end
            and all(day <= latest for day in snapshot["state"]["completed_sessions"]),
            "P4_H5_SUPPLEMENT_ACCOUNT_BINDING",
        )
    _validate_prefix(base, snapshots, config["sessions"])
    views = _frozen_views(base, snapshots)
    pending = {
        row["endpoint_session"]
        for row in [*base["head_daily"], *base["rank_ic_daily"]]
        if WAITING
        in (
            row.get("unavailable_reason"),
            row.get("benchmark_h5_status"),
            row.get("rank_ic_reason"),
        )
    }
    require(
        all(day in config["sessions"] and day > stage_end for day in pending),
        "P4_H5_SUPPLEMENT_PENDING_CALENDAR",
    )
    final_endpoint = max(pending, default=stage_end)
    as_of = min(latest, final_endpoint)
    bundle = shared_bundle(source, latest)
    bundle_root = safe_path(Path(bundle["root"]))
    require(
        bundle_root.parent == source / "snapshots" / latest
        and bundle["history_files"] == source_state["history_files"],
        "P4_H5_SUPPLEMENT_PUBLISHED_SOURCE_BINDING",
    )
    archived_bundle, input_pins[bundle_root / "bundle.json"] = read_pinned(
        bundle_root / "bundle.json"
    )
    require(archived_bundle == bundle, "P4_H5_SUPPLEMENT_PUBLISHED_SOURCE_BINDING")
    manifest = bundle_root / "manifest.json"
    _, input_pins[manifest] = read_pinned(manifest, bundle["manifest_pin"])
    paths = {
        code.replace(".", "").upper(): safe_path(Path(path))
        for code, path in bundle["history_files"].items()
    }
    require(
        len(paths) == len(bundle["history_files"])
        and all(not path.is_relative_to(output) for path in paths.values()),
        "P4_H5_SUPPLEMENT_HISTORY_PATHS",
    )
    evaluated = _evaluate(
        base,
        views,
        {code: path for code, path in paths.items() if path.is_file()},
        as_of,
        source,
        snapshots[CANDIDATE_ACCOUNT_ID],
    )
    heads, ic = evaluated["heads"], evaluated["ic"]
    input_pins.update(
        {Path(ref["path"]): ref["sha256"] for ref in evaluated["history_inputs"].values()}
    )
    input_pins.update(
        {Path(path): pin for path, pin in evaluated["benchmark"]["input_sha256"].items()}
    )
    require(
        all(sha256(path.read_bytes()).hexdigest() == pin for path, pin in input_pins.items()),
        "P4_H5_SUPPLEMENT_INPUT_CHANGED",
    )
    waiting = sorted(day for day in pending if day > as_of)
    body = {
        "schema_version": SCHEMA,
        "state": "WAITING" if waiting else "COMPLETED",
        "base_report": {
            "path": str(stage_result),
            "sha256": base_pin,
            "report_id": base["report_id"],
        },
        "economic_prefix": {
            "start_session": base["candidate_start_session"],
            "end_session": stage_end,
            "sessions": 20,
            "comparison": base["comparison"],
        },
        "signal_window": base["signal_window"],
        "label_evaluation_asof": as_of,
        "latest_received_session": latest,
        "last_expected_endpoint": final_endpoint,
        "pending_endpoint_sessions": waiting,
        "source_available_at": bundle["observed_at"],
        "source": {
            "state_sha256": input_pins[state_path],
            "manifest_path": str(manifest),
            "manifest_sha256": input_pins[manifest],
            "bundle_sha256": input_pins[bundle_root / "bundle.json"],
        },
        "newly_evaluated_rows": evaluated["newly_evaluated_rows"],
        "coverage": {
            "head_stock": dict(Counter(row["maturity"] for row in heads)),
            "head_etf": dict(Counter(row["benchmark_h5_status"] for row in heads)),
            "defined_rank_ic_rows": sum(row["rank_ic"] is not None for row in ic),
        },
        "head_daily": heads,
        "head_summary": _heads(heads),
        "rank_ic_daily": ic,
        "rank_ic_summary": _summary(ic),
        "head_benchmark": {
            "baseline": base["head_benchmark"],
            "supplement": evaluated["benchmark"],
        },
        "history_inputs": evaluated["history_inputs"],
        "label": base["label"],
        "model_fit_count": 0,
        "processor_fit_count": 0,
        "new_economic_paths": 0,
        "live_trading_enabled": False,
        "broker_orders_enabled": False,
        "online_auto_retraining": False,
    }
    result = {**body, "supplement_id": digest(body)}
    output.mkdir(parents=True)
    (output / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    pending_text = "、".join(waiting) if waiting else "无"
    start = base["candidate_start_session"]
    added = evaluated["newly_evaluated_rows"]
    (output / "report.md").write_text(
        "# P4 首轮 20 会话 H5 成熟补充\n\n"
        f"原报告 `{base['report_id']}` 的经济前缀为 {start} 至 {stage_end}。"
        f"H5 标签评价至 {as_of}，仍待行情端点 {pending_text}。\n\n"
        f"新增评价头部股票 {added['head_stock']} 行、同窗 ETF {added['head_etf']} 行、"
        f"全截面 Rank IC {added['rank_ic']} 行。\n\n"
        "信号成员、决策风险及既有评价沿原报告保留。已到端点的缺价仍按缺失记录。"
        "逐日头部 H5、同窗 ETF 和全截面 Rank IC 保存在 result.json。\n",
        encoding="utf-8",
    )
    return result
