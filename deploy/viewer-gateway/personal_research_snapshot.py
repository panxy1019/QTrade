"""Publish model, factor and backtest summaries from the existing personal archive."""

import argparse
import json
import re
from decimal import Decimal
from pathlib import Path

from personal_portal import (
    ACCOUNT_STATUS,
    ACCOUNTS,
    NATIVE_ROOT,
    TEMPLATE_ID,
    PersonalPortal,
    count,
    day,
    decimal_text,
    no_authority,
    timestamp,
)
from public_reads import check_public
from render_gateway import replace_private

SCHEMA = "qtrade.personal-research-summary.v1"
WORKBENCH_SCHEMA = "qtrade.personal-workbench.v1"
MARKER = '<script type="application/json" id="research-archive">null</script>'
METRIC_NUMBERS = (
    "net_profit_cny",
    "net_return",
    "maximum_drawdown",
    "mean_stock_exposure",
    "transaction_fees_cny",
)
COMPARISON_NUMBERS = (
    "opening_nav_cny",
    "opening_stock_market_value_cny",
    "closing_nav_cny",
    "net_profit_cny",
    "net_return",
    "common_max_drawdown",
    "account_max_drawdown",
    "mean_stock_exposure",
    "transaction_fees_cny",
)


def get_document(portal, path: str, schema: str) -> dict:
    status, raw = portal._private("GET", path)
    if status != 200:
        raise ValueError(f"Personal archive request returned {status}")
    data = json.loads(raw, parse_float=Decimal)
    if data["schema_version"] != schema:
        raise ValueError("Unexpected personal archive schema")
    return data


def metric(row: dict) -> dict:
    return {
        **{
            key: row[key]
            for key in ("model_id", "policy_id", "evaluation_kind", "status")
        },
        **{key: decimal_text(row[key]) for key in METRIC_NUMBERS},
        "fills": None if row["fills"] is None else count(row["fills"]),
    }


def research_group(group: dict | None) -> dict:
    if group is None:
        return {"stage": None, "updated_at": None, "decision": None, "metrics": []}
    return {
        "stage": group["stage"],
        "updated_at": timestamp(group["updated_at"]),
        "decision": group.get("candidate_decision"),
        "metrics": [metric(row) for row in group["metrics"]],
    }


def compare_period(group: dict | None) -> dict | None:
    if group is None:
        return None
    if group["schema_version"] != "qtrade.personal-p4-comparison.v1":
        raise ValueError("Unexpected comparative-account schema")
    labels = {value: key for key, value in ACCOUNTS.items()}
    return {
        "state": group["state"],
        "start_session": day(group["start_session"]),
        "end_session": day(group["end_session"]),
        "common_sessions": count(group["common_sessions"]),
        "initial_holdings_note": group.get("initial_holdings_note"),
        "accounts": [
            {
                "account": labels[row["account_id"]],
                **{key: decimal_text(row[key]) for key in COMPARISON_NUMBERS},
            }
            for row in group["accounts"]
        ],
    }


def holdings_by_session(segment: dict, sessions: list[str]) -> dict:
    # Equivalence with holdingsAt in the old workbench. Missing FIFO matches stay unknown.
    offsets = {session: index for index, session in enumerate(sessions)}
    audit = segment.get("holding_audit") or {}
    lots = {}
    for row in (*audit.get("closed", []), *audit.get("right_censored", [])):
        instrument = row["instrument"]
        lots.setdefault(instrument, []).append(
            (
                day(row["entry_session"]),
                day(row.get("exit_session")),
                count(row["raw_shares"]),
            )
        )
    result = {}
    for point, session in zip(segment["points"], sessions, strict=True):
        positions = []
        for instrument, raw_shares in point["holdings"].items():
            shares = count(raw_shares)
            held = [
                (entry, qty)
                for entry, exit_day, qty in lots.get(instrument, ())
                if entry and entry <= session and (exit_day is None or session < exit_day)
            ]
            ages = [offsets[session] - offsets[entry] for entry, _ in held if entry in offsets]
            matched = len(ages) == len(held) and sum(qty for _, qty in held) == shares
            positions.append([
                instrument, shares, decimal_text(point["close_prices"].get(instrument)),
                [min(ages), max(ages)] if matched and ages else None,
            ])
        if positions:
            result[session] = positions
    return result


def replay_summary(document: dict) -> dict:
    no_authority(
        document,
        "live_trading_enabled",
        "external_order_transmission",
        "paper_admission",
    )
    if document["job"]["state"] != "COMPLETED":
        raise ValueError("Replay archive is not complete")
    detail = document["detail"]
    no_authority(
        detail, "live_trading_enabled", "external_order_transmission", "paper_admission"
    )
    if detail["schema_version"] != "qtrade.personal-regulatory-diagnostic-view.v1":
        raise ValueError("Unexpected replay archive schema")
    windows = {}
    for name in ("valid", "test"):
        segment = detail["segments"][name]
        path = segment["points"]
        closes = count(segment["completed_closes"])
        sessions = [day(row["session"]) for row in path]
        if (
            any(session is None for session in sessions)
            or sessions != sorted(set(sessions))
            or len(sessions) != closes
        ):
            raise ValueError("Replay session path is inconsistent")
        metrics = (
            None if segment["completed_prefix_only"] else segment["full_period_metrics"]
        )
        windows[name] = {
            "start_session": sessions[0] if sessions else None,
            "end_session": sessions[-1] if sessions else None,
            "completed_prefix_only": segment["completed_prefix_only"],
            "state": segment["state"],
            "reason": segment.get("reason"),
            "completed_closes": closes,
            "net_return": decimal_text((metrics or {}).get("total_return")),
            "max_drawdown": decimal_text((metrics or {}).get("maximum_drawdown")),
            "fees": decimal_text((metrics or {}).get("total_fees_cny")),
            "mean_cash": decimal_text(segment["mean_cash_fraction"]),
            "fills": count(segment["filled_orders"]),
            "empty_closes": count(segment["empty_closes"]),
            "max_positions": max((count(row["holdings_count"]) for row in path), default=None),
            "first_stop_new_session": day(segment.get("first_stop_new_session")),
            "first_stop_new_reason": segment.get("first_stop_new_reason"),
            "holdings": holdings_by_session(segment, sessions),
            "curve": [
                [
                    session,
                    decimal_text(row["nav_cny"]),
                    decimal_text(row["cash_fraction"]),
                ]
                for session, row in zip(sessions, path, strict=True)
            ],
        }
    return {
        "recorded_at": timestamp(document["submitted_at"]),
        "model_fits": count(detail["model_fit_count"]),
        "parent_model_fits": count(detail["parent_model_fit_count"]),
        "capital_cny": decimal_text(detail["capital_cny"]),
        "audit": {
            key: detail[key]
            for key in ("result_id", "parent_result_id", "prediction_sha256")
        },
        "windows": windows,
    }


def legacy_job(portal, job_id: str) -> dict:
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise ValueError("Unexpected archived replay identity")
    record = get_document(
        portal, NATIVE_ROOT + "/jobs/" + job_id, "qtrade.personal-regulatory-job.v1"
    )
    no_authority(record, "live_trading_enabled", "external_order_transmission", "paper_admission")
    if record["job"]["template_id"] != TEMPLATE_ID or record["job"]["job_id"] != job_id:
        raise ValueError("Unexpected archived replay template")
    return record


def collect(portal, *, source=None, archive_ids=()) -> dict:
    if source is None:
        source = get_document(portal, ACCOUNT_STATUS, "qtrade.personal-p3-view.v1")
    no_authority(source["flags"], "live_trading_enabled", "broker_orders_enabled")
    research = source["research"]
    if not archive_ids:
        jobs = get_document(portal, NATIVE_ROOT + "/jobs", "qtrade.personal-regulatory-jobs.v1")
        no_authority(jobs, "live_trading_enabled", "external_order_transmission", "paper_admission")
        archive_ids = tuple(
            job["job_id"]
            for job in jobs["jobs"]
            if job["state"] == "COMPLETED" and job["template_id"] == TEMPLATE_ID
        )[:1]
    history = []
    replay = None
    for job_id in archive_ids:
        record = legacy_job(portal, job_id)
        state = record["job"]["state"]
        if state not in {"COMPLETED", "CANCELLED", "FAILED", "REJECTED"}:
            raise ValueError("Historical jobs must have a terminal state")
        reason = record.get("terminal_reason")
        history.append({
            "state": state,
            "submitted_at": timestamp(record["submitted_at"]),
            "terminal_reason": reason if isinstance(reason, str) and re.fullmatch(r"[A-Z][A-Z_0-9]{1,127}", reason) else None,
        })
        if state == "COMPLETED" and replay is None:
            replay = replay_summary(record)
            proof = get_document(
                portal, NATIVE_ROOT + "/jobs/" + job_id + "/comparison",
                "qtrade.personal-regulatory-exact-parent-comparison.v1",
            )
            no_authority(proof, "live_trading_enabled", "external_order_transmission", "paper_admission")
            replay["parent_comparison"] = {
                "prediction_equal": proof["parent_prediction_bytes_equal"] is True,
                "economics_equal": proof["execution_windows_and_economics_equal"] is True,
            }
    result = {
        "schema_version": SCHEMA,
        "observed_at": timestamp(source["observed_at"]),
        "model_count": count(research["trained_model_count"]),
        "fit_count": count(research["fit_count"]),
        "models": [
            {
                **{
                    key: run[key]
                    for key in ("model_id", "feature_set", "algorithm", "state")
                },
                "fit_count": count(run["fit_count"]),
                "started_at": timestamp(run.get("started_at")),
                "completed_at": timestamp(run.get("completed_at")),
            }
            for run in research["runs"]
        ],
        "p3": research_group(research),
        "p4": research_group(source.get("p4_research")),
        "comparison": compare_period(source.get("comparison")),
        "replay": replay,
        "jobs": history,
    }
    check_public(result)
    return result


def render(template: Path, output: Path, summary: dict) -> None:
    if template.resolve() == output.resolve():
        raise ValueError("Write the deployed page outside the source template")
    html = template.read_text(encoding="utf-8")
    if summary["schema_version"] not in {SCHEMA, WORKBENCH_SCHEMA} or html.count(MARKER) != 1:
        raise ValueError("Unexpected personal research template")
    check_public(summary)
    payload = json.dumps(
        summary, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    payload = payload.replace("<", "\\u003c")
    replace_private(
        output, html.replace(MARKER, MARKER.replace(">null<", f">{payload}<"))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-port", type=int, default=8140)
    parser.add_argument("--personal-evidence-port", type=int)
    parser.add_argument("--archive-job", action="append", default=[])
    parser.add_argument("--personal-credentials", type=Path, required=True)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    portal = PersonalPortal(args.upstream_port, args.personal_credentials)
    if args.personal_evidence_port is not None:
        from personal_workbench import PersonalWorkbench

        snapshot = PersonalWorkbench(portal, args.personal_evidence_port, args.archive_job).snapshot()
        summary = snapshot["archive"]
        if summary is None:
            parser.error("Could not verify the personal research archive")
    else:
        summary = snapshot = collect(portal, archive_ids=args.archive_job)
    render(args.template, args.output, snapshot)
    print(f"Rendered {len(summary['models'])} model groups and {len(summary['p3']['metrics']) + len(summary['p4']['metrics'])} research results.")


if __name__ == "__main__":
    main()
