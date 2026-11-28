"""Additive research feedback from the original bounded account receipt readers.

Reuse/source audit: paper_accounts and observed_paper_view validate the complete
original owner exports. This module reuses those pure checks, never execution
admission, a Book, SQLite or a current research catalog. Embedded signed candidate
contracts describe the frozen research; absent historical fields stay unknown.
"""

from __future__ import annotations

from datetime import timedelta, timezone
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import observed_paper_view as old
from qtrade.research import paper_accounts as accounts
from qtrade.research.workflow import canonical

SCHEMA = "qtrade.paper-feedback-view.v1"
ACCOUNT_SCHEMA = "qtrade.paper-account-feedback.v1"
DETAIL_LIMIT = 50
_EXECUTION = (
    "frequency",
    "deal_price",
    "timing",
    "trade_unit",
    "limit_threshold",
    "volume_threshold",
    "impact_cost",
    "buy_cost_bps",
    "sell_cost_bps",
    "min_cost",
    "initial_cash",
    "slippage_bps",
)
_PORTFOLIO = ("method", "topk", "n_drop", "hold_thresh", "risk_degree")
_FEES = (
    "version",
    "commission_rate",
    "minimum_commission",
    "sell_tax_rate",
    "transfer_rate",
    "exchange_handling_rate",
    "regulatory_rate",
    "commission_policy",
)


def _display(value: Any) -> str | None:
    """Only bounded scalar research settings, never private paths or arbitrary JSON."""
    if value is None:
        return None
    if type(value) is list:
        old._require(len(value) <= 10)
        parts = [_display(item) for item in value]
        old._require(all(part is not None for part in parts))
        return ", ".join(str(part) for part in parts)
    old._require(type(value) in {str, int, bool})
    result = str(value)
    old._require(0 < len(result) <= 200 and not any(c in result for c in "/\\:\n\r"))
    return result


def _settings(value: Any, fields: tuple[str, ...]) -> str | None:
    old._require(type(value) is dict)
    settings = [f"{key}={_display(value[key])}" for key in fields if value.get(key) is not None]
    text = "; ".join(settings) if settings else None
    old._require(text is None or len(text) <= 2000)
    return text


def _contracts(candidate: dict[str, Any], account: dict[str, Any]) -> dict[str, Any]:
    ridge = account["signal_kind"] == "FACTOR_RIDGE"
    timing: str | None
    if ridge:
        original = old._checked(candidate["research_contract"])
        source = {
            "kind": "EMBEDDED_SIGNED_PORTFOLIO_CONTRACT",
            "reference_id": old._text(original["run_id"]),
            "contract_sha256": original["evidence_sha256"],
            "physical_contract_sha256": candidate["research"]["contract_sha256"],
        }
        binding, execution, portfolio = (
            original[k] for k in ("data_binding", "execution", "portfolio")
        )
        scope = accounts._scope(original["instruments"])
        schedule = original["schedule"]
        old._require(type(schedule) is list and 0 < len(schedule) <= old.ENTRY_LIMIT)
        days = [old._day(row["execution_session"]) for row in schedule]
        old._require(days == sorted(set(days)))
        period = f"{days[0]} .. {days[-1]} ({len(days)})"
        reference_period = None
        timing = "PREVIOUS_SIGNAL_NEXT_SESSION_OPEN"
    else:
        base = old._checked(candidate["base_candidate"])
        original = old._checked(base["research_definition"], "qtrade.factor-strategy-definition.v1")
        reference = base["research_reference"]
        old._require(type(reference) is dict and type(reference["files"]) is dict)
        source = {
            "kind": "EMBEDDED_SIGNED_REFERENCE_DEFINITION",
            "reference_id": old._text(reference["run_id"]),
            "contract_sha256": original["evidence_sha256"],
            "physical_contract_sha256": reference["files"].get("contract.json"),
        }
        binding = base["research_data_binding"]
        execution = original["execution"]
        old._require(execution == base["research_execution_reference"])
        portfolio = original["portfolio"]
        scope = accounts._scope(base["instruments"])
        old._require(original["spec"]["factor_ref"] == account["factor_ref"])
        test = original["spec"]["segments"]["test"]
        old._require(type(test) is list and len(test) == 2)
        reference_period = old._day(test[0]) + " .. " + old._day(test[1])
        # The fixed candidate embeds reference settings, not the replay schedule.
        period = None
        timing = _display(execution.get("timing"))
        candidate = base
    old._require(
        old._hash(source["contract_sha256"])
        and (
            source["physical_contract_sha256"] is None
            or old._hash(source["physical_contract_sha256"])
        )
    )
    old._require(type(binding) is dict and old._hash(binding["data_version_id"]))
    forward_policy = candidate.get("policy", candidate.get("topk_policy"))
    if forward_policy is None:
        forward_policy = {key: candidate[key] for key in ("topk", "risk_degree")}
    fees = _settings(candidate["fees"], _FEES)
    old._require(fees is not None)
    rows = []
    for dimension, before, after, state in (
        ("UNIVERSE", ", ".join(scope), ", ".join(account["instruments"]), None),
        (
            "RESEARCH_DATA_VERSION",
            binding["data_version_id"],
            "PER_SESSION_ORIGINAL_READY",
            "DIFFERENT",
        ),
        (
            "EXECUTION_DATES",
            period,
            "ACTUAL_FUTURE_COMPLETED_SESSIONS_ONLY",
            "DIFFERENT" if period else "UNKNOWN",
        ),
        ("REFERENCE_TEST_SEGMENT", reference_period, None, "UNKNOWN"),
        ("SIGNAL_TIMING", timing, "FROZEN_BEFORE_EXECUTION_OPEN", "DIFFERENT"),
        (
            "PRICE_AND_EXECUTION",
            _settings(execution, _EXECUTION),
            "SIMULATED_END_OF_DAY_OPEN_PRICE; raw open fills; raw close marks; "
            "no auction/slippage proof",
            "DIFFERENT",
        ),
        (
            "FEES",
            _settings(execution, ("buy_cost_bps", "sell_cost_bps", "min_cost", "slippage_bps")),
            fees,
            "DIFFERENT",
        ),
        (
            "PORTFOLIO",
            _settings(portfolio, _PORTFOLIO),
            _settings(forward_policy, _PORTFOLIO),
            None,
        ),
        (
            "INITIAL_CASH",
            _display(execution.get("initial_cash")),
            account["planned_initial_cash"],
            None,
        ),
        (
            "CONSTRAINTS",
            "ARCHIVED_RESEARCH_EXECUTION_SETTINGS",
            "ACTUAL_DAILY_LIMIT_ST_SUSPENSION_ACTION_VOLUME; unknown blocks; "
            "unpriced holdings halt",
            "DIFFERENT",
        ),
    ):
        rows.append(
            {
                "dimension": dimension,
                "backtest": before,
                "forward": after,
                "comparison": state
                or (
                    "UNKNOWN"
                    if before is None or after is None
                    else "SAME"
                    if before == after
                    else "DIFFERENT"
                ),
            }
        )
    return {
        "source": source,
        "rows": rows,
        "performance_ranking_allowed": False,
        "arithmetic_gap_is_alpha": False,
    }


def _sessions(
    evidence: old._Evidence, root: Path, candidate: dict[str, Any], account: dict[str, Any]
) -> list[dict[str, Any]]:
    if not (root / "observations").exists():
        evidence.absent.append(root / "observations")
        return []
    result = []
    for directory in evidence.entries(root / "observations"):
        day = old._day(directory.name)
        report = evidence.document(directory / "operator-report.json", old.FILE_LIMIT)
        if account["signal_kind"] == "FACTOR_RIDGE":
            packet = evidence.document(directory / "original-target.json", old.FILE_LIMIT)
            envelope = evidence.document(directory / "original-observation.json", old.FILE_LIMIT)
            projected = accounts._observation(report, packet, envelope, account, day)
        else:
            projected = old._observation(report, account, day)
        raw = report["observation"]["observation"]
        old._require(
            old._stamp(raw["observed_at"])
            .astimezone(timezone(timedelta(hours=8)))
            .date()
            .isoformat()
            == day
        )
        result.append(
            {
                **{
                    key: projected[key]
                    for key in (
                        "session",
                        "observed_at",
                        "target_id",
                        "data_version_id",
                        "net_asset_value",
                        "forward_return",
                        "turnover",
                        "fees",
                        "order_count",
                        "fill_count",
                        "blocked_count",
                    )
                },
                "report_sha256": report["evidence_sha256"],
                "rejected_order_count": sum(
                    order["status"] in {"RISK_REJECTED", "REJECTED"} for order in raw["orders"]
                ),
                "missing_price_count": sum(
                    reason == "MISSING_MARKET" for reason in raw["blocked"].values()
                ),
            }
        )
    return result


def _aggregate(rows: list[dict[str, Any]], opening_cash: str) -> dict[str, Any]:
    """Cumulative dated receipt arithmetic; no synthetic or missing daily values."""
    with localcontext() as context:
        context.prec = 80
        prior = peak = Decimal(opening_cash)
        old._require(prior > 0)
        drawdown = Decimal(0)
        for row in rows:
            nav, daily = Decimal(row["net_asset_value"]), Decimal(row["forward_return"])
            # Book's receipt divisions use Decimal's 28-digit context. A material
            # discontinuity is unavailable evidence, never a patched daily return.
            old._require(
                abs(nav - prior * (1 + daily)) <= max(prior, nav, Decimal(1)) * Decimal("1e-24")
            )
            peak = max(peak, nav)
            drawdown = min(drawdown, nav / peak - 1)
            prior = nav
        value = {
            "first_session": rows[0]["session"],
            "last_session": rows[-1]["session"],
            "net_asset_value": rows[-1]["net_asset_value"],
            "cumulative_return": old._decimal(str(prior / Decimal(opening_cash) - 1)),
            "max_drawdown": old._decimal(str(drawdown)),
            "sum_daily_turnover": old._decimal(
                str(sum((Decimal(r["turnover"]) for r in rows), Decimal(0)))
            ),
            "total_fees": old._decimal(str(sum((Decimal(r["fees"]) for r in rows), Decimal(0)))),
        }
        value.update(
            {
                key: sum(r[key] for r in rows)
                for key in (
                    "order_count",
                    "fill_count",
                    "rejected_order_count",
                    "blocked_count",
                    "missing_price_count",
                )
            }
        )
    return value


def read_account(kind: str, path: Path, identity: str) -> dict[str, Any]:
    """Validate the whole original projection and aggregate all receipts, or none."""
    view = old.read_view()
    view.pop("evidence_sha256")
    view["schema_version"] = accounts.ACCOUNT_SCHEMA
    result: dict[str, Any] = {
        **AUTHORITY,
        "schema_version": ACCOUNT_SCHEMA,
        "observed_at": old._clock().isoformat(),
        "account_view": None,
        "state": "EVIDENCE_UNAVAILABLE",
        "contract_comparison": None,
        "completed_sessions": None,
        "performance": None,
        "sessions": [],
        "sessions_truncated": False,
    }
    evidence = old._Evidence()
    try:
        if kind == "FIXED_FACTOR":
            profile, account = old._account(evidence, path, identity)
            candidate = evidence.document(
                Path(profile["candidate_path"]), old.FILE_LIMIT, profile["candidate_file_sha256"]
            )
        else:
            old._require(kind == "FACTOR_RIDGE")
            profile, candidate, account = accounts._ridge_account(evidence, path, identity)
        view["account"] = account
        contract = _contracts(candidate, account)
        root = Path(profile["run_root"])
        evidence.path(root)
        rows = []
        if not root.exists():
            evidence.absent.append(root)
            view["lifecycle"]["state"] = "PREPARED"
        else:
            view["lifecycle"].update(state="REPORTED", process_state="UNKNOWN")
            if kind == "FIXED_FACTOR":
                old._run(evidence, root, profile, identity, account, view)
            else:
                accounts._run(evidence, root, profile, identity, candidate, account, view)
            old._require(
                view["lifecycle"]["terminal_reason"] in {None, "OPERATOR_STOP_OR_PROCESS_EXIT"}
            )
            rows = _sessions(evidence, root, candidate, account)
            old._require(
                (rows[-1] if rows else None) is None or view["latest_completed"] is not None
            )
        performance = _aggregate(rows, account["planned_initial_cash"]) if rows else None
        evidence.finish()
        result.update(
            state="REPORTED" if rows else "NO_COMPLETED_SESSIONS",
            contract_comparison=contract,
            completed_sessions=len(rows),
            performance=performance,
            sessions=rows[-DETAIL_LIMIT:],
            sessions_truncated=len(rows) > DETAIL_LIMIT,
        )
    except (*accounts._ERRORS, RecursionError):
        view["lifecycle"].update(
            state="HALTED" if view["lifecycle"]["terminal_reason"] else "EVIDENCE_UNAVAILABLE",
            process_state="HALTED" if view["lifecycle"]["terminal_reason"] else "UNKNOWN",
            reconciliation_required=True,
        )
        view["target"] = view["latest_completed"] = None
    view["observed_at"] = old._clock().isoformat()
    result["account_view"] = signed(view)
    result["observed_at"] = old._clock().isoformat()
    return signed(result)


def read_view(index_path: Path | None = None, index_sha256: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        **AUTHORITY,
        "schema_version": SCHEMA,
        "observed_at": old._clock().isoformat(),
        "accounts": [],
    }
    if index_path is None and index_sha256 is None:
        return signed(result)
    try:
        old._require(index_path is not None and type(index_sha256) is str)
        evidence = old._Evidence()
        rows = accounts._index(evidence, index_path, str(index_sha256))  # type: ignore[arg-type]
        result["accounts"] = [
            {
                "id": row["id"],
                "label": row["label"],
                "feedback": read_account(
                    row["kind"], Path(row["profile_path"]), row["profile_sha256"]
                ),
            }
            for row in rows
        ]
        evidence.finish()
        # Keep the public response bounded independently of original file limits.
        old._require(len(canonical(result)) <= 1_000_000)
    except (*accounts._ERRORS, RecursionError):
        raise ValueError("PAPER_FEEDBACK_CONFIGURATION_UNAVAILABLE") from None
    result["observed_at"] = old._clock().isoformat()
    return signed(result)
