"""Bounded read-only display of one explicitly pinned predeclared study report.

Reuse audit: signed/checksummed documents and the stable physical-file reader
already protect account observations. Reuse only those pure document utilities.
An offline collector owns research archive verification and result extraction;
this reader never opens SQLite, a Book, an archive, a model or a current catalog.
No study, fit, candidate selection or account action is performed by this view.
"""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path
from typing import Any

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import observed_paper_view as documents

INDEX_SCHEMA = "qtrade.predeclared-study-index.v1"
REPORT_SCHEMA = "qtrade.predeclared-study-report.v1"
SCHEMA = "qtrade.predeclared-studies-view.v1"
INDEX_LIMIT = 16_000
REPORT_LIMIT = 128_000
RECIPE = "alpha158-lgbm-close1-cszscore-20261029-v1"
METRICS = ("total_return_net", "max_drawdown", "mean_daily_turnover", "total_fees")
FEES = (("zero", "0", "0", "0"), ("baseline", "8", "13", "5"), ("double", "16", "26", "10"))
REQUIRED_LIMITATIONS = {
    "OBSERVED_2026_NOT_UNSEEN",
    "COST_CASES_SEPARATE_NET_GROUPS_NO_RANKING",
    "CONSTANT_PREDICTIONS_NOT_MODEL_ALPHA",
    "NO_CANDIDATE_OR_ACCOUNT_AUTHORITY",
}
REQUIRED_PINS = {
    "lowvol_data_version": "b82baaac956745f4e02a520a35b2aa277b0037510a4d164d798db803ce77e0d5",
    "lowvol_parent_spec": "00f2abc7451de34fcfa7a78b709f08d81f63b8418173e5527175b4000d7ed708",
    "lowvol_parent_manifest": "8ef415d89c3ea9549041ab742a8b6179f431194c89bd0f0754957b2ed1b5b6d0",
    "lowvol_parent_aggregate": "d54d1a2f944d98bd70f23f9456d5ad1e946dfcb5d09f0f8c2cdce97815d067d5",
    "alpha_baseline_spec": "b8567b1af0cfbc267ffdaf3d23ee41b18237c104d630e12b293bf70f8496758d",
}
_ERRORS = (OSError, ValueError, TypeError, KeyError, ArithmeticError, RecursionError)


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("PREDECLARED_STUDY_EVIDENCE_UNAVAILABLE")


def _code(value: Any, *, lower: bool = False) -> bool:
    pattern = r"[a-z][a-z0-9_]{0,63}" if lower else r"[A-Z][A-Z0-9_]{0,159}"
    return type(value) is str and re.fullmatch(pattern, value) is not None


def _identifier(value: Any) -> bool:
    return (
        type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", value) is not None
    )


def _number(
    value: Any,
    *,
    minimum: Decimal | None = None,
    maximum: Decimal | None = None,
    nullable: bool = True,
) -> None:
    if value is None:
        _require(nullable)
        return
    _require(type(value) is str and re.fullmatch(r"-?\d+(?:\.\d+)?", value) is not None)
    number = Decimal(documents._decimal(value))
    _require((minimum is None or number >= minimum) and (maximum is None or number <= maximum))


def _integer(value: Any, *, nullable: bool = True) -> None:
    _require(value is None and nullable or type(value) is int and 0 <= value <= 10_000_000)


def _metrics(value: Any, *, accepted: bool) -> None:
    _require(type(value) is dict and set(value) == set(METRICS))
    if not accepted:
        _require(all(value[key] is None for key in METRICS))
    for key in METRICS:
        minimum = Decimal(-1) if key in {"total_return_net", "max_drawdown"} else Decimal(0)
        _number(
            value[key],
            minimum=minimum,
            maximum=Decimal(0) if key == "max_drawdown" else None,
            nullable=not accepted,
        )


def validate_report(value: Any) -> dict[str, Any]:
    """Validate the report's exact portable schema; checksums are not new archive QA."""
    report = documents._checked(value, REPORT_SCHEMA)
    _require(
        set(report)
        == {
            *AUTHORITY,
            "schema_version",
            "collected_at",
            "source",
            "costs",
            "alpha",
            "limitations",
            "evidence_sha256",
        }
    )
    documents._stamp(report["collected_at"])
    source = report["source"]
    _require(
        type(source) is dict
        and set(source) == {"revision", "pins"}
        and documents._hash(source["revision"], 40)
        and type(source["pins"]) is list
        and 1 <= len(source["pins"]) <= 24
    )
    roles = set()
    for pin in source["pins"]:
        _require(
            type(pin) is dict
            and set(pin) == {"role", "identity", "sha256"}
            and _code(pin["role"], lower=True)
            and pin["role"] not in roles
            and _identifier(pin["identity"])
            and documents._hash(pin["sha256"])
        )
        roles.add(pin["role"])
    pins = {pin["role"]: pin["sha256"] for pin in source["pins"]}
    _require(all(pins.get(role) == identity for role, identity in REQUIRED_PINS.items()))
    costs = report["costs"]
    _require(type(costs) is list and len(costs) == 3)
    groups, runs = set(), set()
    for row, (case, buy, sell, minimum) in zip(costs, FEES, strict=True):
        _require(
            type(row) is dict
            and set(row)
            == {
                "case_id",
                "fees",
                "state",
                "run_id",
                "manifest_sha256",
                "net_group_id",
                "metrics",
                "executed_sessions",
                "failure_reason",
                "performance_rank",
            }
        )
        _require(
            row["case_id"] == case
            and type(row["fees"]) is dict
            and row["fees"] == {"buy_bps": buy, "sell_bps": sell, "min_cost": minimum}
            and row["state"] in {"ACCEPTED", "FAILED", "PENDING"}
            and row["performance_rank"] is None
            and (row["run_id"] is None or _identifier(row["run_id"]))
            and (row["manifest_sha256"] is None or documents._hash(row["manifest_sha256"]))
            and (row["net_group_id"] is None or _identifier(row["net_group_id"]))
        )
        accepted = row["state"] == "ACCEPTED"
        _metrics(row["metrics"], accepted=accepted)
        _integer(row["executed_sessions"])
        if accepted:
            _require(
                row["run_id"] is not None
                and row["manifest_sha256"] is not None
                and row["net_group_id"] is not None
                and row["executed_sessions"] is not None
                and row["executed_sessions"] > 0
                and row["failure_reason"] is None
                and row["net_group_id"] not in groups
            )
            groups.add(row["net_group_id"])
        else:
            _require(
                row["executed_sessions"] is None
                and (
                    _code(row["failure_reason"])
                    if row["state"] == "FAILED"
                    else row["failure_reason"] is None
                )
            )
        if row["run_id"] is not None:
            _require(row["run_id"] not in runs)
            runs.add(row["run_id"])
    alpha = report["alpha"]
    if alpha is not None:
        _require(
            type(alpha) is dict
            and set(alpha)
            == {
                "recipe_id",
                "model_id",
                "specification_sha256",
                "manifest_sha256",
                "train_fit_rows",
                "train_prediction_unique",
                "learned_label_std",
                "valid_prediction_unique",
                "valid_ic",
                "valid_rank_ic",
                "valid_portfolio",
                "valid_sessions",
                "restore_valid_max_diff",
                "restore_test_max_diff",
                "test_used_for_selection",
                "constant_prediction",
            }
        )
        _require(
            alpha["recipe_id"] == RECIPE
            and _identifier(alpha["model_id"])
            and documents._hash(alpha["specification_sha256"])
            and documents._hash(alpha["manifest_sha256"])
            and alpha["test_used_for_selection"] is False
            and type(alpha["constant_prediction"]) is bool
        )
        for key in (
            "train_fit_rows",
            "train_prediction_unique",
            "valid_prediction_unique",
            "valid_sessions",
        ):
            _integer(alpha[key])
        for key in ("learned_label_std", "restore_valid_max_diff", "restore_test_max_diff"):
            _number(alpha[key], minimum=Decimal(0))
        for key in ("valid_ic", "valid_rank_ic"):
            _number(alpha[key], minimum=Decimal(-1), maximum=Decimal(1))
        has_valid = alpha["valid_sessions"] is not None and alpha["valid_sessions"] > 0
        _metrics(alpha["valid_portfolio"], accepted=has_valid)
        if alpha["constant_prediction"]:
            _require(
                alpha["train_prediction_unique"] == 1
                and alpha["valid_prediction_unique"] in {None, 1}
                and alpha["valid_ic"] is alpha["valid_rank_ic"] is None
            )
    limits = report["limitations"]
    _require(
        type(limits) is list
        and 4 <= len(limits) <= 24
        and all(_code(value) for value in limits)
        and len(set(limits)) == len(limits)
        and set(limits) >= REQUIRED_LIMITATIONS
    )
    return report


def read_view(index_path: Path | None = None, index_sha256: str | None = None) -> dict[str, Any]:
    """No configured report or any evidence failure means unknown, never cached success."""
    result: dict[str, Any] = {
        **AUTHORITY,
        "schema_version": SCHEMA,
        "observed_at": documents._clock().isoformat(),
        "state": "NOT_CONFIGURED",
        "report": None,
    }
    if index_path is None and index_sha256 is None:
        return signed(result)
    try:
        _require(index_path is not None and documents._hash(index_sha256))
        evidence = documents._Evidence()
        index = evidence.document(index_path, INDEX_LIMIT, str(index_sha256))  # type: ignore[arg-type]
        _require(
            set(index)
            == {*AUTHORITY, "schema_version", "report_path", "report_sha256", "evidence_sha256"}
            and index["schema_version"] == INDEX_SCHEMA
            and type(index["report_path"]) is str
            and len(index["report_path"]) <= 4096
            and documents._hash(index["report_sha256"])
        )
        path = Path(index["report_path"])
        report = validate_report(evidence.document(path, REPORT_LIMIT, index["report_sha256"]))
        evidence.finish()
        result.update(state="REPORTED", report=report)
    except _ERRORS:
        result.update(state="EVIDENCE_UNAVAILABLE", report=None)
    result["observed_at"] = documents._clock().isoformat()
    return signed(result)
