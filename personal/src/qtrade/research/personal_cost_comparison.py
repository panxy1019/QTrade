"""Run an explicit zero-transaction-fee diagnostic from one verified C0 parent.

Reuse the original parent validator, native portfolio, source controls, economic
reconciliation and Recorder. The new contract has a separate identity while the
parent source closure, preparation, predictions and economic files remain inputs.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Callable
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from typing import Any

from qtrade.research import personal_regulatory_replay as parent_replay
from qtrade.research.data_versions import file_hash
from qtrade.research.personal.account_scope import flat_account_view
from qtrade.research.personal.contract import PersonalContract, digest
from qtrade.research.personal.fees import require
from qtrade.research.personal.identity import disjoint
from qtrade.research.personal.market_preparation import PURPOSE
from qtrade.research.personal.market_task import MarketContract, _record, economic_path
from qtrade.research.personal.portfolio import run_personal_portfolio
from qtrade.research.personal.prepared_storage import StorageScope
from qtrade.research.personal.tasks import model_runtime
from qtrade.research.personal_research_fees import ZeroFeeBand, ZeroFeeSchedule
from qtrade.research.qlib_core.contract import read_json, write_once

SCHEMA = "qtrade.personal-zero-fee-comparison-request.v1"
RESULT_SCHEMA = "qtrade.personal-zero-fee-comparison-result.v1"
NAMESPACE = "personal-30k-c0-zero-transaction-fee-diagnostic-v1"
FIELDS = {
    "schema_version",
    "purpose",
    "namespace",
    "fee_mode",
    "parent_reference_id",
    "parent_result_id",
    "prediction_sha256",
    "source_sha256",
    "model_runtime",
}


def source_pins() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    names = (
        "src/qtrade/research/personal_cost_comparison.py",
        "src/qtrade/research/personal_research_fees.py",
        "scripts/run_personal_cost_comparison.py",
    )
    return {**parent_replay.source_pins(), **{name: file_hash(root / name) for name in names}}


class ZeroFeeMarketContract(MarketContract):
    def __post_init__(self) -> None:
        super().__post_init__()
        require(type(self.fees) is ZeroFeeSchedule, "COST_EXPLICIT_ZERO_RESEARCH_FEES")

    def descriptor(self) -> dict[str, Any]:
        return {
            **super().descriptor(),
            "schema_version": "qtrade.personal-zero-fee-market-contract.v1",
            "fee_mode": "ZERO_TRANSACTION_FEES",
            "diagnostic_only": True,
            "fee_status": "RESEARCH_COUNTERFACTUAL_NOT_PERSONAL_FEE_SCHEDULE",
            "personal_economic_admission": False,
        }


def zero_contract(parent: MarketContract) -> ZeroFeeMarketContract:
    """Keep original dates and every non-fee economic field explicitly bound."""
    old = parent.fees
    fees = ZeroFeeSchedule(
        status="RESEARCH_SCENARIO",
        aggregation=old.aggregation,
        rounding=old.rounding,
        historical_basis=old.historical_basis,
        bands=tuple(
            ZeroFeeBand(
                effective_from=band.effective_from,
                effective_until=band.effective_until,
                commission_rate="0",
                minimum_commission_cny="0",
                commission_includes_regulatory_fees=True,
                additional_regulatory_rate="0",
                transfer_rate="0",
                sell_stamp_rate="0",
            )
            for band in old.bands
        ),
    )
    values = {field.name: getattr(parent, field.name) for field in fields(PersonalContract)}
    return ZeroFeeMarketContract(**{**values, "fees": fees})


def request_for(
    reference: dict[str, Any], *, parent_result_id: str, prediction_sha256: str
) -> dict[str, Any]:
    return dict(
        schema_version=SCHEMA,
        purpose=PURPOSE,
        namespace=NAMESPACE,
        fee_mode="ZERO_TRANSACTION_FEES",
        parent_reference_id=reference["reference_id"],
        parent_result_id=parent_result_id,
        prediction_sha256=prediction_sha256,
        source_sha256=source_pins(),
        model_runtime=model_runtime(),
    )


def _request(value: dict[str, Any], reference: dict[str, Any]) -> None:
    require(
        os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "COST_LIVE_ENV_FALSE"
    )
    require(
        type(value) is dict
        and set(value) == FIELDS
        and value["schema_version"] == SCHEMA
        and value["purpose"] == PURPOSE
        and value["namespace"] == NAMESPACE
        and value["fee_mode"] == "ZERO_TRANSACTION_FEES",
        "COST_CLOSED_REQUEST",
    )
    require(
        value["source_sha256"] == source_pins() and value["model_runtime"] == model_runtime(),
        "COST_SOURCE_OR_RUNTIME_CHANGED",
    )
    for name in ("parent_result_id", "prediction_sha256", "parent_reference_id"):
        require(
            type(value[name]) is str and re.fullmatch(r"[0-9a-f]{64}", value[name]) is not None,
            "COST_REFERENCE_DIGEST",
        )
    require(
        value["parent_reference_id"] == reference.get("reference_id"),
        "COST_PARENT_REFERENCE_BINDING",
    )


def run_cost_comparison(
    value: dict[str, Any],
    reference: dict[str, Any],
    output: Path,
    scope: StorageScope,
    *,
    on_phase: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    import pandas as pd

    value, reference = deepcopy(value), deepcopy(reference)
    _request(value, reference)

    def phase(name: str) -> None:
        if on_phase is not None:
            on_phase(name)

    phase("VALIDATING_PARENT")
    checked = parent_replay.validate_regulatory_replay(
        parent_replay.request_for(reference),
        reference,
        scope,
    )
    accepted = checked["parent_accepted"]
    require(
        accepted["result_id"] == value["parent_result_id"]
        and checked["prediction_sha256"] == value["prediction_sha256"],
        "COST_PINNED_PARENT_OR_PREDICTION",
    )
    source, prep = checked["source"], checked["preparation_root"]
    parent_contract = checked["contract"]
    contract = zero_contract(parent_contract)
    require(contract.identity != parent_contract.identity, "COST_NEW_CONTRACT_IDENTITY")
    original = {
        field.name: getattr(parent_contract, field.name)
        for field in fields(PersonalContract)
        if field.name != "fees"
    }
    require(
        original == {name: getattr(contract, name) for name in original},
        "COST_NONFEE_FIELDS_CHANGED",
    )
    output = scope.destination(output, fresh=True)
    retained = [
        checked["parent_output"],
        prep,
        checked["source_root"],
        source.root,
        checked["regulatory"].root,
    ]
    if checked["actions"] is not None:
        retained.append(checked["actions"].root)
    require(all(disjoint(output, path) for path in retained), "COST_OUTPUT_OVERLAP")
    output.mkdir()
    write_once(output / "comparison-request.json", value)
    write_once(output / "parent-reference.json", reference)
    write_once(
        output / "parent-economic-contract.json",
        {
            **parent_contract.descriptor(),
            "contract_id": parent_contract.identity,
        },
    )
    shutil.copyfile(
        checked["parent_output"] / "predictions.parquet", output / "predictions.parquet"
    )
    require(
        file_hash(output / "predictions.parquet") == value["prediction_sha256"],
        "COST_PREDICTION_COPY_CHANGED",
    )
    phase("LOADING_RAW_QUOTES")
    quotes = pd.concat(
        {
            code: pd.read_parquet(prep / "raw-quotes" / f"{code}.parquet")
            for code in source.instruments
        },
        names=["instrument"],
    ).sort_index()
    phase("LOADING_ELIGIBILITY")
    eligibility = {}
    for code in source.instruments:
        rows = source.read_symbol(code)
        eligibility.update(
            {(day, code): source.eligibility_at(rows, code, day) for day in source.calendar}
        )
    results = {}
    for segment in checked["parent_task"]["execution_segments"]:
        sessions = parent_replay._sessions(checked, segment)
        for day in sessions:
            require(
                contract.fees.calculate("0", 1, day)["total"] == 0, "COST_ZERO_FEE_DATE_COVERAGE"
            )
        actions = flat_account_view(checked["actions"], source.calendar, sessions)
        phase("RUNNING_" + segment.upper())
        component = run_personal_portfolio(
            provider_root=prep / "raw-provider",
            calendar=source.calendar,
            execution_sessions=sessions,
            instruments=source.instruments,
            quotes=quotes,
            scores=checked["scores"],
            eligibility=eligibility,
            themes={},
            contract=contract,
            output=output / segment,
            theme_budget_mode="C0_UNKNOWN_ALL_NAMES_CORRELATED",
            action_evidence=actions,
            holding_policy=checked["holding_policy"],
            source_controls=source,
            regulatory_evidence=checked["regulatory"],
        )
        phase("VERIFYING_" + segment.upper())
        path = economic_path(
            output / segment,
            component,
            sessions,
            contract,
            source_controls=source,
            actions=actions,
            holding_policy=checked["holding_policy"],
            regulatory_evidence=checked["regulatory"],
        )
        orders = read_json(output / segment / "execution-orders.json")["orders"]
        require(all(order["fee"] == 0 for order in orders), "COST_NATIVE_FEES_MUST_BE_ZERO")
        results[segment] = path
        write_once(output / segment / "market-path.json", path)
    phase("VERIFYING_INPUTS_AFTER_EXECUTION")
    source.verify_unchanged()
    parent_replay._unchanged(checked, scope)
    checked["regulatory"].verify_unchanged()
    if checked["actions"] is not None:
        checked["actions"].verify_unchanged()
    _request(value, reference)
    require(
        file_hash(output / "predictions.parquet") == value["prediction_sha256"],
        "COST_FINAL_PREDICTION_BYTES",
    )
    report = dict(
        schema_version=RESULT_SCHEMA,
        purpose=PURPOSE,
        namespace=NAMESPACE,
        comparison_id=digest(value),
        fee_mode="ZERO_TRANSACTION_FEES",
        parent_result_id=accepted["result_id"],
        parent_reference_id=reference["reference_id"],
        parent_task_id=accepted["task_id"],
        parent_preparation_id=accepted["preparation_id"],
        parent_contract_id=parent_contract.identity,
        contract_id=contract.identity,
        dataset_id=accepted["dataset_id"],
        source_controls_id=source.identity,
        source_sha256=value["source_sha256"],
        model_runtime=value["model_runtime"],
        prediction_sha256=value["prediction_sha256"],
        prediction_rows=len(checked["scores"]),
        model_fit_count=0,
        parent_model_fit_count=1,
        model_refitted_or_restored=False,
        market_model_fitted_or_predicted=False,
        market_portfolio_run=True,
        execution_segments=list(results),
        capital_cny="30000",
        max_positive_positions=5,
        segments=results,
        diagnostic_only=True,
        scenario_only=True,
        personal_economic_admission=False,
        historical_pit_certified=False,
        profit_or_alpha_certified=False,
        paper_admission=False,
        live_trading_enabled=False,
        fee_status="EXPLICIT_ZERO_TRANSACTION_FEE_RESEARCH_COUNTERFACTUAL",
        risk_status="PARENT_RESEARCH_SCENARIO_NOT_USER_APPROVED",
        limitations=[
            "ALL_2026_PREVIOUSLY_OBSERVED_HISTORY",
            "CASH_LOTS_HOLDINGS_AND_RISK_RECOMPUTED_ON_NEW_NATIVE_PATH",
            "DIVIDEND_TAX_AND_NONTRANSACTION_ACTION_TERMS_FOLLOW_PARENT",
            "PARENT_REGULATORY_SOURCE_AND_HISTORICAL_PIT_LIMITATIONS_RETAINED",
            "DAILY_OPEN_AND_CAPACITY_PROXY",
        ],
    )
    write_once(output / "result.json", report)
    phase("RECORDING")
    recorder = _record(
        output,
        [path for path in sorted(output.rglob("*")) if path.is_file()],
        namespace=NAMESPACE,
    )
    require(
        recorder["recorder_id"] != accepted["recorder"]["recorder_id"],
        "COST_INDEPENDENT_RECORDER_REQUIRED",
    )
    result = {**report, "recorder": recorder}
    result["result_id"] = digest(result)
    write_once(output / "acceptance.json", result)
    phase("COMPLETE")
    return result
