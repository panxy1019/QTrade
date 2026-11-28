"""Run four predeclared paid variants with one accepted immutable C0 context."""

from __future__ import annotations

import csv
import gzip
from dataclasses import fields
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from time import monotonic
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.account_scope import flat_account_view
from qtrade.research.personal.contract import PersonalContract, digest
from qtrade.research.personal.corporate_actions import ActionEvidence
from qtrade.research.personal.fees import require
from qtrade.research.personal.holdings import HoldingPolicy
from qtrade.research.personal.market_preparation import PURPOSE
from qtrade.research.personal.market_task import MarketContract, _record
from qtrade.research.personal.regulatory_risk import RegulatoryEvidence
from qtrade.research.personal.study import economic_contract
from qtrade.research.personal_native_comparison import FILES, _segment
from qtrade.research.personal_p2_context import reuse_source_context
from qtrade.research.personal_p2_strategy import P2Policy, run_p2_portfolio
from qtrade.research.qlib_core.contract import read_json, write_once


def run_experiment(
    *,
    parent_root: Path,
    reference_path: Path,
    preparation_root: Path,
    readiness_path: Path,
    readiness_sha256: str,
    spec_path: Path,
    spec_sha256: str,
    output: Path,
    selected_policy_ids: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    import json

    import pandas as pd

    started = datetime.now(UTC).isoformat()
    begin = monotonic()
    require(not output.exists(), "P2_FRESH_OUTPUT")
    require(file_hash(spec_path) == spec_sha256, "P2_FROZEN_SPEC_PIN")
    spec = read_json(spec_path)
    policy_ids = [policy["policy_id"] for policy in spec["policies"]]
    selection = policy_ids if selected_policy_ids is None else list(selected_policy_ids)
    require(
        bool(selection)
        and len(selection) == len(set(selection))
        and set(selection) <= set(policy_ids),
        "P2_POLICY_SELECTION",
    )
    reference = read_json(reference_path)
    require(
        reference["reference_id"]
        == spec["parent_reference_id"]
        == digest({k: v for k, v in reference.items() if k != "reference_id"}),
        "P2_PARENT_REFERENCE",
    )
    accepted = read_json(parent_root / "acceptance.json")
    task = read_json(parent_root / "task.json")
    require(
        accepted["result_id"]
        == spec["parent_result_id"]
        == digest({k: v for k, v in accepted.items() if k != "result_id"})
        and accepted["task_id"] == digest(task),
        "P2_PARENT_ACCEPTANCE",
    )
    for name in ("acceptance.json", "result.json", "task.json", "predictions.parquet"):
        require(
            file_hash(parent_root / name) == reference["file_pins"][name]["sha256"],
            "P2_PARENT_INPUT_PIN",
        )
    require(
        file_hash(parent_root / "predictions.parquet") == spec["prediction_sha256"],
        "P2_SAME_PREDICTION",
    )
    manifest = read_json(preparation_root / "market-preparation.json")
    require(
        file_hash(preparation_root / "market-preparation.json") == reference["preparation_sha256"]
        and manifest["market_preparation_id"]
        == task["preparation_id"]
        == spec["parent_preparation_id"],
        "P2_ACCEPTED_PREPARATION",
    )
    source_root = Path(__file__).resolve().parents[3]
    for name, expected in reference["source_sha256"].items():
        require(file_hash(source_root / name) == expected, "P2_ORIGINAL_NUMERICAL_SOURCE")
    source_names = (
        "src/qtrade/research/personal_p2_context.py",
        "src/qtrade/research/personal_p2_strategy.py",
        "src/qtrade/research/personal_p2_execution.py",
        "scripts/run_personal_p2_experiment.py",
        "src/qtrade/research/personal_native_comparison.py",
    )
    source_pins = {name: file_hash(source_root / name) for name in source_names}
    raw_basis = gzip.decompress(readiness_path.read_bytes())
    from hashlib import sha256

    require(sha256(raw_basis).hexdigest() == readiness_sha256, "P2_READINESS_BASIS_PIN")
    source, reuse_receipt = reuse_source_context(
        manifest,
        json.loads(raw_basis),
        reuse_preparation_binding=selected_policy_ids is not None and "PARENT_C0" not in selection,
    )
    base = economic_contract(manifest["proposal"]["economics"])
    contract = MarketContract(
        **{
            **{field.name: getattr(base, field.name) for field in fields(PersonalContract)},
            "purpose": PURPOSE,
        }
    )
    scores = pd.read_parquet(parent_root / "predictions.parquet")["score"]
    require(
        len(scores) == accepted["prediction_rows"]
        and scores.index.names == ["datetime", "instrument"]
        and not scores.index.has_duplicates,
        "P2_FIXED_SCORE_GRID",
    )
    regulatory = RegulatoryEvidence(
        Path(task["regulatory_risk"]["root"]), task["regulatory_risk"]["sha256"]
    )
    actions = (
        None
        if task["corporate_actions"] is None
        else ActionEvidence(
            Path(task["corporate_actions"]["root"]),
            task["corporate_actions"]["sha256"],
            source.calendar,
        )
    )
    policy = None if task["holding_policy"] is None else HoldingPolicy(**task["holding_policy"])
    for retained in (parent_root, preparation_root, source.root, source_root, regulatory.root):
        require(
            not output.is_relative_to(retained) and not retained.is_relative_to(output),
            "P2_OUTPUT_DISJOINT",
        )
    output.mkdir(parents=True)
    write_once(output / "experiment-spec.json", spec)
    write_once(output / "execution-selection.json", {"policy_ids": selection})
    write_once(output / "parent-reference.json", reference)
    write_once(output / "numerical-source-pins.json", source_pins)

    def phase(name: str) -> None:
        (output / "phase.json").write_text(
            json.dumps(dict(phase=name, observed_at=datetime.now(UTC).isoformat())),
            encoding="utf-8",
        )
        print(name, flush=True)

    phase("LOADING_ACCEPTED_QUOTES_AND_ELIGIBILITY")
    parts, eligibility = {}, {}
    for i, code in enumerate(source.instruments):
        path = preparation_root / "raw-quotes" / f"{code}.parquet"
        expected = manifest["files"]["raw-quotes/" + code + ".parquet"]
        require(
            path.stat().st_size == expected["bytes"] and file_hash(path) == expected["sha256"],
            "P2_USED_PREP_QUOTE_PIN",
        )
        parts[code] = pd.read_parquet(path)
        rows = source.read_symbol(code)
        eligibility.update(
            {(day, code): source.eligibility_at(rows, code, day) for day in source.calendar}
        )
        if (i + 1) % 500 == 0:
            print(f"p2_source_loaded={i + 1}/{len(source.instruments)}", flush=True)
    quotes = pd.concat(parts, names=["instrument"]).sort_index()
    del parts
    all_results, daily, summary_rows = {}, [], []
    for policy_value in spec["policies"]:
        if policy_value["policy_id"] not in selection:
            continue
        selected = P2Policy(**policy_value)
        run_root = output / selected.policy_id
        run_root.mkdir()
        write_once(run_root / "policy.json", selected.descriptor())
        segments = {}
        for segment, (first, last) in spec["segments"].items():
            phase(selected.policy_id + "_" + segment.upper())
            sessions = [day for day in source.calendar if first <= day <= last]
            component = run_p2_portfolio(
                policy=selected,
                provider_root=preparation_root / "raw-provider",
                calendar=source.calendar,
                execution_sessions=sessions,
                instruments=source.instruments,
                quotes=quotes,
                scores=scores,
                eligibility=eligibility,
                themes={},
                contract=contract,
                output=run_root / segment,
                theme_budget_mode="C0_UNKNOWN_ALL_NAMES_CORRELATED",
                action_evidence=flat_account_view(actions, source.calendar, sessions),
                holding_policy=policy,
                source_controls=source,
                regulatory_evidence=regulatory,
            )
            require((run_root / segment / "report.parquet").is_file(), "P2_NATIVE_PATH_INCOMPLETE")
            pins = {
                segment + "/" + name: dict(
                    bytes=(run_root / segment / name).stat().st_size,
                    sha256=file_hash(run_root / segment / name),
                )
                for name in FILES
            }
            checked = _segment(run_root, segment, pins, role="parent")
            filled = read_json(run_root / segment / "execution-orders.json")["orders"]
            for order in filled:
                require(
                    contract.fees.calculate(
                        str(order["trade_value"]), order["direction"], order["session"]
                    )
                    == {key: Decimal(str(value)) for key, value in order["fee_components"].items()},
                    "P2_EXACT_EXECUTION_FEE_COMPONENTS",
                )
            same_economics = all(
                file_hash(run_root / segment / name)
                == reference["file_pins"][segment + "/" + name]["sha256"]
                for name in (
                    "positions.json",
                    "execution-orders.json",
                    "risk.json",
                    "fifo.json",
                    "accounting.json",
                )
            )
            if selected.policy_id == "PARENT_C0":
                require(same_economics, "P2_PARENT_REPLAY_MISMATCH")
            summary = checked["summary"]
            summary.update(
                policy_id=selected.policy_id,
                segment=segment,
                status="NO_OP"
                if same_economics and selected.policy_id != "PARENT_C0"
                else "EXECUTED",
                matches_original_paid_economics=same_economics,
                budget_exceeded=Decimal(summary["maximum_drawdown"]) >= Decimal("0.10"),
            )
            segments[segment] = dict(
                summary=summary, component_state=component["state"], input_pins=pins
            )
            summary_rows.append(
                {key: value for key, value in summary.items() if not isinstance(value, dict)}
            )
            for row in checked["rows"]:
                daily.append(
                    dict(
                        policy_id=selected.policy_id,
                        segment=segment,
                        **{
                            key: value
                            for key, value in row.items()
                            if key not in {"holdings", "pending_share_rights"}
                        },
                    )
                )
        report = dict(
            schema_version="qtrade.personal-p2-native-variant.v1",
            policy=selected.descriptor(),
            spec_sha256=spec_sha256,
            parent_result_id=accepted["result_id"],
            prediction_sha256=spec["prediction_sha256"],
            source_sha256=source_pins,
            segments=segments,
            model_fit_count=0,
            personal_economic_admission=False,
            historical_pit_certified=False,
            profit_or_alpha_certified=False,
            paper_admission=False,
            live_trading_enabled=False,
        )
        write_once(run_root / "result.json", report)
        phase(selected.policy_id + "_RECORDING")
        recorder = _record(
            run_root,
            [p for p in sorted(run_root.rglob("*")) if p.is_file()],
            namespace="personal-30k-p2-" + selected.policy_id.lower(),
        )
        result = {**report, "recorder": recorder}
        result["result_id"] = digest(result)
        write_once(run_root / "acceptance.json", result)
        all_results[selected.policy_id] = result
    phase("FINAL_LEDGER_COMPARISON")
    for name, values in [("summary.csv", summary_rows), ("daily-comparison.csv", daily)]:
        with (output / name).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    source.verify_unchanged()
    require(
        file_hash(spec_path) == spec_sha256
        and all(file_hash(source_root / name) == pin for name, pin in source_pins.items()),
        "P2_FINAL_INPUT_IDENTITY",
    )
    write_once(output / "source-context-reuse.json", reuse_receipt)
    result = dict(
        schema_version="qtrade.personal-p2-native-experiment.v1",
        state="COMPLETED",
        started_at=started,
        completed_at=datetime.now(UTC).isoformat(),
        elapsed_seconds=monotonic() - begin,
        spec_sha256=spec_sha256,
        parent_result_id=accepted["result_id"],
        prediction_sha256=spec["prediction_sha256"],
        source_sha256=source_pins,
        variants=all_results,
        executed_policy_ids=selection,
        model_fit_count=0,
        original_source_reaudit_performed=False,
        broker_fee_verified=False,
        historical_pit_certified=False,
        profit_or_alpha_certified=False,
        paper_admission=False,
        live_trading_enabled=False,
    )
    result["result_id"] = digest(result)
    write_once(output / "acceptance.json", result)
    phase("COMPLETE")
    return result
