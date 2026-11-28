"""Run the frozen capital subplan over sealed scores; never fit or predict.

This independent diagnostic is not the ordinary REUSE_FROZEN model lifecycle.
Deploy its two added files beside the exact original40 numerical sources.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

MODE = "SEALED_SCORE_PORTFOLIO_DIAGNOSTIC"
NEW_FILES = (
    "src/qtrade/research/qlib_core/capital_portfolio.py",
    "scripts/run_qlib_capital_diagnostic.py",
)
CHILD_TIMEOUT_SECONDS = 7200


def require(value: bool, code: str) -> None:
    if not value:
        raise ValueError("CAPITAL_DIAGNOSTIC_" + code)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def validate_plan(plan: dict[str, Any]) -> None:
    require(plan["schema_version"] == "qtrade.sealed-score-capital-plan.v1", "PLAN_SCHEMA")
    require(plan["model_execution_mode"] == MODE, "MODE")
    require(
        plan["capital_cny"] == [100000, 1000000, 10000000]
        and plan["execution_order_cny"] == [1000000, 100000, 10000000]
        and plan["control_capital_cny"] == 1000000,
        "CAPITAL_GRID",
    )
    require(
        plan["policy_id"] == "topk_dropout"
        and plan["policy_parameters"]
        == {"topk": 20, "n_drop": 2, "hold_thresh": 2, "risk_degree": 0.8},
        "POLICY",
    )
    require(plan["costs"] == {"buy_cost_bps": 8.0, "sell_cost_bps": 13.0, "min_cost": 5.0}, "COSTS")
    require(
        plan["segments"]
        == {
            "train": ["2024-01-02", "2024-12-31"],
            "valid": ["2025-01-02", "2025-12-31"],
            "test": ["2026-01-05", "2026-10-29"],
        }
        and plan["portfolio_segments"] == ["valid", "test"],
        "DATES",
    )
    require(plan["valuation_policy"] == "CONFIRMED_SUSPENSION_LAST_MARK", "VALUATION")
    require(
        plan["benchmark"]
        == {
            "instrument": "SH510300",
            "initial_cash_fraction": 0.8,
            "same_initial_cash_as_strategy": True,
            "one_initial_buy_then_hold": True,
        },
        "BENCHMARK",
    )
    require(
        plan["anchor"]["job_id"] == "1af8fca94984c89dd11e762d04453eea"
        and plan["anchor"]["run_id"] == "qlib-core-e86409d9ee924b9b81c568f48d89f44b"
        and plan["anchor"]["model_id"]
        == "c35639c3cd5324ee0b3a3706cf91de63ceb2cdf0d94c6062044afee69762f510",
        "ANCHOR",
    )
    require(
        all(
            plan[key] is False
            for key in [
                "model_fit_performed",
                "prediction_performed",
                "automatic_retry",
                "live_trading_enabled",
                "paper_admission",
            ]
        ),
        "NO_MODEL_OR_AUTHORITY",
    )
    require(len(plan["original_numeric_sources"]) == 40, "ORIGINAL40")
    pins = [
        *plan["anchor"]["physical_pins"].values(),
        *plan["original_numeric_sources"].values(),
        plan["preparation_sha256"],
        plan["portfolio_driver_baseline_sha256"],
    ]
    require(all(type(v) is str and re.fullmatch(r"[a-f0-9]{64}", v) for v in pins), "HASH_FORMAT")
    require(
        plan["original_numeric_sources"]["src/qtrade/research/qlib_core/portfolio.py"]
        == plan["portfolio_driver_baseline_sha256"],
        "ORIGINAL_DRIVER",
    )
    for key in ["root"]:
        require(PurePosixPath(plan["anchor"][key]).is_absolute(), "ANCHOR_PATH")
    for key in ["dataset_root", "preparation_root"]:
        require(PurePosixPath(plan[key]).is_absolute(), "INPUT_PATH")
    for name in [*plan["anchor"]["physical_pins"], *plan["original_numeric_sources"]]:
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts, "RELATIVE_PIN")


def sources(plan: dict[str, Any], root: Path, expected: list[str]) -> dict[str, str]:
    require(
        len(expected) == 2 and all(re.fullmatch(r"[a-f0-9]{64}", p) for p in expected),
        "IMPLEMENTATION_PINS",
    )
    actual = {name: file_hash(root / name) for name in plan["original_numeric_sources"]}
    require(actual == plan["original_numeric_sources"], "ORIGINAL40_CHANGED")
    extra = {name: file_hash(root / name) for name in NEW_FILES}
    require(list(extra.values()) == expected, "IMPLEMENTATION_CHANGED")
    return {**actual, **extra}


def verify_anchor(plan: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Original complete validators; JSON/hash only, no restore or model load."""
    from qtrade.research.qlib_core import runner

    anchor = Path(plan["anchor"]["root"])
    for name, pin in plan["anchor"]["physical_pins"].items():
        require(file_hash(anchor / name) == pin, "ANCHOR_PHYSICAL_PIN")
    result = runner.verify_result(anchor)
    require(
        result["run_id"] == plan["anchor"]["run_id"]
        and result["model_ref"] == plan["anchor"]["model_id"],
        "ANCHOR_RESULT",
    )
    frozen = read(anchor / "model/frozen.json")
    require(
        frozen["identity"]["source_sha256"]
        == plan["original_numeric_sources"]
        == runner.source_hashes(),
        "FROZEN_ORIGINAL40",
    )
    runner.verify_frozen(anchor / "model", frozen["identity"], plan["anchor"]["model_id"])
    spec = read(anchor / "spec.json")
    require(
        spec["segments"] == plan["segments"]
        and spec["costs"] == plan["costs"]
        and spec["policy_ids"] == ["topk_dropout"]
        and spec["portfolio_segments"] == plan["portfolio_segments"]
        and spec["valuation_policy"] == plan["valuation_policy"]
        and spec["feature_set_id"] == "native9"
        and spec["preparation_sha256"] == plan["preparation_sha256"],
        "ORIGINAL_SPEC",
    )
    require(
        file_hash(Path(plan["preparation_root"]) / "preparation.json")
        == plan["preparation_sha256"],
        "PREPARATION_PIN",
    )
    require(result["prediction_rows"] == 2711135, "SEALED_SCORE_ROWS")
    return result, spec


def execution_runtime(anchor: Path) -> dict[str, Any]:
    frozen = read(anchor / "model/frozen.json")
    versions = {
        name: importlib.metadata.version(name) for name in frozen["identity"]["runtime"]["packages"]
    }
    require(versions == frozen["identity"]["runtime"]["packages"], "PACKAGE_RUNTIME_CHANGED")
    expected = read(anchor / "portfolios/test-topk_dropout/summary.json")["native_sources"]
    actual = {
        name: file_hash(Path(inspect.getfile(importlib.import_module(name)))) for name in expected
    }
    require(actual == expected, "NATIVE_EXECUTION_SOURCE_CHANGED")
    return {
        "packages": versions,
        "native_execution_sources": actual,
        "python": sys.version.split()[0],
    }


def control_parity(anchor: Path, execution: Path, plan: dict[str, Any]) -> dict[str, Any]:
    """Require original physical ledger parity, including fees and every float bit."""
    checks = {}
    for segment in plan["portfolio_segments"]:
        for relative in [f"portfolios/{segment}-topk_dropout", f"market-benchmarks/{segment}"]:
            left, right = anchor / relative, execution / relative
            rejected = (left / "rejection.json").exists()
            require(rejected == (right / "rejection.json").exists(), "CONTROL_STATE_CHANGED")
            if rejected:
                names = [
                    "rejection.json",
                    "failed-valuation.json",
                    "failed-execution-orders.json",
                    "failed-decisions.json",
                    "failed-valuation-audit.json",
                ]
                for root in [left, right]:
                    row = read(root / "rejection.json")
                    require(
                        row["state"] == "REJECTED"
                        and row["metrics"] is None
                        and row["accepted_nav"] is None,
                        "CONTROL_REJECTION_NULL",
                    )
            else:
                names = [*plan["control_acceptance"]["ledger_files"], "summary.json"]
            for name in names:
                require(
                    (left / name).is_file() and (right / name).is_file(), "CONTROL_FILE_MISSING"
                )
                pin = file_hash(left / name)
                require(pin == file_hash(right / name), "CONTROL_LEDGER_NOT_EXACT")
                checks[relative + "/" + name] = {"state": "PHYSICAL_BYTES_EXACT", "sha256": pin}
    return {"state": "EXACT_ONE_MILLION_CONTROL", "numeric_tolerance": 0, "checks": checks}


def execution_diagnostics(root: Path, quotes: Any) -> dict[str, Any]:
    """Only actual fills and observed same-day volume; no extrapolated capacity."""
    import pandas as pd

    if (root / "rejection.json").exists():
        return {
            "state": "REJECTED",
            "accepted_financials": None,
            "reason": read(root / "rejection.json")["reason"],
        }
    orders = read(root / "execution-orders.json")["orders"]
    filled = [o for o in orders if o["deal_amount"] > 0]
    q = quotes.reorder_levels(["datetime", "instrument"]).sort_index()
    participation, missing = [], 0
    for order in filled:
        key = (pd.Timestamp(order["session"]), order["instrument"])
        if key not in q.index:
            missing += 1
            continue
        factor, volume, capacity = (
            float(q.loc[key, c]) for c in ["$factor", "$volume", "$capacity"]
        )
        if not (
            all(math.isfinite(x) for x in [factor, volume, capacity])
            and factor > 0
            and volume > 0
            and capacity >= 0
        ):
            missing += 1
            continue
        amount = order["deal_amount"]
        participation.append(
            {
                "session": order["session"],
                "instrument": order["instrument"],
                "filled_raw_shares": amount * factor,
                "same_day_raw_volume": volume * factor,
                "frozen_capacity_raw_shares": capacity * factor,
                "filled_fraction_same_day_volume": amount / volume,
                "used_fraction_frozen_capacity": amount / capacity if capacity else None,
            }
        )
    daily = {}
    for row in participation:
        key = (row["session"], row["instrument"])
        item = daily.setdefault(key, {**row, "filled_raw_shares_parts": []})
        item["filled_raw_shares_parts"].append(row["filled_raw_shares"])
    for item in daily.values():
        total = math.fsum(item.pop("filled_raw_shares_parts"))
        item["filled_raw_shares"] = total
        item["filled_fraction_same_day_volume"] = total / item["same_day_raw_volume"]
        capacity = item["frozen_capacity_raw_shares"]
        item["used_fraction_frozen_capacity"] = total / capacity if capacity else None
    total_fees = math.fsum(o["fee"] for o in filled)
    minimum_count = sum(o["fee"] == 5.0 for o in filled)
    return {
        "state": "ACTUAL_EXECUTION_WITH_EX_POST_PARTICIPATION_PROXY",
        "submitted": len(orders),
        "filled": len(filled),
        "zero_fill": len(orders) - len(filled),
        "partial_fill": sum(0 < o["deal_amount"] < o["requested_amount"] for o in orders),
        "fees_cny": total_fees,
        "fills_fee_exactly_minimum5": minimum_count,
        "minimum_fee_fill_fraction": minimum_count / len(filled) if filled else None,
        "minimum_fee_amount_fraction": minimum_count * 5.0 / total_fees if total_fees else None,
        "minimum_fee_amount_fraction_basis": "ACTUAL_FEE_OF_EXACT5_FILLS_NOT_COUNTERFACTUAL_DRAG",
        "missing_volume_denominators": missing,
        "participation": participation,
        "order_participation_basis": "EACH_ACTUAL_FILL_ABSOLUTE_SHARES_OVER_FULL_DAY_VOLUME",
        "daily_participation": list(daily.values()),
        "daily_participation_basis": "SUM_BUY_AND_SELL_ABSOLUTE_FILLED_SHARES_PER_STOCK_DAY",
        "maximum_order_participation": max(
            (o["filled_fraction_same_day_volume"] for o in participation), default=None
        ),
        "maximum_same_day_participation": max(
            (o["filled_fraction_same_day_volume"] for o in daily.values()), default=None
        ),
        "orderbook_impact_model": False,
        "pit_float_market_cap_available": False,
        "real_market_capacity_claim": False,
    }


def isolated_output(output: Path, plan: dict[str, Any], repo: Path) -> Path:
    output = output.resolve()
    inputs = [
        repo,
        Path(plan["anchor"]["root"]),
        Path(plan["dataset_root"]),
        Path(plan["preparation_root"]),
    ]
    require(
        not output.exists()
        and all(
            not output.is_relative_to(p.resolve()) and not p.resolve().is_relative_to(output)
            for p in inputs
        ),
        "ISOLATED_NEW_OUTPUT",
    )
    require(not any(p.is_symlink() for p in [output, *output.parents]), "NO_OUTPUT_SYMLINK")
    return output


def worker(plan: dict[str, Any], capital: int, output: Path) -> dict[str, Any]:
    import pandas as pd
    from qtrade.research.qlib_core import capital_portfolio, data

    require(capital in plan["capital_cny"] and not output.exists(), "WORKER_CASE")
    repo = Path(__file__).resolve().parents[1]
    output = isolated_output(output, plan, repo)
    require(
        Path(capital_portfolio.__file__).resolve() == repo / NEW_FILES[0], "ADAPTER_IMPORT_LOCATION"
    )
    _, spec = verify_anchor(plan)
    runtime = execution_runtime(Path(plan["anchor"]["root"]))
    bundle = data.load_bundle(Path(plan["dataset_root"]), Path(plan["preparation_root"]), spec)
    scores_path = Path(plan["anchor"]["root"]) / "scores.parquet"
    scores = pd.read_parquet(scores_path)["score"]
    require(len(scores) == 2711135 and scores.index.is_unique, "SCORE_GRID")
    output.mkdir()
    rows, benchmarks, diagnostics = [], {}, {}
    for segment in plan["portfolio_segments"]:
        benchmark = capital_portfolio.run_market_benchmark(
            bundle.get("market_benchmark"),
            spec,
            segment,
            output / "market-benchmarks" / segment,
            initial_cash=capital,
        )
        benchmarks[segment] = benchmark
        path = output / "portfolios" / f"{segment}-topk_dropout"
        row = capital_portfolio.run_portfolio_attempt(
            bundle, spec, scores, segment, "topk_dropout", path, initial_cash=capital
        )
        rows.append(row)
        diagnostics[segment] = execution_diagnostics(path, bundle["quotes"])
    result = {
        "computation_mode": MODE,
        "initial_cash": capital,
        "portfolio_runs": rows,
        "market_benchmarks": benchmarks,
        "execution_diagnostics": diagnostics,
        "model_fit_performed": False,
        "prediction_performed": False,
        "execution_runtime": runtime,
    }
    write(output / "outcomes.json", result)
    require(
        file_hash(scores_path) == plan["anchor"]["physical_pins"]["scores.parquet"],
        "SEALED_SCORES_CHANGED",
    )
    return result


def run(
    args: argparse.Namespace, plan: dict[str, Any], source_map: dict[str, str]
) -> dict[str, Any]:
    from qlib.workflow import R
    from qtrade.research.qlib_core import runner
    from qtrade.research.qlib_core.contract import inventory

    original, _ = verify_anchor(plan)
    repo = Path(__file__).resolve().parents[1]
    output = isolated_output(args.output, plan, repo)
    output.mkdir(parents=True)
    write(output / "plan.json", plan)
    write(
        output / "attempt.json",
        {
            "started_at": datetime.now(UTC).isoformat(),
            "mode": MODE,
            "source42": source_map,
            "automatic_retry": False,
        },
    )
    runner._initialize(Path(plan["preparation_root"]) / "inputs/provider", output / "tracking")
    cases, control = [], None
    for capital in plan["execution_order_cny"]:
        require(capital == 1000000 or control is not None, "CONTROL_REQUIRED_BEFORE_SCALES")
        case = output / f"cash-{capital}"
        case.mkdir()
        run_id = "qlib-capital-" + uuid4().hex
        with R.start(experiment_name="qtrade-sealed-score-capital", recorder_name=run_id):
            recorder = R.get_recorder()
            argv = [
                sys.executable,
                "-B",
                "-P",
                "-m",
                "scripts.run_qlib_capital_diagnostic",
                "--plan",
                str(args.plan),
                "--plan-sha256",
                args.plan_sha256,
                "--module-sha256",
                args.module_sha256,
                "--cli-sha256",
                args.cli_sha256,
                "--output",
                str(case / "execution"),
                "--worker-capital",
                str(capital),
            ]
            with (
                (case / "child.stdout.log").open("xb") as stdout,
                (case / "child.stderr.log").open("xb") as stderr,
            ):
                child = subprocess.run(
                    argv, stdout=stdout, stderr=stderr, timeout=CHILD_TIMEOUT_SECONDS, check=False
                )
            require(child.returncode == 0, "NATIVE_CAPITAL_CHILD_FAILED")
            outcomes = read(case / "execution/outcomes.json")
            if capital == 1000000:
                control = control_parity(Path(plan["anchor"]["root"]), case / "execution", plan)
                write(case / "control-parity.json", control)
            result = {
                **outcomes,
                "run_id": run_id,
                "recorder_id": recorder.id,
                "source_model_ref": plan["anchor"]["model_id"],
                "source_run_id": original["run_id"],
                "source_score_sha256": plan["anchor"]["physical_pins"]["scores.parquet"],
                "execution_sources42": source_map,
                "research_authority": "NATIVE_RECORDER_ARTIFACTS",
                "control_accepted": control["state"],
                "live_trading_enabled": False,
                "paper_admission": False,
                "historical_pit_certified": False,
            }
            write(case / "capital-result.json", result)
            recorder.log_params(
                mode=MODE, initial_cash=str(capital), source_model=plan["anchor"]["model_id"]
            )
            saved = [case / "execution", case / "capital-result.json", output / "plan.json"]
            if capital == 1000000:
                saved.append(case / "control-parity.json")
            for path in saved:
                recorder.save_objects(
                    local_path=str(path),
                    artifact_path=("research/" + path.name if path.is_dir() else "research"),
                )
            recorder.save_objects(
                local_path=str(Path(plan["anchor"]["root"]) / "scores.parquet"),
                artifact_path="sealed-input",
            )
        if recorder.async_log is not None:
            recorder.async_log.wait()
        require(recorder.client.get_run(recorder.id).info.status == "FINISHED", "RECORDER_FINISHED")
        artifacts = Path(recorder.get_local_dir()) / "artifacts"
        require(
            artifacts.resolve().is_relative_to((output / "tracking").resolve()), "RECORDER_LOCATION"
        )
        seal = {
            "recorder_id": recorder.id,
            "status_at_seal": "FINISHED",
            "artifact_directory": artifacts.relative_to(output).as_posix(),
            "artifacts": inventory(artifacts),
        }
        write(case / "recorder-seal.json", seal)
        require(read(artifacts / "research/capital-result.json") == result, "RECORDER_AUTHORITY")
        cases.append(
            {
                "initial_cash": capital,
                "run_id": run_id,
                "recorder_id": recorder.id,
                "result_path": str(case / "capital-result.json"),
                "result_sha256": file_hash(case / "capital-result.json"),
                "recorder_seal_sha256": file_hash(case / "recorder-seal.json"),
            }
        )
    verify_anchor(plan)
    require(
        sources(plan, repo, [args.module_sha256, args.cli_sha256]) == source_map, "SOURCE_CHANGED"
    )
    result = {
        "state": "COMPLETE_SEALED_SCORE_CAPITAL_DIAGNOSTIC",
        "computation_mode": MODE,
        "cases": cases,
        "control_state": control["state"],
        "model_fit_performed": False,
        "prediction_performed": False,
        "live_trading_enabled": False,
        "paper_admission": False,
        "original_refusals_rewritten": False,
        "real_market_capacity_claim": False,
        "files": runner.inventory(output, {"result.json"}, skip_tracking=True),
    }
    write(output / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--module-sha256", required=True)
    parser.add_argument("--cli-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-capital", type=int, choices=[100000, 1000000, 10000000])
    args = parser.parse_args()
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_DISABLED")
    require(sys.version_info[:2] == (3, 11), "PYTHON311")
    require(os.environ.get("PYTHONHASHSEED") == "0", "HASHSEED_ZERO")
    require(file_hash(args.plan) == args.plan_sha256, "PLAN_PIN")
    plan = read(args.plan)
    validate_plan(plan)
    repo = Path(__file__).resolve().parents[1]
    source_map = sources(plan, repo, [args.module_sha256, args.cli_sha256])
    from qtrade.research_startup import configure_numeric_startup

    configure_numeric_startup()
    require(importlib.import_module("qlib").__version__ == "0.9.7", "QLIB097")
    result = (
        worker(plan, args.worker_capital, args.output)
        if args.worker_capital is not None
        else run(args, plan, source_map)
    )
    print(
        json.dumps(
            {k: result[k] for k in ["state", "computation_mode", "control_state"] if k in result},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
