"""Offline counterexamples only: no Qlib engine, SDK, archive or account execution."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest

FIXTURE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("CAPITAL_CANDIDATE_ROOT", str(FIXTURE_ROOT))).resolve()
PLAN_PATH = Path(
    os.environ.get(
        "CAPITAL_PLAN_PATH", str(ROOT / "plans/SEALED_SCORE_CAPITAL_DIAGNOSTIC_20261106.json")
    )
)
BASELINE_PATH = Path(
    os.environ.get(
        "CAPITAL_BASELINE_PATH", str(ROOT / "tests/fixtures/qlib_capital/source40_portfolio.py")
    )
)


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cli = load(ROOT / "scripts/run_qlib_capital_diagnostic.py", "capital_diagnostic_test_cli")


@pytest.fixture
def adapter():
    return load(
        ROOT / "src/qtrade/research/qlib_core/capital_portfolio.py",
        "qtrade.research.qlib_core.capital_portfolio",
    )


@pytest.fixture
def plan():
    return json.loads(PLAN_PATH.read_bytes())


def test_declared_plan_is_c356_not_incremental_and_no_fit(plan):
    cli.validate_plan(plan)
    assert plan["anchor"]["job_id"] == "1af8fca94984c89dd11e762d04453eea"
    assert plan["model_fit_performed"] is plan["prediction_performed"] is False


@pytest.mark.parametrize(
    "key,value",
    [
        ("execution_order_cny", [100000, 1000000, 10000000]),
        ("costs", {"buy_cost_bps": 0.0, "sell_cost_bps": 0.0, "min_cost": 0.0}),
        ("policy_id", "equal_daily"),
        ("model_fit_performed", True),
    ],
)
def test_contract_drift_rejected(plan, key, value):
    plan[key] = value
    with pytest.raises(ValueError):
        cli.validate_plan(plan)


def test_external_pin_typo_and_wrong_anchor_rejected(plan):
    plan["anchor"]["physical_pins"]["scores.parquet"] += "f"
    with pytest.raises(ValueError, match="HASH_FORMAT"):
        cli.validate_plan(plan)
    plan["anchor"]["job_id"] = "b60f-unrelated-incremental-model"
    with pytest.raises(ValueError, match="ANCHOR"):
        cli.validate_plan(plan)


@pytest.mark.parametrize("cash", [True, "1000000", 0, -1, float("nan"), float("inf"), 999999])
def test_cash_guard_precedes_any_output(adapter, tmp_path, cash):
    target = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="DECLARED_INITIAL_CASH"):
        adapter.run_portfolio({}, {}, None, "test", "topk_dropout", target, initial_cash=cash)
    assert not target.exists()


def test_old_default_and_only_three_capitals(adapter):
    assert adapter.run_portfolio.__kwdefaults__["initial_cash"] == 1_000_000.0
    assert [adapter._cash(x) for x in [100000, 1000000, 10000000]] == [1e5, 1e6, 1e7]


def test_benchmark_preserves_actual_open_80pct_then_no_rebalance(adapter, monkeypatch):
    class Base:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class Order:
        BUY = 1

        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    native = SimpleNamespace(Order=Order, TradeDecisionWO=lambda orders, strategy: orders)
    modules = {
        "qlib.contrib.strategy.signal_strategy": SimpleNamespace(BaseSignalStrategy=Base),
        "qlib.backtest.decision": native,
    }
    monkeypatch.setattr(adapter, "import_module", modules.__getitem__)
    day = pd.Timestamp("2026-01-06")
    quotes = pd.DataFrame({"$open": [10.0]}, index=pd.MultiIndex.from_tuples([("SH510300", day)]))
    for cash in [100000, 1000000, 10000000]:
        audit = []
        strategy = adapter._benchmark_factory(None, quotes, ["SH510300"], audit)
        strategy.trade_position = SimpleNamespace(get_cash=lambda cash=cash: cash)
        strategy.trade_calendar = SimpleNamespace(
            get_trade_step=lambda: 0,
            get_step_time=lambda step, shift=0: (day - pd.Timedelta(days=shift), day),
        )
        orders = strategy.generate_trade_decision()
        assert orders[0].amount == 0.8 * cash / 10.0
        assert audit[-1]["price_information"] == "OBSERVED_EXECUTION_OPEN_FOR_SIZING"
        strategy.trade_calendar.get_trade_step = lambda: 1
        assert strategy.generate_trade_decision() == []


def control_fixture(tmp_path, plan):
    old, new = tmp_path / "old", tmp_path / "new"
    for segment in plan["portfolio_segments"]:
        for rel in [f"portfolios/{segment}-topk_dropout", f"market-benchmarks/{segment}"]:
            for base in [old, new]:
                target = base / rel
                target.mkdir(parents=True)
                if segment == "valid" and rel.startswith("portfolios"):
                    row = {"state": "REJECTED", "metrics": None, "accepted_nav": None}
                    (target / "rejection.json").write_text(json.dumps(row))
                    for name in [
                        "failed-valuation.json",
                        "failed-execution-orders.json",
                        "failed-decisions.json",
                        "failed-valuation-audit.json",
                    ]:
                        (target / name).write_text("{}")
                else:
                    for name in [*plan["control_acceptance"]["ledger_files"], "summary.json"]:
                        (target / name).write_bytes(b"PINNED_OFFLINE_BYTE_FIXTURE")
    return old, new


def test_control_requires_all_real_ledger_bytes_and_preserves_null(plan, tmp_path):
    old, new = control_fixture(tmp_path, plan)
    proof = cli.control_parity(old, new, plan)
    assert proof["state"] == "EXACT_ONE_MILLION_CONTROL"
    assert len(proof["checks"]) == 29
    reject = new / "portfolios/valid-topk_dropout/rejection.json"
    reject.write_text(json.dumps({"state": "REJECTED", "metrics": {}, "accepted_nav": 0}))
    with pytest.raises(ValueError, match="CONTROL_REJECTION_NULL"):
        cli.control_parity(old, new, plan)


@pytest.mark.parametrize(
    "relative",
    [
        "portfolios/test-topk_dropout/positions.json",
        "portfolios/test-topk_dropout/execution-orders.json",
        "market-benchmarks/test/report.parquet",
    ],
)
def test_control_detects_one_byte_change_in_account_fill_or_etf(plan, tmp_path, relative):
    old, new = control_fixture(tmp_path, plan)
    path = new / relative
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="CONTROL_LEDGER_NOT_EXACT"):
        cli.control_parity(old, new, plan)


def test_output_guard_rejects_old_archive_before_writing(plan, tmp_path):
    for key in ["dataset_root", "preparation_root"]:
        plan[key] = str(tmp_path / key)
    plan["anchor"]["root"] = str(tmp_path / "archive")
    with pytest.raises(ValueError, match="ISOLATED_NEW_OUTPUT"):
        cli.isolated_output(tmp_path / "archive/new", plan, tmp_path / "repo")
    assert not (tmp_path / "archive").exists()


def test_participation_is_ex_post_not_scaled_capacity(tmp_path):
    row = {
        "session": "2026-01-06",
        "instrument": "SH600000",
        "deal_amount": 20.0,
        "requested_amount": 40.0,
        "fee": 5.0,
    }
    (tmp_path / "execution-orders.json").write_text(json.dumps({"orders": [row, dict(row)]}))
    quotes = pd.DataFrame(
        {"$factor": [2.0], "$volume": [1000.0], "$capacity": [100.0]},
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2026-01-06"), "SH600000")], names=["datetime", "instrument"]
        ),
    )
    proof = cli.execution_diagnostics(tmp_path, quotes)
    assert proof["partial_fill"] == 2 and proof["filled"] == 2
    assert proof["fees_cny"] == 10.0 and proof["fills_fee_exactly_minimum5"] == 2
    assert proof["minimum_fee_fill_fraction"] == 1.0
    assert proof["minimum_fee_amount_fraction"] == 1.0
    assert proof["participation"][0]["filled_raw_shares"] == 40
    assert proof["participation"][0]["same_day_raw_volume"] == 2000
    assert proof["maximum_same_day_participation"] == 0.04
    assert proof["maximum_order_participation"] == 0.02
    assert proof["daily_participation"][0]["filled_raw_shares"] == 80.0
    assert proof["daily_participation"][0]["used_fraction_frozen_capacity"] == 0.4
    assert proof["real_market_capacity_claim"] is False
    quotes.loc[:, "$volume"] = float("nan")
    proof = cli.execution_diagnostics(tmp_path, quotes)
    assert proof["missing_volume_denominators"] == 2
    assert proof["maximum_same_day_participation"] is None


def test_importing_cli_never_imports_model_or_qlib(monkeypatch):
    original = __import__

    def guarded(name, *args, **kwargs):
        assert not (name == "qlib" or name.startswith("qlib.") or name.startswith("qtrade."))
        return original(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", guarded)
    load(ROOT / "scripts/run_qlib_capital_diagnostic.py", "capital_no_runtime_import")


def test_adapter_exchange_and_all_accounting_guards_unchanged_ast():
    old = ast.parse(BASELINE_PATH.read_bytes())
    new = ast.parse((ROOT / "src/qtrade/research/qlib_core/capital_portfolio.py").read_bytes())
    old_fn = next(
        n for n in old.body if isinstance(n, ast.FunctionDef) and n.name == "run_portfolio"
    )
    new_fn = copy.deepcopy(
        next(n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == "run_portfolio")
    )
    new_fn.args.kwonlyargs.pop()
    new_fn.args.kw_defaults.pop()
    # Only explicit, reviewed driver adaptation sites are normalized.
    body = new_fn.body
    body[:] = [
        n
        for n in body
        if not (
            isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id == "initial_cash"
        )
        and not (
            isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Call)
            and any(
                isinstance(a, ast.Constant) and a.value == "CAPITAL_POLICY_SCOPE"
                for a in n.value.args
            )
        )
    ]
    for i, node in enumerate(body):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "component":
                body[i] = ast.parse("component = components.policy(policy)").body[0]
            elif node.targets[0].id == "strategy":
                body[i] = ast.parse(
                    "strategy = component.factory(policy, selected, quotes, "
                    'bundle["raw_closes"], decisions)'
                ).body[0]
        if isinstance(node, ast.If) and isinstance(node.test, ast.BoolOp):
            if any(
                isinstance(x, ast.Attribute) and x.attr == "inverse_volatility_history"
                for x in ast.walk(node.test)
            ):
                node.test = ast.parse("component.inverse_volatility_history", mode="eval").body
            elif any(
                isinstance(x, ast.Attribute) and x.attr == "uses_weight_order_generator"
                for x in ast.walk(node.test)
            ):
                node.test.values = [
                    x
                    for x in node.test.values
                    if not (
                        isinstance(x, ast.Compare)
                        and isinstance(x.left, ast.Name)
                        and x.left.id == "component"
                    )
                ]

    class OldCash(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.Constant(1_000_000.0) if node.id == "initial_cash" else node

    new_fn = OldCash().visit(new_fn)
    assert ast.dump(old_fn, include_attributes=False) == ast.dump(new_fn, include_attributes=False)


def test_missing_benchmark_cannot_turn_into_zero_return(adapter, tmp_path):
    with pytest.raises(ValueError, match="PINNED_BENCHMARK_REQUIRED"):
        adapter.run_market_benchmark(None, {}, "test", tmp_path / "none", initial_cash=100000)
    assert not (tmp_path / "none").exists()


def test_new_capital_held_mark_still_null_and_other_errors_fail(adapter, tmp_path, monkeypatch):
    def held(*args, **kwargs):
        assert kwargs["initial_cash"] == 100000
        tmp_path.mkdir(exist_ok=True)
        for name in [
            "failed-valuation.json",
            "failed-execution-orders.json",
            "failed-decisions.json",
        ]:
            (tmp_path / name).write_text("{}")
        raise adapter.original.HeldMarkUnavailable({"session": "2025-04-30"})

    monkeypatch.setattr(adapter, "run_portfolio", held)
    result = adapter.run_portfolio_attempt(
        {}, {}, None, "valid", "topk_dropout", tmp_path, initial_cash=100000
    )
    assert result["metrics"] is None and result["accepted_nav"] is None
    assert result["state"] == "REJECTED" and result["rejection_session"] == "2025-04-30"

    def programming_error(*args, **kwargs):
        raise ValueError("unexpected bug")

    monkeypatch.setattr(adapter, "run_portfolio", programming_error)
    with pytest.raises(ValueError, match="unexpected bug"):
        adapter.run_portfolio_attempt(
            {}, {}, None, "test", "topk_dropout", tmp_path, initial_cash=100000
        )


def test_cli_has_no_fit_predict_restore_or_sdk_execution_calls():
    tree = ast.parse((ROOT / "scripts/run_qlib_capital_diagnostic.py").read_bytes())
    forbidden = {
        "fit",
        "predict",
        "execute_job",
        "restore_probe",
        "compile_task",
        "login",
        "query_history_k_data_plus",
        "load_native",
        "pickle",
        "read_pickle",
    }
    calls = {
        node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute))
    }
    assert not calls & forbidden
    assert "verify_frozen" in calls and "verify_result" in calls


def test_failed_one_million_control_never_executes_other_capitals(plan, tmp_path, monkeypatch):
    from qtrade.research.qlib_core import runner

    class Context:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    flow = ModuleType("qlib.workflow")
    flow.R = SimpleNamespace(
        start=lambda **kwargs: Context(),
        get_recorder=lambda: SimpleNamespace(id="OFFLINE_FAKE_RECORDER"),
    )
    monkeypatch.setitem(sys.modules, "qlib", ModuleType("qlib"))
    monkeypatch.setitem(sys.modules, "qlib.workflow", flow)
    monkeypatch.setattr(runner, "_initialize", lambda *args: None)
    monkeypatch.setattr(cli, "verify_anchor", lambda p: ({"run_id": "OFFLINE_FIXTURE"}, {}))
    # Local pytest temp is inside the staging source tree. This orchestration
    # fixture uses a distinct synthetic code root; the real guard is tested above.
    real_isolation = cli.isolated_output
    monkeypatch.setattr(
        cli,
        "isolated_output",
        lambda output, contract, repo: real_isolation(
            output, contract, tmp_path / "OFFLINE_CODE_ROOT"
        ),
    )
    seen = []

    def child(argv, **kwargs):
        seen.append(int(argv[-1]))
        target = Path(argv[argv.index("--output") + 1])
        target.mkdir()
        (target / "outcomes.json").write_text("{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.subprocess, "run", child)

    def reject_control(*args):
        raise ValueError("CAPITAL_DIAGNOSTIC_CONTROL_LEDGER_NOT_EXACT")

    monkeypatch.setattr(cli, "control_parity", reject_control)
    args = SimpleNamespace(
        output=tmp_path / "NEW",
        plan=PLAN_PATH,
        plan_sha256="a" * 64,
        module_sha256="b" * 64,
        cli_sha256="c" * 64,
    )
    with pytest.raises(ValueError, match="CONTROL_LEDGER_NOT_EXACT"):
        cli.run(args, plan, {})
    assert seen == [1000000]
    assert not (args.output / "cash-100000").exists()
    assert not (args.output / "cash-10000000").exists()


@pytest.mark.parametrize("worker_capital", [None, 1000000])
@pytest.mark.parametrize("output_kind", ["old-anchor", "existing-output"])
def test_main_rejection_never_writes_failure_into_unowned_directory(
    tmp_path, monkeypatch, worker_capital, output_kind
):
    from qtrade import research_startup

    output = tmp_path / output_kind
    output.mkdir()
    (output / "result.json").write_bytes(b"ORIGINAL_ARCHIVE_BYTES_NOT_A_REAL_ACCOUNT")
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    argv = [
        "capital-diagnostic",
        "--plan",
        str(PLAN_PATH),
        "--plan-sha256",
        cli.file_hash(PLAN_PATH),
        "--module-sha256",
        "b" * 64,
        "--cli-sha256",
        "c" * 64,
        "--output",
        str(output),
    ]
    if worker_capital is not None:
        argv += ["--worker-capital", str(worker_capital)]
    monkeypatch.setattr(cli.sys, "argv", argv)
    monkeypatch.setattr(cli.sys, "version_info", (3, 11, 17))
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setattr(cli, "sources", lambda *args: {})
    monkeypatch.setattr(research_startup, "configure_numeric_startup", lambda: None)
    original_import = cli.importlib.import_module
    monkeypatch.setattr(
        cli.importlib,
        "import_module",
        lambda name: (
            SimpleNamespace(__version__="0.9.7") if name == "qlib" else original_import(name)
        ),
    )
    entered = []

    def refuse(*args):
        entered.append(True)
        # Test the real output guard reached from main. This local fixture has
        # neither a model nor Qlib runtime; old main would nevertheless write
        # failure.json after this rejection.
        return cli.isolated_output(
            output,
            {
                "anchor": {"root": str(output)},
                "dataset_root": str(tmp_path / "DATA"),
                "preparation_root": str(tmp_path / "PREP"),
            },
            tmp_path / "CODE",
        )

    monkeypatch.setattr(cli, "run", refuse)
    monkeypatch.setattr(cli, "worker", refuse)
    with pytest.raises(ValueError, match="ISOLATED_NEW_OUTPUT"):
        cli.main()
    assert entered == [True]
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before
    assert not (output / "failure.json").exists()


def test_real_inventory_boundaries_exclude_mutable_store_but_not_sealed_artifacts(tmp_path):
    from qtrade.research.qlib_core import contract, runner

    (tmp_path / "tracking").mkdir()
    (tmp_path / "tracking/meta.yaml").write_bytes(b"MUTABLE_MLFLOW_METADATA")
    (tmp_path / "recorder-seal.json").write_bytes(b"IMMUTABLE_SEAL_FIXTURE")
    (tmp_path / "result.json").write_bytes(b"ROOT_INDEX_SELF_EXCLUSION")
    # This is the real old API mismatch, not a mock accepting arbitrary kwargs.
    with pytest.raises(TypeError, match="skip_tracking"):
        contract.inventory(tmp_path, {"result.json"}, skip_tracking=True)
    root_files = runner.inventory(tmp_path, {"result.json"}, skip_tracking=True)
    assert set(root_files) == {"recorder-seal.json"}
    artifact_files = contract.inventory(tmp_path)
    assert set(artifact_files) == {"tracking/meta.yaml", "recorder-seal.json", "result.json"}


def test_three_case_fake_orchestration_reaches_real_final_inventory(plan, tmp_path, monkeypatch):
    """IPC/Recorder are file fixtures; no engine, model or economic execution."""
    from qtrade.research.qlib_core import contract, runner

    anchor, template = control_fixture(tmp_path / "CONTROL", plan)
    (anchor / "scores.parquet").write_bytes(b"SEALED_SCORE_BYTES_OFFLINE_FIXTURE")
    plan["anchor"]["root"] = str(anchor)
    plan["dataset_root"] = str(tmp_path / "UNUSED_DATA")
    plan["preparation_root"] = str(tmp_path / "UNUSED_PREPARATION")
    output = tmp_path / "o"
    recorders = []

    class Recorder:
        def __init__(self):
            self.id = f"r{len(recorders)}"
            self.async_log = None
            self.local = output / "tracking" / "e" / self.id
            self.artifacts = self.local / "artifacts"
            (self.artifacts / "tracking").mkdir(parents=True)
            (self.artifacts / "tracking/user-payload.bin").write_bytes(
                b"ARTIFACT_NAMED_TRACKING_IS_STILL_SEALED"
            )
            (self.local / "meta.yaml").write_bytes(b"MUTABLE_RECORDER_METADATA")
            self.client = SimpleNamespace(
                get_run=lambda recorder_id: SimpleNamespace(info=SimpleNamespace(status="FINISHED"))
            )
            recorders.append(self)

        def log_params(self, **kwargs):
            pass

        def get_local_dir(self):
            return str(self.local)

        def save_objects(self, *, local_path, artifact_path):
            source = Path(local_path)
            destination = self.artifacts / artifact_path
            if source.is_dir():
                shutil.copytree(source, destination)
            else:
                destination.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination / source.name)

    class Context:
        def __enter__(self):
            self.recorder = Recorder()
            return self

        def __exit__(self, *args):
            return False

    flow = ModuleType("qlib.workflow")
    flow.R = SimpleNamespace(start=lambda **kwargs: Context(), get_recorder=lambda: recorders[-1])
    monkeypatch.setitem(sys.modules, "qlib", ModuleType("qlib"))
    monkeypatch.setitem(sys.modules, "qlib.workflow", flow)
    monkeypatch.setattr(runner, "_initialize", lambda *args: None)
    monkeypatch.setattr(cli, "verify_anchor", lambda p: ({"run_id": "OFFLINE_FAKE_SOURCE"}, {}))
    source_map = {"OFFLINE_SOURCE_PIN_ONLY": "f" * 64}
    monkeypatch.setattr(cli, "sources", lambda *args: source_map)
    executed = []

    def fake_child(argv, **kwargs):
        cash = int(argv[-1])
        executed.append(cash)
        execution = Path(argv[argv.index("--output") + 1])
        shutil.copytree(template, execution)
        cli.write(
            execution / "outcomes.json",
            {
                "initial_cash": cash,
                "model_fit_performed": False,
                "prediction_performed": False,
                "fixture_only_not_economic_result": True,
            },
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.subprocess, "run", fake_child)
    args = SimpleNamespace(
        output=output,
        plan=PLAN_PATH,
        plan_sha256="a" * 64,
        module_sha256="b" * 64,
        cli_sha256="c" * 64,
    )
    result = cli.run(args, plan, source_map)
    assert executed == [1000000, 100000, 10000000]
    assert cli.read(output / "result.json") == result
    assert result["files"] == runner.inventory(output, {"result.json"}, skip_tracking=True)
    assert not any(name == "tracking" or name.startswith("tracking/") for name in result["files"])
    assert len(result["cases"]) == len(recorders) == 3
    for case, recorder in zip(result["cases"], recorders, strict=True):
        case_root = output / f"cash-{case['initial_cash']}"
        seal = cli.read(case_root / "recorder-seal.json")
        assert seal["artifacts"] == contract.inventory(recorder.artifacts)
        assert "research/capital-result.json" in seal["artifacts"]
        assert "research/execution/outcomes.json" in seal["artifacts"]
        assert "sealed-input/scores.parquet" in seal["artifacts"]
        assert "tracking/user-payload.bin" in seal["artifacts"]
        assert f"cash-{case['initial_cash']}/recorder-seal.json" in result["files"]
        assert cli.read(recorder.artifacts / "research/capital-result.json") == cli.read(
            case_root / "capital-result.json"
        )
        (recorder.local / "meta.yaml").write_bytes(b"LEGITIMATE_POST_FINISH_METADATA_CHANGE")
        assert result["files"] == runner.inventory(output, {"result.json"}, skip_tracking=True)
        assert seal["artifacts"] == contract.inventory(recorder.artifacts)
        (recorder.artifacts / "sealed-input/scores.parquet").write_bytes(b"CORRUPTED_FIXTURE")
        assert seal["artifacts"] != contract.inventory(recorder.artifacts)
