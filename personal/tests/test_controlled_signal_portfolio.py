"""V2 serialization/replay boundary tests, with an explicitly non-native backend.

Only the context sample is collected in an actual seed-zero interpreter. These
tests reuse the existing declared accounting boundary double; genuine native
startup/decision and supervised integration are separate dependency-gated tests.
"""

# ruff: noqa: F811 -- shared pytest fixture names are injected parameters.
from __future__ import annotations

import json

import pytest
from test_execution_context import child
from test_factor_long_backtest import long_case  # noqa: F401
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_signal_portfolio import item, portfolio_double, run, signal_case  # noqa: F401
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401

from qtrade.monitoring.data_freshness import signed
from qtrade.research import execution_context as context
from qtrade.research import experiment_comparison as comparison
from qtrade.research import factor_strategy_backtest as native
from qtrade.research import platform_experiments as platform
from qtrade.research import signal_portfolio as signal
from qtrade.research.data_versions import file_hash


@pytest.fixture
def controlled_boundary(monkeypatch):
    sample = child("import json; from qtrade.research.execution_context import capture;"
                   " print(json.dumps(capture()))")
    monkeypatch.setattr(context, "capture", lambda: sample)

    def execute(*args):
        report, positions, packages = portfolio_double(*args)
        packages.update(qlib_position_source_sha256="f" * 64, pandas="BOUNDARY", numpy="BOUNDARY")
        return report, positions, packages

    monkeypatch.setattr(native, "execute_native", execute)
    return sample


def test_v1_legacy_and_v2_controlled_replay_keep_distinct_net_groups(
    signal_case, controlled_boundary, tmp_path, monkeypatch
):
    case = signal_case
    legacy = run(case, tmp_path / "legacy")
    assert legacy["schema_version"] == signal.RESULT_SCHEMA
    assert context.LEGACY_LIMITATION in legacy["limitations"]
    assert "execution_context" not in legacy
    monkeypatch.setenv(context.MARKER, context.POLICY)
    controlled = run(case, tmp_path / "controlled")
    assert controlled["schema_version"] == signal.CONTROLLED_RESULT_SCHEMA
    assert controlled["execution_context"] == controlled_boundary
    assert context.LEGACY_LIMITATION not in controlled["limitations"]
    assert signal.verify_signal_portfolio(
        tmp_path / "legacy", parent_root=case.archive,
        parent_specification_sha256=case.manifest["specification_sha256"]) == legacy
    assert signal.verify_signal_portfolio(
        tmp_path / "controlled", parent_root=case.archive,
        parent_specification_sha256=case.manifest["specification_sha256"]) == controlled
    result = comparison.compare_archives(
        [item(case, tmp_path / "legacy"), item(case, tmp_path / "controlled")],
        output=tmp_path / "comparison", source_revision="c" * 40)
    a, b = result["rows"]
    assert a["net_group_id"] != b["net_group_id"]
    assert a["net_group_id"] is not None and b["net_group_id"] is not None
    assert a["ic_group_id"] == b["ic_group_id"]
    assert sum("execution_context" in row["net_contract"] for row in result["rows"]) == 1
    projected = platform._project(result, platform._bounded_inventory(tmp_path / "comparison"))
    old = next(row for row in projected["rows"]
               if row["source"]["archive_kind"] == signal.ARCHIVE_SCHEMA)
    new = next(row for row in projected["rows"]
               if row["source"]["archive_kind"] == signal.CONTROLLED_ARCHIVE_SCHEMA)
    assert old["net_group_id"] != new["net_group_id"]
    assert old["source"]["archive_kind"] == signal.ARCHIVE_SCHEMA
    assert "execution_context" not in old
    assert new["source"]["archive_kind"] == signal.CONTROLLED_ARCHIVE_SCHEMA
    assert new["execution_context"] == controlled_boundary


def test_controlled_factor_and_ridge_share_same_seed_context_and_archive_helper_source(
    signal_case, controlled_boundary, tmp_path, monkeypatch
):
    case = signal_case
    monkeypatch.setenv(context.MARKER, context.POLICY)
    factor = run(case, tmp_path / "factor")
    ridge = run(case, tmp_path / "ridge", kind="FACTOR_RIDGE")
    assert factor["execution_context"] == ridge["execution_context"] == controlled_boundary
    assert context.SOURCE in factor["execution_source_sha256"]
    result = comparison.compare_archives(
        [item(case, tmp_path / "factor"), item(case, tmp_path / "ridge", model_input=True)],
        output=tmp_path / "comparison", source_revision="c" * 40)
    assert result["rows"][0]["net_group_id"] == result["rows"][1]["net_group_id"]
    runtime = result["rows"][0]["net_contract"]["native_runtime"]
    assert runtime["qlib_position_source_sha256"] == "f" * 64
    assert runtime["pandas"] == runtime["numpy"] == "BOUNDARY"
    path = tmp_path / "factor/contract.json"
    contract = json.loads(path.read_bytes())
    contract["execution_context"]["environment"]["PYTHONHASHSEED"] = "1"
    path.write_text(json.dumps(signed({k: v for k, v in contract.items()
                                      if k != "evidence_sha256"})))
    with pytest.raises(ValueError):
        signal.verify_signal_portfolio(tmp_path / "factor", parent_root=case.archive,
            parent_specification_sha256=case.manifest["specification_sha256"])


@pytest.mark.parametrize("held_mark", [False, True])
def test_controlled_failure_keeps_context_and_contract_without_accepted_metrics(
    signal_case, controlled_boundary, tmp_path, monkeypatch, held_mark
):
    def rejected(*args):
        if held_mark:
            raise native.HeldMarkUnavailable({"accepted_nav": None, "cash": 100,
                                              "unpriced_holdings": ["SH600001"]})
        raise ValueError("TEST_ONLY_NATIVE_BOUNDARY_FAILURE")

    monkeypatch.setenv(context.MARKER, context.POLICY)
    monkeypatch.setattr(native, "execute_native", rejected)
    output = tmp_path / "rejected"
    with pytest.raises(ValueError):
        run(signal_case, output, kind="FACTOR_RIDGE")
    failure = json.loads((output / "failure.json").read_bytes())
    contract = json.loads((output / "contract.json").read_bytes())
    assert failure["schema_version"] == signal.CONTROLLED_FAILURE_SCHEMA
    assert failure["execution_context"] == controlled_boundary
    assert failure["contract_sha256"] == contract["evidence_sha256"]
    row = comparison.load_archive(comparison.ArchiveInput(output))["rows"][0]
    assert row["execution_context"] == controlled_boundary
    assert row["model_ref"] == contract["model_ref"]
    assert row["metrics"] is row["net_group_id"] is row["performance_rank"] is None


def test_original_v1_without_new_limitation_retains_reader_and_net_group(
    signal_case, controlled_boundary, tmp_path
):
    output = tmp_path / "legacy"
    run(signal_case, output)
    original = comparison.load_archive(item(signal_case, output))["rows"][0]
    contract = json.loads((output / "contract.json").read_bytes())
    result = json.loads((output / "result.json").read_bytes())
    for document in (contract, result):
        document["limitations"].remove(context.LEGACY_LIMITATION)
    contract = signed({k: v for k, v in contract.items() if k != "evidence_sha256"})
    result["contract_sha256"] = contract["evidence_sha256"]
    result = signed({k: v for k, v in result.items() if k != "evidence_sha256"})
    for name, document in (("contract.json", contract), ("result.json", result)):
        (output / name).write_text(json.dumps(document))
    manifest = json.loads((output / "manifest.json").read_bytes())
    manifest["files"] = {name: file_hash(output / name) for name in manifest["files"]}
    (output / "manifest.json").write_text(json.dumps(signed(
        {k: v for k, v in manifest.items() if k != "evidence_sha256"})))
    legacy = comparison.load_archive(item(signal_case, output))["rows"][0]
    assert legacy["net_group_id"] == original["net_group_id"]
    assert legacy["net_contract"] == original["net_contract"]
    assert "execution_context" not in legacy
