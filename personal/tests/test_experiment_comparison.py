"""Real sealed synthetic archives exercise verification, never trading acceptance."""
# ruff: noqa: F811 -- pytest fixture imports intentionally match fixture parameters.
from __future__ import annotations

import json
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from test_factor_long_backtest import backend_double, long_case, run_case  # noqa: F401
from test_factor_research_worker import archive  # noqa: F401
from test_factor_strategy_backtest import fixture_writer, request_for
from test_factor_strategy_contract import setup as strategy_data  # noqa: F401
from test_signal_portfolio import run as run_signal
from test_signal_portfolio import signal_case  # noqa: F401
from test_step2_factor_contract_independent import contract as factor_data  # noqa: F401
from test_strategy_comparison import public_result

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import experiment_comparison as comparison
from qtrade.research import factor_strategy_backtest as native
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest
from scripts import run_factor_strategy_backtest as runner


def synthetic_native(provider, definition, scores):
    """Explicit backend unit double; genuine archive validation remains active."""
    days = [row["execution_session"] for row in scores["schedule"]]
    returns = np.array([0.01, -0.005, 0.02, -0.01, 0.005])
    costs = np.array([0.001] * 5)
    initial = float(definition["spec"]["execution"]["initial_cash"])
    account = initial * np.cumprod(1 + returns - costs)
    previous = np.r_[initial, account[:-1]]
    report = pd.DataFrame({"return": returns, "cost": costs, "turnover": [0.2] * 5,
        "bench": [0.0] * 5, "account": account, "total_cost": np.cumsum(previous * costs)},
        index=pd.to_datetime(days))
    positions = [{"session": day, "cash": float(nav), "holdings": {}}
                 for day, nav in zip(days, account, strict=True)]
    packages = {"fixture_only": "BACKEND_UNIT_DOUBLE_NOT_NATIVE_EXECUTION", "pyqlib": "0.9.7",
        "held_marks_checked_before_account_update": True,
        **{name: "f" * 64 for name in ("qlib_signal_strategy_source_sha256",
            "qlib_exchange_source_sha256", "qlib_executor_source_sha256",
            "qlib_account_source_sha256")}}
    return report, positions, packages


@pytest.fixture
def accepted_archives(archive, monkeypatch, tmp_path):
    setup = archive.setup
    definition = setup.freeze()
    setup.register(definition)
    monkeypatch.setattr(runner, "write_json_immutable", fixture_writer)
    monkeypatch.setattr(runner, "native_backtest", synthetic_native)
    roots = []
    for character in ("b", "c"):
        request = request_for(definition, character * 32)
        archive.request_path.write_text(json.dumps(request))
        root = tmp_path / ("accepted-" + character)
        result = runner.run(base=archive.base, data_database=setup.data.database,
            strategy_database=setup.database, archive_root=archive.folder,
            request_path=archive.request_path, output=root, source_revision="e" * 40)
        assert runner.verify_archive(root) == result
        roots.append(root)
    return roots


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def reseal_manifest(root):
    old = json.loads((root / "manifest.json").read_bytes())
    old["files"] = {path.relative_to(root).as_posix(): file_hash(path)
                    for path in root.rglob("*") if path.is_file()
                    and path != root / "manifest.json"}
    write(root / "manifest.json", signed({key: value for key, value in old.items()
                                         if key != "evidence_sha256"}))


def test_real_archive_verifiers_and_compatible_net_group_without_result_rewrite(
    accepted_archives, tmp_path
):
    before = [{path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
              for root in accepted_archives]
    output = tmp_path / "comparison"
    result = comparison.compare_archives([comparison.ArchiveInput(root)
        for root in accepted_archives], output=output, source_revision="d" * 40)
    assert comparison.verify_comparison_archive(output) == result
    rows = result["rows"]
    assert len(rows) == 2
    assert rows[0]["net_group_id"] == rows[1]["net_group_id"]
    assert rows[0]["ic_group_id"] == rows[1]["ic_group_id"]
    assert {row["performance_rank"] for row in rows} == {1, 2}
    assert all(row["fees_cny"] is not None for row in rows)
    assert float(rows[0]["metrics"]["total_return_net"]) == pytest.approx(
        np.prod(1 + np.array([.01, -.005, .02, -.01, .005]) - .001) - 1)
    assert all(all(path.read_bytes() == raw for path, raw in snapshot.items())
               for snapshot in before)
    assert all(result[key] is False for key in (
        "live_trading_enabled", "external_order_transmission",
        "paper_admission", "model_activation", "active_model_mutation"))
    assert "E:" not in json.dumps(result)
    assert isinstance(rows[0]["metrics"]["total_return_net"], str)
    assert result["compatibility_pairs"][0]["net_comparable"] is True


@pytest.mark.parametrize("field", ["data_binding", "provider_inventory_sha256", "schedule",
                                  "benchmark", "held_close_policy", "native_runtime"])
def test_different_or_missing_execution_contracts_never_share_net_rank(accepted_archives, field):
    loaded = [comparison.load_archive(comparison.ArchiveInput(root)) for root in accepted_archives]
    rows = [value["rows"][0] for value in loaded]
    rows[1]["net_contract"][field] = "EXPLICITLY_DIFFERENT"
    comparison.group_rows(rows)
    assert rows[0]["net_group_id"] != rows[1]["net_group_id"]
    assert [row["performance_rank"] for row in rows] == [1, 1]
    pair = comparison.compatibility_pairs(rows)[0]
    assert pair["net_comparable"] is False
    assert "DIFFERENT_" + field.upper() in pair["net_differences"]


def test_old_missing_held_mark_policy_is_incompatible_not_defaulted(accepted_archives):
    root = accepted_archives[1]
    result = json.loads((root / "result.json").read_bytes())
    result["packages"].pop("held_marks_checked_before_account_update")
    write(root / "result.json", signed({key: value for key, value in result.items()
                                        if key != "evidence_sha256"}))
    reseal_manifest(root)
    rows = comparison.load_archive(comparison.ArchiveInput(root))["rows"]
    groups = comparison.group_rows(rows)
    assert rows[0]["performance_rank"] is None
    assert rows[0]["net_group_id"] is None
    assert "MISSING_HELD_CLOSE_POLICY" in rows[0]["incompatibility_reasons"]
    assert any(group["kind"] == "INCOMPATIBLE" for group in groups)


def test_old_missing_declared_provider_identity_is_incompatible_not_filled(accepted_archives):
    root = accepted_archives[0]
    result = json.loads((root / "result.json").read_bytes())
    result.pop("provider_inventory_sha256")
    write(root / "result.json", signed({key: value for key, value in result.items()
                                        if key != "evidence_sha256"}))
    reseal_manifest(root)
    rows = comparison.load_archive(comparison.ArchiveInput(root))["rows"]
    comparison.group_rows(rows)
    assert rows[0]["net_contract"]["provider_inventory_sha256"] is None
    assert "MISSING_PROVIDER_INVENTORY_SHA256" in rows[0]["incompatibility_reasons"]
    assert rows[0]["performance_rank"] is None


def test_label_and_actual_pair_grid_have_separate_ic_groups(accepted_archives):
    row = comparison.load_archive(comparison.ArchiveInput(accepted_archives[0]))["rows"][0]
    other = deepcopy(row)
    other["row_id"] = "different-label"
    other["ic_contract"]["label"]["kind"] = "OPEN_TO_OPEN"
    comparison.group_rows([row, other])
    assert row["net_group_id"] == other["net_group_id"]
    assert row["ic_group_id"] != other["ic_group_id"]
    assert row["ic_contract"]["label"]["kind"] == "RAW_CLOSE_TO_CLOSE"
    other["ic_contract"] = deepcopy(row["ic_contract"])
    other["ic_contract"]["sample_grid_sha256"] = "0" * 64
    comparison.group_rows([row, other])
    assert row["ic_group_id"] != other["ic_group_id"]


def test_rejected_run_is_failure_card_without_zero_return_or_ranking(tmp_path):
    root = tmp_path / "rejected"
    write(root / "failure.json", signed({**AUTHORITY,
        "state": "FAILED_NO_ACCEPTED_BACKTEST_RESULT", "job_id": "a" * 32,
        "error_class": "HeldMarkUnavailable", "automatic_retry": False}))
    write(root / "rejected-execution-context.json", signed({**AUTHORITY,
        "schema_version": "qtrade.factor-backtest-rejected-valuation.v1", "job_id": "a" * 32,
        "context": {"accepted_nav": None, "cash": 28635.48, "unpriced_holdings": ["SH605258"]}}))
    result = comparison.compare_archives([comparison.ArchiveInput(root)],
        output=tmp_path / "failed-comparison", source_revision="d" * 40)
    row = result["rows"][0]
    assert row["metrics"] is row["ic"] is row["performance_rank"] is None
    assert row["failure_reason"] == "HeldMarkUnavailable"
    assert row["rejected_execution_context"]["accepted_nav"] is None
    assert result["groups"] == []
    assert result["specification"]["inputs"][0]["source_manifest_present"] is False


def test_verified_legacy_comparison_stays_separate_reference(tmp_path):
    root = tmp_path / "legacy"
    result = public_result()  # actual existing public-contract validator; synthetic values
    write(root / "comparison.json", result)
    write(root / "manifest.json", signed({**AUTHORITY,
        "schema_version": "qtrade.strategy-comparison.v1", "comparison_id": result["comparison_id"],
        "files": {"comparison.json": file_hash(root / "comparison.json")}}))
    loaded = comparison.load_archive(comparison.ArchiveInput(root))
    assert len(loaded["rows"]) == 7
    groups = comparison.group_rows(loaded["rows"])
    assert len(groups) == 1 and groups[0]["kind"] == "LEGACY_REFERENCE"
    assert all(row["performance_rank"] is None for row in loaded["rows"])


def test_tampering_input_during_comparison_and_output_overwrite_are_rejected(
    accepted_archives, tmp_path, monkeypatch
):
    root = accepted_archives[0]
    output = tmp_path / "comparison"
    comparison.compare_archives([comparison.ArchiveInput(root)], output=output,
                                source_revision="d" * 40)
    with pytest.raises(ValueError, match="NEW_OUTPUT_REQUIRED"):
        comparison.compare_archives([comparison.ArchiveInput(root)], output=output,
                                    source_revision="d" * 40)
    original = comparison.group_rows

    def changed(rows):
        result = original(rows)
        (root / "diagnostics.json").write_text("[]")
        return result

    monkeypatch.setattr(comparison, "group_rows", changed)
    with pytest.raises(ValueError, match="INPUT_CHANGED"):
        comparison.compare_archives([comparison.ArchiveInput(root)],
            output=tmp_path / "changed", source_revision="d" * 40)
    assert not (tmp_path / "changed").exists()


def test_physical_manifest_tamper_duplicate_and_output_alias_rejected(accepted_archives, tmp_path):
    root = accepted_archives[0]
    with pytest.raises(ValueError, match="DUPLICATE_RUN"):
        comparison.compare_archives([comparison.ArchiveInput(root)] * 2,
            output=tmp_path / "duplicate", source_revision="d" * 40)
    with pytest.raises(ValueError, match="OUTPUT_OVERLAPS_INPUT"):
        comparison.compare_archives([comparison.ArchiveInput(root)],
            output=root / "nested", source_revision="d" * 40)
    (root / "positions.json").write_text("[]")
    with pytest.raises(ValueError, match="MANIFEST_INVENTORY"):
        comparison.load_archive(comparison.ArchiveInput(root))


def test_new_comparison_identity_and_immutable_output_manifest(accepted_archives, tmp_path):
    inputs = [comparison.ArchiveInput(accepted_archives[0])]
    first = comparison.compare_archives(inputs, output=tmp_path / "first", source_revision="d" * 40)
    second = comparison.compare_archives(inputs, output=tmp_path / "second",
                                         source_revision="d" * 40)
    assert first["comparison_id"] != second["comparison_id"]
    assert digest(first["specification"]) == first["comparison_id"]
    (tmp_path / "first" / "comparison.json").write_text("{}")
    with pytest.raises(ValueError, match="MANIFEST_INVENTORY"):
        comparison.verify_comparison_archive(tmp_path / "first")


def test_live_disabled_and_unknown_schema_fail_closed(accepted_archives, tmp_path, monkeypatch):
    root = accepted_archives[0]
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_DISABLED_REQUIRED"):
        comparison.compare_archives([comparison.ArchiveInput(root)],
            output=tmp_path / "live", source_revision="d" * 40)
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    copied = tmp_path / "unknown"
    shutil.copytree(root, copied)
    manifest = json.loads((copied / "manifest.json").read_bytes())
    manifest["schema_version"] = "arbitrary.python.import"
    write(copied / "manifest.json", signed({key: value for key, value in manifest.items()
                                          if key != "evidence_sha256"}))
    with pytest.raises(ValueError, match="UNSUPPORTED_ARCHIVE_SCHEMA"):
        comparison.load_archive(comparison.ArchiveInput(copied))


def test_real_sealed_long_archives_and_parent_refs_feed_general_comparison(
    long_case, monkeypatch, tmp_path
):
    def execute(*args):
        report, positions, packages = backend_double(*args)
        packages.update({key: "f" * 64 for key in (
            "qlib_signal_strategy_source_sha256", "qlib_exchange_source_sha256",
            "qlib_executor_source_sha256", "qlib_account_source_sha256")})
        return report, positions, packages

    monkeypatch.setattr(native, "execute_native", execute)
    first = run_case(long_case)
    second_root = tmp_path / "second-long-run"
    second = run_case(long_case, output=second_root)
    inputs = [comparison.ArchiveInput(root, long_case.archive,
        long_case.manifest["specification_sha256"]) for root in (long_case.output, second_root)]
    result = comparison.compare_archives(inputs, output=tmp_path / "long-comparison",
                                         source_revision="d" * 40)
    assert {row["run_id"] for row in result["rows"]} == {first["run_id"], second["run_id"]}
    assert len({row["net_group_id"] for row in result["rows"]}) == 1
    assert len({row["ic_group_id"] for row in result["rows"]}) == 1
    assert all(row["archive_kind"] == "FACTOR_LONG" and row["fees_cny"] is not None
               for row in result["rows"])
    assert all(reference["long_parent_manifest_sha256"] == file_hash(
        long_case.archive / "manifest.json") for reference in result["specification"]["inputs"])
    assert result["compatibility_pairs"][0]["net_comparable"] is True
    with pytest.raises(ValueError, match="LONG_PARENT_REFERENCE_REQUIRED"):
        comparison.load_archive(comparison.ArchiveInput(long_case.output))


def test_long_parent_cannot_change_during_comparison_or_contain_output(
    long_case, monkeypatch, tmp_path
):
    monkeypatch.setattr(native, "execute_native", backend_double)
    run_case(long_case)
    item = comparison.ArchiveInput(long_case.output, long_case.archive,
                                   long_case.manifest["specification_sha256"])
    with pytest.raises(ValueError, match="OUTPUT_OVERLAPS_INPUT"):
        comparison.compare_archives([item], output=long_case.archive / "comparison",
                                     source_revision="d" * 40)
    original = comparison.group_rows

    def changed(rows):
        result = original(rows)
        path = long_case.archive / "aggregate.json"
        path.write_bytes(path.read_bytes() + b"\n")
        return result

    monkeypatch.setattr(comparison, "group_rows", changed)
    with pytest.raises(ValueError, match="LONG_PARENT_CHANGED"):
        comparison.compare_archives([item], output=tmp_path / "changed-parent",
                                     source_revision="d" * 40)


def test_long_rejected_exposure_keeps_failure_card_without_return(long_case, monkeypatch, tmp_path):
    def rejected(*args):
        raise native.HeldMarkUnavailable({"accepted_nav": None, "cash": 100,
                                          "unpriced_holdings": ["SH600001"]})

    monkeypatch.setattr(native, "execute_native", rejected)
    with pytest.raises(native.HeldMarkUnavailable):
        run_case(long_case)
    result = comparison.compare_archives([comparison.ArchiveInput(long_case.output)],
        output=tmp_path / "long-failure-comparison", source_revision="d" * 40)
    row = result["rows"][0]
    assert row["metrics"] is row["performance_rank"] is None
    assert row["failure_reason"] == "HeldMarkUnavailable"
    assert row["run_id"].startswith("factor-long-backtest-")
    contract = json.loads((long_case.output / "contract.json").read_bytes())
    assert row["factor_ref"] == contract["factor_ref"]


def test_actual_ridge_failure_two_hop_contract_keeps_identity_without_performance(
    signal_case, monkeypatch, tmp_path
):
    def rejected(*args):
        raise native.HeldMarkUnavailable({"accepted_nav": None, "cash": 100,
                                          "unpriced_holdings": ["SH600001"]})
    monkeypatch.setattr(native, "execute_native", rejected)
    output = tmp_path / "ridge-rejected"
    with pytest.raises(native.HeldMarkUnavailable):
        run_signal(signal_case, output, kind="FACTOR_RIDGE")
    failure = json.loads((output / "failure.json").read_bytes())
    assert "contract_sha256" not in failure
    contract = json.loads((output / "contract.json").read_bytes())
    result = comparison.compare_archives([comparison.ArchiveInput(output)],
        output=tmp_path / "ridge-failure-comparison", source_revision="d" * 40)
    row = result["rows"][0]
    assert row["signal_kind"] == "FACTOR_RIDGE"
    for key in ("model_ref", "common_feature_refs", "decision_range", "range_role"):
        assert row[key] == comparison._portable(contract[key])
    assert row["metrics"] is row["ic"] is row["fees_cny"] is row["performance_rank"] is None
    assert row["state"] == "FAILED_NO_ACCEPTED_BACKTEST_RESULT" and result["groups"] == []


def failed_contract(root, *, signal_kind="FACTOR_PARENT", direct=False):
    """Small admission fixture; its contract describes intent, never execution."""
    contract = signed({**AUTHORITY, "schema_version": "qtrade.signal-portfolio-contract.v1",
        "run_id": "signal-portfolio-" + "b" * 32, "signal_kind": signal_kind,
        "factor_ref": {"factor_id": "momentum"} if signal_kind == "FACTOR_PARENT" else None,
        "model_ref": {"experiment_id": "frozen-ridge"} if signal_kind == "FACTOR_RIDGE" else None,
        "common_feature_refs": [{"factor_id": "momentum"}, {"factor_id": "lowvol"}],
        "decision_range": ["2026-10-01", "2026-10-27"],
        "range_role": "POSTHOC_TEST_NOT_UNSEEN", "prediction_sample_grid_sha256": "a" * 64,
        "metrics": {"total_return_net": "999"}, "accepted_nav": "999"})
    rejected = signed({**AUTHORITY, "schema_version": "qtrade.signal-portfolio-failure.v1",
        "run_id": contract["run_id"], "contract_sha256": contract["evidence_sha256"],
        "context": {"accepted_nav": None, "unpriced_holdings": ["SH605258"]}})
    failure = signed({**AUTHORITY, "schema_version": "qtrade.signal-portfolio-failure.v1",
        "run_id": contract["run_id"], "state": "FAILED_NO_ACCEPTED_BACKTEST_RESULT",
        "automatic_retry": False, "error_class": "HeldMarkUnavailable",
        **({"contract_sha256": contract["evidence_sha256"]} if direct else {}),
        "rejected_context_sha256": rejected["evidence_sha256"]})
    for name, value in (("contract.json", contract), ("failure.json", failure),
                        ("rejected-execution-context.json", rejected)):
        write(root / name, value)
    return contract, rejected, failure


@pytest.mark.parametrize("signal_kind", ["FACTOR_PARENT", "FACTOR_RIDGE"])
@pytest.mark.parametrize("direct", [False, True])
def test_bound_failed_intent_projects_only_identity(tmp_path, signal_kind, direct):
    contract, _, _ = failed_contract(tmp_path, signal_kind=signal_kind, direct=direct)
    row = comparison.load_archive(comparison.ArchiveInput(tmp_path))["rows"][0]
    for key in ("signal_kind", "factor_ref", "model_ref", "common_feature_refs",
                "decision_range", "range_role", "prediction_sample_grid_sha256"):
        assert row[key] == contract[key]
    assert row["metrics"] is row["ic"] is row["fees_cny"] is row["performance_rank"] is None
    assert row["net_group_id"] is row["ic_group_id"] is None and "accepted_nav" not in row


@pytest.mark.parametrize("change", ["contract_missing", "contract_unsealed", "contract_resealed",
    "contract_run_id", "contract_schema", "failure_schema", "context_missing",
    "context_unsealed", "context_resealed", "context_run_id", "context_schema", "sha_disagree"])
def test_failed_identity_direct_and_two_hop_bindings_fail_closed(tmp_path, change):
    contract, rejected, failure = failed_contract(tmp_path, direct=change == "sha_disagree")
    if change.endswith("missing"):
        (tmp_path / ("contract.json" if change.startswith("contract")
                     else "rejected-execution-context.json")).unlink()
    elif change.startswith("contract"):
        contract["factor_ref"] = {"factor_id": "changed"}
        if change == "contract_run_id":
            contract["run_id"] = "wrong-run"
        if change == "contract_schema":
            contract["schema_version"] = "unknown.v1"
        if change != "contract_unsealed":
            contract = signed({key: value for key, value in contract.items()
                               if key != "evidence_sha256"})
        write(tmp_path / "contract.json", contract)
        if change in {"contract_run_id", "contract_schema"}:
            rejected["contract_sha256"] = contract["evidence_sha256"]
    elif change == "sha_disagree":
        failure["contract_sha256"] = "0" * 64
    elif change == "failure_schema":
        failure["schema_version"] = rejected["schema_version"] = "unknown.v1"
    else:
        rejected["contract_sha256"] = "0" * 64
        if change == "context_run_id":
            rejected["run_id"] = "wrong-run"
        if change == "context_schema":
            rejected["schema_version"] = "unknown.v1"
    if change not in {"contract_missing", "context_missing", "contract_unsealed"}:
        if change != "context_unsealed":
            rejected = signed({key: value for key, value in rejected.items()
                               if key != "evidence_sha256"})
        write(tmp_path / "rejected-execution-context.json", rejected)
        if change not in {"context_resealed", "context_unsealed", "contract_resealed"}:
            failure["rejected_context_sha256"] = rejected["evidence_sha256"]
        write(tmp_path / "failure.json", signed({key: value for key, value in failure.items()
                                                if key != "evidence_sha256"}))
    with pytest.raises(ValueError):
        comparison.load_archive(comparison.ArchiveInput(tmp_path))


def test_old_failure_without_contract_hash_never_infers_existing_contract(tmp_path):
    _, rejected, failure = failed_contract(tmp_path)
    rejected.pop("contract_sha256")
    rejected = signed({key: value for key, value in rejected.items() if key != "evidence_sha256"})
    failure["rejected_context_sha256"] = rejected["evidence_sha256"]
    write(tmp_path / "failure.json", signed({key: value for key, value in failure.items()
                                            if key != "evidence_sha256"}))
    write(tmp_path / "rejected-execution-context.json", rejected)
    (tmp_path / "contract.json").write_bytes(b"unbound contract must not be interpreted")
    row = comparison.load_archive(comparison.ArchiveInput(tmp_path))["rows"][0]
    assert "signal_kind" not in row and "factor_ref" not in row and "model_ref" not in row
    assert row["metrics"] is row["performance_rank"] is None


@pytest.mark.parametrize("change", ["provider_identity", "cumulative_fees"])
def test_comparison_checks_provider_and_cny_fees_beyond_original_v1_metric_reload(
    accepted_archives, change
):
    root = accepted_archives[0]
    if change == "provider_identity":
        result = json.loads((root / "result.json").read_bytes())
        result["provider_inventory_sha256"] = "0" * 64
        write(root / "result.json", signed({key: value for key, value in result.items()
                                            if key != "evidence_sha256"}))
        expected = "PROVIDER_IDENTITY"
    else:
        report = pq.read_table(root / "portfolio-report.parquet").to_pandas()
        report.loc[report.index[-1], "total_cost"] += 1
        report.to_parquet(root / "portfolio-report.parquet")
        expected = "FEE_NAV_RECONCILIATION"
    reseal_manifest(root)
    # The v1 verifier reconstructs net/IC metrics; the new view additionally
    # checks the provider identity and absolute cumulative-fee accounting.
    runner.verify_archive(root)
    with pytest.raises(ValueError, match=expected):
        comparison.load_archive(comparison.ArchiveInput(root))
