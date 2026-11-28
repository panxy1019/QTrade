"""Explicit fee changes traverse the original native C0 execution and Recorder."""

from copy import deepcopy
from dataclasses import fields
from pathlib import Path

import pytest
from test_personal_native_execution import market as market
from test_personal_native_execution import native as native
from test_personal_regulatory_replay import parent_case, prohibit_model_and_preparation

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import PersonalContract, digest
from qtrade.research.personal_cost_comparison import request_for, run_cost_comparison


def cost_case(market, tmp_path, **kwargs):
    scope, reference, _, accepted, task = parent_case(market, tmp_path, **kwargs)
    request = request_for(
        reference,
        parent_result_id=accepted["result_id"],
        prediction_sha256=file_hash(Path(reference["output_root"]) / "predictions.parquet"),
    )
    return scope, reference, request, accepted, task


def test_zero_fee_native_paths_keep_parent_predictions_and_all_nonfee_fields(
    tmp_path, market, monkeypatch
):
    from qtrade.research.qlib_core.contract import read_json

    scope, reference, request, parent, _ = cost_case(market, tmp_path)
    prohibit_model_and_preparation(monkeypatch)
    output = scope.runtime_root / "cost-output"
    phases = []
    result = run_cost_comparison(request, reference, output, scope, on_phase=phases.append)
    assert phases[0] == "VALIDATING_PARENT" and phases[-1] == "COMPLETE"
    assert result["model_fit_count"] == 0
    assert result["prediction_sha256"] == file_hash(output / "predictions.parquet")
    assert result["parent_result_id"] == parent["result_id"]
    assert result["contract_id"] != result["parent_contract_id"]
    assert result["personal_economic_admission"] is result["paper_admission"] is False
    for segment in ("valid", "test"):
        old = read_json(Path(reference["output_root"]) / segment / "contract.json")
        new = read_json(output / segment / "contract.json")
        assert new["schema_version"] == "qtrade.personal-zero-fee-market-contract.v1"
        assert new["fees"]["fee_mode"] == "ZERO_TRANSACTION_FEES"
        for field in fields(PersonalContract):
            if field.name != "fees":
                assert new[field.name] == old[field.name]
        orders = read_json(output / segment / "execution-orders.json")["orders"]
        assert orders and all(row["fee"] == 0 for row in orders)
        assert result["segments"][segment]["metrics"]["total_fees_cny"] == "0.0"
    assert result["recorder"]["recorder_id"] != parent["recorder"]["recorder_id"]
    for name, pin in result["recorder"]["artifact_sha256"].items():
        for path in (
            output / name,
            output / "readback" / name,
            output / "artifacts" / result["recorder"]["recorder_id"] / "artifacts" / name,
        ):
            assert file_hash(path) == pin


@pytest.mark.parametrize("change", ["mode", "source", "parent", "prediction", "extra", "live"])
def test_cost_request_rejects_changed_identity_before_creating_output(
    tmp_path, market, monkeypatch, change
):
    scope, reference, request, _, _ = cost_case(market, tmp_path)
    request = deepcopy(request)
    if change == "mode":
        request["fee_mode"] = "VERIFIED_PERSONAL"
    elif change == "source":
        request["source_sha256"]["src/qtrade/research/personal_cost_comparison.py"] = "0" * 64
    elif change == "parent":
        request["parent_result_id"] = "0" * 64
    elif change == "prediction":
        request["prediction_sha256"] = "0" * 64
    elif change == "extra":
        request["risk"] = {}
    else:
        monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    prohibit_model_and_preparation(monkeypatch)
    output = scope.runtime_root / "cost-output"
    with pytest.raises(ValueError):
        run_cost_comparison(request, reference, output, scope)
    assert not output.exists()


def test_zero_fee_rejection_keeps_null_metrics_and_completed_prefix(tmp_path, market, monkeypatch):
    scope, reference, request, _, _ = cost_case(market, tmp_path, factor_jump=True)
    prohibit_model_and_preparation(monkeypatch)
    result = run_cost_comparison(request, reference, scope.runtime_root / "cost-output", scope)
    assert result["segments"]["valid"]["state"] == "REJECTED_ACTUAL_PATH"
    assert result["segments"]["valid"]["metrics"] is None
    assert result["result_id"] == digest(
        {key: value for key, value in result.items() if key != "result_id"}
    )
