"""Four native P2 variants reuse one accepted parent without model calls."""

import gzip
import json
import shutil
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest
from test_personal_native_execution import market as market
from test_personal_native_execution import native as native
from test_personal_regulatory_replay import parent_case, prohibit_model_and_preparation

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.personal.source_controls import FixedSourceControls
from qtrade.research.personal_native_comparison import FILES, _pin, _segment
from qtrade.research.personal_p2_context import reuse_source_context
from qtrade.research.personal_p2_execution import run_experiment
from qtrade.research.personal.study import preflight
from qtrade.research.qlib_core.contract import read_json


@pytest.fixture
def p2_case(market, tmp_path):
    scope, reference, _, parent, task = parent_case(market, tmp_path)
    preparation = Path(task["preparation_root"])
    manifest = read_json(preparation / "market-preparation.json")
    source = FixedSourceControls(manifest["proposal"], scope)
    readiness = json.dumps(source.readiness, sort_keys=True, allow_nan=False).encode()
    readiness_path = scope.runtime_root / "readiness.json.gz"
    readiness_path.write_bytes(gzip.compress(readiness))
    reference_path = scope.runtime_root / "p2-parent-reference.json"
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    repo = Path(__file__).resolve().parents[1]
    spec = read_json(repo / "plans/personal/PERSONAL_P2_FROZEN_EXPERIMENT_SPEC_20261114.json")
    spec.update(
        parent_result_id=parent["result_id"],
        parent_reference_id=reference["reference_id"],
        prediction_sha256=file_hash(Path(reference["output_root"]) / "predictions.parquet"),
        parent_preparation_id=task["preparation_id"],
        segments={
            segment: manifest["proposal"]["segments"][segment] for segment in ("valid", "test")
        },
    )
    spec_path = scope.runtime_root / "fixture-p2-spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    arguments = dict(
        parent_root=Path(reference["output_root"]),
        reference_path=reference_path,
        preparation_root=preparation,
        readiness_path=readiness_path,
        readiness_sha256=sha256(readiness).hexdigest(),
        spec_path=spec_path,
        spec_sha256=file_hash(spec_path),
        output=scope.runtime_root / "p2-output",
    )
    return arguments, reference, parent, manifest, source.readiness


def test_four_actual_native_paths_reconcile_and_have_independent_recorders(
    p2_case,
    monkeypatch,
):
    arguments, reference, parent, _, _ = p2_case
    prohibit_model_and_preparation(monkeypatch)
    result = run_experiment(**arguments)
    assert result["state"] == "COMPLETED"
    assert result["model_fit_count"] == 0
    assert result["paper_admission"] is result["live_trading_enabled"] is False
    assert list(result["variants"]) == [
        "PARENT_C0",
        "BUFFER_ONLY",
        "COST_GATE_ONLY",
        "BUFFER_PLUS_COST",
    ]
    assert result["executed_policy_ids"] == list(result["variants"])
    recorders = {parent["recorder"]["recorder_id"]}
    for policy_id, variant in result["variants"].items():
        assert variant["model_fit_count"] == 0
        assert variant["prediction_sha256"] == result["prediction_sha256"]
        recorder = variant["recorder"]
        assert recorder["recorder_id"] not in recorders
        recorders.add(recorder["recorder_id"])
        root = arguments["output"] / policy_id
        for name, pin in recorder["artifact_sha256"].items():
            for path in (
                root / name,
                root / "readback" / name,
                root / "artifacts" / recorder["recorder_id"] / "artifacts" / name,
            ):
                assert file_hash(path) == pin
        for segment, detail in variant["segments"].items():
            checked = _segment(root, segment, detail["input_pins"], role="parent")
            assert checked["summary"]["final_nav_cny"] == detail["summary"]["final_nav_cny"]
            assert checked["summary"]["fills"] == detail["summary"]["fills"]
            assert checked["summary"]["initial_cash_cny"] == "30000"
            assert len(checked["rows"]) in (10, 11)
            if policy_id == "PARENT_C0":
                for name in (
                    "positions.json",
                    "execution-orders.json",
                    "risk.json",
                    "fifo.json",
                    "accounting.json",
                    "report.parquet",
                ):
                    assert (
                        file_hash(root / segment / name)
                        == reference["file_pins"][segment + "/" + name]["sha256"]
                    )
    assert len(recorders) == 5
    reuse = read_json(arguments["output"] / "source-context-reuse.json")
    assert reuse["full_quote_binding_count"] == 1
    assert reuse["historical_source_reaudit_performed"] is False
    assert any(name.startswith("daily/") for name in reuse["used_files"])
    assert (
        file_hash(arguments["parent_root"] / "predictions.parquet") == result["prediction_sha256"]
    )
    selected_arguments = dict(
        arguments, output=arguments["output"].with_name("selected-buffer-output")
    )
    selected = run_experiment(**selected_arguments, selected_policy_ids=("BUFFER_ONLY",))
    assert selected["executed_policy_ids"] == ["BUFFER_ONLY"]
    assert selected["model_fit_count"] == 0
    selected_root = selected_arguments["output"] / "BUFFER_ONLY"
    default_root = arguments["output"] / "BUFFER_ONLY"
    selected_reuse = read_json(selected_arguments["output"] / "source-context-reuse.json")
    assert selected_reuse["full_quote_binding_count"] == 0
    assert selected_reuse["reused_quote_preparation_id"] is not None
    for segment in ("valid", "test"):
        for name in FILES:
            assert (selected_root / segment / name).read_bytes() == (
                default_root / segment / name
            ).read_bytes()
        original_source = read_json(default_root / segment / "source-control-audit.json")
        selected_source = read_json(selected_root / segment / "source-control-audit.json")
        assert selected_source == original_source
    assert selected["variants"]["BUFFER_ONLY"]["recorder"]["recorder_id"] not in recorders


def test_reused_context_rejects_changed_used_symbol(p2_case):
    _, _, _, manifest, readiness = p2_case
    source, _ = reuse_source_context(manifest, readiness)
    code = source.instruments[0]
    source.read_symbol(code)
    path = source.root / "daily" / (code[:2].lower() + "." + code[2:] + ".parquet")
    with path.open("ab") as stream:
        stream.write(b"changed-used-input")
    with pytest.raises(ValueError, match="P2_USED_INPUT_CHANGED"):
        source.read_symbol(code)
    with pytest.raises(ValueError, match="P2_USED_INPUT_CHANGED"):
        source.verify_unchanged()


def test_configurable_context_cache_retains_default_and_checks_signatures_on_hits(
    p2_case, monkeypatch
):
    import pyarrow.parquet as pq

    _, _, _, manifest, readiness = p2_case
    _, default_receipt = reuse_source_context(manifest, readiness)
    assert default_receipt["cache_max_symbols"] == 128
    source, receipt = reuse_source_context(
        manifest, readiness, cache_max_symbols=len(manifest["mainboard_instruments"])
    )
    assert receipt["cache_max_symbols"] == len(source.instruments)
    original_read = pq.read_table
    decoded = []

    def read_table(path, *args, **kwargs):
        decoded.append(str(path))
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(pq, "read_table", read_table)
    first = {code: source.read_symbol(code) for code in source.instruments}
    for _ in range(3):
        assert all(source.read_symbol(code) is first[code] for code in source.instruments)
    assert len(decoded) == len(source.instruments)
    source.verify_unchanged()
    code = source.instruments[0]
    path = source.root / "daily" / (code[:2].lower() + "." + code[2:] + ".parquet")
    with path.open("ab") as stream:
        stream.write(b"changed-cached-source-input")
    with pytest.raises(ValueError, match="P2_USED_INPUT_CHANGED"):
        source.read_symbol(code)
    with pytest.raises(ValueError, match="P2_USED_INPUT_CHANGED"):
        source.verify_unchanged()
    assert len(decoded) == len(source.instruments)


def test_reused_context_rejects_changed_readiness_basis(p2_case, monkeypatch):
    arguments, _, _, manifest, readiness = p2_case
    changed = deepcopy(readiness)
    changed["readiness_id"] = "0" * 64
    with pytest.raises(ValueError, match="P2_READINESS_BASIS_ID"):
        reuse_source_context(manifest, changed)
    raw = json.dumps(changed).encode()
    arguments["readiness_path"].write_bytes(gzip.compress(raw))
    prohibit_model_and_preparation(monkeypatch)
    with pytest.raises(ValueError, match="P2_READINESS_BASIS_PIN"):
        run_experiment(**arguments)
    assert not arguments["output"].exists()


def historical_action_reader_context(
    manifest,
    readiness,
    *,
    reader_sha256="1534c728d66b3f4b7fc2fc2e82cc8a16c89e63937a0d60842176f23ebc601e2d",
):
    """Reconstruct a synthetic preparation made with the frozen prior reader."""
    corporate_action_source = "src/qtrade/research/personal/corporate_actions.py"
    source, _ = reuse_source_context(manifest, readiness)
    historical_manifest = deepcopy(manifest)
    historical_readiness = deepcopy(readiness)
    historical_study = preflight(manifest["proposal"])
    historical_study["source_sha256"][corporate_action_source] = reader_sha256
    historical_study["preflight_id"] = digest(
        {key: value for key, value in historical_study.items() if key != "preflight_id"}
    )
    historical_readiness["source_sha256"][corporate_action_source] = reader_sha256
    historical_readiness["preflight_id"] = historical_study["preflight_id"]
    historical_readiness["readiness_id"] = digest(
        {key: value for key, value in historical_readiness.items() if key != "readiness_id"}
    )
    source.readiness = historical_readiness
    historical_manifest["source_controls_id"] = digest(source.descriptor())
    return historical_manifest, historical_readiness


def older_readiness_basis(manifest, readiness):
    """Model the retained 19-source basis preceding a 21-source preparation."""
    older = deepcopy(readiness)
    older["source_sha256"].pop("src/qtrade/research/personal/observed_sources.py")
    older["source_sha256"].pop("src/qtrade/research/personal/source_controls.py")
    older["source_sha256"]["src/qtrade/research/personal/corporate_actions.py"] = (
        "2200d1e999adc61702e7dae17c240ba631ed0b02318e434b4e95515e003e6dfd"
    )
    older["source_sha256"]["src/qtrade/research/personal/fees.py"] = "a" * 64
    historical_study = preflight(manifest["proposal"])
    historical_study["source_sha256"] = {
        name: value for name, value in older["source_sha256"].items()
        if name in historical_study["source_sha256"]
    }
    older["preflight_id"] = digest(
        {key: value for key, value in historical_study.items() if key != "preflight_id"}
    )
    older["readiness_id"] = digest(
        {key: value for key, value in older.items() if key != "readiness_id"}
    )
    assert len(older["source_sha256"]) == 19
    return older


def test_truncated_action_reader_reuses_only_explicit_historical_preparation(p2_case, monkeypatch):
    _, _, _, manifest, readiness = p2_case
    manifest, readiness = historical_action_reader_context(manifest, readiness)
    original_manifest, original_readiness = deepcopy(manifest), deepcopy(readiness)
    prohibit_model_and_preparation(monkeypatch)
    with pytest.raises(ValueError, match="P2_ACCEPTED_SOURCE_IDENTITY"):
        reuse_source_context(manifest, readiness)
    source, receipt = reuse_source_context(manifest, readiness, allow_truncated_action_reader=True)
    corporate_action_source = "src/qtrade/research/personal/corporate_actions.py"
    assert source.identity == manifest["source_controls_id"]
    assert source.readiness == readiness
    assert source.calendar == manifest["calendar"]
    assert source.pins == manifest["source_original_pins"]
    assert receipt["prepared_source_identity"]["source_controls_id"] == source.identity
    assert receipt["prepared_source_identity"]["source_sha256"] == readiness["source_sha256"]
    assert receipt["prepared_source_identity"]["preflight_id"] == readiness["preflight_id"]
    fresh = preflight(manifest["proposal"])
    assert receipt["runtime_preflight_id"] == fresh["preflight_id"]
    assert receipt["runtime_preflight_id"] != readiness["preflight_id"]
    assert receipt["runtime_source_sha256"][corporate_action_source] == file_hash(
        Path(__file__).resolve().parents[1] / corporate_action_source
    )
    assert receipt["source_compatibility"] == {
        "reason": "EXPLICIT_TRUNCATED_CORPORATE_ACTION_REFERENCE_READER",
        "source_path": corporate_action_source,
        "prepared_sha256": readiness["source_sha256"][corporate_action_source],
        "runtime_sha256": fresh["source_sha256"][corporate_action_source],
    }
    source.verify_unchanged()
    assert (manifest, readiness) == (original_manifest, original_readiness)


def test_truncated_action_reader_rehydrates_older_basis_before_matching_prepared_identity(p2_case, monkeypatch):
    _, _, _, manifest, readiness = p2_case
    manifest, prepared_readiness = historical_action_reader_context(manifest, readiness)
    older_basis = older_readiness_basis(manifest, prepared_readiness)
    original_basis = deepcopy(older_basis)
    prohibit_model_and_preparation(monkeypatch)
    with pytest.raises(ValueError, match="P2_ACCEPTED_SOURCE_IDENTITY"):
        reuse_source_context(manifest, older_basis)
    source, receipt = reuse_source_context(manifest, older_basis, allow_truncated_action_reader=True)
    assert source.identity == manifest["source_controls_id"]
    assert source.readiness == prepared_readiness
    assert len(receipt["prepared_source_identity"]["source_sha256"]) == 21
    assert len(receipt["runtime_source_sha256"]) == 21
    assert receipt["prepared_source_identity"]["source_sha256"] != receipt["runtime_source_sha256"]
    assert older_basis == original_basis
    source.verify_unchanged()


def test_current_prepared_identity_uses_normal_rehydration_with_older_basis(p2_case, monkeypatch):
    _, _, _, manifest, readiness = p2_case
    older_basis = older_readiness_basis(manifest, readiness)
    prohibit_model_and_preparation(monkeypatch)
    for allow_compatibility in (False, True):
        source, receipt = reuse_source_context(
            manifest, older_basis, allow_truncated_action_reader=allow_compatibility
        )
        assert source.identity == manifest["source_controls_id"]
        assert source.readiness == readiness
        assert receipt["source_compatibility"] is None
        assert receipt["prepared_source_identity"]["source_sha256"] == receipt["runtime_source_sha256"]
        assert receipt["prepared_source_identity"]["preflight_id"] == receipt["runtime_preflight_id"]


@pytest.mark.parametrize("change", ["prepared_reader", "runtime_reader", "other_runtime_source", "preflight_data", "readiness_data", "source_pins", "calendar"])
def test_truncated_action_reader_compatibility_rejects_every_other_identity_change(p2_case, monkeypatch, change):
    from qtrade.research import personal_p2_context

    _, _, _, manifest, readiness = p2_case
    manifest, readiness = historical_action_reader_context(
        manifest, readiness, reader_sha256="0" * 64 if change == "prepared_reader" else (
            "1534c728d66b3f4b7fc2fc2e82cc8a16c89e63937a0d60842176f23ebc601e2d"
        )
    )
    corporate_action_source = "src/qtrade/research/personal/corporate_actions.py"
    if change in {"readiness_data", "source_pins"}:
        if change == "readiness_data":
            readiness["dataset_id"] = "changed-dataset"
        else:
            readiness["source_verification"]["file_pins"]["contract.json"]["sha256"] = "0" * 64
        readiness["readiness_id"] = digest(
            {key: value for key, value in readiness.items() if key != "readiness_id"}
        )
    elif change == "calendar":
        manifest["calendar"] = manifest["calendar"][:-1]
    elif change != "prepared_reader":
        original_preflight = personal_p2_context.preflight

        def changed_preflight(proposal):
            study = original_preflight(proposal)
            if change == "preflight_data":
                study["capital_cny"] = "30001"
            else:
                name = corporate_action_source if change == "runtime_reader" else "src/qtrade/research/personal/fees.py"
                study["source_sha256"][name] = "0" * 64
            study["preflight_id"] = digest(
                {key: value for key, value in study.items() if key != "preflight_id"}
            )
            return study

        monkeypatch.setattr(personal_p2_context, "preflight", changed_preflight)
    prohibit_model_and_preparation(monkeypatch)
    reason = {
        "runtime_reader": "P2_ACTION_READER_SOURCE_COMPATIBILITY",
        "source_pins": "P2_REUSED_SOURCE_FACTS_CHANGED",
    }.get(change, "P2_ACCEPTED_SOURCE_IDENTITY")
    with pytest.raises(ValueError, match=reason):
        reuse_source_context(manifest, readiness, allow_truncated_action_reader=True)


def test_legacy_accounting_rejects_nonzero_action_even_with_matching_file_pin(p2_case, tmp_path):
    arguments, _, _, _, _ = p2_case
    root = tmp_path / "changed-legacy"
    folder = root / "valid"
    folder.mkdir(parents=True)
    for name in FILES:
        shutil.copyfile(arguments["parent_root"] / "valid" / name, folder / name)
    accounting = read_json(folder / "accounting.json")
    assert "schema_version" not in accounting
    assert "closing_cash" in accounting["daily"][0]
    accounting["daily"][0]["cash_credit_cny"] = "1.00"
    (folder / "accounting.json").write_text(json.dumps(accounting), encoding="utf-8")
    pins = {"valid/" + name: _pin(folder / name) for name in FILES}
    with pytest.raises(ValueError, match="LEGACY_ACTION_STATE"):
        _segment(root, "valid", pins, role="parent")


def test_selected_single_policy_executes_two_native_segments_without_model_calls(
    p2_case,
    monkeypatch,
):
    arguments, _, parent, manifest, _ = p2_case
    prohibit_model_and_preparation(monkeypatch)
    spec_pin = arguments["spec_sha256"]
    result = run_experiment(**arguments, selected_policy_ids=("COST_GATE_ONLY",))
    assert result["state"] == "COMPLETED"
    assert result["executed_policy_ids"] == ["COST_GATE_ONLY"]
    assert list(result["variants"]) == ["COST_GATE_ONLY"]
    assert result["spec_sha256"] == spec_pin == file_hash(arguments["spec_path"])
    assert result["model_fit_count"] == 0
    assert result["paper_admission"] is result["live_trading_enabled"] is False
    selection = read_json(arguments["output"] / "execution-selection.json")
    assert selection == {"policy_ids": ["COST_GATE_ONLY"]}
    reuse = read_json(arguments["output"] / "source-context-reuse.json")
    assert reuse["full_quote_binding_count"] == 0
    assert reuse["reused_quote_preparation_id"] == manifest["market_preparation_id"]
    assert not any(
        (arguments["output"] / name).exists()
        for name in (
            "PARENT_C0",
            "BUFFER_ONLY",
            "BUFFER_PLUS_COST",
        )
    )
    variant = result["variants"]["COST_GATE_ONLY"]
    assert variant["recorder"]["recorder_id"] != parent["recorder"]["recorder_id"]
    for segment, detail in variant["segments"].items():
        checked = _segment(
            arguments["output"] / "COST_GATE_ONLY", segment, detail["input_pins"], role="parent"
        )
        assert checked["summary"]["final_nav_cny"] == detail["summary"]["final_nav_cny"]
        assert checked["summary"]["initial_cash_cny"] == "30000"


def test_invalid_duplicate_and_empty_policy_selection_reject_before_output(p2_case, monkeypatch):
    arguments, _, _, _, _ = p2_case
    prohibit_model_and_preparation(monkeypatch)
    for selection in (("UNKNOWN",), ("COST_GATE_ONLY", "COST_GATE_ONLY"), ()):
        with pytest.raises(ValueError, match="P2_POLICY_SELECTION"):
            run_experiment(**arguments, selected_policy_ids=selection)
        assert not arguments["output"].exists()
