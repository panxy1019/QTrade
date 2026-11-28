"""Closed native task and Recorder authority checks without the Qlib dependency."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from qtrade.research import combinatorial_execution as reference
from qtrade.research import qlib_core
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import runner
from qtrade.research.workflow import canonical, digest


@pytest.fixture
def selection():
    return {
        "dataset_id": "immutable-dataset",
        "factor_ids": ["momentum20", "reversal5"],
        "model_id": "ridge",
        "policy_ids": ["topk_dropout"],
        "segments": {
            "train": ["2022-01-01", "2023-12-31"],
            "valid": ["2024-01-01", "2024-12-31"],
            "test": ["2025-01-01", "2025-12-31"],
        },
        "portfolio_segments": ["valid", "test"],
        "costs": {"buy_cost_bps": 8, "sell_cost_bps": 13, "min_cost": 5},
        "model_mode": "FIT_NEW",
        "frozen_model_id": None,
        "dataset_contract_sha256": "a" * 64,
        "acceptance_sha256": "b" * 64,
        "preparation_root": "/immutable/prepared",
        "preparation_sha256": "c" * 64,
    }


def test_facade_and_task_export_do_not_import_qlib(selection):
    code = """
import json, sys
from pathlib import Path
from qtrade.research.qlib_core.runner import compile_task
spec = json.loads(sys.stdin.read())
task = compile_task(Path('/data'), Path('/prepared'), spec, Path('/run'), 'a' * 40)
assert 'qlib' not in sys.modules
assert task['model']['module_path'] == 'qtrade.research.qlib_core.models'
assert task['record'][0]['class'] == 'ResearchRecord'
print(json.dumps(task))
"""
    child = subprocess.run(
        [sys.executable, "-B", "-c", code],
        input=json.dumps(selection),
        capture_output=True,
        text=True,
        check=True,
    )
    task = json.loads(child.stdout)
    assert task["dataset"]["kwargs"]["spec"]["execution_backend"] == "qlib_core"
    assert task["model"]["kwargs"] == {"algorithm": "ridge", "frozen_model_root": None}


def test_feature_sets_have_separate_selection_identity(selection):
    legacy = qlib_core.validate_selection(selection)
    native = qlib_core.validate_selection({**selection, "feature_set_id": "native9"})
    alpha = qlib_core.validate_selection(
        {**selection, "feature_set_id": "alpha158", "factor_ids": ["Alpha158"]}
    )
    assert legacy["factor_ids"] == native["factor_ids"]
    assert len({digest(legacy), digest(native), digest(alpha)}) == 3
    sets = {row["id"]: row for row in qlib_core.catalog()["feature_sets"]}
    assert sets["alpha158"]["selection_mode"] == "COMPLETE"
    assert sets["native9"]["compatible_model_ids"] == reference.catalog()["model_ids"]


@pytest.mark.parametrize(
    "change,code",
    [
        ({"feature_set_id": "arbitrary-python"}, "FEATURE_SET"),
        (
            {"feature_set_id": "alpha158", "factor_ids": ["Alpha158", "momentum20"]},
            "ALPHA158_COMPLETE",
        ),
        ({"feature_set_id": "legacy9", "factor_ids": ["Alpha158"]}, "FACTOR_IDS"),
        ({"module_path": "user_uploaded"}, "SPEC_FIELDS"),
        ({"execution_backend": "old-write-path"}, "EXECUTION_BACKEND"),
        ({"preparation_sha256": "unbound"}, "PREPARATION_PIN"),
    ],
)
def test_selection_is_closed(selection, change, code):
    with pytest.raises(ValueError, match=code):
        qlib_core.validate_selection({**selection, **change})


def _archive(root: Path, selection: dict) -> Path:
    spec = runner.validate_selection(selection)
    root.mkdir()
    reference._write(root / "spec.json", spec)
    artifacts = root / "tracking" / "7" / "a-native-recorder" / "artifacts"
    (artifacts / "research").mkdir(parents=True)
    (artifacts / "params.pkl").write_bytes(b"not-loaded-by-read-only-verifier")
    portfolios = [
        {
            "segment": name,
            "policy_id": "topk_dropout",
            "state": "REJECTED",
            "metrics": None,
            "accepted_nav": None,
            "reason": "HELD_MARK_UNAVAILABLE",
        }
        for name in spec["portfolio_segments"]
    ]
    authority = {
        "schema_version": runner.RESULT_SCHEMA,
        "run_id": "qlib-core-test",
        "recorder_id": "a-native-recorder",
        "execution_backend": "qlib_core",
        "state": "COMPLETE_WITH_REJECTIONS",
        "live_trading_enabled": False,
        "spec_sha256": digest(spec),
        "portfolio_runs": portfolios,
    }
    reference._write(artifacts / "research" / "record-result.json", authority)
    reference._write(
        root / "recorder.json",
        {
            "artifact_directory": artifacts.relative_to(root).as_posix(),
            "recorder_id": "a-native-recorder",
            "status_at_seal": "FINISHED",
            "artifacts": runner.inventory(artifacts),
        },
    )
    body = {
        **authority,
        "recorder_seal_sha256": file_hash(root / "recorder.json"),
        "files": runner.inventory(root, {"result.json"}, skip_tracking=True),
    }
    reference._write(root / "result.json", {**body, "result_sha256": digest(body)})
    return artifacts


def test_mutable_mlflow_metadata_does_not_invalidate_completed_artifact_seal(tmp_path, selection):
    root = tmp_path / "archive"
    artifacts = _archive(root, selection)
    metadata = artifacts.parent / "meta.yaml"
    metadata.write_text("status: FINISHED\nend_time: 1\n")
    assert runner.verify_result(root)["state"] == "COMPLETE_WITH_REJECTIONS"
    metadata.write_text("status: FINISHED\nend_time: 2\n")
    (artifacts.parent / "tags").mkdir()
    (artifacts.parent / "tags" / "train_status").write_text("end_task_train")
    assert runner.verify_result(root)["recorder_id"] == "a-native-recorder"


def test_recorder_artifact_tampering_is_rejected_without_deserialization(tmp_path, selection):
    root = tmp_path / "archive"
    artifacts = _archive(root, selection)
    (artifacts / "params.pkl").write_bytes(b"mutated-native-model")
    with pytest.raises(ValueError, match="RECORDER_ARTIFACT_BYTES"):
        runner.verify_result(root)


def test_self_consistent_product_projection_cannot_replace_recorder_result(tmp_path, selection):
    root = tmp_path / "archive"
    _archive(root, selection)
    result = reference._read(root / "result.json")
    body = {key: value for key, value in result.items() if key != "result_sha256"}
    body["run_id"] = "other-product-truth"
    (root / "result.json").write_bytes(canonical({**body, "result_sha256": digest(body)}))
    with pytest.raises(ValueError, match="RECORDER_PROJECTION_MISMATCH"):
        runner.verify_result(root)


def test_live_flag_fails_before_any_output_or_framework_import(tmp_path, selection, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="LIVE_DISABLED"):
        runner.execute_job(tmp_path / "data", selection, output, "a" * 40)
    assert not output.exists()


def test_all_native_source_dependencies_exist():
    repo = Path(__file__).resolve().parents[1]
    assert all((repo / name).is_file() for name in qlib_core.SOURCE_FILES)
    assert "src/qtrade/research/combinatorial_execution.py" in qlib_core.SOURCE_FILES
    assert "scripts/run_qlib_core.py" in qlib_core.SOURCE_FILES


def test_native_facade_has_no_old_execute_job_call():
    repo = Path(__file__).resolve().parents[1]
    for name in ("runner.py", "models.py", "records.py", "task.py"):
        source = (repo / "src/qtrade/research/qlib_core" / name).read_text()
        assert "adapters.execute_job(" not in source
        assert "combinatorial_execution.execute_job(" not in source
