"""Isolated native-forward gates; fixtures never certify an actual future session."""

from __future__ import annotations

import copy
import shutil
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from qtrade.domain import Side
from qtrade.execution import FeeSchedule
from qtrade.monitoring.data_freshness import Calendar
from qtrade.research import forward_paper
from qtrade.research.data_versions import file_hash
from qtrade.research.forward_paper import ObservedSecurity, ObservedSession
from qtrade.research.qlib_core import forward
from qtrade.research.qlib_core.contract import read_json, write_once
from qtrade.research.topk_forward import OrderIntent
from qtrade.research.workflow import digest


def seal_daily_fixture(root: Path) -> None:
    """Software-only accepted-source stand-in; never a real admission proof."""
    pins = {
        path.relative_to(root).as_posix(): {"bytes": path.stat().st_size, "sha256": file_hash(path)}
        for path in (root / "daily").glob("*.parquet")
    }
    (root / "manifest.json").write_text(__import__("json").dumps({"files": pins}))


@pytest.fixture
def case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    now = datetime.fromisoformat("2026-11-03T17:15:00+08:00")
    monkeypatch.setattr(forward, "_clock", lambda: now)
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    reference = {
        "root": str(tmp_path / "native-run"),
        "run_id": "qlib-core-fixture",
        "model_id": "a" * 64,
        "result_sha256": "b" * 64,
        "model_completed_at": "2026-11-03T16:35:00+08:00",
        "source_revision": "c" * 40,
        "research_scope_end": "2026-10-29",
        "training_data_source": {
            "dataset_id": "fixture-training-base",
            "contract_sha256": "1" * 64,
            "manifest_sha256": "2" * 64,
            "acceptance_sha256": "3" * 64,
        },
        "identity": {
            "factor_ids": ["momentum20"],
            "factor_refs": [{"factor_id": "native9-fixture"}],
        },
    }
    monkeypatch.setattr(forward, "_native_reference", lambda root: copy.deepcopy(reference))
    calendar = Calendar(
        {"valid_from": "2026-01-01", "valid_through": "2026-12-31", "weekday_closures": []}
    )
    fees = FeeSchedule("fixture-fees", Decimal("0.0003"), Decimal("0.0005"), Decimal("5"))
    candidate_path = tmp_path / "candidate.json"
    candidate = forward.freeze_candidate(
        run_root=Path(reference["root"]),
        instruments=["SH600000", "SH600001"],
        policy={"topk": 2, "n_drop": 1, "hold_thresh": 1, "risk_degree": "0.8"},
        opening_cash=Decimal("100000"),
        fees=fees,
        actor="new-scope-test",
        output=candidate_path,
    )
    root = tmp_path / "accepted-daily-fixture"
    (root / "daily").mkdir(parents=True)
    days = pd.bdate_range(end="2026-11-03", periods=70).strftime("%Y-%m-%d").tolist()
    for symbol in candidate["scope"]:
        vendor = symbol[:2].lower() + "." + symbol[2:]
        for kind in ("raw", "hfq"):
            directory = root / "raw" / vendor
            directory.mkdir(parents=True, exist_ok=True)
            write_once(
                directory / (kind + ".json"),
                {
                    "observed_at": "2026-11-03T16:00:00+08:00",
                    "historical_available_at": None,
                    "fragments": [],
                },
            )
        rows = pd.DataFrame(
            {
                "date": days,
                "instrument": vendor,
                "open": 10.0,
                "high": 11.0,
                "low": 9.0,
                "close": 10.0,
                "volume": 100000.0,
                "amount": 1000000.0,
                "hfq_open": 100.0,
                "hfq_high": 110.0,
                "hfq_low": 90.0,
                "hfq_close": 100.0,
                "adjustment_valid": True,
                "raw_valid": True,
                "buy_eligible": True,
                "sell_eligible": True,
                "score_eligible": True,
                "source_observed_at": "2026-11-03T16:00:00+08:00",
            }
        )
        rows.to_parquet(root / "daily" / (vendor + ".parquet"))
    write_once(root / "contract.json", {"dataset_id": "fixture-day"})
    seal_daily_fixture(root)
    write_once(root / "quality-acceptance.json", {"fixture": True})
    accepted = {
        "sessions": days,
        "instruments": ["sh.600000", "sh.600001"],
        "acceptance": {"observed_at": "2026-11-03T16:45:00+08:00"},
    }
    monkeypatch.setattr(forward.data, "_accepted_source", lambda path: copy.deepcopy(accepted))
    return {
        "candidate": candidate,
        "candidate_path": candidate_path,
        "root": root,
        "calendar": calendar,
        "accepted": accepted,
        "tmp": tmp_path,
        "now": now,
    }


def readiness(case: dict[str, Any]) -> dict[str, Any]:
    return forward.admission_readiness(
        candidate_path=case["candidate_path"], dataset_root=case["root"], calendar=case["calendar"]
    )


def test_same_day_postclose_candidate_allows_actual_next_open_without_legacy_ready(case) -> None:
    result = readiness(case)
    assert result["target_ready"] is True
    assert result["data_admission_kind"] == forward.ADMISSION
    assert result["execution_at"].startswith("2026-11-04T09:30:00")
    assert result["data"]["legacy_ready_event_created"] is False
    assert result["session_execution_ready"] is result["future_session_accepted"] is False


def test_nov2_history_cannot_freeze_nov4_signal_or_backfill_past_open(case) -> None:
    case["accepted"]["sessions"] = case["accepted"]["sessions"][:-1]
    result = readiness(case)
    assert result["target_ready"] is False
    assert "ACCEPTED_DATA_NOT_LATEST_COMPLETED_SESSION" in result["reasons"]
    assert "PROSPECTIVE_TARGET_FREEZE_WINDOW_PASSED" in result["reasons"]


def test_unknown_future_acceptance_or_observation_clock_blocks(case) -> None:
    case["accepted"]["acceptance"]["observed_at"] = "2026-11-03T18:00:00+08:00"
    assert readiness(case)["target_ready"] is False
    case["accepted"]["acceptance"]["observed_at"] = "2026-11-03T16:45:00+08:00"
    path = case["root"] / "raw/sh.600000/raw.json"
    value = read_json(path)
    value["observed_at"] = "2026-11-03T18:00:00+08:00"
    path.write_text(__import__("json").dumps(value))
    result = readiness(case)
    assert result["target_ready"] is False
    assert any("DEPENDENCY_CLOCK" in reason for reason in result["reasons"])


def test_new_scope_and_candidate_identity_cannot_adopt_old_authority(case) -> None:
    with pytest.raises(ValueError, match="EXPLICIT_ONE_TO_FIVE_MAIN_BOARD"):
        forward._scope(["SH688001"])
    with pytest.raises(ValueError, match="EXPLICIT_ONE_TO_FIVE_MAIN_BOARD"):
        forward._scope([f"SH60000{index}" for index in range(6)])
    with pytest.raises(ValueError, match="CREATE_ONLY_CANDIDATE"):
        forward.freeze_candidate(
            run_root=Path(case["candidate"]["model"]["root"]),
            instruments=case["candidate"]["scope"],
            policy=case["candidate"]["policy"],
            opening_cash=Decimal("1"),
            fees=forward.documents._fees(case["candidate"]["fees"]),
            actor="test",
            output=case["candidate_path"],
        )
    altered = copy.deepcopy(case["candidate"])
    altered["paper_admission"] = True
    case["candidate_path"].write_text(__import__("json").dumps(altered))
    with pytest.raises(ValueError, match="CANDIDATE_IDENTITY"):
        forward.read_candidate(case["candidate_path"])


def test_create_account_reuses_real_engine_and_keeps_it_stopped(case, monkeypatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Automatic recovery/start attempted")

    monkeypatch.setattr(forward.ForwardPaperBook, "recover", forbidden)
    root = case["tmp"] / "new-independent-book"
    report = forward.create_new_account(
        root=root, candidate_path=case["candidate_path"], actor="test"
    )
    assert report["state"] == "CREATED_NOT_STARTED"
    assert report["account_started"] is report["existing_account_recovery"] is False
    assert (root / "paper/forward.sqlite").is_file()
    assert (root / "paper/operations.sqlite").is_file()
    with pytest.raises(ValueError, match="CREATE_ONLY_ROOT"):
        forward.create_new_account(root=root, candidate_path=case["candidate_path"], actor="test")


def test_prospective_target_uses_causal_new_day_without_labels_or_book_writes(
    case, monkeypatch
) -> None:
    monkeypatch.setattr(forward.data, "_runtime", lambda: {})
    monkeypatch.setattr(
        forward.dynamic_pool, "load_general_dataset", lambda *args, **kwargs: case["accepted"]
    )
    monkeypatch.setattr(forward.runner, "_initialize", lambda *args: None)
    monkeypatch.setattr(forward, "native_runtime", lambda: {"qlib": "0.9.7"})

    def expressions(provider, symbols, index, definition):
        assert definition["id"] == "native9"
        assert definition["future_label_validity_used_for_score_mask"] is False
        assert set(index.get_level_values("datetime")) == {pd.Timestamp("2026-11-03")}
        return pd.DataFrame(1.0, index=index, columns=definition["factor_ids"])

    monkeypatch.setattr(forward.features, "evaluate", expressions)
    monkeypatch.setattr(
        forward,
        "_restore_scores",
        lambda candidate, frame: pd.Series([0.2, 0.1], index=frame.index),
    )
    report = forward.score_prospective_target(
        candidate_path=case["candidate_path"],
        dataset_root=case["root"],
        calendar=case["calendar"],
        output_root=case["tmp"] / "target",
    )
    assert report["state"] == "FROZEN_TARGET_FILE_NOT_ACCOUNT_ADMISSION"
    assert report["target"]["score_session"] == "2026-11-03"
    assert report["new_labels_read"] is report["new_model_or_processor_fit"] is False
    assert report["book_target_written"] is report["account_started"] is False
    assert report["future_session_accepted"] is False


def test_waiting_readiness_creates_no_target_provider_or_account(case) -> None:
    case["accepted"]["sessions"] = case["accepted"]["sessions"][:-1]
    output = case["tmp"] / "must-not-exist"
    with pytest.raises(ValueError, match="TARGET_ADMISSION_WAITING"):
        forward.score_prospective_target(
            candidate_path=case["candidate_path"],
            dataset_root=case["root"],
            calendar=case["calendar"],
            output_root=output,
        )
    assert not output.exists()


def test_actual_qlib_saved_processor_and_safe_ridge_restore_never_fit(
    tmp_path, monkeypatch
) -> None:
    pytest.importorskip("qlib")
    if __import__("sys").version_info[:2] != (3, 11):
        pytest.skip("Audited forward numerical runtime is Python3.11 only")
    model = tmp_path / "model"
    model.mkdir()
    np.savez(
        model / "processor-state.npz",
        mean=np.array([1.0, 2.0]),
        scale=np.array([1.0, 2.0]),
        ignore=np.array([False, False]),
    )
    np.savez(model / "model-state.npz", coefficients=np.array([3.0, 4.0]), intercept=np.array(5.0))
    monkeypatch.setattr(forward.library_models, "_runtime", lambda algorithm: {})
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2026-11-03"), "SH600000")], names=["datetime", "instrument"]
    )
    frame = pd.DataFrame([[2.0, 6.0]], columns=["momentum20", "momentum60"], index=index)
    candidate = {
        "model": {
            "root": str(tmp_path),
            "algorithm": "ridge",
            "identity": {"runtime": {}, "segments": {"train": ["2024-01-02", "2024-12-31"]}},
        }
    }
    result = forward._restore_scores(candidate, frame)
    assert float(result.iloc[0]) == pytest.approx(16.0, abs=1e-6)


def test_native_reference_rechecks_actual_frozen_train_endpoint_identity(tmp_path, monkeypatch):
    root, prep = tmp_path / "native-run", tmp_path / "prepared"
    (root / "model").mkdir(parents=True)
    (root / "inputs").mkdir()
    prep.mkdir()
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2024-01-02", "2024-01-03", "2026-10-29"]), ["SH600000"]],
        names=["datetime", "instrument"],
    )
    fields = pd.DataFrame(
        {
            "label": [0.1, 0.2, 0.3],
            "label_endpoint": ["2024-01-03", "2024-01-04", "2026-10-30"],
            "score_eligible": True,
            "learning_eligible": True,
        },
        index=index,
    )
    fields.to_parquet(root / "inputs/eligibility-labels.parquet")
    description = forward.features.descriptor("native9")
    write_once(
        prep / "preparation.json",
        {"dataset": {"dataset_id": "fixture-source", "contract_sha256": "f" * 64}},
    )
    identity = {
        "dataset_id": "fixture-source",
        "dataset_contract_sha256": "f" * 64,
        "preparation_sha256": file_hash(prep / "preparation.json"),
        "feature_set_id": "native9",
        "source_sha256": {},
        "factor_ids": ["momentum20"],
        "factor_refs": description["factor_refs"][:1],
        "segments": {
            "train": ["2024-01-02", "2024-01-03"],
            "valid": ["2025-01-02", "2025-12-31"],
            "test": ["2026-01-05", "2026-10-29"],
        },
        "fit_index_sha256": forward.library_models._index_hash(index[:1]),
    }
    frozen = {"identity": identity}
    write_once(root / "model/frozen.json", frozen)
    write_once(root / "model/processor.json", {"fit_rows": 1, "validation_in_fit": False})
    write_once(
        root / "spec.json",
        {
            "feature_set_id": "native9",
            "model_id": "ridge",
            "dataset_id": identity["dataset_id"],
            "dataset_contract_sha256": identity["dataset_contract_sha256"],
            "segments": identity["segments"],
            "preparation_root": str(prep),
            "preparation_sha256": identity["preparation_sha256"],
        },
    )
    write_once(root / "attempt.json", {"source_revision": "e" * 40})
    write_once(
        root / "resource-stages.json",
        {
            "stages": [
                {
                    "stage": "FRESH_PROCESS_NATIVE_RECORDER_NO_FIT_RESTORE_COMPLETE",
                    "observed_at": "2026-11-03T16:35:00+08:00",
                }
            ]
        },
    )
    write_once(root / "result.json", {"fixture": True})
    monkeypatch.setattr(
        forward.runner,
        "verify_result",
        lambda path: {"model_ref": "d" * 64, "train_rows": 1, "run_id": "qlib-core-fixture"},
    )
    monkeypatch.setattr(forward.runner, "verify_frozen", lambda *args: frozen)
    monkeypatch.setattr(forward.runner, "source_hashes", lambda: {})
    monkeypatch.setattr(
        forward, "_clock", lambda: datetime.fromisoformat("2026-11-03T17:15:00+08:00")
    )
    reference = forward._native_reference(root)
    assert reference["train_label_endpoint_max"] == "2024-01-03"
    preparation_path = prep / "preparation.json"
    original = preparation_path.read_bytes()
    preparation_path.write_text('{"dataset":{"dataset_id":"unrelated-training-base"}}')
    with pytest.raises(ValueError, match="FROZEN_TRAINING_PREPARATION_PIN"):
        forward._native_reference(root)
    preparation_path.write_bytes(original)
    fields.loc[index[0], "label_endpoint"] = "2024-01-04"
    fields.to_parquet(root / "inputs/eligibility-labels.parquet")
    with pytest.raises(ValueError, match="MATURE_FROZEN_TRAIN_IDENTITY"):
        forward._native_reference(root)


def scored(case, monkeypatch, name):
    monkeypatch.setattr(forward.data, "_runtime", lambda: {})
    monkeypatch.setattr(
        forward.dynamic_pool, "load_general_dataset", lambda *args, **kwargs: case["accepted"]
    )
    monkeypatch.setattr(forward.runner, "_initialize", lambda *args: None)
    monkeypatch.setattr(forward, "native_runtime", lambda: {"qlib": "0.9.7"})
    monkeypatch.setattr(
        forward.features,
        "evaluate",
        lambda provider, symbols, index, definition: pd.DataFrame(
            1.0, index=index, columns=definition["factor_ids"]
        ),
    )
    monkeypatch.setattr(
        forward,
        "_restore_scores",
        lambda candidate, frame: pd.Series([0.2, 0.1], index=frame.index),
    )
    root = case["tmp"] / name
    forward.score_prospective_target(
        candidate_path=case["candidate_path"],
        dataset_root=case["root"],
        calendar=case["calendar"],
        output_root=root,
    )
    return root


def new_started_account(case):
    root = case["tmp"] / "native-independent-account"
    forward.create_new_account(root=root, candidate_path=case["candidate_path"], actor="test")
    account = forward.NativeForwardAccount(root, case["candidate_path"])
    account.start_fresh(
        actor="explicit-new-start", dataset_root=case["root"], calendar=case["calendar"]
    )
    return account


def advance_daily_case(case, *, no_signal=False):
    # This is a second software fixture version, never an actual accepted new day.
    successor = case["tmp"] / "accepted-daily-fixture-day4"
    shutil.copytree(case["root"], successor)
    case["root"] = successor
    case["accepted"]["sessions"].append("2026-11-04")
    case["accepted"]["acceptance"]["observed_at"] = "2026-11-04T16:45:00+08:00"
    for symbol in case["candidate"]["scope"]:
        vendor = symbol[:2].lower() + "." + symbol[2:]
        path = successor / "daily" / (vendor + ".parquet")
        rows = pd.read_parquet(path)
        last = rows.tail(1).copy()
        last["date"] = "2026-11-04"
        last["score_eligible"] = not no_signal
        pd.concat([rows, last]).to_parquet(path, index=False)
        for kind in ("raw", "hfq"):
            path = successor / "raw" / vendor / (kind + ".json")
            value = read_json(path)
            value["observed_at"] = "2026-11-04T16:00:00+08:00"
            path.write_text(__import__("json").dumps(value))
    (successor / "contract.json").write_text('{"dataset_id":"fixture-next-day"}')
    seal_daily_fixture(successor)


def no_signal_scope(case):
    for path in (case["root"] / "daily").glob("*.parquet"):
        rows = pd.read_parquet(path)
        rows.loc[rows.index[-1], "score_eligible"] = False
        rows.to_parquet(path, index=False)
    seal_daily_fixture(case["root"])


def reseal_target_fixture(root, value):
    value["target_id"] = forward.documents._target(value["target"]).identity
    value["files"] = forward.inventory(root, excluded=("target.json",))
    value["target_packet_id"] = digest(
        {key: item for key, item in value.items() if key != "target_packet_id"}
    )
    (root / "target.json").write_text(__import__("json").dumps(value))


def test_admitted_no_signal_freezes_explicit_mark_only_without_model_or_topk(case, monkeypatch):
    no_signal_scope(case)
    monkeypatch.setattr(forward.data, "_runtime", lambda: {})
    monkeypatch.setattr(
        forward.dynamic_pool, "load_general_dataset", lambda *args, **kwargs: case["accepted"]
    )

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "A no-signal target tried scoring, fitting or constructing native Topk"
        )

    monkeypatch.setattr(forward.runner, "_initialize", forbidden)
    monkeypatch.setattr(forward.features, "evaluate", forbidden)
    monkeypatch.setattr(forward, "_restore_scores", forbidden)
    monkeypatch.setattr(forward, "native_runtime", forbidden)
    root = case["tmp"] / "explicit-mark-only"
    packet = forward.score_prospective_target(
        candidate_path=case["candidate_path"],
        dataset_root=case["root"],
        calendar=case["calendar"],
        output_root=root,
    )
    assert packet["action"] == packet["target"]["action"] == "MARK_ONLY"
    assert packet["no_signal_reason"] == forward.NO_SIGNAL_REASON
    assert packet["risk_action"] == "MARK_ONLY_NO_ORDERS"
    assert packet["target"]["weights"] == {}
    assert pd.read_parquet(root / "features.parquet").empty
    assert pd.read_parquet(root / "scores.parquet").empty
    assert not (root / "provider").exists()
    verified, target = forward._target_packet(root, case["candidate"], case["calendar"])
    assert verified == packet and type(target) is forward.ForwardMarkOnlyTarget
    qualification = read_json(root / "signal-qualification.json")
    assert qualification["eligible_instruments"] == []
    assert all(
        row["exclusion_reasons"] == ["SOURCE_FORECAST_INELIGIBLE"]
        for row in qualification["instruments"].values()
    )


def test_missing_admission_cannot_masquerade_as_no_signal_mark_only(case, monkeypatch):
    no_signal_scope(case)
    case["accepted"]["sessions"] = case["accepted"]["sessions"][:-1]
    output = case["tmp"] / "unadmitted-mark-only-forbidden"
    with pytest.raises(ValueError, match="TARGET_ADMISSION_WAITING"):
        forward.score_prospective_target(
            candidate_path=case["candidate_path"],
            dataset_root=case["root"],
            calendar=case["calendar"],
            output_root=output,
        )
    assert not output.exists()


@pytest.mark.parametrize("mode", ["exception", "empty"])
def test_scoring_failure_or_empty_model_output_cannot_become_mark_only(case, monkeypatch, mode):
    # Source qualification has real rows; failures remain failures, not a hold instruction.
    monkeypatch.setattr(forward.data, "_runtime", lambda: {})
    monkeypatch.setattr(
        forward.dynamic_pool, "load_general_dataset", lambda *args, **kwargs: case["accepted"]
    )
    monkeypatch.setattr(forward.runner, "_initialize", lambda *args: None)
    monkeypatch.setattr(
        forward.features,
        "evaluate",
        lambda provider, symbols, index, definition: pd.DataFrame(
            1.0, index=index, columns=definition["factor_ids"]
        ),
    )

    def failed(candidate, frame):
        if mode == "exception":
            raise ValueError("FIXTURE_MODEL_RESTORE_FAILED")
        return pd.Series(dtype=float)

    monkeypatch.setattr(forward, "_restore_scores", failed)
    output = case["tmp"] / ("failed-model-" + mode)
    with pytest.raises(ValueError):
        forward.score_prospective_target(
            candidate_path=case["candidate_path"],
            dataset_root=case["root"],
            calendar=case["calendar"],
            output_root=output,
        )
    assert (output / "failure.json").is_file()
    assert not (output / "target.json").exists()


@pytest.mark.parametrize("forgery", ["empty_rebalance", "empty_topk", "wrong_reason"])
def test_mark_only_packet_rejects_liquidation_type_empty_topk_or_wrong_reason(
    case, monkeypatch, forgery
):
    no_signal_scope(case)
    root = scored(case, monkeypatch, "mark-only-type-" + forgery)
    value = read_json(root / "target.json")
    if forgery == "empty_rebalance":
        value["target"].pop("action")  # Empty ForwardTarget means liquidation in the original Book.
    elif forgery == "empty_topk":
        value["target"].update(
            action="TOPK_DROPOUT",
            scores=[],
            score_session=value["signal_session"],
            policy=case["candidate"]["policy"],
            native_runtime={"qlib": "0.9.7"},
        )
        value.update(action="TOPK_DROPOUT", no_signal_reason=None, risk_action="NATIVE_TOPK_POLICY")
        value["target"]["signal_id"] = forward._signal_identity(
            read_json(root / "input-readiness.json"),
            read_json(root / "signal-qualification.json"),
            pd.read_parquet(root / "scores.parquet")["score"],
            mark_only=False,
        )
    else:
        value["no_signal_reason"] = "READY_MISSING"
    reseal_target_fixture(root, value)
    with pytest.raises(ValueError):
        forward._target_packet(root, case["candidate"], case["calendar"])


def test_forged_no_signal_qualification_cannot_override_actual_accepted_source(case, monkeypatch):
    root = scored(case, monkeypatch, "forged-no-signal")
    value = read_json(root / "target.json")
    target = value["target"]
    for key in ("scores", "score_session", "policy", "native_runtime"):
        target.pop(key)
    target["action"] = "MARK_ONLY"
    value.update(
        action="MARK_ONLY",
        no_signal_reason=forward.NO_SIGNAL_REASON,
        risk_action="MARK_ONLY_NO_ORDERS",
    )
    qualification = read_json(root / "signal-qualification.json")
    qualification["eligible_instruments"] = []
    for row in qualification["instruments"].values():
        row.update(
            source_score_eligible=False,
            selected_for_scoring=False,
            exclusion_reasons=["SOURCE_FORECAST_INELIGIBLE"],
        )
    qualification["qualification_id"] = digest(
        {key: item for key, item in qualification.items() if key != "qualification_id"}
    )
    (root / "signal-qualification.json").write_text(__import__("json").dumps(qualification))
    for name in ("scores.parquet", "features.parquet"):
        path = root / name
        pd.read_parquet(path).iloc[:0].to_parquet(path)
    target["signal_id"] = forward._signal_identity(
        read_json(root / "input-readiness.json"),
        qualification,
        pd.read_parquet(root / "scores.parquet")["score"],
        mark_only=True,
    )
    reseal_target_fixture(root, value)
    with pytest.raises(ValueError, match="TARGET_CAUSAL_SCOPE_QUALIFICATION"):
        forward._target_packet(root, case["candidate"], case["calendar"])


def test_mark_only_real_book_preserves_held_stock_cash_and_age_without_any_orders(
    case, monkeypatch
):
    first = scored(case, monkeypatch, "held-before-no-signal")
    account = new_started_account(case)
    try:
        account.freeze_target(target_root=first, calendar=case["calendar"])

        def first_buy(**kwargs):
            return [OrderIntent("SH600000", Side.BUY, 100)], {"projected_sells": []}

        monkeypatch.setattr(forward_paper, "topk_decision", first_buy)
        first_market = observed("2026-11-04", "2026-11-03", "2026-11-05", case["calendar"])
        monkeypatch.setattr(
            forward, "_clock", lambda: datetime.fromisoformat("2026-11-04T17:15:00+08:00")
        )
        monkeypatch.setattr(forward, "_observed_inputs", lambda *args: (first_market, {}, {}))
        before = account.observe(calendar=case["calendar"], request={"day": "2026-11-04"})
        advance_daily_case(case, no_signal=True)
        mark_root = scored(case, monkeypatch, "held-no-signal-mark-only")
        frozen = account.freeze_target(target_root=mark_root, calendar=case["calendar"])
        assert frozen["target"]["action"] == "MARK_ONLY"

        def no_strategy(**kwargs):
            raise AssertionError("A mark-only target entered Topk order generation")

        monkeypatch.setattr(forward_paper, "topk_decision", no_strategy)
        market = observed("2026-11-05", "2026-11-04", "2026-11-06", case["calendar"])
        # Known ST restrictions block orders while verified raw marks remain available.
        market = replace(
            market,
            securities={symbol: replace(row, st=True) for symbol, row in market.securities.items()},
        )
        monkeypatch.setattr(
            forward, "_clock", lambda: datetime.fromisoformat("2026-11-05T17:15:00+08:00")
        )
        monkeypatch.setattr(forward, "_observed_inputs", lambda *args: (market, {}, {}))
        after = account.observe(calendar=case["calendar"], request={"day": "2026-11-05"})
        result = after["observation"]
        assert result["holdings"] == before["observation"]["holdings"] == {"SH600000": 100}
        assert result["orders"] == result["fills"] == []
        assert result["cash"] == before["observation"]["cash"]
        assert result["net_asset_value"] == before["observation"]["net_asset_value"]
        assert account.book.holding_counts() == {"SH600000": 2}
        assert account.book.db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 2
        unknown = replace(
            market,
            securities={
                symbol: replace(row, corporate_action_clear=None)
                for symbol, row in market.securities.items()
            },
        )
        monkeypatch.setattr(forward, "_observed_inputs", lambda *args: (unknown, {}, {}))
        with pytest.raises(ValueError, match="ACTUAL_CONSTRAINTS_INCOMPLETE_WAITING"):
            account.observe(calendar=case["calendar"], request={"day": "2026-11-05"})
        assert account.book.bundle.risk.state is forward.KillState.HALTED
    finally:
        account.close()


def observed(day, previous, following, calendar, *, clear=True):
    securities = {
        symbol: ObservedSecurity(
            symbol,
            "SSE",
            Decimal("10"),
            Decimal("10.5"),
            1000000,
            100,
            Decimal(".01"),
            False,
            False,
            Decimal("11"),
            Decimal("9"),
            clear,
            "fixture-observed",
            1000000,
        )
        for symbol in ("SH600000", "SH600001")
    }
    return ObservedSession(
        __import__("datetime").date.fromisoformat(day),
        __import__("datetime").date.fromisoformat(previous),
        __import__("datetime").date.fromisoformat(following),
        datetime.fromisoformat(day + "T09:30:00+08:00"),
        datetime.fromisoformat(day + "T15:00:00+08:00"),
        datetime.fromisoformat(day + "T16:00:00+08:00"),
        digest(calendar.document),
        "unit-software-market",
        securities,
    )


def test_explicit_fresh_start_and_atomic_book_target_not_automatic_halt_recovery(case, monkeypatch):
    packet = scored(case, monkeypatch, "target-for-freeze")
    account = new_started_account(case)
    try:
        with pytest.raises(ValueError, match="FRESH_START_ONLY"):
            account.start_fresh(actor="test", dataset_root=case["root"], calendar=case["calendar"])
        account.book.bundle.report_incident("software fixture halt")
        with pytest.raises(ValueError, match="CURRENT_HUMAN_RECONCILIATION_REQUIRED"):
            account.freeze_target(target_root=packet, calendar=case["calendar"])
        assert account.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 0
        result = account.freeze_target(
            target_root=packet, calendar=case["calendar"], reconcile_actor="explicit-current-human"
        )
        assert result["state"] == "FROZEN_IN_EXISTING_BOOK"
        assert account.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 1
        assert (
            account.book.db.execute("SELECT COUNT(*) FROM native_forward_packets").fetchone()[0]
            == 1
        )
        assert account.freeze_target(target_root=packet, calendar=case["calendar"]) == result
    finally:
        account.close()


def test_engine_target_and_native_packet_rollback_together(case, monkeypatch):
    packet = scored(case, monkeypatch, "target-for-rollback")
    account = new_started_account(case)
    original = account.book.freeze

    def interrupted(*args, **kwargs):
        original(*args, **kwargs)
        raise ValueError("FIXTURE_INTERRUPTED_BEFORE_PACKET_COMMIT")

    monkeypatch.setattr(account.book, "freeze", interrupted)
    try:
        with pytest.raises(ValueError, match="FIXTURE_INTERRUPTED"):
            account.freeze_target(target_root=packet, calendar=case["calendar"])
        assert account.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 0
        assert (
            account.book.db.execute("SELECT COUNT(*) FROM native_forward_packets").fetchone()[0]
            == 0
        )
    finally:
        account.close()


def test_missing_prior_ledger_blocks_freezing_next_days_new_risk(case, monkeypatch):
    packet_root = scored(case, monkeypatch, "target-with-no-prior-ledger")
    account = new_started_account(case)
    try:
        account.freeze_target(target_root=packet_root, calendar=case["calendar"])
        packet, target = forward._target_packet(packet_root, case["candidate"], case["calendar"])
        next_target = replace(
            target,
            execution_at=datetime.fromisoformat("2026-11-05T09:30:00+08:00"),
            score_session=__import__("datetime").date(2026, 11, 4),
        )
        monkeypatch.setattr(forward, "_target_packet", lambda *args: (packet, next_target))
        with pytest.raises(ValueError, match="PREVIOUS_FROZEN_SESSION_NOT_RECONCILED_NO_NEW_RISK"):
            account.freeze_target(target_root=packet_root, calendar=case["calendar"])
        assert account.book.db.execute("SELECT COUNT(*) FROM targets").fetchone()[0] == 1
        assert account.book.db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
    finally:
        account.close()


def test_missing_actual_constraints_wait_without_creating_a_session(case, monkeypatch):
    packet = scored(case, monkeypatch, "target-for-unknown-constraints")
    account = new_started_account(case)
    try:
        account.freeze_target(target_root=packet, calendar=case["calendar"])
        monkeypatch.setattr(
            forward, "_clock", lambda: datetime.fromisoformat("2026-11-04T17:15:00+08:00")
        )
        market = observed("2026-11-04", "2026-11-03", "2026-11-05", case["calendar"], clear=None)
        monkeypatch.setattr(forward, "_observed_inputs", lambda *args: (market, {}, {}))
        with pytest.raises(ValueError, match="ACTUAL_CONSTRAINTS_INCOMPLETE_WAITING"):
            account.observe(calendar=case["calendar"], request={"day": "2026-11-04"})
        assert account.book.db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
    finally:
        account.close()


def test_two_day_real_book_cash_fees_holdings_and_explicit_restart_reconciliation(
    case, monkeypatch
):
    packet1 = scored(case, monkeypatch, "target-day1")
    account = new_started_account(case)
    account.freeze_target(target_root=packet1, calendar=case["calendar"])

    def decisions(**kwargs):
        if not kwargs["holdings"]:
            return [OrderIntent("SH600000", Side.BUY, 100)], {"projected_sells": []}
        fee = kwargs["fees"].calculate(Side.SELL, Decimal("10"), 100)
        return [OrderIntent("SH600000", Side.SELL, 100), OrderIntent("SH600001", Side.BUY, 100)], {
            "projected_sells": [{"net_cash": str(Decimal("1000") - fee)}]
        }

    monkeypatch.setattr(forward_paper, "topk_decision", decisions)
    day1 = observed("2026-11-04", "2026-11-03", "2026-11-05", case["calendar"])
    monkeypatch.setattr(
        forward, "_clock", lambda: datetime.fromisoformat("2026-11-04T17:15:00+08:00")
    )
    monkeypatch.setattr(forward, "_observed_inputs", lambda *args: (day1, {}, {}))
    result1 = account.observe(calendar=case["calendar"], request={"day": "2026-11-04"})
    assert result1["observation"]["holdings"] == {"SH600000": 100}
    assert len(result1["observation"]["fills"]) == 1
    root = account.root
    account.close()
    # A new immutable daily version advances naturally; the previous root remains pinned.
    advance_daily_case(case)
    packet2 = scored(case, monkeypatch, "target-day2")
    reopened = forward.NativeForwardAccount(root, case["candidate_path"])
    try:
        with pytest.raises(ValueError, match="CURRENT_HUMAN_RECONCILIATION_REQUIRED"):
            reopened.freeze_target(target_root=packet2, calendar=case["calendar"])
        reopened.freeze_target(
            target_root=packet2,
            calendar=case["calendar"],
            reconcile_actor="explicit-restart-reconciled",
        )
        day2 = observed("2026-11-05", "2026-11-04", "2026-11-06", case["calendar"])
        monkeypatch.setattr(
            forward, "_clock", lambda: datetime.fromisoformat("2026-11-05T17:15:00+08:00")
        )
        monkeypatch.setattr(forward, "_observed_inputs", lambda *args: (day2, {}, {}))
        result2 = reopened.observe(calendar=case["calendar"], request={"day": "2026-11-05"})
        assert len(result2["observation"]["fills"]) == 2
        assert result2["observation"]["holdings"] == {"SH600001": 100}
        assert Decimal(result2["observation"]["cash"]) < Decimal(result1["observation"]["cash"])
        assert reopened.book.db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 2
        assert reopened.book.holding_counts() == {"SH600001": 1}
        assert (
            result2["future_session_accepted"] is False
        )  # A software fixture is not future evidence.
        unknown = replace(
            day2,
            securities={
                symbol: replace(security, corporate_action_clear=None)
                for symbol, security in day2.securities.items()
            },
        )
        monkeypatch.setattr(forward, "_observed_inputs", lambda *args: (unknown, {}, {}))
        with pytest.raises(ValueError, match="ACTUAL_CONSTRAINTS_INCOMPLETE_WAITING"):
            reopened.observe(calendar=case["calendar"], request={"day": "2026-11-05"})
        assert reopened.book.bundle.risk.state is forward.KillState.HALTED
        assert reopened.book.db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 2
    finally:
        reopened.close()


def scope_source_case(case, monkeypatch):
    """Mock only independent data audit; exercise real signal/packet dispatch."""
    from qtrade.research.qlib_core import forward_scope_data

    scope = ["SH600000", "SH600004", "SH600008", "SH600009", "SH600010"]
    candidate = copy.deepcopy(case["candidate"])
    candidate["scope"] = scope
    candidate["candidate_id"] = digest(
        {key: value for key, value in candidate.items() if key != "candidate_id"}
    )
    case["candidate"] = candidate
    case["candidate_path"].write_text(__import__("json").dumps(candidate))
    template = pd.read_parquet(case["root"] / "daily/sh.600000.parquet")
    for symbol in scope[1:]:
        vendor = symbol[:2].lower() + "." + symbol[2:]
        rows = template.copy()
        rows["instrument"] = vendor
        rows.to_parquet(case["root"] / "daily" / (vendor + ".parquet"))
    training = candidate["model"]["training_data_source"]
    contract = {
        "schema_version": forward_scope_data.SCHEMA,
        "dataset_id": "fixture-five-scope-only",
        "training_data": training,
        "scope": scope,
    }
    (case["root"] / "contract.json").write_text(__import__("json").dumps(contract))
    seal_daily_fixture(case["root"])
    calls = []
    source = {
        "sessions": case["accepted"]["sessions"],
        "instruments": [symbol[:2].lower() + "." + symbol[2:] for symbol in scope],
        "acceptance": {
            "state": "PASSED",
            "observed_at": "2026-11-03T16:45:00+08:00",
            "scope_signal_only_allowed": True,
            "formal_experiments_allowed": False,
        },
        "dependency_clocks": {
            "fixture-source": {
                "observed_at": "2026-11-03T16:00:00+08:00",
                "system_available_at": "2026-11-03T16:01:00+08:00",
            }
        },
    }

    def load(root, *, expected_scope, expected_training_data, calendar, now):
        calls.append(now)
        actual = read_json(root / "contract.json")
        if expected_scope != actual["scope"]:
            raise ValueError("FIXTURE_SCOPE_MISMATCH")
        if expected_training_data != actual["training_data"]:
            raise ValueError("FIXTURE_TRAINING_BASE_MISMATCH")
        assert calendar is case["calendar"]
        return {**copy.deepcopy(source), "pins": forward.data._data_pins(root)}

    def forbidden(*args, **kwargs):
        raise AssertionError("Scope-only data entered the full research contract")

    monkeypatch.setattr(forward_scope_data, "load_source", load)
    monkeypatch.setattr(forward.data, "_accepted_source", forbidden)
    monkeypatch.setattr(forward.dynamic_pool, "load_general_dataset", forbidden)
    return source, calls


def test_scope_only_contract_scores_and_revalidates_next_day_without_full_research(
    case, monkeypatch
):
    source, calls = scope_source_case(case, monkeypatch)
    result = readiness(case)
    assert result["target_ready"] is True
    assert result["data_admission_kind"] == forward.SCOPE_ADMISSION
    assert result["data"]["dataset_id"] == "fixture-five-scope-only"
    monkeypatch.setattr(forward.data, "_runtime", lambda: {})
    monkeypatch.setattr(forward.runner, "_initialize", lambda *args: None)
    monkeypatch.setattr(forward, "native_runtime", lambda: {"qlib": "0.9.7"})
    monkeypatch.setattr(
        forward.features,
        "evaluate",
        lambda provider, symbols, index, definition: pd.DataFrame(
            1.0, index=index, columns=definition["factor_ids"]
        ),
    )
    monkeypatch.setattr(
        forward,
        "_restore_scores",
        lambda candidate, frame: pd.Series(np.arange(len(frame)), index=frame.index, dtype=float),
    )
    root = case["tmp"] / "scope-only-target"
    packet = forward.score_prospective_target(
        candidate_path=case["candidate_path"],
        dataset_root=case["root"],
        calendar=case["calendar"],
        output_root=root,
    )
    # Full retained history preserves the original first valid HFQ anchor (100).
    provider = np.fromfile(root / "provider/features/sh600000/close.day.bin", dtype="<f4")
    assert len(provider) == len(source["sessions"]) + 1
    assert np.array_equal(provider[1:], np.ones(len(source["sessions"])))
    assert packet["new_model_or_processor_fit"] is packet["account_started"] is False
    assert len(pd.read_parquet(root / "scores.parquet")) == 5
    next_day = datetime.fromisoformat("2026-11-04T17:15:00+08:00")
    monkeypatch.setattr(forward, "_clock", lambda: next_day)
    checked, _ = forward._target_packet(root, case["candidate"], case["calendar"])
    assert checked == packet
    assert calls[-1] == next_day and len(calls) == 4
    receipt = case["root"] / "quality-acceptance.json"
    before = receipt.read_bytes()
    receipt.write_bytes(before + b"\n")
    with pytest.raises(ValueError, match="TARGET_ACCEPTED_SOURCE_CHANGED"):
        forward._target_packet(root, case["candidate"], case["calendar"])
    receipt.write_bytes(before)
    readiness_path = root / "input-readiness.json"
    before = readiness_path.read_bytes()
    forged = read_json(readiness_path)
    forged["data"]["accepted_at"] = "2026-11-03T16:44:00+08:00"
    forged["readiness_id"] = digest(
        {key: value for key, value in forged.items() if key != "readiness_id"}
    )
    readiness_path.write_text(__import__("json").dumps(forged))
    reseal_target_fixture(root, copy.deepcopy(packet))
    with pytest.raises(ValueError, match="TARGET_SCOPE_ACCEPTANCE_CLOCKS_CHANGED"):
        forward._target_packet(root, case["candidate"], case["calendar"])
    readiness_path.write_bytes(before)
    reseal_target_fixture(root, copy.deepcopy(packet))
    # A different scope or training base is rejected by the independent loader.
    for field, value, message in (
        ("scope", ["SH600000"], "FIXTURE_SCOPE_MISMATCH"),
        ("training_data", {}, "FIXTURE_TRAINING_BASE_MISMATCH"),
    ):
        changed = copy.deepcopy(case["candidate"])
        if field == "scope":
            changed[field] = value
        else:
            changed["model"]["training_data_source"] = value
        with pytest.raises(ValueError, match=message):
            forward._target_packet(root, changed, case["calendar"])


@pytest.mark.parametrize("failure", ["availability", "research_authority", "source_error"])
def test_scope_only_bad_admission_cannot_fallback_or_become_mark_only(case, monkeypatch, failure):
    from qtrade.research.qlib_core import forward_scope_data

    source, _ = scope_source_case(case, monkeypatch)
    no_signal_scope(case)
    if failure == "availability":
        source["dependency_clocks"]["fixture-source"]["system_available_at"] = (
            "2026-11-03T17:00:00+08:00"
        )
        expected = "QLIB_CORE_FORWARD_ACCEPTANCE_PREDATES_SOURCE_AVAILABILITY"
    elif failure == "research_authority":
        source["acceptance"]["formal_experiments_allowed"] = True
        expected = "QLIB_CORE_FORWARD_SCOPE_ONLY_SIGNAL_ACCEPTANCE_REQUIRED"
    else:
        def failed(*args, **kwargs):
            raise ValueError("SDK_SOURCE_INCOMPLETE")

        monkeypatch.setattr(forward_scope_data, "load_source", failed)
        expected = "SDK_SOURCE_INCOMPLETE"
    result = readiness(case)
    assert result["target_ready"] is False and expected in result["reasons"]
    assert result["data_admission_kind"] == forward.SCOPE_ADMISSION
    output = case["tmp"] / ("no-scoped-target-" + failure)
    with pytest.raises(ValueError, match="TARGET_ADMISSION_WAITING"):
        forward.score_prospective_target(
            candidate_path=case["candidate_path"],
            dataset_root=case["root"],
            calendar=case["calendar"],
            output_root=output,
        )
    assert not output.exists()


def test_fresh_start_rechecks_scope_contract_before_any_engine_recovery(case, monkeypatch):
    from qtrade.research.qlib_core import forward_scope_data

    _, calls = scope_source_case(case, monkeypatch)
    # No account/ledger is created: this stub observes the start gate only.
    account = object.__new__(forward.NativeForwardAccount)
    account.root = case["tmp"] / "start-gate-only"
    account.root.mkdir()
    account.candidate_path = case["candidate_path"]
    account.candidate = case["candidate"]
    account.owner = {"fixture": "no-account"}
    monkeypatch.setattr(account, "_unchanged", lambda: None)

    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid input triggered engine recovery")

    account.book = SimpleNamespace(
        db=SimpleNamespace(execute=lambda *args: SimpleNamespace(fetchone=lambda: (0,))),
        recover=forbidden,
    )

    def failed(*args, **kwargs):
        raise ValueError("SCOPE_FRESH_START_INPUT_INVALID")

    monkeypatch.setattr(forward_scope_data, "load_source", failed)
    with pytest.raises(ValueError, match="INITIAL_ADMISSION_WAITING"):
        account.start_fresh(
            actor="test-only", dataset_root=case["root"], calendar=case["calendar"]
        )
    assert calls == []
    assert list(account.root.iterdir()) == []


def test_scope_only_pin_change_during_scoring_remains_a_failed_target(case, monkeypatch):
    from qtrade.research.qlib_core import forward_scope_data

    scope_source_case(case, monkeypatch)
    original = forward_scope_data.load_source
    count = 0

    def changed(root, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            receipt = root / "quality-acceptance.json"
            receipt.write_bytes(receipt.read_bytes() + b"\n")
        return original(root, **kwargs)

    monkeypatch.setattr(forward_scope_data, "load_source", changed)
    monkeypatch.setattr(forward.data, "_runtime", lambda: {})
    root = case["tmp"] / "scope-pins-changed"
    with pytest.raises(ValueError, match="DAILY_ADMISSION_CHANGED"):
        forward.score_prospective_target(
            candidate_path=case["candidate_path"],
            dataset_root=case["root"],
            calendar=case["calendar"],
            output_root=root,
        )
    assert (root / "failure.json").is_file()
    assert not (root / "target.json").exists()


@pytest.mark.parametrize("source", [None, "eastmoney", "tencent"])
def test_observed_constraint_source_is_explicit_and_defaults_to_eastmoney(
    case, monkeypatch, source
):
    from scripts import qlib_forward_paper_adapter

    raw = object()
    monkeypatch.setattr(
        qlib_forward_paper_adapter, "observed_session", lambda *args, **kwargs: (raw, {})
    )
    captured = []

    def overlay(**kwargs):
        assert kwargs["raw_session"] is raw
        captured.append(kwargs["quote_source"])
        return raw, {}

    monkeypatch.setattr(forward.forward_constraints, "overlay_constraints", overlay)
    request = {
        "day": "2026-11-04",
        "store_root": "fixture-no-store",
        "batch_ids": [],
        "previous_batch_ids": [],
        "constraint_root": "fixture-no-constraints",
        "constraint_manifest_sha256": "a" * 64,
        "status_records": {},
    }
    if source is not None:
        request["constraint_quote_source"] = source
    assert forward._observed_inputs(case["candidate"], case["calendar"], request)[0] is raw
    assert captured == [source or "eastmoney"]


@pytest.mark.parametrize("source", [None, "unreviewed", [], True])
def test_unknown_constraint_source_stops_before_observed_reader(case, monkeypatch, source):
    from scripts import qlib_forward_paper_adapter

    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid source reached observed raw or constraints")

    monkeypatch.setattr(qlib_forward_paper_adapter, "observed_session", forbidden)
    monkeypatch.setattr(forward.forward_constraints, "overlay_constraints", forbidden)
    with pytest.raises(ValueError, match="CONSTRAINT_QUOTE_SOURCE"):
        forward._observed_inputs(
            case["candidate"],
            case["calendar"],
            {"day": "2026-11-04", "constraint_quote_source": source},
        )


@pytest.mark.parametrize("change,reason", [
    ({"corporate_action_clear": False}, "CORPORATE_ACTION_REQUIRES_RECONCILIATION"),
    ({"st": True}, "ST_EXCLUDED"),
    ({"suspended": True}, "SUSPENDED"),
])
def test_unheld_known_ban_preserves_other_real_book_orders_and_valuation(
    case, monkeypatch, change, reason
):
    packet = scored(case, monkeypatch, "unheld-ban-target")
    account = new_started_account(case)
    try:
        account.freeze_target(target_root=packet, calendar=case["calendar"])
        market = observed("2026-11-04", "2026-11-03", "2026-11-05", case["calendar"])
        banned = replace(market.securities["SH600001"], **change)
        market = replace(market, securities={**market.securities, "SH600001": banned})
        monkeypatch.setattr(
            forward, "_clock", lambda: datetime.fromisoformat("2026-11-04T17:15:00+08:00")
        )
        monkeypatch.setattr(forward, "_observed_inputs", lambda *args: (market, {}, {}))

        def decisions(**kwargs):
            assert kwargs["market"].securities["SH600001"] is banned
            assert banned.block_reason() == reason
            return [OrderIntent(symbol, Side.BUY, 100) for symbol in case["candidate"]["scope"]], {
                "projected_sells": []
            }

        monkeypatch.setattr(forward_paper, "topk_decision", decisions)
        checked = forward.check_observed_constraints(
            candidate_path=case["candidate_path"], calendar=case["calendar"], request={}
        )
        assert checked["state"] == "CONSTRAINT_INPUTS_COMPLETE_WITH_ORDER_EXCLUSIONS"
        assert checked["input_block_reasons"] == {}
        assert checked["order_exclusions"] == {"SH600001": reason}
        result = account.observe(calendar=case["calendar"], request={"day": "2026-11-04"})
        observation = result["observation"]
        assert observation["blocked"] == {"SH600001": reason}
        assert observation["holdings"] == {"SH600000": 100}
        assert [order["symbol"] for order in observation["orders"]] == ["SH600000"]
        assert [fill["symbol"] for fill in observation["fills"]] == ["SH600000"]
        assert Decimal(observation["cash"]) == Decimal("98995")
        assert Decimal(observation["net_asset_value"]) == Decimal("100045")
        assert account.book.bundle.risk.state is forward.KillState.NORMAL
        assert account.book.holding_counts() == {"SH600000": 1}
        assert result["order_exclusions"] == checked["order_exclusions"]
        assert result["future_session_accepted"] is False
    finally:
        account.close()


@pytest.mark.parametrize("ban", [
    {"corporate_action_clear": False}, {"st": True}, {"suspended": True},
])
@pytest.mark.parametrize("missing,expected", [
    ({"previous_session_volume": None}, "UNKNOWN_PREVIOUS_SESSION_VOLUME"),
    ({"raw_close": Decimal("NaN")}, "INVALID_MARKET_VALUES"),
    ({"upper_limit": None}, "UNKNOWN_TRADING_CONSTRAINTS"),
])
def test_known_ban_cannot_hide_missing_volume_price_or_constraint(
    case, monkeypatch, ban, missing, expected
):
    market = observed("2026-11-04", "2026-11-03", "2026-11-05", case["calendar"])
    market = replace(market, securities={**market.securities, "SH600001": replace(
        market.securities["SH600001"], **ban, **missing
    )})
    monkeypatch.setattr(forward, "_observed_inputs", lambda *args: (market, {}, {}))
    checked = forward.check_observed_constraints(
        candidate_path=case["candidate_path"], calendar=case["calendar"], request={}
    )
    assert checked["state"] == "WAITING"
    assert checked["input_block_reasons"] == {"SH600001": expected}
    assert checked["order_exclusions"] == {}
    assert checked["book_observe_called"] is False


@pytest.mark.parametrize("change", [
    {"corporate_action_clear": False}, {"corporate_action_clear": None},
    {"raw_close": Decimal("NaN")},
])
def test_held_action_or_unknown_mark_still_halts_without_new_orders_or_nav(
    case, monkeypatch, change
):
    first = scored(case, monkeypatch, "held-constraint-day1")
    account = new_started_account(case)
    try:
        account.freeze_target(target_root=first, calendar=case["calendar"])
        market = observed("2026-11-04", "2026-11-03", "2026-11-05", case["calendar"])
        monkeypatch.setattr(
            forward, "_clock", lambda: datetime.fromisoformat("2026-11-04T17:15:00+08:00")
        )
        monkeypatch.setattr(forward, "_observed_inputs", lambda *args: (market, {}, {}))
        monkeypatch.setattr(forward_paper, "topk_decision", lambda **kwargs: (
            [OrderIntent("SH600000", Side.BUY, 100)], {"projected_sells": []}
        ))
        first_result = account.observe(calendar=case["calendar"], request={"day": "2026-11-04"})
        advance_daily_case(case)
        second = scored(case, monkeypatch, "held-constraint-day2")
        account.freeze_target(target_root=second, calendar=case["calendar"])
        market = observed("2026-11-05", "2026-11-04", "2026-11-06", case["calendar"])
        market = replace(market, securities={**market.securities, "SH600000": replace(
            market.securities["SH600000"], **change
        )})
        monkeypatch.setattr(
            forward, "_clock", lambda: datetime.fromisoformat("2026-11-05T17:15:00+08:00")
        )
        monkeypatch.setattr(forward, "_observed_inputs", lambda *args: (market, {}, {}))
        with pytest.raises(ValueError, match="ACTUAL_CONSTRAINTS_INCOMPLETE_WAITING"):
            account.observe(calendar=case["calendar"], request={"day": "2026-11-05"})
        assert account.book.bundle.risk.state is forward.KillState.HALTED
        assert account.book.bundle.ledger.account.position_quantity("SH600000") == 100
        assert str(account.book.bundle.ledger.account.cash) == first_result["observation"]["cash"]
        assert account.book.db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1
        assert account.book.db.execute(
            "SELECT COUNT(*) FROM sessions WHERE day='2026-11-05'"
        ).fetchone()[0] == 0
    finally:
        account.close()


def test_eod_source_failure_never_becomes_complete_with_exclusions(case, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("SOURCE_PHYSICAL_BYTES_OR_CLOCK_INVALID")

    monkeypatch.setattr(forward, "_observed_inputs", broken)
    with pytest.raises(ValueError, match="SOURCE_PHYSICAL_BYTES_OR_CLOCK_INVALID"):
        forward.check_observed_constraints(
            candidate_path=case["candidate_path"], calendar=case["calendar"], request={}
        )
