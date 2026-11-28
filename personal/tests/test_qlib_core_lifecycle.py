from copy import deepcopy
from types import SimpleNamespace

import pandas as pd
import pytest

from qtrade.research.qlib_core.contract import write_once
from qtrade.research.qlib_core.lifecycle import (
    audit_cumulative_signals,
    audit_transition,
    checked_windows,
    validate_experiment_name,
    verify_historical_lifecycle,
)
from qtrade.research.qlib_core.runner import inventory
from qtrade.research.workflow import digest


def task(train, valid, test):
    return {"dataset": {"kwargs": {"segments": {"train": train, "valid": valid, "test": test}}}}


def test_generated_future_window_is_excluded_without_clipping_or_historical_fills():
    observed = [f"2024-01-{i:02d}" for i in range(1, 20)]
    first = task(observed[:2], observed[2:4], observed[4:6])
    future = task(observed[1:3], observed[3:5], [observed[6], "2024-01-31"])
    before = deepcopy([first, future])
    selected, excluded = checked_windows([first, future], observed, max_windows=2)
    assert len(selected) == 1
    assert excluded[0]["reason"] == "BOUND_OUTSIDE_MATERIALIZED_OBSERVED_DECISIONS"
    assert excluded[0]["segments"]["test"][1] == "2024-01-31"
    assert [first, future] == before


def test_overlapping_windows_and_declared_budget_do_not_enter_online_history():
    days = [f"2024-01-{i:02d}" for i in range(1, 20)]
    inputs = [
        task(days[:2], days[2:4], days[4:6]),
        task(days[:2], days[2:4], days[5:7]),
        task(days[1:3], days[3:5], days[7:9]),
    ]
    accepted, excluded = checked_windows(inputs, days, max_windows=1)
    assert len(accepted) == 1
    assert [row["reason"] for row in excluded] == [
        "OVERLAPPING_TEST_WINDOWS",
        "DECLARED_WINDOW_BUDGET",
    ]


def test_production_experiment_cannot_be_given_to_historical_executor():
    with pytest.raises(ValueError, match="ISOLATED_ONLINE_EXPERIMENT_NAME"):
        validate_experiment_name("ACTIVE")


def recorder(root, identity, tag, *, uri=None, experiment="7", status="FINISHED"):
    directory = root / experiment / identity
    directory.mkdir(parents=True)
    return SimpleNamespace(
        id=identity,
        uri=uri or str(root),
        get_local_dir=lambda: str(directory),
        client=SimpleNamespace(
            get_run=lambda rid: SimpleNamespace(
                info=SimpleNamespace(status=status, experiment_id=experiment)
            )
        ),
        list_tags=lambda: {"online_status": tag, "train_status": "end_task_train"},
    )


def test_transition_requires_real_offline_old_model_in_same_registry(tmp_path):
    tracking = tmp_path / "tracking"
    first = recorder(tracking, "first", "offline")
    second = recorder(tracking, "second", "online")
    result = audit_transition([first, second], [second], ["first", "second"], tracking)
    assert result["offline_recorder_ids"] == ["first"]
    assert result["online_recorder_ids"] == ["second"]
    assert result["exactly_one_current"] and result["all_previous_really_offline"]


def test_old_model_still_online_cannot_masquerade_as_transition(tmp_path):
    tracking = tmp_path / "tracking"
    first = recorder(tracking, "first", "online")
    second = recorder(tracking, "second", "online")
    with pytest.raises(ValueError, match="ONLINE_PREVIOUS_MODEL_NOT_OFFLINE"):
        audit_transition([first, second], [second], ["first", "second"], tracking)
    with pytest.raises(ValueError, match="ONLINE_CURRENT_EXACTLY_ONE"):
        audit_transition([first, second], [first, second], ["first", "second"], tracking)


@pytest.mark.parametrize("different", ["path", "uri", "experiment", "unfinished"])
def test_cross_store_and_unfinished_native_recorders_are_rejected(tmp_path, different):
    tracking = tmp_path / "tracking"
    kwargs = {}
    old_root = tracking
    if different == "path":
        old_root = tmp_path / "old-window-tracking"
    elif different == "uri":
        kwargs["uri"] = "/some/other/registry"
    elif different == "experiment":
        kwargs["experiment"] = "8"
    else:
        kwargs["status"] = "RUNNING"
    first = recorder(old_root, "first", "offline", **kwargs)
    second = recorder(tracking, "second", "online")
    with pytest.raises(
        ValueError, match="ONLINE_SINGLE_TRACKING_STORE|ONLINE_SINGLE_REGISTRY|NOT_FINISHED"
    ):
        audit_transition([first, second], [second], ["first", "second"], tracking)


def test_signals_must_accumulate_exact_values_once_without_overlap_or_replacement():
    first = pd.DataFrame(
        {"score": [1.0, 2.0]},
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2024-01-02"), "SH600000"), (pd.Timestamp("2024-01-03"), "SH600000")],
            names=["datetime", "instrument"],
        ),
    )
    second = pd.DataFrame(
        {"score": [3.0]},
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2024-01-04"), "SH600000")], names=["datetime", "instrument"]
        ),
    )
    combined = pd.concat([first, second])
    audit_cumulative_signals([first, second], combined)
    with pytest.raises(ValueError, match="UNIQUE_SIGNAL_GRID"):
        audit_cumulative_signals([first, first], pd.concat([first, first]))
    altered = combined.copy()
    altered.iloc[0, 0] = 99
    with pytest.raises(AssertionError):
        audit_cumulative_signals([first, second], altered)
    with pytest.raises(ValueError, match="UNIQUE_SIGNAL_GRID"):
        audit_cumulative_signals([first, second], second)


def test_all_transition_tags_are_sealed_only_in_final_lifecycle_snapshot(tmp_path):
    output = tmp_path / "lifecycle"
    tracking = output / "tracking/7/model/tags"
    tracking.mkdir(parents=True)
    (tracking / "online_status").write_text("online")
    states = [{"recorder_id": "model", "online_status": "online"}]
    write_once(
        output / "lifecycle-seal.json",
        {
            "tracking_files": inventory(output / "tracking"),
            "final_recorder_states": states,
            "seal_policy": "AFTER_ALL_NATIVE_ONLINE_OFFLINE_TRANSITIONS",
        },
    )
    body = {
        "schema_version": "qtrade.qlib-core-historical-lifecycle.v2",
        "state": "COMPLETE_HISTORICAL_SINGLE_REGISTRY_LIFECYCLE",
        "classification": "HISTORICAL_DEVELOPMENT_NOT_FORWARD_OR_UNSEEN",
        "live_trading_enabled": False,
        "paper_admission": False,
        "final_recorder_states": states,
        "transitions": [{"exactly_one_current": True, "all_previous_really_offline": True}] * 2,
        "files": inventory(output, {"lifecycle.json"}),
    }
    write_once(output / "lifecycle.json", {**body, "result_sha256": digest(body)})
    assert verify_historical_lifecycle(output)["state"].startswith("COMPLETE_HISTORICAL_SINGLE")
    (tracking / "online_status").write_text("offline")
    with pytest.raises(ValueError, match="LIFECYCLE_SEALED_BYTES"):
        verify_historical_lifecycle(output)
