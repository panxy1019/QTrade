"""Forward publication timing, failure recovery, concurrency and label guards."""

from __future__ import annotations

import copy
import hashlib
import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pytest

from qtrade.research import personal_forward_signals as forward
from qtrade.research.personal_source_observations import canonical, digest


def write(path: Path, value) -> str:
    path.write_bytes(canonical(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def setup(tmp_path, monkeypatch):
    now = datetime.fromisoformat("2026-11-14T08:00:00+00:00")
    monkeypatch.setattr(forward, "clock_now", lambda: now)
    days = [
        "2026-11-13",
        "2026-11-16",
        "2026-11-17",
        "2026-11-18",
        "2026-11-19",
        "2026-11-20",
        "2026-11-23",
    ]
    calendar_pin = write(tmp_path / "calendar.json", days)
    rows = [
        dict(instrument="sh.600000", state="ELIGIBLE", raw_close=10, reasons=[]),
        dict(instrument="sz.002731", state="INELIGIBLE", raw_close=None, reasons=["DELISTED"]),
    ]
    candidates_pin = write(tmp_path / "candidates.json", rows)
    source_pin = write(tmp_path / "accepted-source.json", {"accepted": True})
    request = dict(
        schema_version=forward.SCHEMA,
        model=dict(
            model_id="parent-frozen",
            root=str(tmp_path),
            files={"model-state.npz": "a" * 64, "processor-state.npz": "b" * 64},
        ),
        source=dict(
            data_pin="c" * 64,
            last_expected_close="2026-11-13",
            ready_at="2026-11-13T13:10:00+00:00",
            state="READY/FRESH",
            used_inputs={str(tmp_path / "accepted-source.json"): source_pin},
        ),
        calendar=dict(path=str(tmp_path / "calendar.json"), sha256=calendar_pin),
        candidates=dict(path=str(tmp_path / "candidates.json"), sha256=candidates_pin),
        features=dict(
            path=str(tmp_path / "features.parquet"), sha256="d" * 64, source_data_pin="c" * 64
        ),
        decision_session="2026-11-16",
        policy_id="C0",
    )
    monkeypatch.setattr(
        forward,
        "predict_frozen",
        lambda request, candidates: [{**r, "score": 0.5} for r in candidates],
    )
    return request, tmp_path / "output"


def test_repeat_restart_and_immutable_bytes(setup):
    request, root = setup
    first = forward.archive_forward(request, root)
    path = root / "signals" / (first["signal_run_id"] + ".json")
    raw = path.read_bytes()
    assert forward.archive_forward(copy.deepcopy(request), Path(str(root))) == first
    assert path.read_bytes() == raw
    assert len(list((root / "signals").glob("*.json"))) == 1
    assert first["generated_at"].startswith("2026-11-14")
    assert first["effective_session"] == "2026-11-16"
    assert first["model_fit_count"] == first["processor_fit_count"] == 0
    assert first["proposed_orders"]["status"] == "UNAVAILABLE"


def test_concurrent_publish_one_identity(setup):
    request, root = setup
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: forward.archive_forward(request, root), range(24)))
    assert all(result == results[0] for result in results)
    assert len(list((root / "signals").glob("*.json"))) == 1


@pytest.mark.parametrize(
    "state", ["READY/STALE", "INCOMPLETE", "UNVERIFIED", "UNKNOWN", "DISCONNECTED"]
)
def test_late_gap_disconnect_then_recovery(setup, state):
    request, root = setup
    request["source"]["state"] = state
    result = forward.archive_forward(request, root)
    assert result["state"] == "NOT_READY"
    assert not (root / "signals").exists()
    request["source"]["state"] = "READY/FRESH"
    assert forward.archive_forward(request, root)["state"] == "READY"
    assert len(list((root / "attempts").glob("*.json"))) == 1


@pytest.mark.parametrize(
    "mutation,reason",
    [
        (
            lambda r: r["source"].update(ready_at="2026-11-15T00:00:00+00:00"),
            "SOURCE_NOT_YET_AVAILABLE",
        ),
        (
            lambda r: r["source"].update(last_expected_close="2026-11-12"),
            "CALENDAR_SESSION_UNAVAILABLE",
        ),
        (lambda r: r.update(decision_session="2026-11-17"), "STALE_OR_GAPPED_SOURCE_SESSION"),
        (lambda r: r.update(decision_session="2026-11-13"), "DECISION_SESSION_ALREADY_OPEN"),
        (lambda r: r.update(features=None), "FROZEN_FEATURES_UNAVAILABLE"),
    ],
)
def test_future_clock_and_stale_source_guards(setup, mutation, reason):
    request, root = setup
    mutation(request)
    result = forward.archive_forward(request, root)
    assert result["state"] == "NOT_READY"
    assert reason in result["reasons"]


def test_retry_changed_payload_rejected(setup):
    request, root = setup
    forward.archive_forward(request, root)
    request["features"]["sha256"] = "e" * 64
    with pytest.raises(ValueError, match="RETRY_BINDING_CONFLICT"):
        forward.archive_forward(request, root)


def test_input_changed_or_unavailable_preserves_attempt(setup):
    request, root = setup
    Path(request["candidates"]["path"]).write_text("[]")
    result = forward.archive_forward(request, root)
    assert result["state"] == "NOT_READY"
    assert "INPUT_PIN" in result["reasons"][0]


def test_missing_model_records_clear_failure(setup, monkeypatch):
    request, root = setup
    monkeypatch.setattr(
        forward,
        "predict_frozen",
        lambda *args: (_ for _ in ()).throw(FileNotFoundError("model-state.npz")),
    )
    result = forward.archive_forward(request, root)
    assert result["state"] == "NOT_READY"
    assert "model-state.npz" in result["reasons"][0]


def test_price_and_unknown_eligibility(setup):
    request, root = setup
    path = Path(request["candidates"]["path"])
    rows = json.loads(path.read_bytes())
    rows[0]["raw_close"] = -1
    request["candidates"]["sha256"] = write(path, rows)
    assert "CANDIDATE_RAW_PRICE" in forward.archive_forward(request, root)["reasons"][0]
    rows[0].update(state="UNKNOWN", raw_close=None)
    request["candidates"]["sha256"] = write(path, rows)
    assert all(r["rank"] is None for r in forward.archive_forward(request, root)["predictions"])


def test_future_labels_cannot_enter_first_record(setup, monkeypatch):
    request, root = setup
    signal = forward.archive_forward(request, root)
    signal_path = root / "signals" / (signal["signal_run_id"] + ".json")
    original = signal_path.read_bytes()
    labels = dict(
        signal_run_id=signal["signal_run_id"],
        entry_session="2026-11-16",
        endpoint_session="2026-11-23",
        first_seen_at="2026-11-23T07:10:00+00:00",
        available_at="2026-11-23T07:11:00+00:00",
        rows=[
            dict(
                instrument="sh.600000",
                entry_hfq_open=10,
                endpoint_hfq_open=11,
                entry_eligible=True,
                endpoint_eligible=True,
            )
        ],
    )
    labels_path = root / "labels.json"
    pin = write(labels_path, labels)
    with pytest.raises(ValueError, match="LABEL_NOT_MATURE"):
        forward.append_evaluation(signal_path, labels_path, pin, root)
    monkeypatch.setattr(
        forward, "clock_now", lambda: datetime.fromisoformat("2026-11-23T08:00:00+00:00")
    )
    evaluated = forward.append_evaluation(signal_path, labels_path, pin, root)
    assert evaluated["rows"][0]["gross_h5_return"] == pytest.approx(0.1)
    assert forward.append_evaluation(signal_path, labels_path, pin, root) == evaluated
    assert signal_path.read_bytes() == original
    assert signal["label"]["values"] is None
    assert signal["content_hash"] == digest(
        {k: v for k, v in signal.items() if k != "content_hash"}
    )


def test_baostock_calendar_keeps_actual_trading_days():
    assert forward.calendar_sessions(
        dict(
            fields=["calendar_date", "is_trading_day"],
            rows=[["2026-11-13", "1"], ["2026-11-14", "0"], ["2026-11-16", "1"]],
        )
    ) == ["2026-11-13", "2026-11-16"]


def test_native_ridge_restore_and_training_state_with_fit_forbidden(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    from qlib.contrib.model.linear import LinearModel
    from qlib.data.dataset.processor import ZScoreNorm

    from qtrade.research import library_factors

    def forbidden(*args, **kwargs):
        raise AssertionError("FORWARD_MUST_NEVER_FIT")

    monkeypatch.setattr(ZScoreNorm, "fit", forbidden)
    monkeypatch.setattr(LinearModel, "fit", forbidden)
    np.savez(
        tmp_path / "model-state.npz",
        coefficients=np.arange(1, 10, dtype=float),
        intercept=np.array(0.1),
    )
    np.savez(
        tmp_path / "processor-state.npz",
        mean=np.ones(9),
        scale=np.full(9, 2.0),
        ignore=np.zeros(9, dtype=bool),
    )
    index = pd.MultiIndex.from_product(
        [[pd.Timestamp("2026-11-13")], ["sh.600000", "sz.000001"]], names=["datetime", "instrument"]
    )
    frame = pd.DataFrame(np.full((2, 9), 3.0), index=index, columns=library_factors.ALIASES)
    frame.iloc[1, 0] = np.nan
    frame = frame.astype({name: "float32" for name in library_factors.ALIASES[3:]})
    frame.to_parquet(tmp_path / "features.parquet")

    def pin(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    request = dict(
        model=dict(
            root=str(tmp_path),
            files={
                name: pin(tmp_path / name) for name in ("model-state.npz", "processor-state.npz")
            },
        ),
        features=dict(
            path=str(tmp_path / "features.parquet"),
            sha256=pin(tmp_path / "features.parquet"),
            source_data_pin="fixed",
        ),
        source=dict(last_expected_close="2026-11-13", data_pin="fixed"),
    )
    candidates = [
        dict(instrument=code, state="ELIGIBLE", raw_close=10) for code in ("sh.600000", "sz.000001")
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        actual = forward.predict_frozen(request, candidates)
    assert [row["score"] for row in actual] == pytest.approx([45.1, 44.1])


def test_native9_forward_preparation_uses_accepted_shards(tmp_path, monkeypatch):
    import csv

    import numpy as np
    import pandas as pd

    monkeypatch.setattr(
        forward, "clock_now", lambda: datetime.fromisoformat("2026-11-14T08:00:00+00:00")
    )
    source = tmp_path / "data"
    (source / "daily").mkdir(parents=True)
    days = pd.bdate_range(end="2026-11-13", periods=65).strftime("%Y-%m-%d").tolist()
    close = np.linspace(10, 12, 65) + np.sin(np.arange(65)) / 10
    daily = pd.DataFrame(
        dict(
            date=days,
            instrument="sh.600000",
            open=close,
            high=close + 1,
            low=close - 1,
            close=close,
            hfq_open=close * 2,
            hfq_high=(close + 1) * 2,
            hfq_low=(close - 1) * 2,
            hfq_close=close * 2,
            volume=np.linspace(10000, 20000, 65),
            amount=close * np.linspace(10000, 20000, 65),
            raw_valid=True,
            adjustment_valid=True,
            buy_eligible=True,
            sell_eligible=True,
            score_eligible=True,
            candidate=True,
        )
    )
    shard = source / "daily/sh.600000.parquet"
    daily.to_parquet(shard)
    contract_pin = write(
        source / "contract.json", dict(sessions=days, end=days[-1], dataset_id="synthetic")
    )
    manifest_pin = write(
        source / "manifest.json",
        dict(
            contract_sha256=contract_pin,
            dataset_id="synthetic",
            files={
                "daily/sh.600000.parquet": dict(
                    bytes=shard.stat().st_size,
                    sha256=hashlib.sha256(shard.read_bytes()).hexdigest(),
                )
            },
        ),
    )
    csv_path = tmp_path / "latest.csv"
    row = dict(
        instrument="sh.600000",
        session="2026-11-13",
        raw_source_present="True",
        raw_tradestatus_lexeme="1",
        raw_isST_lexeme="0",
        panel_buy_eligible="True",
        raw_open_lexeme="12",
        raw_high_lexeme="13",
        raw_low_lexeme="11",
        raw_close_lexeme="12",
        ipo_date="1999-11-10",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    witness_pin = write(
        tmp_path / "witness.json", dict(fixed_mainboard_members=1, excluded_candidate_rows=[])
    )
    boundary_pin = write(
        tmp_path / "boundary.json", ["2026-11-13", "2026-11-16", "2026-11-17", "2026-11-18"]
    )
    request = dict(
        data_root=str(source),
        session="2026-11-13",
        contract_sha256=contract_pin,
        manifest_sha256=manifest_pin,
        latest_csv=str(csv_path),
        latest_csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        lifecycle=str(tmp_path / "witness.json"),
        lifecycle_sha256=witness_pin,
        boundary_calendar=dict(path=str(tmp_path / "boundary.json"), sha256=boundary_pin),
        source_revision="c430ed9bf51cd23fb8f23ae73e8a1e4f6a4c1df4",
    )
    result = forward.prepare_forward_features(request, tmp_path / "prepared")
    features = pd.read_parquet(tmp_path / "prepared/features.parquet")
    assert features.shape == (1, 9)
    assert np.isfinite(features.to_numpy()).all()
    assert features.index.get_level_values("instrument").tolist() == ["SH600000"]
    assert result["future_label_rows_read"] == 0
    assert result["source_data_pin"] == contract_pin
    assert (
        json.loads((tmp_path / "prepared/candidates.json").read_bytes())[0]["state"] == "ELIGIBLE"
    )


def test_verified_closure_calendar_is_reused():
    document = dict(
        valid_from="2026-11-13", valid_through="2026-11-18", weekday_closures=["2026-11-17"]
    )
    assert forward.calendar_sessions(document) == ["2026-11-13", "2026-11-16", "2026-11-18"]
