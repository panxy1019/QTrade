"""Frozen forward Rank IC cohorts, endpoint clocks and read-only CLI regressions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from test_personal_p3_paper import signal, stamp
from test_personal_p4_daily import context as context
from test_personal_p4_paper import POLICY, candidate_signal, contract_for

from qtrade.research import personal_p3_paper as paper
from qtrade.research import personal_p4_daily as daily
from qtrade.research import personal_p4_signal_diagnostics as diagnostics
from qtrade.research.personal.contract import digest
from qtrade.research.personal_p3_strategy import P3Policy


def snapshot(scores=(1.0, 1.0, 3.0), eligible=("SH600000", "SH600002")):
    calendar = pd.bdate_range("2026-11-02", periods=12).strftime("%Y-%m-%d").tolist()
    value = {
        "signal_session": calendar[0], "execution_session": calendar[1],
        "predictions": [{"instrument": f"SH60000{index}", "score": score, "state": "ELIGIBLE"}
                        for index, score in enumerate(scores)],
        "ranked_eligible_instruments": list(eligible),
    }
    value["intent_id"] = digest(value)
    return {
        "config": {"account_id": paper.CANDIDATE_ACCOUNT_ID, "calendar": calendar},
        "intents": [value],
        "state": {"checkpoint": {"decisions": [
            {"session": calendar[1], "risk_accepts_new": False},
        ]}},
    }


def histories(tmp_path, value, returns=(0.3, 0.1, 0.1)):
    files = {}
    days = value["config"]["calendar"][:7]
    for index, gross in enumerate(returns):
        code = f"SH60000{index}"
        rows = pd.DataFrame({"date": days, "instrument": code, "hfq_open": 10.0,
                             "raw_valid": True, "adjustment_valid": True})
        rows.loc[rows.index[-1], "hfq_open"] = None if gross is None else 10 * (1 + gross)
        path = tmp_path / (code + ".parquet")
        rows.to_parquet(path, index=False)
        files[code] = str(path)
    return files


def test_ties_average_rank_and_original_eligible_membership(tmp_path):
    value = snapshot()
    files = histories(tmp_path, value)
    rows = diagnostics.diagnose_snapshot(value, files, value["config"]["calendar"][6])
    all_scored, eligible = rows
    assert all_scored["cohort"] == "ALL_SCORED" and all_scored["cohort_count"] == 3
    assert all_scored["rank_ic"] == pytest.approx(-0.5)
    assert eligible["cohort"] == "FROZEN_ELIGIBLE" and eligible["cohort_count"] == 2
    assert eligible["rank_ic"] == pytest.approx(-1.0)
    assert set(eligible["history_sha256"]) == {"SH600000", "SH600002"}
    assert all(row["intent_id"] == value["intents"][0]["intent_id"] for row in rows)
    assert all(row["risk_group"] == "BLOCKS_NEW_RISK" for row in rows)
    assert all(row["valid_pairs"] >= 2 and row["rank_ic_reason"] is None for row in rows)


@pytest.mark.parametrize("scores,labels,reason,valid", [
    ((1, 1, 1), (0.1, 0.2, 0.3), "CONSTANT_SCORES", 3),
    ((1, 2, 3), (0.1, 0.1, 0.1), "CONSTANT_LABELS", 3),
    ((1, 2, 3), (0.1, None, None), "INSUFFICIENT_VALID_PAIRS", 1),
])
def test_undefined_ic_keeps_counts_and_reason(tmp_path, scores, labels, reason, valid):
    value = snapshot(scores, eligible=("SH600000", "SH600001", "SH600002"))
    files = histories(tmp_path, value, labels)
    rows = diagnostics.diagnose_snapshot(value, files, value["config"]["calendar"][6])
    assert all(row["rank_ic"] is None and row["rank_ic_reason"] == reason for row in rows)
    assert all(row["valid_pairs"] == valid for row in rows)
    assert all(row["missing_label_count"] == 3 - valid for row in rows)


def test_missing_history_and_price_stay_in_original_cohort_counts(tmp_path):
    value = snapshot((1, 2, 3, 4), eligible=("SH600000", "SH600001", "SH600002", "SH600003"))
    files = histories(tmp_path, value, (0.1, 0.2, None))
    rows = diagnostics.diagnose_snapshot(value, files, value["config"]["calendar"][6])
    for row in rows:
        assert row["cohort_count"] == 4 and row["valid_pairs"] == 2
        assert row["missing_label_count"] == 2 and row["rank_ic"] == pytest.approx(1.0)
        assert row["missing_label_reasons"] == {"HISTORY_OR_ENDPOINT_UNAVAILABLE": 2}
        assert len(row["history_sha256"]) == 3


@pytest.mark.parametrize("calendar_endpoint_known", [True, False])
def test_unmatured_or_unknown_endpoint_never_reads_history(
    tmp_path, monkeypatch, calendar_endpoint_known,
):
    value = snapshot()
    as_of = value["config"]["calendar"][5]
    if not calendar_endpoint_known:
        value["config"]["calendar"] = value["config"]["calendar"][:6]

    def forbidden(*args, **kwargs):
        raise AssertionError("future endpoint must not read a history file or price")

    monkeypatch.setattr(diagnostics, "_mature_label", forbidden)
    monkeypatch.setattr(pd, "read_parquet", forbidden)
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    files = {row["instrument"]: str(tmp_path / "future.parquet")
             for row in value["intents"][0]["predictions"]}
    rows = diagnostics.diagnose_snapshot(value, files, as_of)
    reason = "ENDPOINT_NOT_OBSERVED" if calendar_endpoint_known else "CALENDAR_ENDPOINT_UNKNOWN"
    assert all(row["rank_ic"] is None and row["rank_ic_reason"] == reason for row in rows)
    assert all(row["history_sha256"] == {} and row["valid_pairs"] == 0 for row in rows)
    assert all(row["missing_label_count"] == row["cohort_count"] for row in rows)


@pytest.fixture
def cli_context(context, tmp_path, monkeypatch):
    config, _ = context
    calendar = [*config["sessions"],
                *pd.bdate_range("2026-11-19", "2026-11-30").strftime("%Y-%m-%d")]
    config["sessions"] = calendar
    daily._write(Path(config["calendar"]["path"]), calendar)
    config["calendar"]["sha256"] = daily._pin(Path(config["calendar"]["path"]))["sha256"]
    control = Path(config["control_paper_root"])
    paper.initialize(control, calendar=calendar, signal=signal(),
                     execution_contract=contract_for(P3Policy("S0")),
                     now=stamp("2026-11-15T20:00:00"))
    paper.freeze_intent(control, signal(), now=stamp("2026-11-15T21:00:00"))
    paper.freeze_intent(control, signal("2026-11-17", "2026-11-16", "2026-11-16T20:00:00"),
                        now=stamp("2026-11-16T21:00:00"))
    candidate = Path(config["paper_root"])
    value = candidate_signal(source="2026-11-16", session="2026-11-17",
                             generated="2026-11-16T20:00:00")
    paper.initialize(candidate, calendar=calendar, signal=value, execution_contract=contract_for(),
                     account_id=paper.CANDIDATE_ACCOUNT_ID, policy=POLICY,
                     now=stamp("2026-11-16T20:00:00"))
    paper.freeze_intent(candidate, value, now=stamp("2026-11-16T21:00:00"))
    config_path = tmp_path / "daily-config.json"
    daily._write(config_path, config)
    monkeypatch.setattr(diagnostics, "clock_now", lambda: stamp("2026-11-16T21:00:00"))
    return config, config_path, daily._pin(config_path)["sha256"]


def test_cli_uses_actual_bundle_and_preserves_databases_and_source_bytes(
    cli_context, tmp_path, monkeypatch, capsys,
):
    from scripts.analyze_personal_p4_forward_signals import main

    config, config_path, pin = cli_context
    roots = [Path(config[key]) for key in ("source_daily_root", "control_paper_root", "paper_root")]
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns)
              for root in roots for path in root.rglob("*") if path.is_file()}

    def no_future_history(*args, **kwargs):
        raise AssertionError("all actual frozen signal endpoints are still in the future")

    monkeypatch.setattr(diagnostics, "_mature_label", no_future_history)
    output = tmp_path / "diagnostics-1"
    monkeypatch.setattr(sys, "argv", [
        "analyze_personal_p4_forward_signals.py", "--config", str(config_path),
        "--config-sha256", pin, "--output", str(output),
    ])
    main()
    stdout = json.loads(capsys.readouterr().out)
    result = json.loads((output / "result.json").read_text())
    assert stdout["rows"] == 6 and stdout["history_files_read"] == 0
    assert result["evaluation_asof"] == "2026-11-16" and result["history_inputs"] == {}
    assert result["model_fit_count"] == result["processor_fit_count"] == 0
    assert all(row["rank_ic_reason"] == "ENDPOINT_NOT_OBSERVED" for row in result["rows"])
    second = tmp_path / "diagnostics-2"
    repeated = diagnostics.analyze_forward(config_path, pin, second)
    assert repeated == result
    assert (output / "rank-ic-daily.csv").read_bytes() == (
        second / "rank-ic-daily.csv").read_bytes()
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns)
            for root in roots for path in root.rglob("*") if path.is_file()} == before


def test_mature_report_exports_full_cohort_pins_and_unknown_decision_group(
    cli_context, tmp_path, monkeypatch,
):
    config, config_path, pin = cli_context
    source = Path(config["source_daily_root"])
    root = source / "snapshots/2026-11-24/mature-fixture"
    (root / "history").mkdir(parents=True)
    days = pd.bdate_range("2026-11-13", "2026-11-24").strftime("%Y-%m-%d").tolist()
    files = {}
    for index in range(7):
        vendor = f"sh.60000{index}"
        frame = pd.DataFrame({"date": days, "instrument": vendor, "hfq_open": 10.0,
                              "raw_valid": True, "adjustment_valid": True})
        frame.loc[frame["date"].isin(["2026-11-23", "2026-11-24"]), "hfq_open"] = (
            10 * (1 + (7 - index) / 100)
        )
        path = root / "history" / (vendor + ".parquet")
        frame.to_parquet(path, index=False)
        files[vendor] = str(path)
    daily._write(root / "manifest.json", {"sessions": days})
    daily._write(root / "bundle.json", {
        "root": str(root), "observed_at": "2026-11-24T18:00:00+08:00",
        "history_files": files, "manifest_pin": daily._pin(root / "manifest.json")["sha256"],
    })
    daily._write(source / "state.json", {"last_session": "2026-11-24", "history_files": files})
    for module in (diagnostics, daily):
        monkeypatch.setattr(module, "clock_now", lambda: stamp("2026-11-24T21:00:00"))
    result = diagnostics.analyze_forward(config_path, pin, tmp_path / "mature-report")
    candidate = [row for row in result["rows"] if row["account_id"] == paper.CANDIDATE_ACCOUNT_ID]
    assert len(candidate) == 2 and len(result["history_inputs"]) == 7
    assert all(row["rank_ic"] == pytest.approx(1.0) and row["valid_pairs"] == 7
               and row["missing_label_count"] == 0 for row in candidate)
    assert all(row["risk_group"] == "DECISION_UNOBSERVED" for row in result["rows"])
    for row in candidate:
        assert row["history_sha256"] == {
            code: reference["sha256"] for code, reference in result["history_inputs"].items()
        }
    summary = [row for row in result["summary"] if row["account_id"] == paper.CANDIDATE_ACCOUNT_ID]
    assert all(row["defined_ic_days"] == 1 and row["mean_daily_rank_ic"] == pytest.approx(1.0)
               for row in summary)


@pytest.mark.parametrize("future", ["state", "manifest"])
def test_future_source_state_or_manifest_is_rejected_before_account_read(
    cli_context, tmp_path, monkeypatch, future,
):
    config, config_path, pin = cli_context
    source = Path(config["source_daily_root"])
    if future == "state":
        state = daily._read(source / "state.json")
        state["last_session"] = "2026-11-17"
        daily._write(source / "state.json", state)
    else:
        bundle_path = next((source / "snapshots/2026-11-16").glob("*/bundle.json"))
        bundle = daily._read(bundle_path)
        manifest_path = Path(bundle["root"]) / "manifest.json"
        manifest = daily._read(manifest_path)
        manifest["sessions"].append("2026-11-17")
        daily._write(manifest_path, manifest)
        bundle["manifest_pin"] = daily._pin(manifest_path)["sha256"]
        daily._write(bundle_path, bundle)

    def forbidden(*args, **kwargs):
        raise AssertionError("future shared data must be rejected before opening an account")

    monkeypatch.setattr(diagnostics, "account_read_only", forbidden)
    output = tmp_path / "future-output"
    with pytest.raises(ValueError, match="FUTURE_SOURCE|SHARED_CLOSED_SESSION"):
        diagnostics.analyze_forward(config_path, pin, output)
    assert not output.exists()
