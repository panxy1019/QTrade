"""Check delayed labels against the exact cohort of the published twenty-session report."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest
from test_personal_p3_paper import stamp
from test_personal_p4_observation import calendar, make_account, update_state, use_action_accounting
from test_personal_p4_stage_report import (
    add_intent,
    bind_benchmark,
    collect_benchmark,
    file_state,
    reference,
)
from test_personal_p4_stage_report import report_context as report_context

from qtrade.research import personal_p4_daily as daily
from qtrade.research import personal_p4_stage_h5_supplement as h5
from qtrade.research import personal_p4_stage_report as stage
from qtrade.research.personal.contract import digest
from qtrade.research.personal_p3_paper import ACCOUNT_ID, CANDIDATE_ACCOUNT_ID


def append_sessions(root, tmp_path, account, start, count):
    extended = make_account(tmp_path, account, count=count, start=start)
    if account == ACCOUNT_ID:
        use_action_accounting(tmp_path)
        extended = stage.account_read_only(tmp_path)["state"]

    def append(state):
        existing = state["completed_sessions"]
        assert existing == extended["completed_sessions"][: len(existing)]
        state["completed_sessions"] = extended["completed_sessions"]
        checkpoint = state["checkpoint"]
        for name in ("positions", "risk", "decisions", "orders"):
            checkpoint[name].extend(extended["checkpoint"][name][len(existing) :])
        checkpoint["accounting"]["daily"].extend(
            extended["checkpoint"]["accounting"]["daily"][len(existing) :]
        )

    update_state(root, append)


def publish_source(source, files, offset):
    days = calendar()
    path = source / "snapshots" / days[offset] / "later-accepted"
    history = {}
    for code, prior in files.items():
        quote = path / "history" / (code + ".parquet")
        quote.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.read_parquet(prior)
        frame.loc[frame["date"] == days[8], "hfq_open"] = 99.0
        frame.loc[frame["date"].isin([days[25], days[26], days[28]]), "hfq_open"] = 10 + int(
            code[-1]
        )
        if code == "SH600001":
            frame.loc[frame["date"].isin([days[25], days[28]]), "hfq_open"] = None
        frame.to_parquet(quote)
        history[code] = str(quote)
    daily._write(path / "manifest.json", {"sessions": days[: offset + 1]})
    daily._write(
        path / "bundle.json",
        {
            "root": str(path),
            "history_files": history,
            "manifest_pin": reference(path / "manifest.json")["sha256"],
            "observed_at": days[offset] + "T18:00:00+08:00",
        },
    )
    daily._write(source / "state.json", {"last_session": days[offset], "history_files": history})


@pytest.fixture
def base_report(report_context, tmp_path, monkeypatch):
    config, config_path, config_pin, files = report_context()
    root = Path(config["paper_root"])
    control = Path(config["control_paper_root"])
    source = Path(config["source_daily_root"])
    days = calendar()
    use_action_accounting(control)
    for module in (h5, stage, daily):
        monkeypatch.setattr(module, "clock_now", lambda: stamp("2024-01-31T21:00:00"))
    # The stage reaches day 20. Newer files already contain one potential label,
    # but the original stage still uses its fixed day-20 label clock.
    add_intent(control, days[2], days[3])
    for direction in (root, control):
        add_intent(direction, days[19], days[20])
        add_intent(direction, days[22], days[23])
    bind_benchmark(root, collect_benchmark(source, days[20], 10), days[20])
    absent = Path(files["SH600002"])
    history = pd.read_parquet(absent)
    history.loc[history["date"] == days[8], "hfq_open"] = None
    history.to_parquet(absent)
    output = tmp_path / "original-stage"
    base = stage.summarize_stage(config_path, config_pin, 20, output)
    result_path = output / "result.json"
    assert base["candidate_stage_end"] == days[22]
    assert base["state"] == "COMPLETED"
    return config, config_path, config_pin, files, base, result_path


def test_normal_cli_retains_scope_risk_and_completed_rows_with_delayed_h5(
    base_report, tmp_path, monkeypatch, capsys
):
    from scripts.supplement_personal_p4_stage_h5 import main

    config, config_path, config_pin, files, base, report = base_report
    root = Path(config["paper_root"])
    control = Path(config["control_paper_root"])
    source = Path(config["source_daily_root"])
    days = calendar()
    append_sessions(root, tmp_path / "future-candidate", CANDIDATE_ACCOUNT_ID, 3, 23)
    append_sessions(control, tmp_path / "future-control", ACCOUNT_ID, 1, 25)
    bind_benchmark(root, collect_benchmark(source, days[25], 11), days[25])
    publish_source(source, files, 25)
    before = file_state([root, control, source, report.parent])
    report_pin = reference(report)["sha256"]
    first = tmp_path / "partial"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "supplement_personal_p4_stage_h5.py",
            "--config",
            str(config_path),
            "--config-sha256",
            config_pin,
            "--stage-result",
            str(report),
            "--stage-sha256",
            report_pin,
            "--output",
            str(first),
        ],
    )
    main()
    assert json.loads(capsys.readouterr().out)["state"] == "WAITING"
    output = json.loads((first / "result.json").read_text(encoding="utf-8"))
    assert output["pending_endpoint_sessions"] == [days[26], days[28]]
    assert output["economic_prefix"]["comparison"] == base["comparison"]
    c0 = next(row for row in base["comparison"]["accounts"] if row["account_id"] == ACCOUNT_ID)
    assert c0["opening_nav_cny"] == 30010 and c0["opening_stock_market_value_cny"] == 5000
    assert output["head_benchmark"]["baseline"] == base["head_benchmark"]
    assert (
        output["head_benchmark"]["supplement"]["session_anchors"][days[25]]["state"] == "VERIFIED"
    )
    early = [row for row in base["head_daily"] if row["signal_session"] == days[2]]
    assert early == [row for row in output["head_daily"] if row["signal_session"] == days[2]]
    early_ic = [row for row in base["rank_ic_daily"] if row["signal_session"] == days[2]]
    assert early_ic == [row for row in output["rank_ic_daily"] if row["signal_session"] == days[2]]
    observed = [row for row in output["head_daily"] if row["signal_session"] == days[19]]
    assert observed and all(row["benchmark_gross_h5"] == pytest.approx(0.1) for row in observed)
    assert all(row["evaluation_asof"] == days[25] for row in observed)
    assert {row["maturity"] for row in observed} == {"MATURE", "UNAVAILABLE"}
    assert all(
        row["head_minus_benchmark_gross_h5"] is None
        for row in observed
        if row["maturity"] == "UNAVAILABLE"
    )
    assert not any(row["signal_session"] > days[22] for row in output["rank_ic_daily"])
    assert file_state([root, control, source, report.parent]) == before

    append_sessions(root, tmp_path / "latest-candidate", CANDIDATE_ACCOUNT_ID, 3, 26)
    append_sessions(control, tmp_path / "latest-control", ACCOUNT_ID, 1, 28)
    publish_source(source, files, 28)
    latest = h5.supplement_stage(config_path, config_pin, report, report_pin, tmp_path / "latest")
    assert latest["state"] == "COMPLETED" and latest["pending_endpoint_sessions"] == []
    assert latest["last_expected_endpoint"] == latest["label_evaluation_asof"] == days[28]
    assert len(latest["head_daily"]) == len(base["head_daily"])
    assert len(latest["rank_ic_daily"]) == len(base["rank_ic_daily"])
    last = [row for row in latest["rank_ic_daily"] if row["signal_session"] == days[22]]
    assert last and all(row["risk_group"] == "DECISION_UNOBSERVED" for row in last)
    assert all(row["rank_ic"] == pytest.approx(-1) for row in last)
    last_head = [row for row in latest["head_daily"] if row["signal_session"] == days[22]]
    assert any(row["maturity"] == "UNAVAILABLE" for row in last_head)
    assert all(row["benchmark_gross_h5"] is None for row in last_head)
    assert (
        h5.supplement_stage(config_path, config_pin, report, report_pin, tmp_path / "same")
        == latest
    )


def test_immature_endpoint_does_not_open_history_or_etf_inputs(base_report, tmp_path, monkeypatch):
    config, config_path, config_pin, files, base, report = base_report
    source = Path(config["source_daily_root"])
    publish_source(source, files, 22)

    def no_prices(*args, **kwargs):
        raise AssertionError("all originally pending endpoints are still in the future")

    monkeypatch.setattr(pd, "read_parquet", no_prices)
    monkeypatch.setattr(stage, "_benchmark_open", no_prices)
    result = h5.supplement_stage(
        config_path, config_pin, report, reference(report)["sha256"], tmp_path / "waiting"
    )
    assert result["state"] == "WAITING" and result["history_inputs"] == {}
    assert result["newly_evaluated_rows"] == {"head_stock": 0, "head_etf": 0, "rank_ic": 0}
    assert result["head_daily"] == base["head_daily"]
    assert result["rank_ic_daily"] == base["rank_ic_daily"]


@pytest.mark.parametrize(
    "alter", ["hash", "cohort_count", "risk_missing", "intent_replaced", "position_drift"]
)
def test_supplement_rejects_changed_parent_membership_or_prefix(base_report, tmp_path, alter):
    config, config_path, config_pin, _, base, report = base_report
    root = Path(config["paper_root"])
    if alter in {"cohort_count", "risk_missing"}:
        row = base["rank_ic_daily"][0]
        if alter == "cohort_count":
            row["cohort_count"] += 1
        else:
            row.pop("risk_accepts_new_at_decision")
        base.pop("report_id")
        daily._write(report, {**base, "report_id": digest(base)})
    elif alter == "intent_replaced":
        with closing(sqlite3.connect(root / "account.sqlite3")) as db, db:
            day = calendar()[23]
            value = json.loads(
                db.execute(
                    "SELECT body FROM documents WHERE kind='intent' AND key=?", (day,)
                ).fetchone()[0]
            )
            value["predictions"][0]["score"] += 1
            value.pop("intent_id")
            value["intent_id"] = digest(value)
            db.execute(
                "UPDATE documents SET body=?,sha256=? WHERE kind='intent' AND key=?",
                (json.dumps(value), digest(value), day),
            )
    elif alter == "position_drift":
        update_state(root, lambda state: state["checkpoint"]["positions"][0].update(cash=42))
    output = tmp_path / "rejected"
    reason = {
        "hash": "INPUT_PIN",
        "cohort_count": "PUBLISHED_COHORT_COUNT",
        "risk_missing": "PUBLISHED_RISK_MISSING",
        "intent_replaced": "PUBLISHED_INTENT_UNAVAILABLE",
        "position_drift": "PUBLISHED_PREFIX_DRIFT",
    }
    with pytest.raises(ValueError, match=reason[alter]):
        h5.supplement_stage(
            config_path,
            config_pin,
            report,
            "0" * 64 if alter == "hash" else reference(report)["sha256"],
            output,
        )
    assert not output.exists()
