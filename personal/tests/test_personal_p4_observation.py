from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from hashlib import sha256

import pytest

from qtrade.research.personal.contract import digest
from qtrade.research.personal_p3_paper import ACCOUNT_ID, CANDIDATE_ACCOUNT_ID
from qtrade.research.personal_p4_observation import account_read_only, publish_observation


def calendar():
    return [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(31)]


def make_account(root, account_id, count=2, start=1, *, navs=None, amended=False):
    root.mkdir(parents=True, exist_ok=True)
    days = calendar()[start : start + count]
    config = {
        "account_id": account_id,
        "calendar": calendar(),
        "live_trading_enabled": False,
        "broker_orders_enabled": False,
        "online_auto_retraining": False,
    }
    positions, risks, ledger, decisions = [], [], [], []
    opening_nav, opening_cash, high_water = 30000, 30000, 30000
    for i, day in enumerate(days):
        nav = navs[i] if navs else 30000 + i * 10
        cash, fee = nav - 5000, i + 2
        positions.append(
            {
                "session": day,
                "cash": cash,
                "market_value": 5000,
                "net_asset_value": nav,
                "holdings": {"SH600001": 100},
            }
        )
        high_water = max(high_water, nav)
        risks.append(
            {"session": day, "drawdown": 1 - nav / high_water, "stop_new": i > 0, "halted": False}
        )
        ledger.append(
            {"session": day, "opening_nav": opening_nav, "opening_cash": opening_cash, "fees": fee}
        )
        decisions.append({"session": day, "risk_accepts_new": i == 0, "target_entry_exposure": 0.5})
        opening_nav, opening_cash = nav, cash
    checkpoint = {
        "positions": positions,
        "risk": risks,
        "decisions": decisions,
        "accounting": {"daily": ledger, "total_fees": sum(row["fees"] for row in ledger)},
        "orders": [
            {
                "session": day,
                "order_id": day + ":BUY:SH600001",
                "instrument": "SH600001",
                "raw_shares": 100,
                "fee": 2,
            }
            for day in days
        ],
    }
    state = {
        "completed_sessions": days,
        "checkpoint": checkpoint if days else None,
        "checkpoint_id": digest(checkpoint) if days else None,
        "valuation_uncertain": False,
        "operational_block": None,
        "latest_valid_market_session": days[-1] if days else None,
    }
    signal_day = calendar()[max(start - 1, 0)]
    intent = {
        "account_id": account_id,
        "signal_session": signal_day,
        "execution_session": calendar()[start],
        "frozen_at": signal_day + "T20:00:00+08:00",
        "live_trading_enabled": False,
        "predictions": [
            {"instrument": f"SH60000{i}", "score": 7 - i, "state": "ELIGIBLE"} for i in range(1, 7)
        ],
        "ranked_eligible_instruments": [f"SH60000{i}" for i in range(1, 7)],
    }
    intent["intent_id"] = digest(intent)
    documents = [("config", "account", config), ("intent", calendar()[start], intent)]
    if amended:
        config = {**config, "amendment": "synthetic"}
        revised = {**intent, "supersedes_intent_id": intent["intent_id"]}
        revised.pop("intent_id")
        revised["intent_id"] = digest(revised)
        state.update(
            active_config_key="active",
            active_intent_revisions={calendar()[start]: revised["intent_id"]},
        )
        documents += [
            ("config", "active", config),
            ("amended-intent", revised["intent_id"], revised),
        ]
    with sqlite3.connect(root / "account.sqlite3") as connection:
        connection.execute("CREATE TABLE documents (kind TEXT,key TEXT,body TEXT,sha256 TEXT)")
        connection.execute("CREATE TABLE state (key TEXT,body TEXT)")
        for kind, key, value in documents:
            connection.execute(
                "INSERT INTO documents VALUES (?,?,?,?)",
                (kind, key, json.dumps(value), digest(value)),
            )
        connection.execute("INSERT INTO state VALUES ('account',?)", (json.dumps(state),))
    return state


def update_state(root, change):
    with sqlite3.connect(root / "account.sqlite3") as connection:
        value = json.loads(connection.execute("SELECT body FROM state").fetchone()[0])
        change(value)
        if value["checkpoint"] is not None:
            value["checkpoint_id"] = digest(value["checkpoint"])
        connection.execute("UPDATE state SET body=?", (json.dumps(value),))


def use_action_accounting(root):
    with closing(sqlite3.connect(root / "account.sqlite3")) as connection, connection:
        config = json.loads(connection.execute(
            "SELECT body FROM documents WHERE kind='config' AND key='account'"
        ).fetchone()[0])
        config["execution_contract"] = {"initial_cash_cny": "30000"}
        state = json.loads(connection.execute("SELECT body FROM state").fetchone()[0])
        checkpoint = state["checkpoint"]
        ledger = checkpoint["accounting"]["daily"]
        checkpoint["accounting"] = {
            "schema_version": "qtrade.personal-native-action-accounting.v2",
            "daily": [
                {
                    "session": position["session"], "cash": position["cash"],
                    "nav": position["net_asset_value"], "stock_value": position["market_value"],
                    "fees": row["fees"], "cash_credit_cny": "0.00", "bonus_share_credits": {},
                    "bonus_receivable_value_cny": position.get("bonus_receivable_value_cny", 0),
                    "dividend_receivable_cny": position.get("dividend_receivable_cny", 0),
                    "settlement_cash_credit_cny": "0.00", "settlement_receivable_cny": 0,
                }
                for position, row in zip(checkpoint["positions"], ledger, strict=True)
            ],
            "total_fees": sum(row["fees"] for row in ledger),
            "total_cash_dividend_credits": "0.00", "total_final_settlement_cash_credits": "0.00",
            "compound_reference_mark_groups_checked": 0, "source_reference_mark_groups_checked": 0,
            "cash_shares_nav_cost_turnover_reconciled": True, "engine_account_initializations": 1,
            "brokerage_cost_separate_from_dividend_tax_scenario": True,
            "personal_economic_admission": False,
        }
        state["checkpoint_id"] = digest(checkpoint)
        connection.execute(
            "UPDATE documents SET body=?,sha256=? WHERE kind='config' AND key='account'",
            (json.dumps(config), digest(config)),
        )
        connection.execute("UPDATE state SET body=?", (json.dumps(state),))


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_reader_uses_read_only_transaction_and_active_amendment(tmp_path, monkeypatch):
    make_account(tmp_path / "account", ACCOUNT_ID, amended=True)
    path = tmp_path / "account/account.sqlite3"
    before = path.read_bytes(), path.stat().st_mtime_ns
    connect = sqlite3.connect
    calls, statements = [], []

    def capture(database, *args, **kwargs):
        calls.append((database, kwargs))
        connection = connect(database, *args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(sqlite3, "connect", capture)
    snapshot = account_read_only(path.parent)
    assert calls[0][0].endswith("account.sqlite3?mode=ro") and calls[0][1]["uri"] is True
    assert statements[0] == "BEGIN"
    assert all(not sql.startswith(("INSERT", "UPDATE", "CREATE", "PRAGMA")) for sql in statements)
    assert snapshot["config"]["amendment"] == "synthetic"
    assert snapshot["intents"][0]["supersedes_intent_id"]
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


@pytest.mark.parametrize("kind", ["checkpoint", "config", "intent", "amended-intent"])
def test_tampered_digests_are_rejected(tmp_path, kind):
    make_account(tmp_path, ACCOUNT_ID, amended=kind != "intent")
    with sqlite3.connect(tmp_path / "account.sqlite3") as connection:
        if kind == "checkpoint":
            body = json.loads(connection.execute("SELECT body FROM state").fetchone()[0])
            body["checkpoint"]["positions"][0]["cash"] = 1
            connection.execute("UPDATE state SET body=?", (json.dumps(body),))
        else:
            connection.execute("UPDATE documents SET sha256='bad' WHERE kind=?", (kind,))
    with pytest.raises(ValueError, match="INTEGRITY"):
        account_read_only(tmp_path)


@pytest.mark.parametrize("action_accounting", [False, True])
def test_publication_preserves_both_accounts_and_uses_common_opening_nav(
    tmp_path, action_accounting
):
    control, candidate, output = tmp_path / "c", tmp_path / "p", tmp_path / "out"
    make_account(control, ACCOUNT_ID, navs=[28000, 28200])
    make_account(candidate, CANDIDATE_ACCOUNT_ID, start=2, count=1, navs=[29990])
    if action_accounting:
        use_action_accounting(candidate)
    before = {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for root in (control, candidate)
        for path in root.rglob("*")
        if path.is_file()
    }
    result = publish_observation(output, control, candidate)
    comparison = result["comparison"]
    assert comparison["state"] == "COMPLETED" and comparison["common_sessions"] == 1
    first, second = comparison["accounts"]
    assert first["opening_nav_cny"] == 28000 and first["net_profit_cny"] == 200
    assert first["net_return"] == pytest.approx(200 / 28000)
    assert first["common_max_drawdown"] == 0
    assert first["account_max_drawdown"] == pytest.approx(1 - 28000 / 30000)
    assert first["mean_stock_exposure"] == pytest.approx(5000 / 28200)
    assert first["transaction_fees_cny"] == 3
    assert first["opening_stock_market_value_cny"] == 5000
    assert second["opening_nav_cny"] == 30000 and second["net_profit_cny"] == -10
    assert second["opening_stock_market_value_cny"] == 0
    assert "5000.00元" in comparison["initial_holdings_note"]
    daily = rows(output / "control/daily.csv")
    assert [float(row["cumulative_transaction_fees_cny"]) for row in daily] == [2, 5]
    assert rows(output / "paper/trades.csv")[0]["account_id"] == CANDIDATE_ACCOUNT_ID
    assert float(rows(output / "paper/daily.csv")[0]["opening_cash_cny"]) == 30000
    assert json.loads((output / "comparison.json").read_text(encoding="utf-8")) == comparison
    assert all(
        sha256((output / name).read_bytes()).hexdigest() == pin
        for name, pin in result["export_sha256"].items()
    )
    assert all(row["state"] == "WAITING" for row in result["milestones"])
    assert result["accounts"][0]["transaction_fees_cny"] == 5
    assert result["accounts"][0]["mean_stock_exposure"] == pytest.approx(
        (5000 / 28000 + 5000 / 28200) / 2
    )
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in before} == before
    assert not list(control.glob("*-journal"))


def test_action_opening_uses_previous_confirmed_stock_value_separate_from_receivables(tmp_path):
    make_account(tmp_path / "c", ACCOUNT_ID, start=2, count=1)
    make_account(tmp_path / "p", CANDIDATE_ACCOUNT_ID, count=2)
    update_state(tmp_path / "p", lambda state: state["checkpoint"]["positions"][0].update(
        market_value=4000, dividend_receivable_cny=1000
    ))
    use_action_accounting(tmp_path / "p")
    result = publish_observation(tmp_path / "out", tmp_path / "c", tmp_path / "p")
    comparison = result["comparison"]
    assert comparison["state"] == "COMPLETED" and comparison["common_sessions"] == 1
    candidate = comparison["accounts"][1]
    assert candidate["opening_nav_cny"] == 30000
    assert candidate["opening_stock_market_value_cny"] == 4000
    second = rows(tmp_path / "out/paper/daily.csv")[1]
    assert float(second["opening_cash_cny"]) == 25000
    assert float(second["opening_stock_market_value_cny"]) == 4000


def test_action_accounting_missing_daily_remains_unknown(tmp_path):
    make_account(tmp_path / "c", ACCOUNT_ID)
    make_account(tmp_path / "p", CANDIDATE_ACCOUNT_ID)
    use_action_accounting(tmp_path / "p")
    update_state(tmp_path / "p", lambda state: state["checkpoint"]["accounting"].pop("daily"))
    result = publish_observation(tmp_path / "out", tmp_path / "c", tmp_path / "p")
    assert result["comparison"]["state"] == "WAITING_COMMON_SESSIONS"
    assert result["comparison"]["accounts"][1]["opening_nav_cny"] is None
    assert rows(tmp_path / "out/paper/daily.csv")[0]["opening_stock_market_value_cny"] == ""


def test_unstarted_candidate_has_headers_and_no_inferred_common_result(tmp_path):
    make_account(tmp_path / "c", ACCOUNT_ID)
    make_account(tmp_path / "p", CANDIDATE_ACCOUNT_ID, count=0)
    result = publish_observation(tmp_path / "out", tmp_path / "c", tmp_path / "p")
    assert result["comparison"]["state"] == "WAITING_COMMON_SESSIONS"
    assert result["comparison"]["accounts"] == []
    assert rows(tmp_path / "out/paper/daily.csv") == []
    assert rows(tmp_path / "out/paper/trades.csv") == []
    assert result["accounts"][1]["transaction_fees_cny"] == 0
    assert result["accounts"][1]["mean_stock_exposure"] is None


def test_full_account_drawdown_includes_later_settled_control_sessions(tmp_path):
    make_account(tmp_path / "c", ACCOUNT_ID, count=3, navs=[30000, 30000, 25000])
    make_account(tmp_path / "p", CANDIDATE_ACCOUNT_ID, count=1)
    result = publish_observation(tmp_path / "out", tmp_path / "c", tmp_path / "p")
    control = result["comparison"]["accounts"][0]
    assert result["comparison"]["end_session"] == calendar()[1]
    assert control["common_max_drawdown"] == 0
    assert control["account_max_drawdown"] == pytest.approx(1 - 25000 / 30000)


def test_unknown_valuation_keeps_last_confirmed_prefix_and_pending_reason(tmp_path):
    make_account(tmp_path / "c", ACCOUNT_ID)
    make_account(tmp_path / "p", CANDIDATE_ACCOUNT_ID)
    update_state(
        tmp_path / "p",
        lambda state: state.update(
            valuation_uncertain=True,
            operational_block={"reason": "HELD_MARK_UNKNOWN", "session": calendar()[3]},
        ),
    )
    result = publish_observation(tmp_path / "out", tmp_path / "c", tmp_path / "p")
    assert result["accounts"][1]["valuation_uncertain"] is True
    assert result["accounts"][1]["operational_block"]["reason"] == "HELD_MARK_UNKNOWN"
    assert result["comparison"]["end_session"] == calendar()[2]
    assert "LAST_CONFIRMED_PREFIX" in result["comparison"]["pending_reason"]


def test_missing_accounting_does_not_estimate_opening_nav(tmp_path):
    make_account(tmp_path / "c", ACCOUNT_ID)
    make_account(tmp_path / "p", CANDIDATE_ACCOUNT_ID)
    update_state(tmp_path / "p", lambda state: state["checkpoint"]["accounting"].pop("daily"))
    result = publish_observation(tmp_path / "out", tmp_path / "c", tmp_path / "p")
    assert result["comparison"]["state"] == "WAITING_COMMON_SESSIONS"
    assert result["comparison"]["accounts"][1]["net_return"] is None
    assert rows(tmp_path / "out/paper/daily.csv")[0]["opening_nav_cny"] == ""
    assert result["accounts"][1]["transaction_fees_cny"] is None
    assert result["accounts"][1]["mean_stock_exposure"] is not None


def test_h5_is_selected_before_label_availability_without_replacing_missing_heads(tmp_path):
    pd = pytest.importorskip("pandas")
    make_account(tmp_path / "c", ACCOUNT_ID)
    make_account(tmp_path / "p", CANDIDATE_ACCOUNT_ID)
    files = {}
    for number in range(2, 7):
        instrument = f"SH60000{number}"
        path = tmp_path / f"{instrument}.parquet"
        pd.DataFrame(
            {
                "date": calendar(),
                "instrument": instrument,
                "hfq_open": [10 + i for i in range(31)],
                "adjustment_valid": True,
            }
        ).to_parquet(path)
        files[instrument.lower().replace("sh", "sh.")] = path
    result = publish_observation(
        tmp_path / "out",
        tmp_path / "c",
        tmp_path / "p",
        history_files=files,
        history_sessions=calendar()[:7],
        as_of_session=calendar()[6],
    )
    assert result["as_of_session"] == calendar()[6]
    selected = rows(tmp_path / "out/paper/signals.csv")
    top3 = [row for row in selected if row["top_n"] == "3"]
    assert [row["instrument"] for row in top3] == ["SH600001", "SH600002", "SH600003"]
    assert top3[0]["maturity"] == "UNAVAILABLE" and top3[0]["gross_h5_return"] == ""
    assert float(top3[1]["gross_h5_return"]) == pytest.approx(16 / 11 - 1)
    assert top3[1]["history_sha256"]
    assert not any(row["instrument"] == "SH600006" for row in selected)


def test_unmature_h5_never_opens_endpoint_files(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    make_account(tmp_path / "c", ACCOUNT_ID)
    make_account(tmp_path / "p", CANDIDATE_ACCOUNT_ID)

    def forbidden(*args, **kwargs):
        raise AssertionError("Unmature endpoint must not be inspected")

    monkeypatch.setattr(pd, "read_parquet", forbidden)
    publish_observation(
        tmp_path / "out",
        tmp_path / "c",
        tmp_path / "p",
        history_files={"SH600001": tmp_path / "future.parquet"},
        as_of_session=calendar()[5],
    )
    assert all(row["maturity"] == "NOT_MATURE" for row in rows(tmp_path / "out/paper/signals.csv"))


def test_milestones_publish_once_at_real_prefixes_and_respect_asof(tmp_path):
    make_account(tmp_path / "c", ACCOUNT_ID, count=20)
    make_account(tmp_path / "p", CANDIDATE_ACCOUNT_ID, count=20)
    root = tmp_path / "out"
    result = publish_observation(root, tmp_path / "c", tmp_path / "p", as_of_session=calendar()[4])
    assert all(row["state"] == "WAITING" for row in result["milestones"])
    publish_observation(root, tmp_path / "c", tmp_path / "p", as_of_session=calendar()[5])
    first = (root / "observation/milestone-5.md").read_bytes()
    assert "已结算5个会话" in first.decode()
    assert not (root / "observation/milestone-10.md").exists()
    result = publish_observation(root, tmp_path / "c", tmp_path / "p", as_of_session=calendar()[20])
    assert all(row["state"] == "COMPLETED" for row in result["milestones"])
    assert (root / "observation/milestone-5.md").read_bytes() == first
    assert "已结算20个会话" in (root / "observation/milestone-20.md").read_text(encoding="utf-8")


def test_wrong_account_or_output_alias_cannot_publish(tmp_path):
    make_account(tmp_path / "c", ACCOUNT_ID)
    make_account(tmp_path / "p", ACCOUNT_ID)
    with pytest.raises(ValueError, match="ACCOUNT_ID"):
        publish_observation(tmp_path / "out", tmp_path / "c", tmp_path / "p")
    with pytest.raises(ValueError, match="CONTROL_READ_ONLY"):
        publish_observation(tmp_path / "c", tmp_path / "c", tmp_path / "p")
    assert not (tmp_path / "out").exists()


def test_projection_failure_preserves_the_previous_complete_export(tmp_path, monkeypatch):
    from qtrade.research import personal_p4_observation as observation

    make_account(tmp_path / "c", ACCOUNT_ID)
    make_account(tmp_path / "p", CANDIDATE_ACCOUNT_ID)
    output = tmp_path / "out"
    publish_observation(output, tmp_path / "c", tmp_path / "p")
    before = {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}
    original = observation._signals

    def fail_candidate(snapshot, *args, **kwargs):
        if snapshot["config"]["account_id"] == CANDIDATE_ACCOUNT_ID:
            raise ValueError("SYNTHETIC_LABEL_INPUT_FAILURE")
        return original(snapshot, *args, **kwargs)

    monkeypatch.setattr(observation, "_signals", fail_candidate)
    with pytest.raises(ValueError, match="SYNTHETIC_LABEL_INPUT_FAILURE"):
        publish_observation(output, tmp_path / "c", tmp_path / "p")
    assert {path: path.read_bytes() for path in output.rglob("*") if path.is_file()} == before
