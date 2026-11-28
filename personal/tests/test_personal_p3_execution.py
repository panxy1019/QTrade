"""Slippage and recoverable continuous-prefix tests on the native account."""

import json

import pytest
from test_personal_native_execution import market as market
from test_personal_native_execution import native as native
from test_personal_p2_execution import p2_case as p2_case
from test_personal_p3_strategy import execute, load

from qtrade.research.personal_p3_execution import checkpoint, verify_replay_prefix
from qtrade.research.personal_p3_strategy import P3Policy


def test_adverse_slippage_changes_native_cash_and_leaves_reference_quotes(market):
    case = market()
    original = case.quotes.copy(deep=True)
    execute(case)
    orders = load(case, "p3", "execution-orders.json")["orders"]
    buys = [row for row in orders if row["direction"] == 1 and row["raw_shares"]]
    sells = [row for row in orders if row["direction"] == 0 and row["raw_shares"]]
    assert buys and sells
    for row in buys:
        assert row["price"] == pytest.approx(20.01)
        assert row["raw_reference_open"] == 10
        assert row["trade_value"] == pytest.approx(row["raw_shares"] * 10.005)
        assert row["slippage_cost_cny"] == pytest.approx(row["raw_shares"] * 0.005)
    for row in sells:
        assert row["price"] == pytest.approx(19.99)
        assert row["trade_value"] == pytest.approx(row["raw_shares"] * 9.995)
    assert case.quotes.equals(original)
    assert load(case, "p3", "summary.json")["cash_shares_nav_cost_turnover_reconciled"]


@pytest.mark.parametrize("extra", [5, 10])
def test_finalist_cost_stress_is_a_separate_native_account(market, extra):
    case = market()
    execute(case, name="base")
    execute(case, name="stress", policy=P3Policy(extra_slippage_bps_per_side=extra))
    base = load(case, "base", "execution-orders.json")["orders"][0]
    stress = load(case, "stress", "execution-orders.json")["orders"][0]
    assert stress["price"] > base["price"]
    assert stress["slippage_bps_per_side"] == 5 + extra
    assert stress["cash_after"] < base["cash_after"]


def test_replaying_a_prefix_preserves_cash_fifo_risk_and_prior_orders(market):
    case = market()
    execute(case, name="prior", end=12)
    execute(case, name="later", end=23)
    checked = verify_replay_prefix(case.root / "prior", case.root / "later")
    assert checked["verified"]
    state = checkpoint(case.root / "later")
    assert state["last_processed_session"] == case.sessions[23]
    assert state["position"]["cash"] >= 0
    assert state["risk"]["high_water"] >= "30000"
    path = case.root / "later" / "execution-orders.json"
    document = json.loads(path.read_text())
    document["orders"][0]["cash_after"] += 1
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="REPLAY_PREFIX_CHANGED_ORDERS"):
        verify_replay_prefix(case.root / "prior", case.root / "later")


def test_accepted_source_context_runs_continuous_path_and_native_recorder(
    p2_case, tmp_path, monkeypatch
):
    from dataclasses import asdict

    from test_personal_holdings import policy as holding_policy
    from test_personal_observed_sources import historical_actions, write_json

    from qtrade.research.data_versions import file_hash
    from qtrade.research.personal.corporate_actions import ActionEvidence
    from qtrade.research.personal.holdings import HoldingPolicy
    from qtrade.research.personal.regulatory_risk import RegulatoryEvidence
    from qtrade.research.personal_p3_execution import load_native_request, run_portfolios

    arguments, _, _, manifest, _ = p2_case
    task = json.loads((arguments["parent_root"] / "task.json").read_text())
    sessions = manifest["calendar"]
    first = manifest["proposal"]["segments"]["valid"][0]
    last = manifest["proposal"]["segments"]["test"][1]
    action_path, action_document = historical_actions(tmp_path, date="2023-09-29")
    action_document["events"][0].update(
        record_session=sessions[1], ex_session=sessions[2], credit_session=sessions[3]
    )
    write_json(action_path, action_document)
    request = dict(
        preparation_root=str(arguments["preparation_root"]),
        preparation_sha256=file_hash(arguments["preparation_root"] / "market-preparation.json"),
        readiness_path=str(arguments["readiness_path"]),
        readiness_sha256=arguments["readiness_sha256"],
        prediction_path=str(arguments["parent_root"] / "predictions.parquet"),
        prediction_sha256=file_hash(arguments["parent_root"] / "predictions.parquet"),
        execution_sessions=[day for day in sessions if first <= day <= last],
        holding_policy=asdict(holding_policy()),
        corporate_actions=dict(root=str(action_path.parent), sha256=file_hash(action_path)),
        regulatory_risk=task["regulatory_risk"],
        model_id="SYNTHETIC_C0_SIGNAL",
        policy_ids=["S0", "S1"],
        unknown_bucket_cap="0.50",
    )
    from qtrade.research import personal_p3_execution

    original_reuse = personal_p3_execution.reuse_source_context

    def checked_reuse(*args, **kwargs):
        assert kwargs["allow_truncated_action_reader"] is True
        return original_reuse(*args, **kwargs)

    monkeypatch.setattr(personal_p3_execution, "reuse_source_context", checked_reuse)
    loaded = load_native_request(request)
    from qtrade.research.personal_p3_execution import P3SourceControlAudit, adapt_source_controls

    source = loaded["source_controls"]
    original_bind = source.bind
    adapt_source_controls(source)
    assert source.bind is original_bind
    first_audit = source.bind(
        loaded["calendar"],
        loaded["instruments"],
        loaded["quotes"],
        loaded["eligibility"],
        loaded["execution_sessions"],
    )
    second_audit = source.bind(
        loaded["calendar"],
        loaded["instruments"],
        loaded["quotes"],
        loaded["eligibility"],
        loaded["execution_sessions"],
    )
    assert type(first_audit) is type(second_audit) is P3SourceControlAudit
    assert first_audit is not second_audit
    assert first_audit.source is source and not first_audit.sessions
    assert source.identity == manifest["source_controls_id"]
    assert type(loaded["action_evidence"]) is ActionEvidence
    assert type(loaded["holding_policy"]) is HoldingPolicy
    assert type(loaded["regulatory_evidence"]) is RegulatoryEvidence
    assert (
        loaded["action_evidence"].account_scope["execution_sessions"]
        == request["execution_sessions"]
    )
    assert loaded["action_evidence"].account_scope["excluded_prior_event_ids"] == ["dividend-1"]
    consumed = loaded["_source_reuse_receipt"]["used_preparation_files"]
    assert loaded["_source_reuse_receipt"]["cache_max_symbols"] == 128
    assert loaded["_source_reuse_receipt"]["source_compatibility"] is None
    assert loaded["_source_reuse_receipt"]["runtime_preflight_id"] == loaded["_source_reuse_receipt"]["prepared_source_identity"]["preflight_id"]
    explicit_cache = len(manifest["mainboard_instruments"])
    explicit = load_native_request({**request, "source_cache_max_symbols": explicit_cache})
    assert explicit["_source_reuse_receipt"]["cache_max_symbols"] == explicit_cache
    for invalid in (0, True, "7", explicit_cache + 1):
        with pytest.raises(ValueError, match="P3_SOURCE_CACHE_MAX_SYMBOLS"):
            load_native_request({**request, "source_cache_max_symbols": invalid})
    assert "raw-provider/calendars/day.txt" in consumed
    assert all(f"raw-quotes/{code}.parquet" in consumed for code in loaded["instruments"])
    result = run_portfolios(request, arguments["output"].with_name("p3-output"))
    assert result["state"] == "COMPLETED"
    assert result["continuous_account"]
    for path in result["policies"].values():
        assert path["recorder"]["native_recorder_roundtrip_verified"]
        assert path["summary"]["completed_closes"] == len(request["execution_sessions"])
        assert path["component"]["engine_account_initializations"] == 1
        assert path["component"]["cash_action_native_position_and_account_integrated"] is True
        assert path["component"]["held_source_checks_reconciled"] is True
    assert result["unknown_theme_policy"] == "UNKNOWN_BUCKET_CAP_EQUALS_GROSS_50PCT"
    import pandas as pd

    def unexpected_quote_read(*args, **kwargs):
        raise AssertionError("QUOTE_READ_BEFORE_CONTRACT_VALIDATION")

    for field, replacement, reason in (
        (
            "corporate_actions",
            {**request["corporate_actions"], "sha256": "0" * 64},
            "ACTION_DOCUMENT_PIN",
        ),
        (
            "regulatory_risk",
            {**request["regulatory_risk"], "sha256": "0" * 64},
            "REGULATORY_EVIDENCE_PIN",
        ),
        (
            "holding_policy",
            {**request["holding_policy"], "maximum_stale_sessions": 0},
            "HOLDING_STALE_SESSION_LIMIT",
        ),
    ):
        with monkeypatch.context() as context:
            context.setattr(pd, "read_parquet", unexpected_quote_read)
            with pytest.raises(ValueError, match=reason):
                load_native_request({**request, field: replacement})
    for name in ("raw-provider/calendars/day.txt", "raw-quotes/SH600000.parquet"):
        path = arguments["preparation_root"] / name
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"SYNTHETIC_PIN_TAMPER")
            with pytest.raises(ValueError, match="P3_USED_PREPARATION_PIN"):
                load_native_request(request)
        finally:
            path.write_bytes(original)


def test_missed_open_sessions_only_mark_without_backfilled_orders(market):
    case = market()
    execute(case, mark_only=frozenset({case.sessions[1]}))
    orders = load(case, "p3", "execution-orders.json")["orders"]
    assert all(row["session"] != case.sessions[1] for row in orders)
    first = load(case, "p3", "positions.json")["positions"][0]
    assert first["cash"] == 30000 and first["holdings"] == {}
    assert len(load(case, "p3", "risk.json")["observations"]) == 23
    decisions = load(case, "p3", "decisions.json")["decisions"]
    assert decisions[0]["mark_only"]


def test_cross_year_path_retains_cash_fifo_age_and_risk_high_water(market):
    import pandas as pd

    case = market()
    old_sessions = case.sessions
    new_days = pd.bdate_range("2023-12-12", periods=25)
    new_sessions = [str(day.date()) for day in new_days]
    dates = dict(zip(case.days, new_days, strict=True))
    sessions = dict(zip(old_sessions, new_sessions, strict=True))
    for name in ("day.txt", "day_future.txt"):
        (case.provider / "calendars" / name).write_text("\n".join(new_sessions) + "\n")
    for name in ("all.txt", "workflow_supported.txt"):
        (case.provider / "instruments" / name).write_text(
            "".join(f"{code}\t{new_sessions[0]}\t{new_sessions[-1]}\n" for code in case.codes)
        )
    case.quotes.index = pd.MultiIndex.from_tuples(
        [(code, dates[day]) for code, day in case.quotes.index], names=["instrument", "datetime"]
    )
    case.scores.index = pd.MultiIndex.from_tuples(
        [(dates[day], code) for day, code in case.scores.index], names=["datetime", "instrument"]
    )
    case.eligibility = {
        (sessions[day], code): {**row, "asof_session": sessions[day]}
        for (day, code), row in case.eligibility.items()
    }
    case.days, case.sessions = new_days, new_sessions
    result = execute(case)
    assert (
        result["engine_account_initializations"] == result["continuous_native_backtest_calls"] == 1
    )
    fifo = load(case, "p3", "fifo.json")["closed"]
    cross_year = [lot for lot in fifo if lot["entry_session"][:4] != lot["exit_session"][:4]]
    assert cross_year and all(lot["sessions"] == 20 for lot in cross_year)
    risks = load(case, "p3", "risk.json")["observations"]
    assert all(
        float(right["high_water"]) >= float(left["high_water"])
        for left, right in zip(risks, risks[1:], strict=False)
    )
    positions = load(case, "p3", "positions.json")["positions"]
    january = next(row for row in positions if row["session"].startswith("2024"))
    assert january["holdings"] and january["cash"] != 30000


def test_p3_cash_dividend_action_bridge_keeps_raw_price_and_slipped_fees(market, tmp_path):
    from test_personal_contract import software_contract
    from test_personal_corporate_actions import bundle, cash_event

    from qtrade.research.data_versions import file_hash
    from qtrade.research.personal.corporate_actions import ActionEvidence
    from qtrade.research.personal.exchange import native_source_fingerprint
    from qtrade.research.personal_p3_strategy import p3_contract, run_p3_portfolio

    codes = [f"SH60000{i}" for i in range(7)]
    overrides = {(code, offset, "factor"): 1.0 for code in codes for offset in range(25)}
    overrides.update(
        {
            ("SH600000", offset, field): 19.0
            for offset in range(3, 25)
            for field in ("open", "high", "low", "close", "vwap")
        }
    )
    case = market(overrides)
    source = tmp_path / "action-source"
    source.mkdir()
    book = bundle(source, [cash_event()])
    document = json.loads(book.evidence.path.read_text())
    document["events"] = [
        cash_event(
            record_session=case.sessions[2],
            ex_session=case.sessions[3],
            credit_session=case.sessions[5],
            gross_cash_per_raw_share="1.0",
            tax_per_raw_share_scenario="0.2",
            first_public_at="2024-01-02T10:00:00+08:00",
            vendor_published_at="2024-01-02T10:01:00+08:00",
            system_observed_at="2024-01-02T10:02:00+08:00",
        )
    ]
    book.evidence.path.write_text(json.dumps(document))
    evidence = ActionEvidence(
        book.evidence.path.parent, file_hash(book.evidence.path), case.sessions
    )
    policy = P3Policy()
    parent = software_contract(native_source_sha256=native_source_fingerprint())
    result = run_p3_portfolio(
        policy=policy,
        provider_root=case.provider,
        calendar=case.sessions,
        execution_sessions=case.sessions[1:13],
        instruments=case.codes,
        quotes=case.quotes,
        scores=case.scores,
        eligibility=case.eligibility,
        themes={},
        contract=p3_contract(parent, policy, unknown_bucket_cap="0.50"),
        output=case.root / "actions",
        action_evidence=evidence,
        theme_budget_mode="C0_UNKNOWN_ALL_NAMES_CORRELATED",
    )
    assert result["cash_action_native_position_and_account_integrated"]
    assert result["cash_shares_nav_cost_turnover_reconciled"]
    assert float(load(case, "actions", "accounting.json")["total_cash_dividend_credits"]) > 0
    orders = load(case, "actions", "execution-orders.json")["orders"]
    assert orders[0]["price"] == pytest.approx(20.01)
    assert orders[0]["raw_reference_open"] == 20


@pytest.mark.parametrize("investment_stop", [False, True])
def test_data_pause_clears_only_after_fresh_valuation_and_native_fifo_reconciliation(
    market, native, investment_stop
):
    import pandas as pd
    from qlib.backtest.position import Position
    from test_personal_contract import risk_scenario, software_contract
    from test_personal_holdings import halted_case
    from test_personal_holdings import policy as holding_policy

    from qtrade.research.factor_strategy_backtest import QUOTE_FIELDS
    from qtrade.research.personal.exchange import FifoLedger, native_source_fingerprint
    from qtrade.research.personal_p3_execution import (
        P3HoldingAudit,
        P3RiskState,
        build_p3_exchange_class,
    )
    from qtrade.research.personal_p3_strategy import p3_contract

    case = halted_case(market)
    native.init(
        provider_uri=str(case.provider),
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
    )
    policy = P3Policy()
    contract = p3_contract(
        software_contract(
            native_source_sha256=native_source_fingerprint(),
            risk=risk_scenario(single_stock_cap="0.20", stop_new_drawdown="0.07"),
        ),
        policy,
        unknown_bucket_cap="0.50",
    )
    state = P3RiskState(contract.risk, "30000")
    if investment_stop:
        state.observe(case.sessions[0], "27800")
    ledger = FifoLedger(case.sessions)
    ledger.fill(case.codes[0], 1, 200, case.sessions[0], 2.0)
    position = Position(cash=28000, position_dict={case.codes[0]: dict(amount=100, price=20)})
    exchange = build_p3_exchange_class(contract, policy=policy)(
        ledger=ledger,
        risk_state=state,
        start_time=case.sessions[0],
        end_time=case.sessions[-1],
        codes=case.codes,
        subscribe_fields=QUOTE_FIELDS,
        freq="day",
        deal_price="open",
        trade_unit=100,
        limit_threshold=("$buy_block", "$sell_block"),
        volume_threshold=("cum", "$capacity"),
        open_cost=0.0,
        close_cost=0.0,
        min_cost=0.0,
        impact_cost=0.0,
    )
    index = pd.MultiIndex.from_product([case.days, case.codes], names=["datetime", "instrument"])
    controls = pd.DataFrame(dict(candidate=True, list_state="LISTED", tradestatus="1"), index=index)
    for offset in range(2, 7):
        controls.loc[(case.days[offset], case.codes[0]), "tradestatus"] = "0"
    audit = P3HoldingAudit(case.sessions, case.quotes, controls, holding_policy(), state)
    audit.mark(position, case.days[1])
    audit.mark(position, case.days[2])
    assert state.data_pause and not state.accepts_new_risk
    assert state.stop_new is investment_stop and not state.halted
    pause_high_water = state.high_water
    audit.mark(position, case.days[7])
    assert not state.data_pause
    assert state.stop_new is investment_stop and not state.halted
    assert state.accepts_new_risk is (not investment_stop)
    assert state.high_water == pause_high_water
    exchange.assert_native_position(position, case.sessions[7])


def test_mark_only_recovery_day_never_generates_a_retroactive_buy(market):
    case = market()
    execute(case, mark_only=frozenset({case.sessions[11]}))
    decisions = load(case, "p3", "decisions.json")["decisions"]
    assert decisions[10]["mark_only"] and decisions[10]["orders"] == []
    orders = load(case, "p3", "execution-orders.json")["orders"]
    assert not any(order["session"] == case.sessions[11] for order in orders)


@pytest.fixture
def p3_source_fill(market, native, tmp_path):
    from types import SimpleNamespace

    from test_personal_contract import risk_scenario, software_contract
    from test_personal_source_controls import fixed_source, inputs

    from qtrade.research.factor_strategy_backtest import QUOTE_FIELDS
    from qtrade.research.personal.exchange import FifoLedger, native_source_fingerprint
    from qtrade.research.personal.native_actions import NativeRawPosition
    from qtrade.research.personal_p3_execution import (
        P3RiskState,
        adapt_source_controls,
        build_p3_exchange_class,
    )
    from qtrade.research.personal_p3_strategy import p3_contract

    case = market()
    proposal, scope, target = fixed_source(case, tmp_path)
    source, quotes, eligibility = inputs(case, proposal, scope)
    adapt_source_controls(source)
    day = case.sessions[11]
    audit = source.bind(case.sessions, case.codes, quotes, eligibility, [day])
    position = NativeRawPosition(cash=30000)
    audit.before_session(day, position, None, None, None)
    native.init(
        provider_uri=str(case.provider),
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
    )
    policy = P3Policy()
    contract = p3_contract(
        software_contract(
            native_source_sha256=native_source_fingerprint(),
            risk=risk_scenario(single_stock_cap="0.20"),
        ),
        policy,
        unknown_bucket_cap="0.50",
    )
    exchange = build_p3_exchange_class(contract, policy=policy)(
        ledger=FifoLedger(case.sessions),
        risk_state=P3RiskState(contract.risk, "30000"),
        start_time=case.sessions[0],
        end_time=case.sessions[-1],
        codes=case.codes,
        subscribe_fields=QUOTE_FIELDS,
        freq="day",
        deal_price="open",
        trade_unit=100,
        limit_threshold=("$buy_block", "$sell_block"),
        volume_threshold=("cum", "$capacity"),
        open_cost=0.0,
        close_cost=0.0,
        min_cost=0.0,
        impact_cost=0.0,
    )
    exchange.source_audit = audit
    return SimpleNamespace(
        case=case,
        source=source,
        target=target,
        day=day,
        audit=audit,
        position=position,
        exchange=exchange,
        proposal=proposal,
    )


def _start_source_fill(fixture):
    position, exchange = fixture.position, fixture.exchange
    held = {
        code: position.get_stock_amount(code) * position.get_stock_price(code)
        for code in position.get_stock_list()
    }
    bonus = position.bonus_receivable_values()
    exchange.begin_session(fixture.day, position)
    exchange.configure_buy_limits(
        prior_nav=position.get_cash() + sum(held.values()) + sum(bonus.values()),
        prior_held_values=held,
        theme_labels={code: ("UNKNOWN",) for code in fixture.case.codes},
        bonus_receivable_values=bonus,
    )


def test_p3_flat_unknown_source_rejects_order_and_healthy_order_still_fills(p3_source_fill):
    from decimal import Decimal

    from test_personal_native_execution import order

    fixture = p3_source_fill
    exchange, position, audit = fixture.exchange, fixture.position, fixture.audit
    _start_source_fill(fixture)
    rejected = order(fixture.case, offset=11, code=fixture.target)
    assert exchange.deal_order(rejected, position=position)[:2] == (0, 0)
    assert rejected.deal_amount == 0
    assert position.get_cash() == 30000 and position.get_stock_list() == []
    assert exchange.ledger.lots == {} and exchange.ledger.closed == []
    assert exchange.ledger.action_credits == [] and exchange.ledger.factors == {}
    assert exchange.buy_cash_used == 0 and exchange.actual_buy_values == {}
    assert exchange.risk_state.accepts_new_risk
    event = exchange.events[-1]
    assert event["raw_shares"] == event["trade_value"] == event["fee"] == 0
    assert all(Decimal(value) == 0 for value in event["fee_components"].values())
    assert event["rejection"] == "HELD_ACTION_SOURCE_UNKNOWN"
    assert audit.rejections == [] and audit.sessions[0]["new_risk_checks"] == []
    blocked = audit.blocked_new_risk_checks[0]
    assert blocked["order_id"] == rejected.personal_id
    assert blocked["raw_shares"] == 100 and blocked["instrument"] == fixture.target
    assert blocked["reason"] == event["rejection"] and blocked["original_factor_changed"]
    assert audit._local_buy_check is None
    healthy = fixture.case.codes[2]
    accepted = order(fixture.case, offset=11, code=healthy)
    value, fee, _ = exchange.deal_order(accepted, position=position)
    assert value > 0 and fee > 0 and exchange.ledger.quantity(healthy) == 100
    assert exchange.ledger.quantity(fixture.target) == 0
    assert position.get_cash() == pytest.approx(30000 - value - fee)
    audit.before_close(fixture.day, position, None, exchange.events)
    audit.reconcile(
        [{"holdings": {healthy: 100}, "bonus_receivable_shares": {}}], exchange.events
    )
    assert len(audit.sessions[0]["new_risk_checks"]) == 1
    assert len(audit.blocked_new_risk_checks) == 1


@pytest.mark.parametrize("p3_audit", [False, True])
def test_source_before_buy_default_retains_fatal_rejection(p3_source_fill, p3_audit):
    from qtrade.research.personal.source_controls import SourceControlAudit, SourceControlRejected
    from qtrade.research.personal_p3_execution import P3SourceControlAudit

    fixture = p3_source_fill
    cls = P3SourceControlAudit if p3_audit else SourceControlAudit
    audit = cls(fixture.source, [fixture.day])
    audit.before_session(fixture.day, fixture.position, None, None, None)
    with pytest.raises(SourceControlRejected, match="HELD_ACTION_SOURCE_UNKNOWN"):
        audit.before_buy(fixture.day, fixture.target, "default-buy", 100)
    assert len(audit.rejections) == 1
    assert not getattr(audit, "blocked_new_risk_checks", [])
    if p3_audit:
        fatal = list(audit.rejections)
        assert audit.before_buy(
            fixture.day, fixture.target, "later-local-buy", 100, reject_order_only=True
        ) is False
        assert audit.rejections == fatal


@pytest.mark.parametrize("exposure", ["held", "pending_position", "pending_book"])
def test_p3_existing_exposure_source_failure_stays_fatal(p3_source_fill, exposure):
    from types import SimpleNamespace

    from test_personal_native_execution import order

    from qtrade.research.personal.native_actions import NativeRawPosition
    from qtrade.research.personal.source_controls import SourceControlRejected

    fixture = p3_source_fill
    # Exercise direct fills after exposure appears following the earlier callback.
    if exposure == "held":
        fixture.exchange.ledger.fill(fixture.target, 1, 100, fixture.case.sessions[10], 1.0)
        fixture.position = NativeRawPosition(
            cash=28100, position_dict={fixture.target: dict(amount=100, price=19)}
        )
    elif exposure == "pending_position":
        fixture.position.bonus_receivable_shares[fixture.target] = 50
        fixture.position.bonus_receivable_prices[fixture.target] = 19
    else:
        fixture.exchange.action_bridge = SimpleNamespace(
            book=SimpleNamespace(pending_entitlement_names=lambda day: {fixture.target})
        )
    _start_source_fill(fixture)
    cash_before = fixture.position.get_cash()
    quantity_before = fixture.exchange.ledger.quantity(fixture.target)
    with pytest.raises(SourceControlRejected, match="HELD_ACTION_SOURCE_UNKNOWN"):
        fixture.exchange.deal_order(
            order(fixture.case, offset=11, code=fixture.target), position=fixture.position
        )
    assert fixture.position.get_cash() == cash_before
    assert fixture.exchange.ledger.quantity(fixture.target) == quantity_before
    assert len(fixture.audit.rejections) == 1 and not fixture.audit.blocked_new_risk_checks
    assert fixture.audit._local_buy_check is None


def test_p3_ignored_local_rejection_cannot_pass_fill_reconciliation(p3_source_fill):
    from qtrade.research.personal.source_controls import SourceControlRejected

    fixture = p3_source_fill
    assert fixture.audit.before_buy(
        fixture.day, fixture.target, "ignored-rejection", 100, reject_order_only=True
    ) is False
    with pytest.raises(SourceControlRejected, match="HELD_SOURCE_NEW_RISK_NOT_CHECKED"):
        fixture.audit.reconcile(
            [{"holdings": {fixture.target: 100}}],
            [
                dict(
                    session=fixture.day,
                    order_id="ignored-rejection",
                    instrument=fixture.target,
                    direction=1,
                    raw_shares=100,
                )
            ],
        )
    assert fixture.audit.rejections[-1]["reason"] == "HELD_SOURCE_NEW_RISK_NOT_CHECKED"
    assert len(fixture.audit.blocked_new_risk_checks) == 1


def test_p3_source_pin_corruption_propagates_outside_local_order_scope(p3_source_fill):
    from pathlib import Path

    fixture = p3_source_fill
    vendor = fixture.target[:2].lower() + "." + fixture.target[2:]
    path = Path(fixture.proposal["data_root"]) / "daily" / (vendor + ".parquet")
    path.write_bytes(path.read_bytes() + b"SYNTHETIC_CHANGED_PIN")
    with pytest.raises(ValueError, match="SOURCE_CONTROL_ORIGINAL_BYTES"):
        fixture.audit.before_buy(
            fixture.day, fixture.target, "bad-pin", 100, reject_order_only=True
        )
    assert fixture.audit._local_buy_check is None
    assert not fixture.audit.blocked_new_risk_checks and not fixture.audit.rejections


def test_direct_p3_runner_adapts_source_and_completes_after_flat_rejection(market, tmp_path):
    from pathlib import Path

    from test_personal_contract import risk_scenario, software_contract
    from test_personal_source_controls import fixed_source, inputs

    from qtrade.research import personal_p3_execution
    from qtrade.research.data_versions import file_hash
    from qtrade.research.personal.contract import digest
    from qtrade.research.personal.exchange import native_source_fingerprint
    from qtrade.research.personal_p3_strategy import p3_contract, run_p3_portfolio

    case = market()
    proposal, scope, target = fixed_source(case, tmp_path)
    source, quotes, eligibility = inputs(case, proposal, scope)
    assert not getattr(source, "_p3_source_audit_adapted", False)
    policy = P3Policy()
    contract = p3_contract(
        software_contract(
            native_source_sha256=native_source_fingerprint(),
            risk=risk_scenario(single_stock_cap="0.20"),
        ),
        policy,
        unknown_bucket_cap="0.50",
    )
    result = run_p3_portfolio(
        policy=policy,
        provider_root=case.provider,
        calendar=case.sessions,
        execution_sessions=case.sessions[11:16],
        instruments=case.codes,
        quotes=quotes,
        scores=case.scores,
        eligibility=eligibility,
        themes={},
        contract=contract,
        output=case.root / "p3-local-source",
        source_controls=source,
        theme_budget_mode="C0_UNKNOWN_ALL_NAMES_CORRELATED",
    )
    assert result["state"] == "COMPLETE_SOFTWARE_VALIDATION_ONLY"
    assert result["held_source_checks_reconciled"]
    report = load(case, "p3-local-source", "source-control-audit.json")
    assert report["rejections"] == [] and len(report["blocked_new_risk_checks"]) == 1
    assert report["blocked_new_risk_checks"][0]["instrument"] == target
    assert report["source_control_audit_id"] == digest(
        {key: value for key, value in report.items() if key != "source_control_audit_id"}
    )
    assert report["p3_source_audit_adapter"]["source_sha256"] == file_hash(
        Path(personal_p3_execution.__file__)
    )
    orders = load(case, "p3-local-source", "execution-orders.json")["orders"]
    assert any(row["raw_shares"] > 0 for row in orders)
    assert all(row["raw_shares"] == 0 for row in orders if row["instrument"] == target)
