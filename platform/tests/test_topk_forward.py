"""Real native Topk/Exchange/Calendar parity and durable raw Paper integration.

Native tests skip when Qlib is absent; no strategy unit double substitutes for
that evidence. Quote fixtures are finite synthetic provider files, not live data.
"""

from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal as D
from types import SimpleNamespace

import pytest
from test_forward_paper import session

from qtrade.domain import RuntimeMode, Side
from qtrade.execution import FeeSchedule
from qtrade.research.forward_paper import ForwardPaperBook, ForwardTopkTarget
from qtrade.research.topk_forward import LIMITATIONS, TopkPolicy, decision, native_runtime

SYMBOLS = ["SH600000", "SH600001", "SH600002", "SH600003", "SH600004"]
ZERO = FeeSchedule("native-parity-zero", D(0), D(0))


def market(day=27, **changes):
    observed = session(day)
    prototype = next(iter(observed.securities.values()))
    return replace(observed, securities={s: replace(prototype, symbol=s, **changes)
                                         for s in SYMBOLS})


def target(day=27, scores=None, policy=None):
    return ForwardTopkTarget(
        "topk-test", f"score-{day}", "frozen-data", "frozen-source",
        datetime(2026, 10, day - 1, 10, tzinfo=UTC),
        datetime(2026, 10, day, 1, 30, tzinfo=UTC), {}, tuple(LIMITATIONS),
        tuple(scores if scores is not None else [(s, D(5 - i)) for i, s in enumerate(SYMBOLS)]),
        date(2026, 10, day - 1), policy or TopkPolicy(2, 1, 2, D("0.5")), native_runtime(),
    )


def decide(t, m, holdings=None, counts=None, cash=D("10000"), fees=ZERO):
    return decision(policy=t.policy, scores=t.scores, signal_session=t.score_session,
                    generated_at=t.generated_at, execution_at=t.execution_at, market=m,
                    holdings=holdings or {}, holding_counts=counts or {}, cash=cash,
                    fees=fees, expected_runtime=t.native_runtime)


@pytest.fixture
def native_provider(tmp_path, request):
    qlib = pytest.importorskip("qlib", reason="actual Qlib 0.9.7 parity requires native runtime")
    import numpy as np

    provider = tmp_path / "native-provider"
    (provider / "calendars").mkdir(parents=True)
    (provider / "instruments").mkdir()
    days = ["2026-10-23", "2026-10-26", "2026-10-27", "2026-10-28", "2026-10-29"]
    for name in ("day.txt", "day_future.txt"):
        (provider / "calendars" / name).write_text("\n".join(days) + "\n")
    (provider / "instruments/all.txt").write_text(
        "".join(f"{s}\t{days[0]}\t{days[-1]}\n" for s in SYMBOLS))
    for symbol in SYMBOLS:
        folder = provider / "features" / symbol.lower()
        folder.mkdir(parents=True)
        for field, value in {"open": 10, "close": 11, "factor": 1, "volume": 1000000,
                             "buy_block": 0, "sell_block": 0, "capacity": 100000}.items():
            value = getattr(request, "param", {}).get(symbol, {}).get(field, value)
            np.array([0.0, *[float(value)] * len(days)], dtype="<f4").tofile(
                folder / (field + ".day.bin"))
    qlib.init(provider_uri=str(provider), region="cn", expression_cache=None,
              dataset_cache=None, kernels=1)
    return provider


def real_native(t, m, holdings, counts, cash, *, open_cost=0.0, close_cost=0.0):
    """Independent actual native calendar and Exchange, using provider files."""
    import pandas as pd
    from qlib.backtest.exchange import Exchange
    from qlib.backtest.position import Position
    from qlib.backtest.utils import CommonInfrastructure, LevelInfrastructure, TradeCalendarManager
    from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy

    index = pd.MultiIndex.from_tuples([(pd.Timestamp(t.score_session), s) for s, _ in t.scores],
                                     names=["datetime", "instrument"])
    signal = pd.Series([float(v) for _, v in t.scores], index=index, dtype=float)
    position = Position(cash=float(cash), position_dict={
        s: {"amount": q, "price": 11.0, "count_day": counts[s]} for s, q in holdings.items()})
    exchange = Exchange(start_time=str(m.trading_day), end_time=str(m.trading_day),
                        codes=SYMBOLS, deal_price="open", trade_unit=100,
                        limit_threshold=("$buy_block", "$sell_block"),
                        volume_threshold=("cum", "$capacity"), open_cost=open_cost,
                        close_cost=close_cost, min_cost=0.0, impact_cost=0.0)
    common = CommonInfrastructure(trade_account=SimpleNamespace(current_position=position),
                                  trade_exchange=exchange)
    calendar = TradeCalendarManager("day", str(m.trading_day), str(m.trading_day))
    level = LevelInfrastructure(trade_calendar=calendar)
    strategy = TopkDropoutStrategy(
        topk=t.policy.topk, n_drop=t.policy.n_drop, hold_thresh=t.policy.hold_thresh,
        risk_degree=float(t.policy.risk_degree), only_tradable=False,
        forbid_all_trade_at_limit=False, signal=signal,
        common_infra=common, level_infra=level,
    )
    result = strategy.generate_trade_decision()
    return [(order.stock_id, "BUY" if int(order.direction) else "SELL", int(order.amount))
            for order in result.get_decision() if order.amount], exchange, position


@pytest.mark.parametrize("scenario", ["initial", "retained", "rotate", "too_young", "partial",
                                      "missing_held_score", "ties", "n_drop_zero", "paid_sells"])
def test_actual_native_exchange_calendar_decision_parity(native_provider, scenario):
    holdings, counts, cash = {}, {}, D("10000")
    scores = [(s, D(5 - i)) for i, s in enumerate(SYMBOLS)]
    policy, fees = TopkPolicy(2, 1, 2, D("0.5")), ZERO
    if scenario != "initial":
        holdings, counts = {SYMBOLS[0]: 500, SYMBOLS[1]: 300}, {SYMBOLS[0]: 2, SYMBOLS[1]: 2}
    if scenario in {"rotate", "too_young", "paid_sells"}:
        scores = [(s, D(i)) for i, s in enumerate(SYMBOLS)]
    if scenario == "too_young":
        counts = {s: 1 for s in holdings}
    if scenario == "partial":
        holdings, counts = {SYMBOLS[0]: 500}, {SYMBOLS[0]: 2}
    if scenario == "missing_held_score":
        scores = scores[1:]
    if scenario == "ties":
        scores = [(s, D(1)) for s in reversed(SYMBOLS)]
    if scenario == "n_drop_zero":
        policy = replace(policy, n_drop=0)
    if scenario == "paid_sells":
        fees = FeeSchedule("parity-proportional", D("0.001"), D("0.001"))
    t, m = target(scores=scores, policy=policy), market()
    intents, audit = decide(t, m, holdings, counts, cash, fees)
    actual = [(row.symbol, row.side.value, row.quantity) for row in intents]
    expected, _, native_position = real_native(
        t, m, holdings, counts, cash, open_cost=float(fees.commission_rate),
        close_cost=float(fees.commission_rate + fees.sell_tax_rate))
    assert actual == expected
    assert audit["native_holding_order"] == native_position.get_stock_list()
    assert audit["signal_session"] == "2026-10-26"  # real Calendar applies shift once
    assert native_position.get_cash() == float(cash)  # only a disposable copy was sold
    if scenario == "too_young":
        assert any(row.side is Side.BUY for row in intents)
        assert not any(row.side is Side.SELL for row in intents)


def test_native_no_signal_preserves_existing_holdings(native_provider):
    t, m = target(scores=[]), market()
    intents, audit = decide(t, m, {SYMBOLS[0]: 500}, {SYMBOLS[0]: 2})
    expected, _, _ = real_native(t, m, {SYMBOLS[0]: 500}, {SYMBOLS[0]: 2}, D("10000"))
    assert intents == expected == [] and audit["no_signal"]


@pytest.mark.parametrize("native_provider,blocked_side", [
    ({SYMBOLS[0]: {"sell_block": 1}}, "SELL"),
    ({SYMBOLS[-1]: {"buy_block": 1, "close": 10}}, "BUY"),
], indirect=["native_provider"])
def test_real_native_directional_limits_retain_original_candidates(native_provider, blocked_side):
    t = target(scores=[(s, D(i)) for i, s in enumerate(SYMBOLS)])
    m = market()
    if blocked_side == "SELL":
        m = replace(m, securities={**m.securities, SYMBOLS[0]: replace(
            m.securities[SYMBOLS[0]], lower_limit=D("10"))})
    else:
        m = replace(m, securities={**m.securities, SYMBOLS[-1]: replace(
            m.securities[SYMBOLS[-1]], upper_limit=D("10"), raw_close=D("10"))})
    holdings, counts = {SYMBOLS[0]: 500, SYMBOLS[1]: 300}, {SYMBOLS[0]: 2, SYMBOLS[1]: 2}
    intents, _ = decide(t, m, holdings, counts)
    expected, _, _ = real_native(t, m, holdings, counts, D("10000"))
    assert [(row.symbol, row.side.value, row.quantity) for row in intents] == expected
    assert not any(row.side.value == blocked_side for row in intents)


def test_raw_unit_and_frozen_clocks_cannot_adopt_adjusted_shares(native_provider):
    t, m = target(), market()
    with pytest.raises(ValueError, match="RAW_WHOLE_LOT"):
        decide(t, m, {SYMBOLS[0]: 123}, {SYMBOLS[0]: 2})
    with pytest.raises(ValueError, match="PREVIOUS_SIGNAL_SESSION"):
        decide(replace(t, score_session=date(2026, 10, 23)), m)
    with pytest.raises(ValueError, match="FROZEN_NATIVE_RUNTIME_CHANGED"):
        decide(replace(t, native_runtime={}), m)
    with pytest.raises(ValueError, match="FROZEN_BEFORE_EXECUTION"):
        decide(replace(t, generated_at=t.execution_at), m)


def test_real_paper_retains_sizes_counts_no_signal_restart_and_halting(native_provider, tmp_path):
    def book():
        return ForwardPaperBook(tmp_path / "paper", strategy_id="topk-test", mode=RuntimeMode.PAPER,
                                opening_cash=D("10000"), fees=ZERO)

    b, t, m = book(), target(), market()
    b.recover(actor="synthetic test human")
    b.freeze(t, now=t.generated_at)
    first = b.observe(t, m, now=m.observed_at)
    assert first["holdings"] == {SYMBOLS[0]: 200, SYMBOLS[1]: 200}
    assert b.holding_counts() == {SYMBOLS[0]: 1, SYMBOLS[1]: 1}
    assert len(first["orders"]) == len(first["fills"]) == 2
    assert len(b.bundle.journal.applied_trade_payloads()) == 2
    second_target, second_market = target(28, scores=[]), market(28)
    b.freeze(second_target, now=second_target.generated_at)
    second = b.observe(second_target, second_market, now=second_market.observed_at)
    assert second["status"] == "PAPER_MARK_ONLY" and second["fills"] == []
    assert second["holdings"] == first["holdings"]
    assert b.holding_counts() == {SYMBOLS[0]: 2, SYMBOLS[1]: 2}
    restarted = book()
    assert restarted.bundle.risk.state.value == "HALTED"
    assert restarted.holding_counts() == b.holding_counts()
    assert restarted.observe(second_target, second_market, now=second_market.observed_at) == second
    third, third_market = target(29), market(29)
    restarted.freeze(third, now=third.generated_at)
    with pytest.raises(RuntimeError):
        restarted.observe(third, third_market, now=third_market.observed_at)


@pytest.mark.parametrize("change", [{"suspended": True}, {"upper_limit": D("10")},
                                    {"previous_session_volume": 1}, {"st": None}])
def test_actual_paper_constraints_block_native_intents(native_provider, tmp_path, change):
    b = ForwardPaperBook(tmp_path / "paper", strategy_id="topk-test", mode=RuntimeMode.PAPER,
                         opening_cash=D("10000"), fees=ZERO)
    b.recover(actor="synthetic test human")
    t, m = target(), market(**change)
    b.freeze(t, now=t.generated_at)
    result = b.observe(t, m, now=m.observed_at)
    assert result["fills"] == [] and result["holdings"] == {}


def test_real_paper_rotation_uses_cash_after_actual_sell_and_keeps_retained_size(
    native_provider, tmp_path
):
    b = ForwardPaperBook(tmp_path / "paper", strategy_id="topk-test", mode=RuntimeMode.PAPER,
                         opening_cash=D("10000"), fees=ZERO)
    b.recover(actor="synthetic test human")
    t, m = target(policy=TopkPolicy(2, 1, 1, D("0.5"))), market()
    b.freeze(t, now=t.generated_at)
    first = b.observe(t, m, now=m.observed_at)
    next_target = target(28, [(s, D(i)) for i, s in enumerate(SYMBOLS)], t.policy)
    next_market = market(28)
    b.freeze(next_target, now=next_target.generated_at)
    result = b.observe(next_target, next_market, now=next_market.observed_at)
    expected, _, _ = real_native(next_target, next_market, first["holdings"],
                                 {s: 1 for s in first["holdings"]}, D(first["cash"]))
    assert [(r["symbol"], r["side"], r["quantity"]) for r in result["orders"]] == expected
    assert result["holdings"] == {SYMBOLS[1]: 200, SYMBOLS[-1]: 400}
    assert D(result["cash"]) == D("4000")
    assert b.holding_counts() == {SYMBOLS[1]: 2, SYMBOLS[-1]: 1}


def test_actual_risk_sell_rejection_halts_before_buy_budget_can_be_spent(native_provider, tmp_path):
    b = ForwardPaperBook(tmp_path / "paper", strategy_id="topk-test", mode=RuntimeMode.PAPER,
                         opening_cash=D("10000"), fees=ZERO)
    b.recover(actor="synthetic test human")
    t, m = target(policy=TopkPolicy(2, 1, 1, D("0.5"))), market()
    b.freeze(t, now=t.generated_at)
    first = b.observe(t, m, now=m.observed_at)
    # Tighten the real risk engine after the initial fills; no execution double.
    b.bundle.risk._limits = replace(b.bundle.risk._limits, max_order_value=D("1000"))
    next_target = target(28, [(s, D(i)) for i, s in enumerate(SYMBOLS)], t.policy)
    next_market = market(28)
    b.freeze(next_target, now=next_target.generated_at)
    result = b.observe(next_target, next_market, now=next_market.observed_at)
    assert result["status"] == "HALTED_TOPK_SELL_BUDGET"
    assert result["fills"] == [] and result["holdings"] == first["holdings"]
    assert len(result["orders"]) == 1 and result["orders"][0]["status"] == "RISK_REJECTED"
    assert b.bundle.risk.state.value == "HALTED"


@pytest.mark.parametrize("value", [TopkPolicy(0, 1, 1, D("0.5")),
                                   TopkPolicy(2, 3, 1, D("0.5")),
                                   TopkPolicy(2, 1, 0, D("0.5")),
                                   TopkPolicy(2, 1, 1, D("1"))])
def test_invalid_policy_is_rejected_without_native_runtime(value):
    with pytest.raises(ValueError):
        value.validate()
