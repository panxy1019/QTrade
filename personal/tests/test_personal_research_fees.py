"""Zero-fee contract boundaries and labelled synthetic native execution checks."""

import json
import math
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
from datetime import date
from decimal import Decimal

import pytest
from test_personal_contract import fee_scenario, software_contract
from test_personal_native_execution import market as market
from test_personal_native_execution import native as native
from test_personal_native_execution import order, start
from test_personal_raw_price_precision import price_inputs

from qtrade.research.personal.contract import digest
from qtrade.research.personal.exchange import (
    FifoLedger,
    build_exchange_class,
    native_source_fingerprint,
)
from qtrade.research.personal.fees import FeeBand, FeeSchedule, affordable_raw_shares
from qtrade.research.personal.portfolio import run_personal_portfolio
from qtrade.research.personal.raw_price_precision import OriginalRawPriceView
from qtrade.research.personal.risk import RiskState
from qtrade.research.personal_research_fees import (
    FEE_MODE,
    SCHEMA,
    TRANSACTION_FEE_FIELDS,
    ZeroFeeBand,
    ZeroFeeSchedule,
)


def zero_band(**changes):
    values = dict(
        effective_from="2020-01-01",
        effective_until="2030-12-31",
        commission_rate="0",
        minimum_commission_cny="0",
        commission_includes_regulatory_fees=True,
        additional_regulatory_rate="0",
        transfer_rate="0",
        sell_stamp_rate="0",
    )
    return ZeroFeeBand(**{**values, **changes})


def zero_schedule(**changes):
    values = dict(
        status="RESEARCH_SCENARIO",
        aggregation="PER_EXECUTION_FILL",
        rounding="EACH_COMPONENT_HALF_UP_FEN",
        historical_basis="CURRENT_SCENARIO_REPLAY",
        bands=(zero_band(),),
    )
    return ZeroFeeSchedule(**{**values, **changes})


def test_legacy_5bp_formula_and_contract_identity_keep_their_original_values():
    fees = fee_scenario()
    assert fees.calculate("6000", 1, "2026-11-06")["total"] == Decimal("5.06")
    assert fees.calculate("6000", 0, "2026-11-06")["total"] == Decimal("8.06")
    assert set(fees.descriptor()) == {
        "status",
        "aggregation",
        "rounding",
        "historical_basis",
        "bands",
    }
    assert software_contract().identity == (
        "c055cbc14df6af54fe550229e28282e15124a2b8212da5efc885c972d3a05ee6"
    )
    with pytest.raises(ValueError, match="COMMISSION_MUST_BE_5BP"):
        replace(fees.bands[0], commission_rate="0")


def test_zero_fee_schema_and_mode_are_inherited_asdict_contract_identity_fields():
    fees = zero_schedule()
    contract = software_contract(fees=fees)
    assert isinstance(fees, FeeSchedule)
    assert not isinstance(fees.bands[0], FeeBand)
    assert fees.descriptor() == asdict(fees)
    assert contract.descriptor()["fees"] == asdict(contract)["fees"] == fees.descriptor()
    assert contract.descriptor()["fees"]["schema_version"] == SCHEMA
    assert contract.descriptor()["fees"]["fee_mode"] == FEE_MODE
    assert contract.identity == digest(contract.descriptor())
    assert contract.identity != software_contract().identity
    assert (
        contract.identity
        != replace(
            contract,
            fees=replace(fees, bands=(replace(fees.bands[0], effective_until="2031-12-31"),)),
        ).identity
    )
    assert contract.descriptor()["personal_economic_admission"] is False
    assert contract.descriptor()["account_or_live_authority"] is False
    assert contract.live_trading_enabled is False
    with pytest.raises(FrozenInstanceError):
        fees.status = "VERIFIED_PERSONAL"


def test_zero_fee_bands_cannot_be_rewrapped_as_legacy_verified_personal_fees():
    fees = zero_schedule()
    with pytest.raises(ValueError, match="ZERO_FEE_RESEARCH_SCENARIO_ONLY"):
        replace(fees, status="VERIFIED_PERSONAL")
    with pytest.raises(ValueError, match="FEE_BANDS_REQUIRED"):
        replace(fee_scenario(), status="VERIFIED_PERSONAL", bands=fees.bands)
    with pytest.raises(ValueError, match="COMMISSION_MUST_BE_5BP"):
        FeeBand(**asdict(fees.bands[0]))
    with pytest.raises(ValueError, match="ZERO_FEE_BANDS_REQUIRED"):
        replace(fees, bands=fee_scenario().bands)


@pytest.mark.parametrize("json_roundtrip", [False, True])
def test_descriptor_roundtrip_preserves_explicit_dates_mode_and_contract_identity(json_roundtrip):
    fees = zero_schedule(
        historical_basis="DATE_EFFECTIVE_SCENARIO",
        bands=(
            zero_band(effective_until="2023-08-27"),
            zero_band(effective_from="2023-08-28"),
        ),
    )
    descriptor = fees.descriptor()
    if json_roundtrip:
        descriptor = json.loads(json.dumps(descriptor))
    restored = ZeroFeeSchedule.from_descriptor(descriptor)
    assert restored == fees
    assert restored.descriptor() == fees.descriptor()
    assert software_contract(fees=restored).identity == software_contract(fees=fees).identity


@pytest.mark.parametrize("value", [None, [], (), {}, "ZERO_TRANSACTION_FEES"])
def test_descriptor_requires_an_explicit_mapping(value):
    with pytest.raises(ValueError, match="ZERO_FEE_DESCRIPTOR_FIELDS"):
        ZeroFeeSchedule.from_descriptor(value)


@pytest.mark.parametrize(
    "change",
    [
        {"status": "VERIFIED_PERSONAL"},
        {"status": None},
        {"status": []},
        {"aggregation": "PER_ORDER"},
        {"rounding": "TOTAL_HALF_UP_FEN"},
        {"historical_basis": "VERIFIED_HISTORY"},
        {"historical_basis": False},
        {"schema_version": "qtrade.personal-fee.v1"},
        {"schema_version": 1},
        {"fee_mode": "CHARGED"},
        {"fee_mode": None},
    ],
)
def test_descriptor_status_mode_schema_and_fee_terms_are_closed(change):
    with pytest.raises(ValueError):
        ZeroFeeSchedule.from_descriptor({**zero_schedule().descriptor(), **change})


@pytest.mark.parametrize(
    "change",
    [
        "extra_schedule_field",
        "missing_schema",
        "missing_fee_mode",
        "extra_band_field",
        "missing_band_field",
        "band_object",
        "empty_bands",
        "mapping_bands",
        "null_bands",
    ],
)
def test_descriptor_requires_closed_schedule_and_band_fields(change):
    value = deepcopy(zero_schedule().descriptor())
    if change == "extra_schedule_field":
        value["personal_economic_admission"] = True
    elif change == "missing_schema":
        value.pop("schema_version")
    elif change == "missing_fee_mode":
        value.pop("fee_mode")
    elif change == "extra_band_field":
        value["bands"][0]["verified"] = True
    elif change == "missing_band_field":
        value["bands"][0].pop("minimum_commission_cny")
    elif change == "band_object":
        value["bands"] = (zero_band(),)
    elif change == "empty_bands":
        value["bands"] = []
    elif change == "mapping_bands":
        value["bands"] = {"band": value["bands"][0]}
    else:
        value["bands"] = None
    with pytest.raises(ValueError):
        ZeroFeeSchedule.from_descriptor(value)


@pytest.mark.parametrize("name", TRANSACTION_FEE_FIELDS)
@pytest.mark.parametrize(
    "value",
    [
        "0.0005",
        "5",
        "-0.01",
        "NaN",
        "Infinity",
        "-Infinity",
        "",
        0,
        False,
        None,
    ],
)
def test_all_transaction_fee_components_require_explicit_finite_zero_strings(name, value):
    with pytest.raises(ValueError):
        zero_band(**{name: value})


@pytest.mark.parametrize("value", [None, 0, 1, "true"])
def test_regulatory_fee_inclusion_requires_an_explicit_boolean(value):
    with pytest.raises(ValueError, match="REGULATORY_INCLUSION_REQUIRED"):
        zero_band(commission_includes_regulatory_fees=value)
    assert zero_band(commission_includes_regulatory_fees=False).additional_regulatory_rate == "0"


@pytest.mark.parametrize(
    "value",
    [
        None,
        date(2024, 1, 2),
        "20240102",
        "2024-W01-2",
        "2024-02-30",
        "",
    ],
)
@pytest.mark.parametrize("name", ["effective_from", "effective_until"])
def test_fee_band_dates_require_canonical_iso_strings(name, value):
    with pytest.raises(ValueError, match="ZERO_FEE_CANONICAL_DATE"):
        zero_band(**{name: value})


def test_band_dates_order_overlap_and_empty_schedule_are_rejected():
    with pytest.raises(ValueError, match="FEE_DATES"):
        zero_band(effective_from="2031-01-01")
    first = zero_band(effective_until="2023-08-27")
    second = zero_band(effective_from="2023-08-28")
    with pytest.raises(ValueError, match="FEE_BAND_ORDER"):
        zero_schedule(bands=(second, first))
    with pytest.raises(ValueError, match="FEE_BAND_OVERLAP"):
        zero_schedule(bands=(first, replace(second, effective_from="2023-08-27")))
    for bands in ((), [], [first], (asdict(first),)):
        with pytest.raises(ValueError, match="ZERO_FEE_BANDS_REQUIRED"):
            zero_schedule(bands=bands)


@pytest.mark.parametrize("direction", [0, 1])
@pytest.mark.parametrize("value", ["0", "0.00", Decimal("0"), "0.005", "6000"])
def test_zero_notional_and_executed_fills_use_the_existing_zero_component_formula(direction, value):
    fees = zero_schedule()
    expected = {
        name: Decimal("0.00") for name in ("commission", "regulatory", "transfer", "stamp", "total")
    }
    assert fees.calculate(value, direction, "2024-01-02") == expected
    assert fees.calculate(value, direction, "2024-01-02") == FeeSchedule.calculate(
        fees, value, direction, "2024-01-02"
    )


def test_effective_dates_remain_inclusive_and_uncovered_zero_notional_is_rejected():
    fees = zero_schedule(
        bands=(
            zero_band(effective_from="2024-01-02", effective_until="2024-01-03"),
            zero_band(effective_from="2024-01-05", effective_until="2024-01-08"),
        )
    )
    for session in ("2024-01-02", "2024-01-03", "2024-01-05", "2024-01-08"):
        assert fees.calculate("0", 1, session)["total"] == 0
    for session in ("2024-01-01", "2024-01-04", "2024-01-09"):
        with pytest.raises(ValueError, match="FEE_DATE_UNCOVERED"):
            fees.calculate("0", 1, session)


@pytest.mark.parametrize(
    "session",
    [
        None,
        date(2024, 1, 2),
        "20240102",
        "2024-W01-2",
        "2024-02-30",
    ],
)
def test_calculation_rejects_noncanonical_session_even_with_zero_notional(session):
    with pytest.raises(ValueError, match="ZERO_FEE_CANONICAL_DATE"):
        zero_schedule().calculate("0", 1, session)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "-1", 0, False, None])
def test_calculation_keeps_existing_notional_validation(value):
    with pytest.raises(ValueError):
        zero_schedule().calculate(value, 1, "2024-01-02")


@pytest.mark.parametrize("direction", [-1, 2, False, "1", None])
def test_calculation_keeps_existing_direction_validation(direction):
    with pytest.raises(ValueError, match="FEE_DIRECTION"):
        zero_schedule().calculate("0", direction, "2024-01-02")


@pytest.mark.parametrize("factor,price", [(1.0, 60.0), (2.0, 120.0)])
def test_existing_affordability_solver_uses_zero_fees_at_the_100_share_cash_boundary(factor, price):
    inputs = dict(raw_limit=100, factor=factor, normalized_price=price, session="2024-01-02")
    assert affordable_raw_shares(**inputs, cash_limit=6000.0, fees=zero_schedule()) == 100
    assert affordable_raw_shares(**inputs, cash_limit=6000.0, fees=fee_scenario()) == 0
    assert (
        affordable_raw_shares(
            **inputs, cash_limit=math.nextafter(6000.0, -math.inf), fees=zero_schedule()
        )
        == 0
    )
    assert (
        affordable_raw_shares(
            **{**inputs, "raw_limit": 199}, cash_limit=12000.0, fees=zero_schedule()
        )
        == 100
    )
    assert (
        affordable_raw_shares(
            **{**inputs, "raw_limit": 200}, cash_limit=12000.0, fees=zero_schedule()
        )
        == 200
    )


def zero_exchange(case, native, *, raw_price_view=None):
    from qtrade.research.factor_strategy_backtest import QUOTE_FIELDS

    native.init(
        provider_uri=str(case.provider),
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
    )
    contract = software_contract(
        fees=zero_schedule(), native_source_sha256=native_source_fingerprint()
    )
    exchange = build_exchange_class(contract)(
        ledger=FifoLedger(case.sessions),
        risk_state=RiskState(contract.risk, contract.initial_cash_cny),
        raw_price_view=raw_price_view,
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
    return exchange


def test_native_zero_fee_exact_cash_buy_t1_rejection_and_sell_reconcile_fifo(market, native):
    from qlib.backtest.position import Position

    case = market()
    exchange = zero_exchange(case, native)
    position = Position(cash=1000.0)
    start(exchange, case, position, 1)
    buy_result = exchange.deal_order(order(case, offset=1, budget=1000.0), position=position)
    assert buy_result[:2] == (1000.0, 0.0)
    assert position.get_cash() == 0.0
    assert exchange.ledger.quantity(case.codes[0]) == 100
    assert position.get_stock_amount(case.codes[0]) == 50.0
    same_day_sell = order(case, offset=1, direction=0)
    assert exchange.deal_order(same_day_sell, position=position)[:2] == (0.0, 0.0)
    assert position.get_cash() == 0.0
    assert exchange.events[-1]["raw_shares"] == 0
    start(exchange, case, position, 2)
    sell_result = exchange.deal_order(order(case, offset=2, direction=0), position=position)
    assert sell_result[:2] == (1000.0, 0.0)
    assert position.get_cash() == 1000.0
    assert exchange.ledger.names() == set()
    assert exchange.ledger.closed[0]["raw_shares"] == 100
    assert exchange.ledger.closed[0]["sessions"] == 1
    assert all(event["fee"] == 0.0 for event in exchange.events)
    assert all(
        Decimal(value) == 0
        for event in exchange.events
        for value in event["fee_components"].values()
    )


@pytest.mark.parametrize("price,cash", [(0.06, 6.0), (3.35, 335.0)])
def test_original_raw_solver_and_native_fill_share_the_exact_zero_fee_boundary(
    tmp_path,
    market,
    native,
    price,
    cash,
):
    from qlib.backtest.position import Position

    case, controls, quotes, _ = price_inputs(market, tmp_path, price)
    view = OriginalRawPriceView(controls, quotes, case.sessions)
    fees = zero_schedule()
    assert (
        view.affordable(
            case.codes[0],
            case.days[1],
            raw_limit=100,
            cash_limit=cash,
            fees=fees,
            fee_session=case.sessions[1],
        )
        == 100
    )
    assert (
        view.affordable(
            case.codes[0],
            case.days[1],
            raw_limit=100,
            cash_limit=math.nextafter(cash, -math.inf),
            fees=fees,
            fee_session=case.sessions[1],
        )
        == 0
    )
    exchange = zero_exchange(case, native, raw_price_view=view)
    position = Position(cash=cash)
    start(exchange, case, position, 1)
    value, fee, actual_price = exchange.deal_order(
        order(case, offset=1, budget=cash), position=position
    )
    assert (value, fee, actual_price) == (cash, 0.0, price)
    assert position.get_cash() == 0.0
    assert exchange.events[-1]["raw_shares"] == 100
    assert exchange.ledger.quantity(case.codes[0]) == 100
    view.verify_unchanged(view.quotes())


def test_native_account_executor_and_portfolio_record_the_zero_fee_path(market):
    case = market()
    contract = software_contract(
        fees=zero_schedule(), native_source_sha256=native_source_fingerprint()
    )
    output = case.root / "zero-fee-native-output"
    result = run_personal_portfolio(
        provider_root=case.provider,
        calendar=case.sessions,
        execution_sessions=case.sessions[1:13],
        instruments=case.codes,
        quotes=case.quotes,
        scores=case.scores,
        eligibility=case.eligibility,
        themes=case.themes,
        contract=contract,
        output=output,
    )
    saved_contract = json.loads((output / "contract.json").read_text())
    assert saved_contract["contract_id"] == contract.identity
    assert saved_contract["fees"]["schema_version"] == SCHEMA
    assert saved_contract["fees"]["fee_mode"] == FEE_MODE
    events = json.loads((output / "execution-orders.json").read_text())["orders"]
    positions = json.loads((output / "positions.json").read_text())["positions"]
    accounting = json.loads((output / "accounting.json").read_text())
    assert events and any(event["raw_shares"] > 0 for event in events)
    assert all(event["fee"] == 0.0 and event["cash_after"] >= 0 for event in events)
    assert all(
        Decimal(value) == 0 for event in events for value in event["fee_components"].values()
    )
    assert all(row["cash"] >= 0 and len(row["holdings"]) <= 5 for row in positions)
    assert result["engine_account_initializations"] == 1
    assert result["final_nav"] == pytest.approx(30000.0)
    assert accounting["cash_shares_nav_cost_turnover_reconciled"] is True
    assert result["trained_or_predicted"] is False
    assert result["personal_economic_admission"] is False
