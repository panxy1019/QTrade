"""One personal software-validation account using native Qlib daily execution.

This entry consumes fixed scores. It does not train, enqueue research, admit a
model/account, connect a broker, change ACTIVE, or start a service.
"""

from __future__ import annotations

from decimal import Decimal
from datetime import date
import hashlib
from importlib import import_module
import math
from pathlib import Path
from typing import Any

from .contract import PersonalContract, mainboard_code
from .exchange import FifoLedger, build_exchange_class, personal_order
from .fees import affordable_raw_shares, require
from .holdings import HoldingAudit, HoldingPolicy
from .risk import RiskState
from .source_controls import SourceControlRejected

THEME_BUDGET_MODES = ("STRICT_ASOF_THEME_EVIDENCE", "C0_UNKNOWN_ALL_NAMES_CORRELATED")


def mainboard_eligible(code: str, decision_session: str, record: dict[str, Any] | None) -> bool:
    if type(record) is not dict:
        return False
    try:
        valid_clock = (type(record.get("asof_session")) is str
                       and date.fromisoformat(record["asof_session"]).isoformat() == record["asof_session"]
                       and date.fromisoformat(decision_session).isoformat() == decision_session)
    except (ValueError, TypeError):
        valid_clock = False
    return (mainboard_code(code) and valid_clock and record.get("board") == "MAIN_BOARD" and record.get("list_state") == "LISTED"
            and record.get("risk_warning") is False and record.get("initial_listing") is False
            and record.get("eligible") is True and type(record.get("asof_session")) is str
            and record["asof_session"] <= decision_session)


def _theme_labels(record: dict[str, Any] | None, session: str,
                  mode: str = "STRICT_ASOF_THEME_EVIDENCE") -> tuple[str, ...]:
    require(mode in THEME_BUDGET_MODES, "THEME_BUDGET_MODE")
    if mode == "C0_UNKNOWN_ALL_NAMES_CORRELATED":
        # This is one conservative risk bucket for the entire unknown portfolio,
        # never a claim about industry membership or historical diversification.
        return ("UNKNOWN_ALL_NAMES_FULLY_CORRELATED_RISK_BUCKET",)
    require(type(record) is dict and type(record.get("asof_session")) is str and
            record["asof_session"] <= session and type(record.get("labels")) in (list, tuple)
            and bool(record["labels"]) and all(type(label) is str and bool(label) for label in record["labels"]),
            "ASOF_THEME_EVIDENCE_REQUIRED")
    require(date.fromisoformat(record["asof_session"]).isoformat() == record["asof_session"]
            and date.fromisoformat(session).isoformat() == session, "ASOF_THEME_CLOCK")
    return tuple(sorted(set(record["labels"])))


def build_strategy(*, contract: PersonalContract, scores: Any, quotes: Any,
                   eligibility: dict[tuple[str, str], dict[str, Any]],
                   themes: dict[tuple[str, str], dict[str, Any]],
                   exchange: Any, decisions: list[dict[str, Any]], valuation: Any = None,
                   theme_budget_mode: str = "STRICT_ASOF_THEME_EVIDENCE", action_evidence: Any = None,
                   settlement_evidence: Any = None,source_audit: Any = None,holding_policy: Any = None,
                   regulatory_guard: Any = None) -> Any:
    Base = import_module("qlib.contrib.strategy.signal_strategy").BaseSignalStrategy
    TradeDecisionWO = import_module("qlib.backtest.decision").TradeDecisionWO

    class PersonalFiveStockStrategy(Base):
        def generate_trade_decision(self, execute_result: Any = None) -> Any:
            step = self.trade_calendar.get_trade_step()
            start, end = self.trade_calendar.get_step_time(step)
            prior, _ = self.trade_calendar.get_step_time(step, shift=1)
            session, signal_session = str(start.date()), str(prior.date())
            current = self.trade_position
            if source_audit is not None:
                held_halt=source_audit.before_session(session,current,action_evidence,getattr(exchange,'action_bridge',None),holding_policy)
                if held_halt:
                    exchange.risk_state.stop_new=True
                    if not exchange.risk_state.halted:
                        exchange.risk_state.reason='STALE_HELD_MARK_REQUIRES_HUMAN_RECONCILIATION'
            if settlement_evidence is not None:
                from .delisting import NativeSettlementBridge
                if getattr(exchange,"settlement_bridge",None) is None:
                    exchange.settlement_bridge = NativeSettlementBridge(current,exchange.ledger,settlement_evidence,
                        contract.native_source_sha256,list(exchange.ledger.offsets))
                exchange.settlement_bridge.begin_session(session)
            if action_evidence is not None:
                from .corporate_actions import EntitlementBook
                from .native_actions import NativeActionBridge
                if getattr(exchange,"action_bridge",None) is None:
                    exchange.action_bridge = NativeActionBridge(current,
                        EntitlementBook(action_evidence, list(exchange.ledger.offsets),
                                        price_basis="RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES"),
                        contract.native_source_sha256, quote_basis="RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES",
                        ledger=exchange.ledger)
                exchange.action_bridge.begin_session(session)
            exchange.begin_session(session, current)
            held = exchange.ledger.names()
            expired = {code:sum(lot.quantity for lot in exchange.ledger.lots[code]
                if exchange.ledger.offsets[session]-exchange.ledger.offsets[lot.entry_session] >= contract.normal_max_holding_sessions)
                for code in held}
            expired = {code:qty for code,qty in expired.items() if qty}
            row: dict[str, Any] = {"session": session, "signal_session": signal_session,
                                   "contract_id": contract.identity, "held_names": sorted(held),
                                   "cash_basis": "PRIOR_CONFIRMED_CASH_NO_PLANNED_SELL_PROCEEDS",
                                   "risk_accepts_new": exchange.risk_state.accepts_new_risk,
                                   "rebalance": step % contract.rebalance_sessions == 0,
                                   "reserved_names": sorted(set(exchange.reservations.values())),
                                   "normal_max_exit_due_raw":expired,
                                   "orders": [], "exclusions": []}
            if regulatory_guard is not None:
                require(exchange.regulatory_guard is regulatory_guard, "REGULATORY_STRATEGY_EXCHANGE_BINDING")
                row.update(regulatory_guard_id=regulatory_guard.identity, regulatory_checks=[],
                           regulatory_ranked_mainboard_candidates=[])
            decisions.append(row)
            # Risk exits are evaluated every daily session, including non-rebalance
            # days, and bypass the normal five-day minimum while retaining T+1.
            risk_exit = exchange.risk_state.halted
            if not risk_exit and not row["rebalance"] and not expired:
                return TradeDecisionWO([], self)
            try:
                prior_scores = scores.xs(prior.normalize(), level="datetime")
            except KeyError:
                prior_scores = None
            if prior_scores is None and not risk_exit and not expired:
                row["exclusions"].append({"reason": "NO_PRIOR_SIGNAL"})
                return TradeDecisionWO([], self)
            regular_rebalance = row["rebalance"] and prior_scores is not None and not risk_exit
            ranked = [] if not regular_rebalance else sorted(
                [(str(code), float(score)) for code, score in prior_scores.items() if math.isfinite(float(score))],
                key=lambda pair: (-pair[1], pair[0]))
            regulatory_blocked = set()
            if regulatory_guard is not None:
                candidates = [code for code, _ in ranked if mainboard_code(code)]
                row["regulatory_ranked_mainboard_candidates"] = candidates
                row["regulatory_checks"] = regulatory_guard.candidates(candidates, session)
                regulatory_blocked = {r["instrument"] for r in row["regulatory_checks"] if r["blocked"]}
            eligible: list[str] = []
            labels: dict[str, tuple[str, ...]] = {}
            for code, _ in ranked:
                # A warning prevents new exposure. It does not create an exit or
                # remove an existing holding's RAW FIFO, age or occupied slot.
                if code in regulatory_blocked and code not in held:
                    row["exclusions"].append({"instrument": code, "reason": "REGULATORY_RISK_NEW_BUY"})
                    continue
                if (getattr(exchange,"settlement_bridge",None) is not None and
                        code in exchange.settlement_bridge.converted_names):
                    row["exclusions"].append({"instrument":code,"reason":"FINAL_CASH_CANCELLED_SECURITY"})
                    continue
                if not mainboard_eligible(code, signal_session, eligibility.get((signal_session, code))):
                    row["exclusions"].append({"instrument": code, "reason": "MAINBOARD_ASOF_PERMISSION"})
                    continue
                try:
                    labels[code] = _theme_labels(themes.get((signal_session, code)), signal_session, theme_budget_mode)
                except ValueError:
                    row["exclusions"].append({"instrument": code, "reason": "THEME_ASOF_UNKNOWN"})
                    continue
                eligible.append(code)
            desired = set(eligible[:contract.topk]) if regular_rebalance else held
            row["score_selected_before_affordability"] = sorted(desired) if regular_rebalance else []
            prior_marks: dict[str, tuple[float, float]] = {}
            planning_marks, planning_stale = ({}, []) if valuation is None else valuation.planning_marks(
                current, prior.normalize(), held | desired)
            stale_codes = {item["instrument"] for item in planning_stale}
            if planning_stale:
                row["confirmed_halt_planning_marks"] = planning_stale
            for code in held | (desired if exchange.risk_state.accepts_new_risk else set()):
                mark, factor = (float(quotes.loc[(code, prior.normalize()), field])
                                for field in ("$close", "$factor"))
                if action_evidence is not None and code in held:
                    # An ex-date reference adjustment is an explicit action
                    # calculation, not an observed quote or new buying power.
                    mark = float(current.get_stock_price(code))
                if code in stale_codes:
                    mark = float(planning_marks[code])
                    if not math.isfinite(factor) or factor <= 0:
                        factor = exchange.ledger.factors[code]
                require(math.isfinite(mark) and mark > 0 and math.isfinite(factor) and factor > 0,
                        "PRIOR_DECISION_MARK_REQUIRED")
                prior_marks[code] = (mark, factor)
            orders = []
            exit_names = held if risk_exit else (held-desired)|set(expired)
            for code in sorted(exit_names):
                age = 1 if risk_exit else (contract.normal_min_holding_sessions if code not in desired else contract.normal_max_holding_sessions)
                amount = exchange.ledger.sellable(code, session, age)
                if not amount:
                    continue
                factor = prior_marks[code][1]
                order = personal_order(order_id=f"{session}:SELL:{code}", code=code, raw_shares=amount,
                                       prior_factor=factor, direction=0, start=start, end=end,
                                       cash_budget=0.0, max_raw_buy_price=0.0)
                order.personal_minimum_age = age
                order.personal_exit_reason = "RISK" if risk_exit else ("NORMAL_MAX_HOLDING_AGE" if age == 20 else "RANK_REPLACEMENT")
                orders.append(order)
            if not exchange.risk_state.accepts_new_risk or not regular_rebalance:
                row["orders"] = [order.personal_id for order in orders]
                return TradeDecisionWO(orders, self)
            held_values = {code: float(current.get_stock_amount(code)) * prior_marks[code][0] for code in held}
            bonus_values = dict(getattr(current,"bonus_receivable_values",lambda:{})())
            dividend_receivable = float(getattr(current,"dividend_receivable_cny",0))
            settlement_receivable = float(getattr(current,"settlement_receivable_cny",0))
            total_equity_values = {code:held_values.get(code,0)+bonus_values.get(code,0)
                                   for code in set(held_values)|set(bonus_values)}
            cash = float(current.get_cash())
            nav = cash + math.fsum(total_equity_values.values()) + dividend_receivable + settlement_receivable
            gross_room = max(float(Decimal(contract.risk.gross_equity_cap)) * nav - math.fsum(total_equity_values.values()), 0.0)
            slot_budget = float(Decimal(contract.risk.gross_equity_cap)) * nav / contract.topk
            theme_values: dict[str, float] = {}
            for code, value in total_equity_values.items():
                labels[code] = _theme_labels(themes.get((signal_session, code)), signal_session, theme_budget_mode)
                for label in labels[code]:
                    theme_values[label] = theme_values.get(label, 0.0) + value
            exchange.configure_buy_limits(prior_nav=nav, prior_held_values=held_values,
                                          theme_labels=labels,bonus_receivable_values=bonus_values,
                                          dividend_receivable_cny=dividend_receivable,
                                          settlement_receivable_cny=settlement_receivable)
            # Planned sells release neither cash, exposure nor names. A successful
            # sell can create a slot for a later decision; a failed sell never does.
            for code in eligible[:contract.topk]:
                if code in regulatory_blocked or code in held or code in bonus_values:
                    continue
                order_id = f"{session}:BUY:{code}"
                if not exchange.reserve_buy(order_id, code):
                    row["exclusions"].append({"instrument": code, "reason": "HELD_OR_RESERVED_NAME_LIMIT"})
                    continue
                mark, factor = prior_marks[code]
                theme_room = min(max(float(Decimal(contract.risk.correlated_theme_cap)) * nav - theme_values.get(label, 0.0), 0.0)
                                 for label in labels[code])
                budget = min(cash, gross_room, slot_budget, float(Decimal(contract.risk.single_stock_cap)) * nav, theme_room)
                raw_limit = max(0, math.floor(budget / (mark / factor)))
                raw = (exchange.raw_price_view.affordable(code,prior,raw_limit=raw_limit,cash_limit=budget,
                    fees=contract.fees,fee_session=session,field='$close') if exchange.raw_price_view is not None else
                    affordable_raw_shares(raw_limit=raw_limit,factor=factor,normalized_price=mark,
                        cash_limit=budget,fees=contract.fees,session=session))
                if not raw:
                    exchange.cancel_buy(order_id)
                    row["exclusions"].append({"instrument": code, "reason": "PRIOR_RAW_LOT_AND_FEES_UNAFFORDABLE"})
                    continue
                planned_notional = (exchange.raw_price_view.notional(code,prior,raw,field='$close')
                    if exchange.raw_price_view is not None else Decimal(str(raw/factor*mark)))
                planned_value = float(planned_notional)
                planned_fee = float(contract.fees.calculate(planned_notional, 1, session)["total"])
                orders.append(personal_order(order_id=order_id, code=code, raw_shares=raw, prior_factor=factor,
                                             direction=1, start=start, end=end, cash_budget=budget,
                                             max_raw_buy_price=mark / factor * (1 + float(Decimal(contract.max_buy_gap_fraction)))))
                cash -= planned_value + planned_fee
                gross_room -= planned_value
                for label in labels[code]:
                    theme_values[label] = theme_values.get(label, 0.0) + planned_value
            row.update(prior_nav=nav, prior_cash=float(current.get_cash()),
                       orders=[order.personal_id for order in orders])
            return TradeDecisionWO(orders, self)

    return PersonalFiveStockStrategy(signal=scores, risk_degree=float(Decimal(contract.risk.gross_equity_cap)))


def _write(path: Path, value: Any) -> None:
    import json
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def run_personal_portfolio(*, provider_root: Path, calendar: list[str], execution_sessions: list[str],
                           instruments: list[str], quotes: Any, scores: Any,
                           eligibility: dict[tuple[str, str], dict[str, Any]],
                           themes: dict[tuple[str, str], dict[str, Any]],
                           contract: PersonalContract, output: Path,
                           holding_policy: HoldingPolicy | None = None,
                           valuation_controls: Any = None,
                           theme_budget_mode: str = "STRICT_ASOF_THEME_EVIDENCE",
                           cash_action_evidence: Any = None, action_evidence: Any = None,
                           settlement_evidence: Any = None,source_controls: Any = None,
                           regulatory_evidence: Any = None) -> dict[str, Any]:
    """Real Exchange/SimulatorExecutor/Account software fixture, no model fit.

    Accepted outputs explicitly carry no data, model, personal-economic or PAPER
    admission. A separate S2/experiment/Recorder admission must precede research.
    """
    import numpy as np
    import pandas as pd
    require(cash_action_evidence is None or action_evidence is None,"ONE_ACTION_EVIDENCE_REQUIRED")
    actions = action_evidence if action_evidence is not None else cash_action_evidence
    if cash_action_evidence is not None:
        require(all(event.action_type == "CASH_DIVIDEND" for event in cash_action_evidence.events),
                "LEGACY_CASH_ACTION_ENTRY_CASH_ONLY")
    import os
    from qtrade.research import factor_long_backtest as accounting
    from qtrade.research import factor_strategy_backtest as original
    from qtrade.research.combinatorial_native import _ValuationAudit
    from qtrade.research.general_research_jobs import plain_path

    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_ENV_MUST_REMAIN_FALSE")
    require(theme_budget_mode in THEME_BUDGET_MODES, "THEME_BUDGET_MODE")
    provider_root = plain_path(str(provider_root))
    output = plain_path(str(output), exists=False)
    source_root = Path(__file__).resolve().parents[4]
    require(all(not output.is_relative_to(root) and not root.is_relative_to(output)
                for root in (provider_root, source_root)), "OUTPUT_OVERLAPS_RETAINED_INPUT")
    require(calendar == sorted(set(calendar)) and bool(execution_sessions) and
            execution_sessions == sorted(set(execution_sessions)), "EXPLICIT_EXECUTION_CALENDAR")
    offsets = [calendar.index(session) for session in execution_sessions]
    require(offsets[0] > 0 and offsets == list(range(offsets[0], offsets[-1] + 1)), "CONTIGUOUS_EXECUTION_SESSIONS")
    require(instruments == sorted(set(instruments)) and bool(instruments), "INSTRUMENTS")
    regulatory_guard = None
    if regulatory_evidence is not None:
        from .regulatory_risk import RegulatoryGuard
        regulatory_guard = RegulatoryGuard(regulatory_evidence, calendar, execution_sessions)
    source_audit=None
    if source_controls is not None:
        from .source_controls import FixedSourceControls
        require(type(source_controls) is FixedSourceControls,'SOURCE_CONTROL_TYPE')
        source_audit=source_controls.bind(calendar,instruments,quotes,eligibility,execution_sessions)
    require(scores.index.names == ["datetime", "instrument"] and not scores.index.has_duplicates
            and np.isfinite(scores.to_numpy(dtype=float)).all(), "FIXED_SCORE_GRID")
    require(quotes.index.names == ["instrument", "datetime"] and not quotes.index.has_duplicates,
            "QUOTE_GRID")
    Exchange = build_exchange_class(contract)
    require(not output.exists(), "OUTPUT_MUST_BE_NEW")
    # The process-global provider is intentionally one provider per test process.
    import_module("qlib").init(provider_uri=str(provider_root), region="cn", kernels=1,
                              expression_cache=None, dataset_cache=None)
    quote_days = calendar[offsets[0] - 1:offsets[-1] + 1]
    grid = pd.MultiIndex.from_product([instruments, pd.to_datetime(quote_days)], names=["instrument", "datetime"])
    quotes = quotes.reindex(grid)
    original.validate_quotes(quotes, instruments, quote_days)
    if actions is not None:
        from .corporate_actions import ActionEvidence
        require(type(actions) is ActionEvidence and
                (quotes["$factor"].dropna() == 1.0).all(), "RAW_CASH_ACTION_SOURCE_AND_FACTOR_REQUIRED")
        actions.verify_unchanged()
        for event in actions.events:
            event.validate(calendar)
    if settlement_evidence is not None:
        from .delisting import SettlementEvidence
        require(type(settlement_evidence) is SettlementEvidence and (quotes["$factor"].dropna() == 1.0).all(),
                "RAW_SETTLEMENT_SOURCE_AND_FACTOR_REQUIRED")
        settlement_evidence.verify_unchanged()
        for event in settlement_evidence.events:
            event.validate(calendar)
            require(actions is None or not any(e.instrument == event.instrument and e.action_type == "BONUS_SHARES" and
                    e.record_session <= event.conversion_session <= e.credit_session for e in actions.events),
                    "DELISTING_PENDING_BONUS_RIGHTS_UNSUPPORTED")
    observed = import_module("qlib.data").D.features(instruments, original.QUOTE_FIELDS,
                                                     start_time=quote_days[0], end_time=quote_days[-1])
    observed = observed.reorder_levels(["instrument", "datetime"]).reindex(grid)
    require(np.array_equal(observed[original.QUOTE_FIELDS].to_numpy(), quotes[original.QUOTE_FIELDS].to_numpy(), equal_nan=True),
            "PROVIDER_QUOTE_BYTES")
    raw_price_view = None
    if source_controls is not None:
        from .raw_price_precision import OriginalRawPriceView
        raw_price_view = OriginalRawPriceView(source_controls, quotes, quote_days)
        quotes = raw_price_view.quotes()
    output.mkdir(parents=True)
    if raw_price_view is not None:
        _write(output/'raw-price-precision.json', {**raw_price_view.descriptor(), 'price_precision_id':raw_price_view.identity,
            'source_sha256':raw_price_view.source_sha256()})
    ledger = FifoLedger(calendar)
    risk = RiskState(contract.risk, contract.initial_cash_cny)
    if source_controls is not None and holding_policy is not None:
        original_controls=source_controls.valuation_controls(quote_days)
        require(valuation_controls is None or valuation_controls.equals(original_controls),'SOURCE_CONTROL_VALUATION_BINDING')
        valuation_controls=original_controls
    require(holding_policy is not None or valuation_controls is None, "HOLDING_POLICY_REQUIRED_WITH_CONTROLS")
    valuation = (_ValuationAudit({"calendar": calendar}, quotes, "STRICT_OBSERVED")
                 if holding_policy is None else HoldingAudit(calendar, quotes, valuation_controls, holding_policy, risk))
    exchange = Exchange(ledger=ledger, risk_state=risk, raw_price_view=raw_price_view, regulatory_guard=regulatory_guard,
                        start_time=quote_days[0], end_time=quote_days[-1],
                        codes=instruments, subscribe_fields=original.QUOTE_FIELDS, freq="day", deal_price="open",
                        trade_unit=100, limit_threshold=("$buy_block", "$sell_block"),
                        volume_threshold=("cum", "$capacity"), open_cost=0.0, close_cost=0.0,
                        min_cost=0.0, impact_cost=0.0)
    exchange.source_audit=source_audit
    decisions: list[dict[str, Any]] = []
    strategy = build_strategy(contract=contract, scores=scores, quotes=quotes, eligibility=eligibility,
                              themes=themes, exchange=exchange, decisions=decisions,
                              valuation=valuation if holding_policy is not None else None,
                              theme_budget_mode=theme_budget_mode, action_evidence=actions,
                              settlement_evidence=settlement_evidence,source_audit=source_audit,holding_policy=holding_policy,
                              regulatory_guard=regulatory_guard)
    Executor = import_module("qlib.backtest.executor").SimulatorExecutor

    class AuditedNativeExecutor(Executor):
        def _collect_data(self, trade_decision: Any, level: int = 0) -> Any:
            result, details = super()._collect_data(trade_decision, level)
            day, _ = self.trade_calendar.get_step_time()
            if source_audit is not None:
                source_audit.before_close(str(day.date()),self.trade_account.current_position,
                                          getattr(exchange,'action_bridge',None),exchange.events)
            if actions is not None:
                exchange.action_bridge.mark_bonus_receivables(str(day.date()),quotes,day)
                exchange.action_bridge.record_close(str(day.date()))
            valuation.mark(self.trade_account.current_position, day)
            snapshot = valuation.snapshots[str(day.date())]
            if actions is not None or settlement_evidence is not None:
                receivable = float(self.trade_account.current_position.dividend_receivable_cny)
                bonus_position = self.trade_account.current_position
                bonus_value = math.fsum(bonus_position.bonus_receivable_values().values())
                snapshot["dividend_receivable_cny"] = receivable
                snapshot.update(bonus_receivable_shares=dict(bonus_position.bonus_receivable_shares),
                                bonus_receivable_prices=dict(bonus_position.bonus_receivable_prices),
                                bonus_receivable_value_cny=bonus_value)
                settlement_value = float(bonus_position.settlement_receivable_cny)
                snapshot["settlement_receivable_cny"] = settlement_value
                snapshot["net_asset_value"] += receivable+bonus_value+settlement_value
            exchange.assert_native_position(self.trade_account.current_position, str(day.date()))
            if raw_price_view is not None:
                snapshot['holdings'] = raw_price_view.canonical_holdings(str(day.date()),snapshot['holdings'],
                    {code:ledger.quantity(code) for code in ledger.names()})
            risk.observe(str(day.date()), str(snapshot["net_asset_value"]))
            return result, details

    try:
        position_kwargs = {}
        if actions is not None or settlement_evidence is not None:
            from .native_actions import NativeRawPosition
            position_kwargs["pos_type"] = NativeRawPosition
        report, positions = import_module("qlib.contrib.evaluate").backtest_daily(
            start_time=execution_sessions[0], end_time=execution_sessions[-1], strategy=strategy,
            account=float(Decimal(contract.initial_cash_cny)),
            benchmark=pd.Series(0.0, index=pd.to_datetime(execution_sessions)),
            exchange_kwargs={"exchange": exchange},
            executor=AuditedNativeExecutor(time_per_step="day", generate_portfolio_metrics=True, trade_type="serial"),
            **position_kwargs)
    except SourceControlRejected as error:
        risk.halt(error.context['reason'])
        failure={'state':'REJECTED','reason':error.context['reason'],'context':error.context,'metrics':None,
                 'accepted_nav':None,'personal_economic_admission':False}
        _write(output/'rejection.json',failure)
        return failure
    except original.HeldMarkUnavailable as error:
        failure = {"state": "REJECTED", "reason": "HELD_MARK_UNAVAILABLE", "context": error.context,
                   "metrics": None, "accepted_nav": None, "personal_economic_admission": False}
        _write(output / "rejection.json", failure)
        return failure
    except Exception as error:
        risk.halt("EXECUTION_OR_ACCOUNTING_FAILURE")
        _write(output / "failure.json", {"state": "FAILED", "error_type": type(error).__name__,
                                         "error": str(error), "accepted_nav": None})
        raise
    finally:
        completed=[row['session'] for row in risk.observations]
        if raw_price_view is not None:
            _write(output/'raw-share-mapping.json',raw_price_view.share_mapping_receipt(completed))
        _write(output/'completed-close-prefix.json',{
            'native_completed_closes_only':True,
            'positions':[valuation.snapshots[day] for day in completed],
            'full_period_nav':None,'full_period_metrics':None,'personal_economic_admission':False,
            'orders_may_include_a_later_incomplete_session':True})
        if source_audit is not None:_write(output/'source-control-audit.json',source_audit.report())
        _write(output / "contract.json", {**contract.descriptor(), "contract_id": contract.identity})
        _write(output / "execution-orders.json", {"orders": exchange.events})
        _write(output / "decisions.json", {"decisions": decisions})
        if regulatory_guard is not None:
            _write(output / "regulatory-risk-audit.json", regulatory_guard.report())
        _write(output / "risk.json", {"observations": risk.observations})
        if holding_policy is not None:
            _write(output / "valuation-audit.json", {**valuation.summary(), "days": valuation.days})
        if actions is not None and getattr(exchange,"action_bridge",None) is not None:
            _write(output / "action-transitions.json", {"transitions":exchange.action_bridge.receipts,
                "action_evidence_sha256":actions.expected_sha256,
                "bonus_mark_receipts":exchange.action_bridge.bonus_mark_receipts,
                "price_basis":"RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES"})
        if settlement_evidence is not None and getattr(exchange,"settlement_bridge",None) is not None:
            _write(output/"settlement-transitions.json",{"transitions":exchange.settlement_bridge.receipts,
                "evidence_sha256":settlement_evidence.expected_sha256})
    snapshots = [valuation.snapshot(position, day) for day, position in positions.items()]
    if raw_price_view is not None:raw_price_view.verify_unchanged(quotes)
    if source_audit is not None:source_audit.reconcile(snapshots,exchange.events)
    regulatory_receipt = None
    if regulatory_guard is not None:
        from .regulatory_risk import reconcile_regulatory_risk
        regulatory_receipt = reconcile_regulatory_risk(output, regulatory_evidence, calendar, execution_sessions)
        _write(output / "regulatory-risk-reconciliation.json", regulatory_receipt)
    if actions is None and settlement_evidence is None:
        audit = accounting.audit_accounting(report, snapshots, exchange.events, float(Decimal(contract.initial_cash_cny)))
    else:
        from .native_actions import audit_cash_action_accounting
        action_arguments = {} if settlement_evidence is None else {"settlement_bridge":exchange.settlement_bridge}
        audit = audit_cash_action_accounting(report,snapshots,exchange.events,getattr(exchange,"action_bridge",None),
                                             float(Decimal(contract.initial_cash_cny)),**action_arguments)
    for row in snapshots:
        require(row["cash"] >= 0 and len(row["holdings"]) <= 5, "DAILY_CASH_AND_NAMES")
    report.to_parquet(output / "report.parquet")
    _write(output / "positions.json", {"positions": snapshots})
    _write(output / "accounting.json", audit)
    sources = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
               for path in Path(__file__).parent.glob("*.py") if path.name in
               {"contract.py", "fees.py", "risk.py", "exchange.py", "portfolio.py"}}
    _write(output / "fifo.json", {"closed": ledger.closed, "right_censored": ledger.terminal(execution_sessions[-1]),
                                 "action_credits":ledger.action_credits})
    result = {"schema_version": "qtrade.personal-native-software-validation.v1",
              "state": "COMPLETE_SOFTWARE_VALIDATION_ONLY", "contract_id": contract.identity,
              "initial_cash": float(Decimal(contract.initial_cash_cny)), "final_nav": float(report.iloc[-1]["account"]),
              "continuous_native_backtest_calls": 1, "engine_account_initializations": 1,
              "normal_maximum_holding_exit_attempt_sessions":20,"daily_expiry_retry_implemented":True,
              "orders": len(exchange.events), "fees_cny": audit["total_fees"],
              "cash_shares_nav_cost_turnover_reconciled": True,
              "native_source_sha256": contract.native_source_sha256, "personal_source_sha256": sources,
              "personal_economic_admission": False, "trained_or_predicted": False,
              "account_or_live_authority": False, "live_trading_enabled": False,
              "limitations": ["SOFTWARE_FIXTURE_NOT_MARKET_ALPHA_OR_CERTIFIED_DATA_EVIDENCE",
                              "PER_EXECUTION_FILL_COMPONENT_HALF_UP_FEES_ONLY_NO_ORDER_DAY_GROUPING",
                              "STRICT_HELD_MARKS_NULL_ON_MISSING_NO_STALE_CARRY",
                              "ADJUSTED_SHARE_FACTOR_CHANGES_REJECTED_USE_EXPLICIT_RAW_ACTION_EVIDENCE",
                              "DAILY_OPEN_AND_CAPACITY_PROXY_NOT_AUCTION_QUEUE_OR_INTRADAY_STOP_GUARANTEE",
                              "DAILY_20_SESSION_EXIT_ATTEMPTS_BLOCKED_OR_LOCKED_POSITIONS_MAY_EXCEED_20"]}
    if source_audit is not None:
        result.update(held_source_checks_reconciled=True,source_controls_id=source_controls.identity,
                      source_control_audit_id=source_audit.report()['source_control_audit_id'])
        result['personal_source_sha256']['source_controls.py']=hashlib.sha256(Path(__file__).with_name('source_controls.py').read_bytes()).hexdigest()
        result.update(source_raw_price_precision_id=raw_price_view.identity,
                      source_raw_cent_prices_and_notional_verified=True)
        result.update(source_raw_share_mapping_verified=True,
                      source_raw_share_mapping_id=raw_price_view.share_mapping_receipt(completed)['raw_share_mapping_id'])
        result['personal_source_sha256']['raw_price_precision.py']=hashlib.sha256(Path(__file__).with_name('raw_price_precision.py').read_bytes()).hexdigest()
    if holding_policy is not None:
        result.update(schema_version="qtrade.personal-native-holding-validation.v1",
                      holding_policy=holding_policy.descriptor(), valuation_diagnostics=valuation.summary())
        result["limitations"] = [value for value in result["limitations"] if value != "STRICT_HELD_MARKS_NULL_ON_MISSING_NO_STALE_CARRY"]
        result["limitations"].append("CONFIRMED_HALT_RETAINED_NATIVE_MARK_PROXY_WITH_EXPLICIT_STALE_LIMITS")
        result["personal_source_sha256"]["holdings.py"] = hashlib.sha256(Path(__file__).with_name("holdings.py").read_bytes()).hexdigest()
    if theme_budget_mode != "STRICT_ASOF_THEME_EVIDENCE":
        result.update(theme_budget_mode=theme_budget_mode, actual_industry_membership_known=False)
        result["limitations"].append("C0_ALL_UNKNOWN_NAMES_SHARE_ONE_RISK_BUCKET_NO_THEME_MEMBERSHIP_OR_DIVERSIFICATION_CLAIM")
    if actions is not None:
        result.update(schema_version="qtrade.personal-native-cash-action-validation.v1",
                      cash_action_evidence_sha256=actions.expected_sha256,
                      corporate_action_information_mode=actions.information_mode,historical_pit_certified=False,
                      cash_action_native_position_and_account_integrated=True,
                      bonus_share_fifo_integration_implemented=True)
        if action_evidence is not None:
            result["schema_version"] = "qtrade.personal-native-actions-validation.v2"
        result["personal_source_sha256"]["native_actions.py"] = hashlib.sha256(Path(__file__).with_name("native_actions.py").read_bytes()).hexdigest()
        for name in ('corporate_actions.py','observed_sources.py'):
            result['personal_source_sha256'][name]=hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        result["limitations"].append("RAW_ACTIONS_WITH_EXPLICIT_TAX_AND_EXACT_RECORD_LOT_ALLOTMENT_NO_REAL_SOURCE_OR_TAX_CERTIFICATION")
    if settlement_evidence is not None:
        result.update(schema_version="qtrade.personal-native-final-cash-cancellation-validation.v1",
                      final_cash_cancellation_native_integrated=True,settlement_evidence_sha256=settlement_evidence.expected_sha256)
        result["personal_source_sha256"]["delisting.py"] = hashlib.sha256(Path(__file__).with_name("delisting.py").read_bytes()).hexdigest()
        result["limitations"].append("EXPLICIT_FINAL_NET_CASH_CANCELLATION_SOFTWARE_ONLY_NO_MARKET_DELISTING_COVERAGE_CERTIFICATION")
    for name,evidence in (("corporate_action_scope",actions),("settlement_scope",settlement_evidence)):
        account_scope = getattr(evidence,"account_scope",None)
        if account_scope is not None:
            result[name] = account_scope
            result["personal_source_sha256"]["account_scope.py"] = hashlib.sha256(Path(__file__).with_name("account_scope.py").read_bytes()).hexdigest()
    if regulatory_receipt is not None:
        result.update(schema_version="qtrade.personal-native-regulatory-risk-validation.v1",
                      regulatory_guard_id=regulatory_guard.identity,
                      regulatory_evidence_id=regulatory_evidence.identity,
                      regulatory_evidence_sha256=regulatory_evidence.expected_sha256,
                      regulatory_research_spec_sha256=regulatory_guard.descriptor()["research_spec_sha256"],
                      regulatory_material_kind=regulatory_evidence.material_kind,
                      regulatory_checks_reconciled=True, historical_pit_certified=False)
        result["personal_source_sha256"]["regulatory_risk.py"] = hashlib.sha256(Path(__file__).with_name("regulatory_risk.py").read_bytes()).hexdigest()
        result["limitations"].append("OBSERVED_HISTORY_REGULATORY_SOURCE_SCOPE_INCOMPLETE_NO_NEW_BUY_DENIAL_IS_NOT_CLEARANCE")
    _write(output / "summary.json", result)
    return result
