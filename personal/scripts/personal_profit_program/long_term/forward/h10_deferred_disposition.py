"""Prove the disposition and cash maturity of a pending H10 reference slot."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from audit_economic_h10_rows import cash_entitlements
from build_h10_panel import SLIP, SLOT, raw_ticks
from forward_pair_seal import digest
from label_endpoint_values import h10_values
from qtrade.research import dynamic_pool
from qtrade.research.personal.data_audit import _valid_basis
from qtrade.research.personal.delisting import SettlementEvidence
from qtrade.research.personal.source_controls import SourceControlAudit, SourceControlRejected, raw_quote_shard
from validate_forward_pair import SHANGHAI, instant, local_time, require, seal


SCHEMA = "qtrade.personal-profit-forward.h10-deferred-reference-slot.v1"
NOMINAL_BLOCKED = "KNOWN_H10_EXIT_CONSTRAINED"
NOMINAL_CASH_PENDING = "DIVIDEND_CREDIT_REQUIRES_LATER_ENDPOINT"
PENDING_NOMINAL_STATES = {NOMINAL_BLOCKED, NOMINAL_CASH_PENDING}
READY = "RECONCILED"
SKIP_REASONS = {"CONFIRMED_HALT", "RAW_OPEN_AT_SELL_LIMIT", "INSUFFICIENT_NATIVE_FULL_SLOT_CAPACITY"}
CENT = Decimal("0.01")


def settlement_evidence(reference, calendar, kind, inputs):
    """Use the native settlement contract only where its purpose admits it."""
    if reference is None:
        return None
    require(kind == "SYNTHETIC", "DEFERRED_NATIVE_FINAL_CASH_SOURCE_SOFTWARE_ONLY")
    path, pin = inputs.file(Path(reference["root"]) / "delisting-settlements.json", seal(reference["sha256"]))
    value = SettlementEvidence(path.parent, pin, calendar)
    for name, ref in value.files.items():
        inputs.file(path.parent / name, ref["sha256"], ref["bytes"])
    return value


def _publication_clock(event):
    clock = instant(event.system_observed_at)
    publication = getattr(event, "publication", None)
    if publication is not None:
        clock = max(clock, instant(publication.index_observed_at), instant(publication.notice_observed_at))
    return clock


class _ObservedPrefix:
    """Expose only visited, unmodified RAW rows to the native held-basis check."""

    def __init__(self, code):
        self.code = code
        self.rows = []
        self.offsets = {}

    def append(self, day, row):
        self.offsets[day] = len(self.rows)
        self.rows.append({**row, "date": day})

    def read_symbol(self, code):
        require(code == self.code, "DEFERRED_PREFIX_INSTRUMENT")
        return self.rows


def _witness(market, code, day):
    observation = market.quote(code, day)
    clock = observation.observed_at
    path = observation.capture_path
    witness = {"session": day, "source_path": path, "source_sha256": market.inputs.files.get(path),
               "observed_at": clock}
    if observation.reason or not (observation.raw and observation.row is not None and clock):
        return None, {**witness, "reason": observation.reason or "RAW_OPEN_CAPTURE_UNVERIFIED"}
    if not local_time(day, 9, 30) <= instant(clock) <= market.clock:
        return None, {**witness, "reason": "CAPTURE_CLOCK_OUTSIDE_POST_OPEN_OBSERVED_WINDOW"}
    require(witness["source_sha256"] is not None, "DEFERRED_CAPTURE_BYTE_PIN_REQUIRED")
    return observation.row, witness


def _halt(row):
    return (row["list_state"] == "LISTED" and row["candidate"] is True and row["tradestatus"] == "0"
            and all(dynamic_pool._number(row.get(name)) is None for name in dynamic_pool.PRICE_FIELDS))


def _tick(value):
    import numpy as np

    return int(raw_ticks(np.asarray([value], dtype="float64"))[0])


def _sell_state(prefix, shares):
    current = prefix.rows[-1]
    if _halt(current):
        return {"reason": "CONFIRMED_HALT", "open_raw_cny": None, "capacity_shares": 0}
    if current["list_state"] == "DELISTED":
        return {"reason": "FINAL_SETTLEMENT_SOURCE_REQUIRED", "open_raw_cny": None, "capacity_shares": None}
    opening, limit = _tick(current["open"]), _tick(current["limit_down"])
    if not opening or not limit or current["raw_valid"] is not True or current["tradestatus"] != "1":
        return {"reason": "RAW_SELL_OPEN_OR_LIMIT_UNVERIFIED", "open_raw_cny": None, "capacity_shares": None}
    rows = prefix.rows[-2:]
    require(len(rows) == 2, "DEFERRED_NATIVE_CAPACITY_REQUIRES_PREVIOUS_SESSION")
    values = raw_quote_shard(rows, [row["date"] for row in rows]).iloc[-1]
    capacity = int(values["$capacity"])
    details = {"open_raw_cny": str(Decimal(opening) / 100), "sell_lower_limit_raw_cny": str(Decimal(limit) / 100),
               "capacity_shares": capacity, "capacity_previous_session": rows[0]["date"]}
    if values["$sell_block"] == 1:
        return {**details, "reason": "RAW_OPEN_AT_SELL_LIMIT" if opening <= limit else "RAW_SELL_BLOCK_UNVERIFIED"}
    return {**details, "reason": "INSUFFICIENT_NATIVE_FULL_SLOT_CAPACITY" if capacity < shares else "EXECUTABLE_FULL_SLOT"}


def _cash_path(market, calendar, events, entry, exit_, shares):
    earned = [event for event in events if entry <= event.record_session < exit_]
    if any(event.action_type != "CASH_DIVIDEND" for event in earned):
        return None, {"reason": "STOCK_OR_UNDELIVERED_RIGHTS_REQUIRE_NATIVE_RECONCILIATION",
                      "event_ids": sorted(e.event_id for e in earned if e.action_type != "CASH_DIVIDEND")}
    if any(_publication_clock(event) > market.clock for event in earned):
        return None, {"reason": "CASH_ACTION_SOURCE_NOT_YET_OBSERVED"}
    end = max([exit_, *(event.credit_session for event in earned)])
    labels = cash_entitlements(earned, (), entry, end, shares)
    require("state" not in labels, "DEFERRED_NATIVE_CASH_COMPUTATION")
    lines = {line["event_id"]: line for line in labels["cash_entitlements"]}
    witnesses = []
    for event in sorted(earned, key=lambda event: (event.credit_session, event.event_id)):
        if event.credit_session > market.through:
            return None, {"reason": "CASH_CREDIT_SESSION_NOT_YET_OBSERVED", "pending_cash_credit_session": event.credit_session,
                          "event_ids": [event.event_id]}
        # Approved public cash terms mature only after the actual credit session
        # is observed. This is a reference-slot entitlement, not bank cash.
        known = _publication_clock(event)
        recognized = max((day for day in calendar if day <= known.astimezone(SHANGHAI).date().isoformat()),
                         default=calendar[0])
        event_end = max(event.credit_session, recognized)
        credit = market.session_proof(event.credit_session)
        maturity = market.session_proof(event_end)
        if credit["state"] != "OBSERVED" or maturity["state"] != "OBSERVED":
            return None, {"reason": "CASH_CREDIT_OR_RECOGNITION_SESSION_UNVERIFIED", "pending_cash_credit_session": event_end,
                          "event_ids": [event.event_id], "market_witnesses": [credit, maturity]}
        witnesses.append({**lines[event.event_id], "action_source": event.source,
                          "action_source_available_at": known.isoformat(), "resolved_through_session": event_end,
                          "credit_session_witness": credit, "recognition_session_witness": maturity})
    return witnesses, None


def reconcile_deferred_slot(market, calendar, fees, gap, action_evidence, nominal, *,
                            kind, final_settlement=None):
    """Return additional evidence while retaining the frozen nominal row verbatim."""
    require(kind in {"REAL", "SYNTHETIC"} and (final_settlement is None or kind == "SYNTHETIC"),
            "DEFERRED_EVIDENCE_SCOPE")
    nominal_state = nominal["state"]
    require(nominal_state in PENDING_NOMINAL_STATES and nominal["value"] is None
            and type(nominal["entered_shares"]) is int and nominal["entered_shares"] > 0
            and nominal["entered_shares"] % 100 == 0, "DEFERRED_REQUIRES_PENDING_NOMINAL_SLOT")
    code, signal, entry, target = (nominal[key] for key in
                                   ("instrument", "signal_session", "entry_session", "nominal_endpoint_session"))
    require(calendar == sorted(set(calendar)), "DEFERRED_APPROVED_CALENDAR_ORDER")
    offsets = {day: index for index, day in enumerate(calendar)}
    require(offsets[signal] + 1 == offsets[entry] and offsets[entry] + 10 == offsets[target]
            and target <= market.through and market.through in offsets, "DEFERRED_FROZEN_OFFICIAL_ENDPOINT")
    nominal_keys = ("signal_session", "entry_session", "nominal_endpoint_session", "frozen_raw_close", "frozen_source_ready_at")
    initial = {key: nominal[key] for key in nominal_keys}
    h10_values(market, {(entry, code): initial}, calendar, fees, gap, action_evidence)
    require(all(initial[key] == nominal[key] for key in
                ("state", "value", "entered_shares", "planned_shares", "pending_cash_credit_session")),
            "DEFERRED_NOMINAL_TRAINING_DEFINITION_MISMATCH")
    shares = initial["entered_shares"]
    term_pin = getattr(action_evidence, "expected_sha256", None)
    body = {"schema_version": SCHEMA, "evidence_kind": kind, "instrument": code, "signal_session": signal,
            "entry_session": entry, "nominal_endpoint_session": target,
            "nominal_state": nominal_state, "nominal_value": None, "entered_raw_shares": shares,
            "market_manifest_sha256": market.pin, "action_terms_sha256": term_pin,
            "slot_cny": str(SLOT), "slippage_bps_per_side": int(SLIP * 10000), "attempts": [],
            "holding_evidence": []}

    def finish(state, **details):
        record = {**body, "state": state, "resolved_through_session": None, **details}
        return {**record, "disposition_id": digest(record)}

    if action_evidence is None:
        return finish("WAITING", reason="ACCEPTED_CORPORATE_ACTION_EVIDENCE_REQUIRED")
    action_evidence.verify_unchanged()
    events = [event for event in action_evidence.events if event.instrument == code]
    final = None
    if nominal_state == NOMINAL_BLOCKED and final_settlement is not None:
        final = next((event for event in final_settlement.events if event.instrument == code), None)
    if final is not None and final.conversion_session <= target:
        return finish("WAITING", reason="FINAL_CONVERSION_PRECEDES_DEFERRED_WINDOW", blocked_session=final.conversion_session)
    path = _ObservedPrefix(code)
    audit = SourceControlAudit(path, calendar[offsets[entry]:offsets[market.through] + 1])
    audit.action_evidence = action_evidence
    terminal = None
    for day in calendar[offsets[signal]:offsets[market.through] + 1]:
        if final is not None and final.conversion_session == day and day > target:
            witness = market.session_proof(day)
            if witness["state"] != "OBSERVED" or instant(final.system_observed_at) > market.clock:
                return finish("WAITING", reason="FINAL_CONVERSION_OBSERVATION_REQUIRED", final_conversion_witness=witness)
            terminal = {"kind": "NATIVE_FINAL_CASH_CANCELLATION", "session": day, "source_witness": witness,
                        "final_cash_source_sha256": final_settlement.expected_sha256,
                        "event_id": final.event_id, "cash_credit_session": final.cash_credit_session}
            break
        row, witness = _witness(market, code, day)
        if row is None:
            return finish("WAITING", reason=witness["reason"], blocked_session=day, blocking_witness=witness)
        path.append(day, row)
        if day == signal:
            if not _valid_basis(row) or instant(witness["observed_at"]) > instant(nominal["frozen_source_ready_at"]):
                return finish("WAITING", reason="FROZEN_SIGNAL_PRICE_OR_CLOCK_UNVERIFIED", blocked_session=day)
            body["holding_evidence"].append(witness)
            continue
        on_ex = [event for event in events if event.ex_session == day]
        if any(_publication_clock(event) > market.clock for event in on_ex):
            return finish("WAITING", reason="CORPORATE_ACTION_NOT_YET_OBSERVED", blocked_session=day)
        if _halt(row):
            if on_ex:
                return finish("WAITING", reason="HELD_SOURCE_HALTED_ACTION_UNSUPPORTED", blocked_session=day,
                              event_ids=[event.event_id for event in on_ex])
        elif row["list_state"] == "DELISTED":
            if day < target:
                return finish("WAITING", reason="FINAL_SETTLEMENT_SOURCE_REQUIRED", blocked_session=day,
                              blocking_witness=witness)
        elif nominal_state == NOMINAL_BLOCKED:
            # A nominal cash-pending sale has already proved holding basis and
            # ex-date reference in the frozen H10 kernel above.
            try:
                basis = audit._check(code, day, "DEFERRED_REFERENCE_SLOT")
            except SourceControlRejected as error:
                return finish("WAITING", reason=error.context["reason"], blocked_session=day, blocking_witness=witness)
            witness = {**witness, "source_basis": basis}
        body["holding_evidence"].append(witness)
        if day < target:
            continue
        attempt = {**witness, **_sell_state(path, shares)}
        body["attempts"].append(attempt)
        reason = attempt["reason"]
        if nominal_state == NOMINAL_CASH_PENDING:
            if reason != "EXECUTABLE_FULL_SLOT":
                return finish("WAITING", reason="NOMINAL_EXECUTABLE_OPEN_UNVERIFIED", blocked_session=day)
            terminal = {"kind": "NOMINAL_EXECUTABLE_RAW_OPEN", "session": day, "source_witness": attempt}
            break
        if day == target:
            if reason not in SKIP_REASONS:
                return finish("WAITING", reason="NOMINAL_AFFIRMATIVE_EXIT_DENIAL_UNVERIFIED", blocked_session=day)
            continue
        if reason == "EXECUTABLE_FULL_SLOT":
            terminal = {"kind": "FIRST_PROVABLY_EXECUTABLE_RAW_OPEN", "session": day, "source_witness": attempt}
            break
        if reason not in SKIP_REASONS:
            return finish("WAITING", reason=reason, blocked_session=day, blocking_witness=attempt)
    if terminal is None:
        return finish("WAITING", reason="NO_FULL_SLOT_EXIT_OBSERVED_THROUGH_MARKET")
    exit_ = terminal["session"]
    if offsets[exit_] <= offsets[entry]:
        return finish("WAITING", reason="T_PLUS_ONE_OR_CALENDAR_UNVERIFIED")
    tracked = [event for event in events if entry <= event.record_session < exit_]
    if any(offsets[event.ex_session] != offsets[event.record_session] + 1 for event in tracked):
        return finish("WAITING", reason="NATIVE_NONCONSECUTIVE_EX_DATE_UNSUPPORTED", disposition=terminal)
    cash, waiting = _cash_path(market, calendar, events, entry, exit_, shares)
    if waiting:
        return finish("WAITING", disposition=terminal, **waiting)
    buy_ticks = _tick(path.rows[path.offsets[entry]]["open"])
    require(buy_ticks > 0 and entry in fees.band_by_day, "DEFERRED_RESTORED_ENTRY_MARK_OR_FEE")
    buy = _fee_leg(fees, shares, buy_ticks, entry, 1)
    require(Decimal(buy["cash_movement_cny"]) <= SLOT, "DEFERRED_RESTORED_ENTRY_BUDGET")
    if terminal["kind"] in {"FIRST_PROVABLY_EXECUTABLE_RAW_OPEN", "NOMINAL_EXECUTABLE_RAW_OPEN"}:
        if exit_ not in fees.band_by_day:
            return finish("WAITING", reason="DEFERRED_EXIT_FEE_BAND_UNCOVERED", disposition=terminal)
        sell = _fee_leg(fees, shares, _tick(terminal["source_witness"]["open_raw_cny"]), exit_, 0)
        exit_day = exit_
    else:
        final_settlement.verify_unchanged()
        credit = market.session_proof(final.cash_credit_session)
        if credit["state"] != "OBSERVED":
            return finish("WAITING", reason="FINAL_CASH_CREDIT_SESSION_NOT_OBSERVED", disposition=terminal,
                          pending_cash_credit_session=final.cash_credit_session, final_cash_witness=credit)
        amount = (Decimal(shares) * Decimal(final.final_net_cash_per_raw_share)).quantize(CENT, rounding=ROUND_HALF_UP)
        sell = {"cash_movement_cny": str(amount), "type": "FINAL_NET_CASH_CANCELLATION", "fee_components": None,
                "exchange_fill": False, "credit_session_witness": credit}
        exit_day = final.cash_credit_session
    latest = max([exit_day, *(line["resolved_through_session"] for line in cash)])
    post_exit = []
    for day in calendar[offsets[exit_]:offsets[latest] + 1]:
        witness = market.session_proof(day)
        if witness["state"] != "OBSERVED":
            return finish("WAITING", reason="RESOLUTION_SESSION_MARKET_CLOCK_UNVERIFIED", disposition=terminal,
                          blocked_session=day, blocking_witness=witness)
        post_exit.append(witness)
    net_cash = sum((Decimal(line["cash_net_cny"]) for line in cash), Decimal(0))
    net = Decimal(sell["cash_movement_cny"]) - Decimal(buy["cash_movement_cny"]) + net_cash
    return finish(READY, disposition=terminal, resolved_through_session=latest, resolved_at=market.observed_at,
                  resolution_witness=post_exit[-1], post_exit_market_witnesses=post_exit,
                  entry_cost=buy, exit_credit=sell, cash_entitlements=cash,
                  net_cash_entitlement_cny=str(net_cash), net_cny=str(net), net_relative_to_reference_slot=str(net / SLOT))


def _fee_leg(fees, shares, ticks, day, direction):
    raw = Decimal(ticks) / 100
    executable = raw * (1 + SLIP if direction == 1 else 1 - SLIP)
    gross = executable * shares
    parts = fees.calculate.calculate(gross, direction, day)
    movement = gross + parts["total"] if direction == 1 else gross - parts["total"]
    require(fees.net_leg(ticks, shares, fees.band_by_day[day], direction) == movement,
            "DEFERRED_FROZEN_NATIVE_FEE_PARITY")
    return {"session": day, "raw_shares": shares, "raw_open_cny": str(raw), "slipped_price_cny": str(executable),
            "gross_trade_value_cny": str(gross), "fee_components": {name: str(value) for name, value in parts.items()},
            "cash_movement_cny": str(movement), "direction": direction}


def verify_deferred_disposition(expected, market, *args, **kwargs):
    """Re-read source bytes and reproduce the independently identified disposition."""
    observed = reconcile_deferred_slot(market, *args, **kwargs)
    require(expected == observed, "DEFERRED_DISPOSITION_RECOMPUTED_RECORD_DIFFERS")
    market.inputs.verify()
    return observed
