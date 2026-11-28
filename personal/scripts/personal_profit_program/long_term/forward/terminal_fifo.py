"""Follow only the economic boundary's native lots and rights through a checked tail."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP

from export_forward_pair_ledgers import RECEIVABLE_FIELDS, currency
from validate_forward_pair import CNY_TOLERANCE, require

from qtrade.research.personal.contract import mainboard_code


CANCELLATION = "FINAL_CASH_CANCELLATION_NOT_EXCHANGE_SALE"
ZERO = Decimal(0)


def shares(value):
    number = currency(value, "raw_shares")
    require(number == number.to_integral_value(), "TERMINAL_FIFO_NONINTEGER_RAW_SHARES")
    return int(number)


def quantities(values):
    result = {code: shares(value) for code, value in values.items()}
    require(all(mainboard_code(code) for code in result), "TERMINAL_FIFO_MAINBOARD_SCOPE")
    return Counter({code: quantity for code, quantity in result.items() if quantity})


def lot_key(row):
    event, unlock = row.get("action_event_id"), row.get("tradable_session")
    require((event is None) == (unlock is None) and mainboard_code(row["instrument"]), "TERMINAL_FIFO_LOT_KEY")
    return row["instrument"], row["entry_session"], event, unlock


def lots_at_close(native):
    position = native["positions"][-1]
    lots, by_code = Counter(), Counter()
    for row in native["fifo"]["right_censored"]:
        key, quantity = lot_key(row), shares(row["raw_shares"])
        require(row["right_censored"] is True and quantity > 0 and key[1] <= position["session"],
                "TERMINAL_FIFO_RIGHT_CENSOR")
        lots[key] += quantity
        by_code[key[0]] += quantity
    require(by_code == quantities(position["holdings"]), "TERMINAL_FIFO_HOLDINGS_MISMATCH")
    return lots


def confirm_receivable(actual, expected):
    require(abs(currency(actual, "native_rights") - expected) <= CNY_TOLERANCE,
            "TERMINAL_NATIVE_RIGHTS_CASH_OR_MARK_MISMATCH")


def fen(value):
    return value.quantize(Decimal(".01"), rounding=ROUND_HALF_UP)


def dividend_credit(event, quantity):
    gross = Decimal(event["gross_cash_per_raw_share"])
    tax = Decimal(event["tax_per_raw_share_scenario"])
    return fen(quantity * gross) - fen(quantity * tax)


def bonus_credit(event, quantity):
    denominator = event["share_multiplier_denominator"]
    numerator = event["share_multiplier_numerator"] - denominator
    count, remainder = divmod(quantity * numerator, denominator)
    require(count >= 0 and remainder == 0, "TERMINAL_FIFO_BONUS_RAW_ALLOTMENT")
    return count


def value_at_mark(quantity, raw_price):
    if raw_price is None:
        return None
    price = currency(raw_price, "boundary_rights_mark")
    require(price > ZERO, "TERMINAL_NATIVE_RIGHTS_POSITIVE_MARK")
    return str(quantity * price)


def cash_cancellation_claims(native, events, days):
    """Reconcile all checked native cancellations against the original net terms."""
    quantities_by_event = Counter()
    for row in native["fifo"]["closed"]:
        if row.get("exit_reason") is None:
            continue
        require(row["exit_reason"] == CANCELLATION, "TERMINAL_FIFO_UNKNOWN_NONEXCHANGE_EXIT")
        event_id = row["event_id"]
        if event_id in events:
            event = events[event_id]
            require(row["instrument"] == event["instrument"] and row["exit_session"] == event["conversion_session"]
                    and event["conversion_session"] <= event["cash_credit_session"]
                    and event["final_rights"] == "FINAL_NET_CASH_AND_NO_REMAINING_SECURITY_RIGHTS",
                    "TERMINAL_FIFO_CASH_CANCELLATION_BINDING")
        quantities_by_event[event_id] += shares(row["raw_shares"])
    missing = set(quantities_by_event).difference(events)
    if missing:
        return None
    claims = {
        event_id: fen(quantities_by_event[event_id] * Decimal(event["final_net_cash_per_raw_share"]))
        for event_id, event in events.items() if event["conversion_session"] in days
    }
    return claims


def reconcile_native_rights(native, actions, cancellations):
    """Cross-check event identities and amounts against the pinned daily accounting."""
    positions = {row["session"]: row for row in native["positions"]}
    daily = {row["session"]: row for row in native["accounting"]["daily"]}
    require(list(positions) == list(daily), "TERMINAL_NATIVE_RIGHTS_DAILY_AXIS")
    amounts, credits = {}, {}
    for event_id, event in actions.items():
        require(mainboard_code(event["instrument"]) and event["record_session"] < event["ex_session"]
                <= event["credit_session"], "TERMINAL_ACTION_TERMS")
        if event["record_session"] not in positions:
            continue
        quantity = quantities(positions[event["record_session"]]["holdings"])[event["instrument"]]
        if event["action_type"] == "CASH_DIVIDEND":
            amounts[event_id] = dividend_credit(event, quantity)
        else:
            require(event["action_type"] == "BONUS_SHARES" and event["credit_session"] <= event["tradable_session"],
                    "TERMINAL_ACTION_TYPE")
            amounts[event_id] = bonus_credit(event, quantity)
            if event["credit_session"] in positions:
                credits[event_id] = (event["instrument"], event["credit_session"], event["tradable_session"], amounts[event_id])
    observed = {}
    for row in native["fifo"]["action_credits"]:
        event_id = row["event_id"]
        require(event_id not in observed, "TERMINAL_FIFO_DUPLICATE_BONUS_CREDIT")
        observed[event_id] = (row["instrument"], row["credit_session"], row["tradable_session"], shares(row["raw_shares"]))
    require(observed == credits, "TERMINAL_FIFO_BONUS_EVENT_CREDIT_MISMATCH")
    claims = cash_cancellation_claims(native, cancellations, positions)
    if not cancellations and any(currency(row[name], name) for row in daily.values() for name in
                                 ("settlement_cash_credit_cny", "settlement_receivable_cny")):
        claims = None
    for day, position in positions.items():
        cash_credit, dividend_receivable, bonus_credits, pending_bonus = ZERO, ZERO, Counter(), Counter()
        for event_id, total in amounts.items():
            event = actions[event_id]
            due = event["credit_session"] == day
            outstanding = event["ex_session"] <= day < event["credit_session"]
            if event["action_type"] == "CASH_DIVIDEND":
                cash_credit += total if due else ZERO
                dividend_receivable += total if outstanding else ZERO
            else:
                if due and total:
                    bonus_credits[event["instrument"]] += total
                if outstanding and total:
                    pending_bonus[event["instrument"]] += total
        require(quantities(position["bonus_receivable_shares"]) == pending_bonus
                and quantities(daily[day]["bonus_share_credits"]) == bonus_credits,
                "TERMINAL_ACTION_NATIVE_BONUS_SHARES")
        marks = position["bonus_receivable_prices"]
        require(set(marks) == set(pending_bonus), "TERMINAL_ACTION_NATIVE_BONUS_MARKS")
        bonus_value = sum((quantity * currency(marks[code], "bonus_mark") for code, quantity in pending_bonus.items()), ZERO)
        for field, expected in (("dividend_receivable_cny", dividend_receivable),
                                ("bonus_receivable_value_cny", bonus_value)):
            confirm_receivable(position[field], expected)
            confirm_receivable(daily[day][field], expected)
        confirm_receivable(daily[day]["cash_credit_cny"], cash_credit)
        if claims is not None:
            paid = sum((value for event_id, value in claims.items() if cancellations[event_id]["cash_credit_session"] == day), ZERO)
            pending = sum((value for event_id, value in claims.items()
                           if cancellations[event_id]["conversion_session"] <= day < cancellations[event_id]["cash_credit_session"]), ZERO)
            confirm_receivable(daily[day]["settlement_cash_credit_cny"], paid)
            confirm_receivable(daily[day]["settlement_receivable_cny"], pending)
            confirm_receivable(position["settlement_receivable_cny"], pending)
    return amounts, claims


def evaluate_native_disposition(window, tail, actions, *, cancellations=None):
    """Reconcile the disposition of day-60 shares and attached claims by native identity.

    The caller vouches for the exact native bytes and the committed action source.
    This routine uses tail cash only to check payment. It does not calculate returns.
    """
    cancellations = {} if cancellations is None else cancellations
    original_position, last_position = window["positions"][-1], tail["positions"][-1]
    boundary, through = original_position["session"], last_position["session"]
    require([row for row in tail["positions"] if row["session"] <= boundary] == window["positions"],
            "TERMINAL_NATIVE_POSITION_PREFIX_CHANGED")
    old_closed = window["fifo"]["closed"]
    tail_closed = tail["fifo"]["closed"]
    require([row for row in tail_closed if row["exit_session"] <= boundary] == old_closed
            and tail_closed[:len(old_closed)] == old_closed
            and [row for row in tail["fifo"]["action_credits"] if row["credit_session"] <= boundary]
            == window["fifo"]["action_credits"], "TERMINAL_NATIVE_FIFO_PREFIX_CHANGED")
    original = lots_at_close(window)
    ending = {key: quantity for key, quantity in lots_at_close(tail).items() if key[1] <= boundary}
    amounts, cancellation_claims = reconcile_native_rights(tail, actions, cancellations)
    tracked, exits_by_lot, child_credits, child_exits = Counter(), Counter(), Counter(), Counter()
    canceled, cancellation_exits = {}, Counter()
    for key, quantity in original.items():
        tracked[key[0]] += quantity
    records = {event_id: quantities(row["holdings"])[event["instrument"]]
               for row in window["positions"] for event_id, event in actions.items()
               if event["record_session"] == row["session"]}
    exits_by_day = defaultdict(list)
    after_boundary = [row for row in tail["positions"] if row["session"] > boundary]
    expected_days = {row["session"] for row in after_boundary}
    for row in tail_closed[len(old_closed):]:
        require(row["exit_session"] in expected_days and row["entry_session"] < row["exit_session"], "TERMINAL_FIFO_EXIT_CLOCK")
        if row["entry_session"] <= boundary:
            exits_by_day[row["exit_session"]].append(row)
    for position in after_boundary:
        day = position["session"]
        for event_id, event in actions.items():
            if event["credit_session"] == day and event["action_type"] == "BONUS_SHARES" and event_id in records:
                inherited = bonus_credit(event, records[event_id])
                tracked[event["instrument"]] += inherited
                child_credits[event_id] = inherited
        for row in exits_by_day[day]:
            code, quantity = row["instrument"], shares(row["raw_shares"])
            require(quantity > 0 and quantity <= tracked[code], "TERMINAL_FIFO_OLD_SHARE_OVERSELL")
            tracked[code] -= quantity
            if row.get("exit_reason") == CANCELLATION:
                canceled[code] = day
                cancellation_exits[row["event_id"]] += quantity
            else:
                key = lot_key(row)
                if key in original:
                    exits_by_lot[key] += quantity
                else:
                    event_id = key[2]
                    require(event_id in child_credits and actions[event_id]["instrument"] == code
                            and actions[event_id]["tradable_session"] == key[3] <= day,
                            "TERMINAL_FIFO_UNKNOWN_BOUNDARY_DESCENDANT")
                    child_exits[event_id] += quantity
        holdings = quantities(position["holdings"])
        require(all(quantity <= holdings[code] for code, quantity in tracked.items())
                and all(tracked[code] == 0 for code, cancel_day in canceled.items() if cancel_day == day),
                "TERMINAL_FIFO_TRACKED_AMOUNT_ABOVE_NATIVE_HOLDING")
        records.update({event_id: tracked[event["instrument"]] for event_id, event in actions.items()
                        if event["record_session"] == day})

    old_by_code, child_remaining = Counter(), Counter()
    for key, quantity in ending.items():
        old_by_code[key[0]] += quantity
        if key not in original:
            require(key[2] in child_credits and actions[key[2]]["instrument"] == key[0]
                    and actions[key[2]]["tradable_session"] == key[3], "TERMINAL_FIFO_UNKNOWN_OPEN_DESCENDANT")
            child_remaining[key[2]] += quantity
    require(old_by_code == +tracked, "TERMINAL_FIFO_TAIL_LOT_TOTAL_MISMATCH")
    for key, initial in original.items():
        require(exits_by_lot[key] <= initial and (key[0] in canceled or initial - exits_by_lot[key] == ending.get(key, 0)),
                "TERMINAL_FIFO_PARTIAL_EXIT_MISMATCH")
    for event_id, initial in child_credits.items():
        require(child_exits[event_id] <= initial
                and (actions[event_id]["instrument"] in canceled or initial - child_exits[event_id] == child_remaining[event_id]),
                "TERMINAL_FIFO_BONUS_DESCENDANT_QUANTITY")

    rights, posted_rights = [], []
    for event_id, quantity in records.items():
        event = actions[event_id]
        if not quantity or event["credit_session"] <= boundary or event_id not in amounts:
            continue
        if event["credit_session"] <= through:
            credit = {"native_event_cash_credit_cny": str(amounts[event_id])} if event["action_type"] == "CASH_DIVIDEND" else {
                "boundary_raw_shares_credited": child_credits[event_id], "boundary_raw_shares_open": child_remaining[event_id]}
            posted_rights.append({"event_id": event_id, "instrument": event["instrument"], "kind": event["action_type"],
                                  "credit_session": event["credit_session"], "boundary_record_shares": quantity, **credit})
            continue
        if event["action_type"] == "CASH_DIVIDEND":
            value = amounts[event_id]
            if value:
                rights.append({"event_id": event_id, "instrument": event["instrument"], "kind": "DIVIDEND_UNPAID",
                               "credit_session": event["credit_session"], "boundary_record_shares": quantity,
                               "unresolved_cny_upper_bound": str(value)})
        else:
            code = event["instrument"]
            mark = last_position["bonus_receivable_prices"].get(code, last_position.get("close_prices", {}).get(code))
            pending = bonus_credit(event, quantity)
            if pending:
                rights.append({"event_id": event_id, "instrument": code, "kind": "BONUS_NOT_CREDITED",
                               "credit_session": event["credit_session"], "boundary_right_shares": pending,
                               "unresolved_cny_upper_bound": value_at_mark(pending, mark)})
    cash_source_missing = cancellation_claims is None and (
        bool(cancellation_exits) or currency(original_position["settlement_receivable_cny"], "boundary_settlement_receivable") > ZERO)
    for event_id, value in (cancellation_claims or {}).items():
        event = cancellations[event_id]
        boundary_quantity = cancellation_exits[event_id] or sum(
            shares(row["raw_shares"]) for row in old_closed if row.get("event_id") == event_id
            and row.get("exit_reason") == CANCELLATION)
        if not boundary_quantity or not value or event["cash_credit_session"] <= boundary:
            continue
        shared = {"event_id": event_id, "instrument": event["instrument"], "credit_session": event["cash_credit_session"],
                  "boundary_record_shares": boundary_quantity}
        if event["cash_credit_session"] > through:
            rights.append({**shared, "kind": "FINAL_CASH_UNPAID", "unresolved_cny_upper_bound": str(value)})
        else:
            posted_rights.append({**shared, "kind": "FINAL_CASH_CREDITED", "native_event_cash_credit_cny": str(value)})

    original_symbols = {key[0] for key in original}
    for code in sorted(set(old_by_code).difference(original_symbols)):
        mark = last_position.get("close_prices", {}).get(code)
        rights.append({"instrument": code, "kind": "CREDITED_BOUNDARY_RIGHT_SHARES_OPEN", "boundary_right_shares": old_by_code[code],
                       "unresolved_cny_upper_bound": value_at_mark(old_by_code[code], mark)})
    bound = sum((Decimal(right["unresolved_cny_upper_bound"]) for right in rights
                 if right["unresolved_cny_upper_bound"] is not None), ZERO)
    holdings = len(original_symbols.intersection(old_by_code))
    reasons = ["FINAL_CASH_CANCELLATION_EVENT_SOURCE_REQUIRED"] if cash_source_missing else []
    if any(not right["unresolved_cny_upper_bound"] for right in rights):
        reasons.append("UNRESOLVED_BOUNDARY_RIGHTS_WITHOUT_NATIVE_MARK")
    if through == boundary:
        holdings = len(original_symbols)
        bound = sum((currency(original_position[name], name) for name in RECEIVABLE_FIELDS), ZERO)
        if rights and not bound:
            reasons.append("BOUNDARY_RIGHTS_RECORDED_WITH_FUTURE_CREDIT")
    return {
        "reconciled": not reasons, "unresolved_boundary_positions": holdings,
        "unresolved_boundary_receivables_cny": str(bound), "unresolved_rights": rights, "posted_boundary_rights": posted_rights,
        "pending_reasons": reasons,
        "boundary_lots": window["fifo"]["right_censored"], "tail_boundary_exit_rows": [row for day_rows in exits_by_day.values() for row in day_rows],
        "remaining_boundary_lots": [row for row in tail["fifo"]["right_censored"] if row["entry_session"] <= boundary],
        "post_boundary_new_lots": [row for row in tail["fifo"]["right_censored"] if row["entry_session"] > boundary],
    }
