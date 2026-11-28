"""Apply the frozen label definitions to verified prospective observations."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal

from audit_economic_h10_rows import cash_entitlements
from build_h10_panel import RAW_PROBE_COLUMNS, STATES, ZERO_STATES, evaluate_code, new_buffers, prepare_events, projection
from qtrade.research.personal_p4_observation import _mature_label
from validate_forward_pair import FORMAL_LABEL_SCOPE as FORMAL_COHORT, instant, require


H5_ID = "hfq_next_open_5session_v1"


def members(signal, selected, orders):
    predictions = signal["predictions"]
    eligible = sorted((row for row in predictions if row["state"] == "ELIGIBLE"),
                      key=lambda row: (-float(row["score"]), row["instrument"]))
    require(len({row["instrument"] for row in predictions}) == len(predictions)
            and all(type(row["rank"]) is int and row["rank"] == i for i, row in enumerate(eligible, 1))
            and all(row["rank"] is None for row in predictions if row["state"] != "ELIGIBLE"),
            "LABEL_FROZEN_RANK_GRID")
    native_buys = {row["instrument"] for row in orders if row["direction"] == 1}
    fills = {row["instrument"] for row in orders if row["direction"] == 1 and Decimal(str(row["raw_shares"])) > 0}
    known = {row["instrument"]: row for row in eligible}
    actual = set(selected) | native_buys
    require(actual <= known.keys(), "LABEL_NATIVE_ENTRY_OUTSIDE_FROZEN_RANKS")
    head = {row["instrument"] for row in eligible[:FORMAL_COHORT["frozen_rank_eligible_top_n"]]}
    return ({code: {"prediction": known[code], "membership": [field for field, group in (
                        ("TOP5", head), ("NATIVE_SELECTED", selected), ("NATIVE_BUY_REQUEST", native_buys),
                        ("NATIVE_BUY_FILL", fills)) if code in group]}
             for code in sorted(head | actual, key=lambda code: known[code]["rank"])},
            {"scored": len(predictions), "eligible_ranked": len(eligible), "frozen_top5": len(head),
             "native_selected": len(selected), "native_buy_requested": len(native_buys),
             "native_buy_filled": len(fills), "unique_relevant": len(head | actual)})


def h5_value(market, code, entry, endpoint):
    observations = {day: market.quote(code, day) for day in (entry, endpoint)}
    unavailable, definitive = {}, {}
    for day, obs in observations.items():
        if obs.reason:
            unavailable[day] = obs.reason
        elif obs.raw and obs.row["tradestatus"] == "0" and obs.row["list_state"] == "LISTED":
            definitive[day] = "CONFIRMED_OFFICIAL_SESSION_SUSPENSION"
        elif obs.raw and obs.row["list_state"] == "DELISTED" and obs.row["candidate"] is False:
            definitive[day] = "CONFIRMED_DELISTED_BY_SOURCE_LIFECYCLE"
        elif not (obs.hfq and obs.row["candidate"] is True and obs.row["adjustment_valid"] is True):
            unavailable[day] = "HFQ_OR_ENDPOINT_QUALIFICATION_UNVERIFIED"
    details = {"endpoint_observations": {day: {"source_path": obs.capture_path, "observed_at": obs.observed_at}
                                         for day, obs in observations.items()},
               "unavailable": unavailable, "known_undefined": definitive}
    if unavailable:
        return {**details, "state": "WAITING_SOURCE", "value": None}
    if definitive:
        return {**details, "state": "OBSERVED_UNDEFINED_H5", "value": None}
    frame, pin = market.sheet(code)
    value = _mature_label(code, entry, endpoint, {code: market.path}, {code: (frame, pin)})
    require(value["maturity"] == "MATURE", "LABEL_NATIVE_H5_PARITY")
    return {**details, "state": "OBSERVED_H5", "value": value["gross_h5_return"],
            "entry_hfq_open": value["entry_hfq_open"], "endpoint_hfq_open": value["endpoint_hfq_open"],
            "source_sheet_sha256": pin}


def h10_values(market, work, calendar, fees, max_gap, action_evidence):
    """Run the exact historical H10 kernels over only the selected forward grid."""
    positions = {day: index for index, day in enumerate(calendar)}
    actions = defaultdict(list)
    references = {}
    if action_evidence is not None:
        for event in action_evidence.events:
            actions[event.instrument].append(event)
        references = {frozenset(item["event_ids"]): item for item in action_evidence.references}
    by_code = defaultdict(list)
    for key, row in work.items():
        if row.get("state") is None:
            by_code[key[1]].append((key, row))
    for code, items in by_code.items():
        first = min(positions[row["signal_session"]] for _, row in items)
        last = max(positions[row["nominal_endpoint_session"]] for _, row in items)
        dates = calendar[first:last + 1]
        offsets = {day: i for i, day in enumerate(dates)}
        needed = {calendar[index] for _, row in items for index in
                  range(positions[row["signal_session"]], positions[row["nominal_endpoint_session"]] + 1)}
        observations = {day: market.quote(code, day) for day in dates if day in needed}
        source = {field: [observations[day].row.get(field) if day in observations and observations[day].row
                          else None for day in dates] for field in RAW_PROBE_COLUMNS}
        raw = projection(source)
        visible_events, unread = [], []
        for event in actions.get(code, []):
            if event.ex_session not in needed or event.ex_session == dates[0]:
                continue
            clock = instant(event.system_observed_at)
            publication = getattr(event, "publication", None)
            if publication is not None:
                clock = max(clock, instant(publication.index_observed_at), instant(publication.notice_observed_at))
            (visible_events if clock <= market.clock else unread).append(event)
        event_days = prepare_events(visible_events, references, dates, offsets, source, raw)
        valid_items = []
        for key, row in items:
            start = row["signal_session"]
            prior = observations[start]
            frozen = row["frozen_raw_close"]
            if (not prior.raw or not prior.hfq or prior.row["close"] != float(frozen)
                    or instant(prior.observed_at) > instant(row["frozen_source_ready_at"])):
                row.update(state="WAITING_FROZEN_PRIOR_BASIS", value=None,
                           source_reason=prior.reason, opening_capture=prior.capture_path)
            elif {row["entry_session"], row["nominal_endpoint_session"]} - fees.band_by_day.keys():
                row.update(state="WAITING_FEE_BAND", value=None)
            else:
                valid_items.append((key, row))
        if not valid_items:
            continue
        buffers = new_buffers(len(valid_items))
        evaluate_code(range(len(valid_items)), [offsets[row["signal_session"]] for _, row in valid_items],
                      dates, raw, fees, max_gap, event_days, cash_entitlements, buffers)
        for i, (_, row) in enumerate(valid_items):
            state = STATES[int(buffers["state"][i])]
            entered = int(buffers["entered_shares"][i])
            entry, end = row["entry_session"], row["nominal_endpoint_session"]
            unknown_action = [e.event_id for e in unread if entry <= e.ex_session <= end]
            if state in {"RAW_PRICE_AND_FEES_OBSERVED", "RAW_PRICE_FEES_AND_CASH_OBSERVED"} and (
                    unknown_action or action_evidence is None):
                state = "WAITING_ACTION_EVIDENCE"
            finite = state in ZERO_STATES | {"RAW_PRICE_AND_FEES_OBSERVED", "RAW_PRICE_FEES_AND_CASH_OBSERVED"}
            used_days = dates[offsets[row["signal_session"]]:offsets[end] + 1]
            pending_credit = None
            if state == "DIVIDEND_CREDIT_REQUIRES_LATER_ENDPOINT":
                pending_credit = max(e.credit_session for e in visible_events if entry <= e.record_session < end
                                     and entry <= e.ex_session <= end and e.credit_session > end)
            row.update(state=state, value=float(buffers["label"][i]) if finite else None,
                       planned_shares=int(buffers["planned_shares"][i]), entered_shares=entered,
                       label_endpoint_session=dates[buffers["endpoint"][i]] if buffers["endpoint"][i] >= 0 else None,
                       observed_cash_entitlement_cny=float(buffers["cash_entitlement"][i]) if finite else None,
                       pending_cash_credit_session=pending_credit,
                       unknown_action_ids=unknown_action, currently_unverified_dates={day: observations[day].reason
                           for day in used_days if observations[day].reason},
                       opening_capture_paths={day: observations[day].capture_path for day in (row["signal_session"], entry, end)},
                       closing_observation_at={day: observations[day].observed_at for day in (row["signal_session"], entry, end)})
