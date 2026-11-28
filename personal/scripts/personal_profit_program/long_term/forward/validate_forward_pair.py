"""Evaluate a pre-registered, common-clock pair of shadow account ledgers."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, DecimalException
from pathlib import Path, PurePosixPath


PROTOCOL_SCHEMA = "qtrade.personal-profit-forward.protocol.v1"
LEDGER_SCHEMA = "qtrade.personal-profit-forward.ledger.v1"
ENDPOINT_SCHEMA = "qtrade.personal-profit-forward.endpoints.v1"
WINDOW_ATTRIBUTION_SCHEMA = "qtrade.personal-forward-window-attribution.v1"
FORMAL_LABEL_SCOPE = {
    "schema_version": "qtrade.personal-profit-forward.label-scope.v1",
    "frozen_rank_eligible_top_n": 5,
    "extras": ["NATIVE_SCORE_SELECTED_BEFORE_AFFORDABILITY", "NATIVE_BUY_REQUESTS_AND_FILLS"],
    "base_and_pressure_scope": "EACH_ROLE_USES_FROZEN_SOURCE_SIGNAL_AND_ITS_OWN_NATIVE_ADDITIONS",
    "require_last_nominal_endpoint_observed": True,
    "unavailable_h5": "OBSERVED_UNDEFINED_ONLY_FOR_CONFIRMED_SUSPENSION_OR_DELISTING",
    "h10_cash": "PROVEN_ENTRY_DENIAL_ZERO_AT_NOMINAL_ENDPOINT",
    "h10_exit_or_unsettled_action": "WAITING_FOR_VERIFIED_DISPOSITION",
}
FORMAL_LABEL_SCOPE_SHA256 = hashlib.sha256(
    json.dumps(FORMAL_LABEL_SCOPE, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()
BASELINE = "baseline"
CANDIDATE = "candidate"
BASE_ROLES = (BASELINE, CANDIDATE)
PRESSURE_ROLES = ("stress_baseline", "stress_candidate")
ROLES = BASE_ROLES + PRESSURE_ROLES
CAPITAL = Decimal(30000)
DRAW_DOWN_LIMIT = Decimal("0.10")
STOP_NEW = Decimal("0.07")
HALT = Decimal("0.08")
SESSIONS = 60
BLOCK = 20
SHANGHAI = timezone(timedelta(hours=8))
CNY_TOLERANCE = Decimal("0.0001")
RATE_TOLERANCE = Decimal("0.000000001")


class InvalidEvidence(ValueError):
    """A contradiction or malformed receipt in the supplied inputs."""


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise InvalidEvidence(reason)


def canonical_date(value: str) -> date:
    parsed = date.fromisoformat(value)
    require(parsed.isoformat() == value, "NONCANONICAL_SESSION_DATE")
    return parsed


def instant(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    require(parsed.utcoffset() is not None, "TIMESTAMP_WITHOUT_OFFSET")
    return parsed


def local_time(session: str, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(canonical_date(session), time(hour, minute), SHANGHAI)


def seal(value: str) -> str:
    require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None,
            "INVALID_SHA256")
    return value


def amount(value: object, name: str) -> Decimal:
    require(type(value) in (int, str, Decimal), f"INVALID_NUMBER:{name}")
    parsed = Decimal(value)
    require(parsed.is_finite() and 0 <= parsed, f"INVALID_NUMBER:{name}")
    return parsed


def integer(value: object, name: str) -> int:
    require(type(value) is int and value >= 0, f"INVALID_INTEGER:{name}")
    return value


def flag(value: object, name: str) -> bool:
    require(type(value) is bool, f"INVALID_BOOLEAN:{name}")
    return value


def decode_json(content: bytes) -> object:
    def unique_object(pairs: list[tuple]) -> dict:
        value = dict(pairs)
        require(len(value) == len(pairs), "DUPLICATE_JSON_KEY")
        return value

    return json.loads(content.decode("utf-8-sig"), parse_float=Decimal, object_pairs_hook=unique_object)


def read_json(path: Path) -> tuple[object, str]:
    content = path.read_bytes()
    return decode_json(content), hashlib.sha256(content).hexdigest()


@dataclass(frozen=True)
class Close:
    session: str
    nav: Decimal
    cash: Decimal
    equity: Decimal
    receivables: Decimal
    fees: Decimal
    slippage: Decimal
    drawdown: Decimal
    fills: int
    buy_fills: int
    holdings: int
    pnl: Decimal
    shared_evidence: tuple
    frozen_intent: tuple
    settlement_sha256: str
    settled_at: datetime


def axis_for(calendar: list[str], start: str) -> tuple[str, list[str]]:
    require(type(calendar) is list and bool(calendar), "CALENDAR_SESSION_LIST_REQUIRED")
    require(calendar == sorted(set(calendar)), "CALENDAR_SESSION_ORDER")
    require(all(canonical_date(day).weekday() < 5 for day in calendar), "NON_EXCHANGE_WEEKDAY")
    require(start in calendar and calendar.index(start) > 0, "NO_START_OR_PRIOR_EXCHANGE_SESSION")
    anchor = calendar.index(start)
    return calendar[anchor - 1], calendar[anchor:anchor + SESSIONS]


def shared_evidence(row: dict, session: str, prior: str, frozen: datetime,
                    now: datetime, label: str) -> tuple[tuple, tuple, str, datetime]:
    decision_available = instant(row["decision_ready_at"])
    intent_frozen = instant(row["intent_frozen_at"])
    cohort_sealed = instant(row["cohort_sealed_at"])
    market_observed = instant(row["market_observed_at"])
    settled = instant(row["settled_at"])
    intent = seal(row["intent_sha256"])
    settlement = seal(row["settlement_sha256"])
    require(row["signal_session"] == prior
            and local_time(prior, 15) <= decision_available <= intent_frozen <= cohort_sealed
            and frozen <= intent_frozen and cohort_sealed < local_time(session, 9, 15),
            f"DECISION_CLOCK:{label}")
    require(local_time(session, 15) <= market_observed <= settled <= now,
            f"SETTLEMENT_CLOCK:{label}")
    shared = (seal(row["decision_snapshot_sha256"]), decision_available,
              seal(row["joint_seal_sha256"]), cohort_sealed,
              seal(row["market_snapshot_sha256"]), market_observed)
    return shared, (intent, intent_frozen), settlement, settled


def ledger_closes(ledger: dict, role: str, protocol: dict, protocol_pin: str,
                  prior: str, axis: list[str], now: datetime) -> list[Close]:
    expected_slippage = 5 if role in BASE_ROLES else 10
    strategy = BASELINE if role in (BASELINE, PRESSURE_ROLES[0]) else CANDIDATE
    require(ledger["schema_version"] == LEDGER_SCHEMA
            and ledger["evidence_kind"] == protocol["evidence_kind"], f"LEDGER_SCHEMA:{role}")
    require(ledger["protocol_sha256"] == protocol_pin
            and ledger["matching_terms_sha256"] == protocol["matching_terms_sha256"]
            and ledger["account_id"] == protocol["account_ids"][role]
            and ledger["strategy_sha256"] == protocol[f"{strategy}_strategy_sha256"]
            and integer(ledger["slippage_bps_per_side"], "slippage_bps_per_side") == expected_slippage,
            f"LEDGER_CONTRACT_BINDING:{role}")
    require(amount(ledger["initial_cash_cny"], "initial_cash_cny") == CAPITAL
            and integer(ledger["initial_holdings_count"], "initial_holdings_count") == 0,
            f"LEDGER_INITIAL_CASH_OR_HOLDINGS:{role}")
    raw_rows = ledger["rows"]
    require(type(raw_rows) is list and [row["session"] for row in raw_rows] == axis[:len(raw_rows)],
            f"LEDGER_MUST_BE_COMMON_CALENDAR_PREFIX:{role}")
    frozen = instant(protocol["frozen_at"])
    closes = []
    previous_nav = previous_cash = high = CAPITAL
    previous_stop = previous_halt = False
    for row in raw_rows:
        session = row["session"]
        label = f"{role}:{session}"
        require(flag(row["reconciled"], "reconciled") and not flag(row["mark_only"], "mark_only"),
                f"UNRECONCILED_OR_MARK_ONLY:{label}")
        evidence, frozen_intent, settlement, settled_at = shared_evidence(row, session, prior, frozen, now, label)
        nav = amount(row["nav_cny"], "nav_cny")
        cash = amount(row["cash_cny"], "cash_cny")
        equity = amount(row["stock_market_value_cny"], "stock_market_value_cny")
        receivables = amount(row["receivables_cny"], "receivables_cny")
        opening_nav = amount(row["opening_nav_cny"], "opening_nav_cny")
        opening_cash = amount(row["opening_cash_cny"], "opening_cash_cny")
        require(abs(opening_nav - previous_nav) <= CNY_TOLERANCE
                and abs(opening_cash - previous_cash) <= CNY_TOLERANCE
                and abs(nav - cash - equity - receivables) <= CNY_TOLERANCE
                and amount(row["external_cash_flow_cny"], "external_cash_flow_cny") == 0,
                f"CASH_NAV_CONTINUITY:{label}")
        holdings = integer(row["holdings_count"], "holdings_count")
        require(holdings <= protocol["max_positions"] and (equity > 0 or holdings == 0)
                and (equity == 0 or holdings > 0), f"POSITION_LIMIT_OR_VALUATION:{label}")
        fills = integer(row["simulated_fill_count"], "simulated_fill_count")
        buys = integer(row["buy_fill_count"], "buy_fill_count")
        fees = amount(row["transaction_fees_cny"], "transaction_fees_cny")
        slippage = amount(row["slippage_cost_cny"], "slippage_cost_cny")
        require(buys <= fills and (fills > 0 or fees == slippage == 0), f"FILL_COST_BINDING:{label}")
        high = max(high, nav)
        drawdown = (high - nav) / high
        require(abs(drawdown - amount(row["drawdown"], "drawdown")) <= RATE_TOLERANCE,
                f"DRAWDOWN_HIGH_WATER_MISMATCH:{label}")
        stop = flag(row["risk_stop_new"], "risk_stop_new")
        halt = flag(row["risk_halted"], "risk_halted")
        accepts_new = flag(row["risk_accepts_new_at_decision"], "risk_accepts_new_at_decision")
        preserves_stop = stop or (not previous_stop and drawdown < STOP_NEW)
        preserves_halt = halt or (not previous_halt and drawdown < HALT)
        obeys_buy_gate = not (accepts_new and (previous_stop or previous_halt)) and (not buys or accepts_new)
        require(preserves_stop and preserves_halt and obeys_buy_gate, f"RISK_STATE_OR_NEW_BUY:{label}")
        closes.append(Close(session, nav, cash, equity, receivables, fees, slippage, drawdown,
                            fills, buys, holdings, nav - previous_nav, evidence, frozen_intent, settlement, settled_at))
        previous_nav, previous_cash, prior = nav, cash, session
        previous_stop, previous_halt = stop, halt
    return closes


def concentration(daily_pnl: list[Decimal]) -> dict:
    positive = sorted((pnl for pnl in daily_pnl if pnl > 0), reverse=True)
    positive_total = sum(positive, Decimal(0))
    best = positive[0] if positive else Decimal(0)
    complete_blocks = [sum(daily_pnl[offset:offset + BLOCK], Decimal(0))
                       for offset in range(0, len(daily_pnl) - BLOCK + 1, BLOCK)]
    best_block = max(Decimal(0), max(complete_blocks, default=Decimal(0)))
    net = sum(daily_pnl, Decimal(0))
    return {
        "positive_day_count": len(positive),
        "top_day_share_of_positive_pnl": best / positive_total if positive_total else None,
        "top_3_day_share_of_positive_pnl": sum(positive[:3]) / positive_total if positive_total else None,
        "net_pnl_excluding_best_positive_day_cny": net - best,
        "net_pnl_excluding_best_complete_positive_block_cny": net - best_block if complete_blocks else None,
    }


def account_metrics(rows: list[Close]) -> dict:
    nav = rows[-1].nav if rows else CAPITAL
    exposures = [row.equity / row.nav for row in rows if row.nav > 0]
    return {
        "terminal_nav_cny": nav,
        "net_profit_cny": nav - CAPITAL,
        "return_fraction": nav / CAPITAL - 1,
        "max_drawdown": max((row.drawdown for row in rows), default=Decimal(0)),
        "transaction_fees_cny": sum((row.fees for row in rows), Decimal(0)),
        "slippage_cost_cny": sum((row.slippage for row in rows), Decimal(0)),
        "buy_fills": sum(row.buy_fills for row in rows),
        "simulated_fills": sum(row.fills for row in rows),
        "days_holding_stock": sum(row.holdings > 0 for row in rows),
        "mean_equity_exposure": sum(exposures) / len(exposures) if exposures else None,
        "terminal_open_positions": rows[-1].holdings if rows else 0,
        "terminal_receivables_cny": rows[-1].receivables if rows else Decimal(0),
        "pnl_concentration": concentration([row.pnl for row in rows]),
    }


def pair_metrics(baseline: list[Close], candidate: list[Close]) -> dict:
    common = min(len(baseline), len(candidate))
    baseline_metrics = account_metrics(baseline[:common])
    candidate_metrics = account_metrics(candidate[:common])
    net_excess = candidate_metrics["net_profit_cny"] - baseline_metrics["net_profit_cny"]
    blocks = []
    for offset in range(0, common - BLOCK + 1, BLOCK):
        begin_baseline = baseline[offset - 1].nav if offset else CAPITAL
        begin_candidate = candidate[offset - 1].nav if offset else CAPITAL
        end_baseline = baseline[offset + BLOCK - 1].nav
        end_candidate = candidate[offset + BLOCK - 1].nav
        blocks.append({
            "from": baseline[offset].session,
            "through": baseline[offset + BLOCK - 1].session,
            "baseline_return_fraction": end_baseline / begin_baseline - 1 if begin_baseline else None,
            "candidate_return_fraction": end_candidate / begin_candidate - 1 if begin_candidate else None,
            "candidate_won": (begin_baseline > 0 and begin_candidate > 0
                              and end_candidate * begin_baseline > end_baseline * begin_candidate),
        })
    return {
        "common_completed_sessions": common,
        "last_common_session": baseline[common - 1].session if common else None,
        "per_arm_completed_sessions": {BASELINE: len(baseline), CANDIDATE: len(candidate)},
        "candidate_beating_blocks": sum(block["candidate_won"] for block in blocks),
        "fixed_20_session_blocks": blocks,
        "baseline": baseline_metrics,
        "candidate": candidate_metrics,
        "net_excess_cny": net_excess,
        "net_excess_return_fraction": net_excess / CAPITAL,
        "net_excess_concentration": concentration([
            candidate[index].pnl - baseline[index].pnl for index in range(common)
        ]),
    }


def criteria(result: dict) -> list[str]:
    reasons = []
    if result["candidate"]["net_profit_cny"] <= 0:
        reasons.append("CANDIDATE_NET_NOT_POSITIVE")
    if result["net_excess_cny"] <= 0:
        reasons.append("CANDIDATE_NO_NET_EXCESS_OVER_M4")
    if result["candidate_beating_blocks"] < 2:
        reasons.append("CANDIDATE_FEWER_THAN_TWO_WINNING_BLOCKS")
    return reasons


def bind_endpoint_artifact(root: Path, relative: str, expected_pin: str, label: str) -> None:
    require(isinstance(relative, str) and bool(relative) and "\\" not in relative and ":" not in relative,
            f"ENDPOINT_ARTIFACT_PATH:{label}")
    path = PurePosixPath(relative)
    require(not path.is_absolute() and path.as_posix() == relative and bool(path.parts) and ".." not in path.parts,
            f"ENDPOINT_ARTIFACT_PATH:{label}")
    source = root.joinpath(*path.parts)
    require(source.resolve() == source and source.is_relative_to(root), f"ENDPOINT_ARTIFACT_PATH:{label}")
    require(source.is_file(), f"ENDPOINT_ARTIFACT_UNAVAILABLE:{label}")
    try:
        with source.open("rb") as stream:
            require(bool(stream.read(1)), f"ENDPOINT_ARTIFACT_EMPTY:{label}")
            stream.seek(0)
            observed_pin = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as error:
        raise InvalidEvidence(f"ENDPOINT_ARTIFACT_UNAVAILABLE:{label}") from error
    require(observed_pin == seal(expected_pin), f"ENDPOINT_ARTIFACT_PIN_MISMATCH:{label}")


def bind_endpoint_components(root: Path, proof: dict, protocol: dict, closes: dict) -> None:
    require(protocol.get("label_scope_sha256") == FORMAL_LABEL_SCOPE_SHA256,
            "ENDPOINT_FROZEN_LABEL_SCOPE_REQUIRED")
    references = proof.get("components", {})
    schemas = {"labels": "qtrade.personal-profit-forward.label-endpoints.v1",
               "terminal": "qtrade.personal-forward-terminal-disposition.v1"}
    if protocol["evidence_kind"] == "REAL" or "attribution" in references:
        schemas["attribution"] = WINDOW_ATTRIBUTION_SCHEMA
    require(set(references) == set(schemas), "ENDPOINT_COMPUTED_COMPONENTS_REQUIRED")
    reports = {}
    for part, schema in schemas.items():
        reference = references[part]
        bind_endpoint_artifact(root, reference["path"], reference["sha256"], part)
        raw = (root / reference["path"]).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == reference["sha256"], "ENDPOINT_COMPONENT_BYTES_CHANGED")
        report = decode_json(raw)
        require(report["schema_version"] == schema and set(report["accounts"]) == set(ROLES)
                and all(report[field] == proof[field]
                        for field in ("evidence_kind", "protocol_sha256", "window_sessions")),
                f"ENDPOINT_COMPONENT_SCOPE:{part}")
        reports[part] = report
    labels, terminal = reports["labels"], reports["terminal"]
    require(labels["scope_sha256"] == FORMAL_LABEL_SCOPE_SHA256
            and all(labels[field] == proof[field] for field in
                    ("evaluation_through_session", "evaluation_market_observed_at", "evaluation_market_sha256"))
            and terminal["evaluation_through_session"] <= proof["evaluation_through_session"],
            "ENDPOINT_COMPONENT_EVALUATION_BINDING")
    for role in ROLES:
        label_row, terminal_row = labels["accounts"][role], terminal["accounts"][role]
        require(all(label_row[field] == terminal_row[field] for field in ("account_id", "ledger_sha256"))
                and proof["accounts"][role] == {**terminal_row, "labels": label_row["labels"]},
                f"ENDPOINT_COMPONENT_LEDGER_OR_ROLE_MISMATCH:{role}")
    if "attribution" in reports:
        attribution = reports["attribution"]
        count = integer(attribution["benchmark_observed_sessions"], "benchmark_observed_sessions")
        expected_coverage = "NONE" if count == 0 else "COMPLETE" if count == SESSIONS else "PARTIAL"
        require(attribution["state"] == "ATTRIBUTED" and attribution["accounting_bridge_reconciled"] is True
                and attribution["economic_cutoff_session"] == proof["window_sessions"][-1]
                and attribution["economic_export_sha256"] == terminal["economic_export_sha256"]
                and count <= SESSIONS and attribution["benchmark_coverage_state"] == expected_coverage,
                "ENDPOINT_ATTRIBUTION_WINDOW_OR_RECONCILIATION")
        files = attribution["files_sha256"]
        receipt_paths = {attribution["benchmark_receipt_path"]}
        prefix = PurePosixPath(references["attribution"]["path"]).parent
        for role, row in attribution["accounts"].items():
            expected = terminal["accounts"][role]
            final = closes[role][-1]
            net = Decimal(row["whole_account"]["native_net_cny"])
            require(row["account_id"] == expected["account_id"] and row["ledger_sha256"] == expected["ledger_sha256"]
                    and row["terminal_settlement_sha256"] == final.settlement_sha256
                    and row["last_intent_sha256"] == final.frozen_intent[0]
                    and abs(amount(row["whole_account"]["terminal_nav_cny"], "attribution_nav") - final.nav) <= CNY_TOLERANCE
                    and net.is_finite() and abs(net - (final.nav - CAPITAL)) <= CNY_TOLERANCE
                    and files[row["receipt_path"]] == row["receipt_sha256"],
                    f"ENDPOINT_ATTRIBUTION_LEDGER_MISMATCH:{role}")
            receipt_paths.add(row["receipt_path"])
        require(receipt_paths <= set(files), "ENDPOINT_ATTRIBUTION_EVIDENCE_REQUIRED")
        for name, (left, right) in (("base", BASE_ROLES), ("stress", PRESSURE_ROLES)):
            difference = attribution["paired_differences"][name]
            net = Decimal(difference["native_net_candidate_less_baseline_cny"])
            pieces = [Decimal(value) for value in difference["contributions_to_native_net_difference_cny"].values()]
            require(net.is_finite() and all(piece.is_finite() for piece in pieces)
                    and abs(net - (closes[right][-1].nav - closes[left][-1].nav)) <= CNY_TOLERANCE
                    and abs(sum(pieces, Decimal(0)) - net) <= CNY_TOLERANCE,
                    f"ENDPOINT_ATTRIBUTION_PAIR_DELTA:{name}")
        for relative, checksum in files.items():
            bind_endpoint_artifact(root, (prefix / relative).as_posix(), checksum, f"attribution:{relative}")


def endpoint_role_reasons(entry: dict, role: str, terminal: Close, last_signal: str, allowed: list[str],
                          required_label_day: str, evaluated_at: datetime, account_id: str,
                          ledger_pin: str, artifact_root: Path | None) -> list[str]:
    require(entry["account_id"] == account_id
            and seal(entry["ledger_sha256"]) == seal(ledger_pin)
            and seal(entry["terminal_settlement_sha256"]) == terminal.settlement_sha256
            and integer(entry["terminal_open_positions"], "terminal_open_positions") == terminal.holdings
            and amount(entry["terminal_receivables_cny"], "terminal_receivables_cny") == terminal.receivables,
            f"ENDPOINT_TERMINAL_LEDGER_MISMATCH:{role}")
    labels = entry["labels"]
    seal(labels["receipt_sha256"])
    if artifact_root is not None:
        bind_endpoint_artifact(artifact_root, labels.get("receipt_path"), labels["receipt_sha256"], f"labels:{role}")
    require(labels["through_signal_session"] == last_signal, f"ENDPOINT_LAST_SIGNAL_MISMATCH:{role}")
    label_day = labels["last_observed_endpoint_session"]
    label_clock = instant(labels["observed_at"])
    complete = flag(labels["complete"], "labels.complete")
    require(label_clock <= evaluated_at and
            (label_day is None and not complete
             or label_day in allowed and local_time(label_day, 15) <= label_clock),
            f"ENDPOINT_LABEL_CLOCK_OR_DATE:{role}")
    label_mature = complete and label_day >= required_label_day

    tail = entry["terminal_disposition"]
    tail_day = tail["settled_through_session"]
    tail_receipt = seal(tail["settlement_sha256"])
    if artifact_root is not None:
        bind_endpoint_artifact(artifact_root, tail.get("settlement_path"), tail_receipt, f"settlement:{role}")
    tail_clock = instant(tail["observed_at"])
    require(tail_day in allowed and tail_day >= terminal.session
            and max(local_time(tail_day, 15), terminal.settled_at) <= tail_clock <= evaluated_at,
            f"ENDPOINT_DISPOSITION_CLOCK_OR_DATE:{role}")
    remaining_holdings = integer(tail["unresolved_boundary_positions"], "unresolved_boundary_positions")
    remaining_receivables = amount(tail["unresolved_boundary_receivables_cny"], "unresolved_boundary_receivables_cny")
    reconciled = flag(tail["reconciled"], "terminal_disposition.reconciled")
    require(remaining_holdings <= terminal.holdings, f"ENDPOINT_DISPOSITION_SCOPE:{role}")
    if tail_day == terminal.session:
        require(tail_receipt == terminal.settlement_sha256 and remaining_holdings == terminal.holdings
                and remaining_receivables == terminal.receivables, f"ENDPOINT_DISPOSITION_CHANGED_DAY_60:{role}")
    else:
        require(tail_receipt != terminal.settlement_sha256, f"ENDPOINT_TAIL_SETTLEMENT_REQUIRED:{role}")
    reasons = []
    if not label_mature:
        reasons.append(f"LABEL_ENDPOINTS_NOT_MATURE:{role}")
    if not reconciled or remaining_holdings or remaining_receivables:
        reasons.append(f"TERMINAL_POSITIONS_OR_RECEIVABLES_PENDING:{role}")
    return reasons


def endpoint_gate(protocol: dict, protocol_pin: str, calendar: list[str], axis: list[str],
                  closes: dict, ledger_pins: dict | None, receipt: tuple[bytes | None, str | None] | None,
                  now: datetime, candidate_horizon: int, artifact_root: Path | None) -> dict:
    end = calendar.index(axis[-1])
    required_days = {
        role: calendar[end + horizon] if end + horizon < len(calendar) else None
        for role, horizon in ((BASELINE, 5), (CANDIDATE, candidate_horizon),
                              (PRESSURE_ROLES[0], 5), (PRESSURE_ROLES[1], candidate_horizon))
    }
    report = {"state": "WAITING", "required_label_endpoints": required_days,
              "proof_sha256": None, "evaluation_through_session": None, "reasons": []}
    reasons = report["reasons"]
    if any(day is None for day in required_days.values()):
        reasons.append("CALENDAR_COVERAGE_SHORT_OF_LABEL_ENDPOINTS")
    if receipt is None or receipt[0] is None or receipt[1] is None:
        reasons.append("PINNED_ENDPOINT_PROOF_REQUIRED")
    if reasons:
        return report

    try:
        raw, proof_pin = receipt
        require(hashlib.sha256(raw).hexdigest() == seal(proof_pin), "ENDPOINT_PROOF_PIN_MISMATCH")
        proof = decode_json(raw)
        require(proof["schema_version"] == ENDPOINT_SCHEMA
                and proof["evidence_kind"] == protocol["evidence_kind"], "ENDPOINT_EVIDENCE_KIND_OR_SCHEMA")
        require(proof["protocol_sha256"] == protocol_pin and proof["window_sessions"] == axis,
                "ENDPOINT_PROTOCOL_OR_WINDOW_MISMATCH")
        require(set(proof["accounts"]) == set(ROLES), "ENDPOINT_ACCOUNT_ROLES")
        require(ledger_pins is not None and set(ledger_pins) == set(ROLES), "ENDPOINT_LEDGER_BYTE_PINS_REQUIRED")
        through = proof["evaluation_through_session"]
        require(through in calendar and through >= axis[-1], "ENDPOINT_EVALUATION_SESSION_UNAPPROVED")
        tail_end = calendar.index(through)
        require(proof["evaluation_tail_sessions"] == calendar[end + 1:tail_end + 1],
                "ENDPOINT_EVALUATION_CALENDAR_MISMATCH")
        market_clock = instant(proof["evaluation_market_observed_at"])
        evaluated_at = instant(proof["evaluated_at"])
        seal(proof["evaluation_market_sha256"])
        require(local_time(through, 15) <= market_clock <= evaluated_at <= now, "ENDPOINT_EVALUATION_CLOCK")
        source_root = None
        if protocol["evidence_kind"] == "REAL" or "evaluation_market_path" in proof:
            require(artifact_root is not None, "ENDPOINT_ARTIFACT_ROOT_REQUIRED")
            source_root = artifact_root.resolve()
            bind_endpoint_artifact(source_root, proof.get("evaluation_market_path"),
                                   proof["evaluation_market_sha256"], "market")
        if protocol["evidence_kind"] == "REAL" or "components" in proof:
            require(source_root is not None, "ENDPOINT_COMPONENT_ARTIFACT_ROOT_REQUIRED")
            bind_endpoint_components(source_root, proof, protocol, closes)
        allowed = calendar[calendar.index(axis[0]):tail_end + 1]
        for role in ROLES:
            reasons.extend(endpoint_role_reasons(proof["accounts"][role], role, closes[role][-1],
                                                 calendar[end - 1], allowed, required_days[role], evaluated_at,
                                                 protocol["account_ids"][role], ledger_pins[role], source_root))
        report.update(proof_sha256=proof_pin, evaluation_through_session=through,
                      evaluation_market_observed_at=proof["evaluation_market_observed_at"],
                      evaluated_at=proof["evaluated_at"])
    except (OSError, RuntimeError, TypeError, KeyError, DecimalException, ValueError) as error:
        reasons.append(str(error) if isinstance(error, InvalidEvidence) else "ENDPOINT_PROOF_MALFORMED")
    if not reasons:
        report["state"] = "MATURE"
    return report


def validate_pair(protocol: dict, protocol_pin: str, calendar: list[str], ledgers: dict,
                  *, endpoint_receipt: tuple[bytes | None, str | None] | None = None,
                  ledger_pins: dict | None = None,
                  endpoint_artifact_root: Path | None = None,
                  now: datetime | None = None) -> dict:
    """Inspect only supplied documents, returning the frozen base/pressure evidence."""
    now = datetime.now(timezone.utc) if now is None else now
    require(protocol["schema_version"] == PROTOCOL_SCHEMA
            and protocol["evidence_kind"] in {"REAL", "SYNTHETIC"}, "PROTOCOL_SCHEMA")
    seal(protocol_pin)
    seal(protocol["matching_terms_sha256"])
    require(seal(protocol["baseline_strategy_sha256"]) != seal(protocol["candidate_strategy_sha256"]),
            "CANDIDATE_MUST_HAVE_DISTINCT_FROZEN_STRATEGY")
    require(set(protocol["account_ids"]) == set(ROLES), "PROTOCOL_ACCOUNT_ROLES")
    identities = list(protocol["account_ids"].values())
    require(all(isinstance(value, str) and value.strip() for value in identities)
            and len(set(identities)) == len(ROLES), "DISTINCT_ACCOUNT_IDENTITIES_REQUIRED")
    require(1 <= integer(protocol["max_positions"], "max_positions") <= 5, "MAX_POSITIONS")
    candidate_horizon = integer(protocol.get("candidate_label_horizon_sessions", 5), "candidate_label_horizon_sessions")
    require(candidate_horizon in (5, 10), "CANDIDATE_LABEL_HORIZON_MUST_BE_H5_OR_H10")
    start = protocol["start_session"]
    require(instant(protocol["frozen_at"]) <= now
            and instant(protocol["frozen_at"]) < local_time(start, 9, 15), "PROTOCOL_CLOCK")
    prior, axis = axis_for(calendar, start)
    require(set(BASE_ROLES) <= set(ledgers) <= set(ROLES), "LEDGER_ACCOUNT_ROLES")
    require(all(role in ledgers for role in PRESSURE_ROLES)
            or not any(role in ledgers for role in PRESSURE_ROLES), "PRESSURE_REQUIRES_BOTH_ACCOUNTS")
    closes = {
        role: ledger_closes(ledgers[role], role, protocol, protocol_pin, prior, axis, now)
        for role in ROLES if role in ledgers
    }
    for index, session in enumerate(axis):
        evidence = {rows[index].shared_evidence for rows in closes.values() if index < len(rows)}
        require(len(evidence) <= 1, f"MISMATCHED_SHARED_SNAPSHOT_OR_CLOCK:{session}")
    for base_role, pressure_role in zip(BASE_ROLES, PRESSURE_ROLES):
        original, replay = closes[base_role], closes.get(pressure_role, [])
        require(len(replay) <= len(original), f"PRESSURE_HAS_UNSETTLED_BASE_SESSION:{pressure_role}")
        for base_close, pressure_close in zip(original, replay):
            require(base_close.frozen_intent == pressure_close.frozen_intent,
                    f"PRESSURE_MUST_REUSE_FROZEN_INTENT:{pressure_role}:{pressure_close.session}")

    base = pair_metrics(closes[BASELINE], closes[CANDIDATE])
    pressure = pair_metrics(*(closes[role] for role in PRESSURE_ROLES)) if PRESSURE_ROLES[0] in closes else None
    risk_crossings = {role: next((row.session for row in rows if row.drawdown > DRAW_DOWN_LIMIT), None)
                      for role, rows in closes.items()}
    first_candidate_crossing = risk_crossings[CANDIDATE]
    if pressure is not None and pressure["common_completed_sessions"] == SESSIONS:
        pressure["economic_flags"] = criteria(pressure)
    waiting_reasons = []
    if len(axis) < SESSIONS:
        waiting_reasons.append("CALENDAR_COVERAGE_SHORT_OF_60_SESSIONS")
    if base["common_completed_sessions"] < SESSIONS:
        waiting_reasons.append("BASE_PAIR_SHORT_OF_60_SESSIONS")
    if pressure is None or pressure["common_completed_sessions"] < SESSIONS:
        waiting_reasons.append("PRESSURE_PAIR_SHORT_OF_60_SESSIONS")
    economic_flags = criteria(base) if base["common_completed_sessions"] == SESSIONS else []
    maturity = None
    if not waiting_reasons:
        maturity = endpoint_gate(protocol, protocol_pin, calendar, axis, closes, ledger_pins, endpoint_receipt,
                                 now, candidate_horizon, endpoint_artifact_root)
        waiting_reasons.extend(maturity["reasons"])
    rejected = economic_flags.copy() if not waiting_reasons else []
    if first_candidate_crossing is not None:
        rejected.insert(0, f"DRAWDOWN_EXCEEDS_10_PERCENT:{CANDIDATE}:{first_candidate_crossing}")
    status = "REJECT" if rejected else "WAITING" if waiting_reasons else "PASS"
    return {
        "state": status,
        "evidence_kind": protocol["evidence_kind"],
        "protocol_sha256": protocol_pin,
        "frozen_start_session": start,
        "candidate_label_horizon_sessions": candidate_horizon,
        "required_common_sessions": SESSIONS,
        "known_calendar_sessions": len(axis),
        "base_5bp_per_side": base,
        "stress_10bp_per_side": pressure,
        "endpoint_gate": maturity,
        "fixed_window_economic_flags": economic_flags,
        "first_drawdown_over_budget_by_account_role": risk_crossings,
        "rejection_reasons": rejected,
        "waiting_reasons": waiting_reasons,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "calendar", "baseline", "candidate", "stress-baseline", "stress-candidate"):
        parser.add_argument(f"--{name}", type=Path, required=not name.startswith("stress-"))
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--calendar-sha256", required=True)
    parser.add_argument("--endpoint-proof", type=Path)
    parser.add_argument("--endpoint-proof-sha256")
    args = parser.parse_args()
    try:
        protocol, protocol_pin = read_json(args.protocol)
        calendar, calendar_pin = read_json(args.calendar)
        require(protocol_pin == seal(args.protocol_sha256), "PROTOCOL_PIN_MISMATCH")
        require(calendar_pin == seal(args.calendar_sha256), "CALENDAR_PIN_MISMATCH")
        inputs, pins = {}, {}
        for role in ROLES:
            path = getattr(args, role)
            if path is not None:
                inputs[role], pins[role] = read_json(path)
        endpoint_raw = None
        endpoint_artifact_root = None
        if args.endpoint_proof is not None:
            try:
                proof_path = args.endpoint_proof.resolve(strict=True)
                endpoint_raw = proof_path.read_bytes()
                endpoint_artifact_root = proof_path.parent
            except (OSError, RuntimeError, ValueError):
                endpoint_raw = None
        result = validate_pair(protocol, protocol_pin, calendar, inputs,
                               endpoint_receipt=(endpoint_raw, args.endpoint_proof_sha256), ledger_pins=pins,
                               endpoint_artifact_root=endpoint_artifact_root)
        result.update(calendar_sha256=calendar_pin, ledger_sha256=pins)
        code = 0
    except (TypeError, KeyError, OSError, DecimalException, ValueError) as error:
        reason = str(error) if isinstance(error, InvalidEvidence) else type(error).__name__
        result, code = {"state": "REJECT", "error": "INVALID_EVIDENCE", "reason": reason}, 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, default=str, allow_nan=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
