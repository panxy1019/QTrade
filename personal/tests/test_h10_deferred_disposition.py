"""Synthetic paths through the original quote, H10, fee and settlement readers."""

from copy import deepcopy
from datetime import timedelta
from decimal import Decimal
from importlib import import_module
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from qtrade.research import dynamic_pool as pool
from qtrade.research.personal import fees as native_fees
from qtrade.research.personal.corporate_actions import Action
from qtrade.research.personal.observed_sources import MODE


STUDY = Path(__file__).resolve().parents[1] / "scripts/personal_profit_program/long_term"
sys.path[:0] = [str(Path(__file__).resolve().parent), str(STUDY), str(STUDY / "forward")]
deferred = import_module("h10_deferred_disposition")
market_module = import_module("label_endpoint_market")
Market, PinnedInputs = market_module.Market, market_module.PinnedInputs
h10_values = import_module("label_endpoint_values").h10_values
Fees = import_module("build_h10_panel").Fees
local_time = import_module("validate_forward_pair").local_time

CODE = "SH600001"
VENDOR = "sh.600001"
FEE_TERMS = {"status": "RESEARCH_SCENARIO", "aggregation": "PER_EXECUTION_FILL", "rounding": "EACH_COMPONENT_HALF_UP_FEN",
             "historical_basis": "CURRENT_SCENARIO_REPLAY", "bands": [
                 {"effective_from": "2024-01-01", "effective_until": "2026-11-02", "commission_rate": "0.0005",
                  "minimum_commission_cny": "5.00", "commission_includes_regulatory_fees": True,
                  "additional_regulatory_rate": "0", "transfer_rate": "0.00001", "sell_stamp_rate": "0.0005"}]}


def capture(root, day, vendor, kind, flags, quote, *, early=False):
    attempt = pool.digest([vendor, day, kind])[:32]
    request = {"code": vendor, "fields": pool.FIELDS, "start_date": day, "end_date": day, "frequency": "d", "adjustflag": flags}
    start = local_time(day, 8 if early else 16)

    def clock(seconds):
        return (start + timedelta(seconds=seconds)).isoformat()

    row = {"date": day, "code": vendor, "adjustflag": flags, "isST": "0", **quote}
    payload = {"schema_version": "qtrade.dynamic-pool-source.v1", "source": "BaoStock query_history_k_data_plus",
               "request": request, "attempt_id": attempt, "sdk_error_code": "0", "body_complete": True,
               "historical_available_at": None, "historical_pit_certified": False, "query_started_at": clock(0),
               "observed_at": clock(1), "system_available_at": clock(2), "rows": [row]}
    receipt = {"attempt_id": attempt, "state": "SUCCEEDED", "request": request, "rows": 1,
               "source_content_sha256": pool.digest(payload), "finished_at": clock(3)}
    pool.write_json(root / day / "captures" / vendor / kind / "attempts" / (attempt + ".receipt.json"), receipt)
    return payload


def quote(price, reference, volume, *, halted=False, factor=Decimal(1)):
    return {**{field: str(value * factor) for field, value in (
               ("open", price), ("close", price), ("high", price + Decimal("0.04")), ("low", price),
               ("preclose", reference))}, "volume": str(volume), "amount": str(volume * price),
            "tradestatus": "0" if halted else "1"}


@pytest.fixture
def make_case(tmp_path):
    days = pd.bdate_range("2026-09-01", periods=18).strftime("%Y-%m-%d").tolist()
    contract_path = os.environ.get("QTRADE_H10_DEFERRED_ARCHIVED_CONTRACT")
    if contract_path:
        import json

        path = Path(contract_path)
        assert pool.file_hash(path) == "f074072944621b94eb83a28af76755562ba4bbf8083eb63bb3f34aa8e110b1a0"
        descriptor = json.loads(path.read_bytes())
        assert descriptor["fees"] == FEE_TERMS
    fees = Fees(FEE_TERMS, days, native_fees)

    def build(*, denial="halt", gap=None, early=None, through=17, cash=False, bonus=False, no_credit_day=None,
              notice_index=12, action_ex_index=13):
        source, snapshot = tmp_path / "collection", tmp_path / "pinned-native"
        stock = {"code": VENDOR, "ipoDate": "2024-01-01", "outDate": ""}
        rows = []
        for i, day in enumerate(days[:through + 1]):
            value = Decimal("9.20") if i == 13 else Decimal("10.20") if i >= 14 else Decimal("10.00")
            if i == 11 and denial == "limit":
                value = Decimal("9.00")
            if i == 11 and denial == "none":
                value = Decimal("10.50")
            if bonus and i >= 13:
                value = Decimal("5.20")
            reference = (Decimal("5.00") if bonus and i >= action_ex_index else
                         Decimal("9.90") if cash and i == action_ex_index else Decimal("10.00"))
            factor = Decimal(2) if (cash or bonus) and i >= action_ex_index else Decimal(1)
            volume = 10000 if i == 10 and denial == "capacity" else 100000
            halted = i == 11 and denial == "halt"
            raw = capture(source, day, VENDOR, "raw", "3", quote(value, reference, volume, halted=halted), early=i == early)
            hfq = capture(source, day, VENDOR, "hfq", "1", quote(value, reference, volume, halted=halted, factor=factor))
            if i != gap:
                pool.write_json(source / day / (VENDOR + ".json"), {"state": "OBSERVED", "session": day,
                    "instrument": VENDOR, "observed_at": local_time(day, 17).isoformat(), "observations": {"raw": raw, "hfq": hfq}})
            mini = {"start": day, "end": day, "sessions": [day], "feature_lookback_sessions": 0,
                    "segments": [{"name": "train", "start": day, "end": day}]}
            rows.extend(pool.build_daily(mini, stock, raw, hfq))
            if i != no_credit_day:
                vendor = "sh.510300"
                etf = capture(source, day, vendor, "raw", "3", quote(Decimal(4), Decimal(4), 100000))
                pool.write_json(source / day / (vendor + ".json"), {"state": "OBSERVED", "instrument": vendor,
                    "session": day, "observed_at": local_time(day, 17).isoformat(), "observations": {"raw": etf}})
        name = f"daily/{CODE}.parquet"
        parquet = snapshot / name
        parquet.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(parquet, index=False)
        path = snapshot / "manifest.json"
        pool.write_json(path, {"schema_version": market_module.MANIFEST_SCHEMA, "sessions": days[:through + 1],
            "observed_at": local_time(days[through], 18).isoformat(), "live_trading_enabled": False, "master": {CODE: stock},
            "daily_files": {CODE: name}, "files": {name: {"sha256": pool.file_hash(parquet), "bytes": parquet.stat().st_size}}})
        market = Market({"path": str(path), "sha256": pool.file_hash(path)}, source, days, local_time(days[-1], 20), PinnedInputs())
        events, refs = [], []
        if cash or bonus:
            event = Action("SYNTHETIC-ACCEPTED-CASH", CODE, "CASH_DIVIDEND" if cash else "BONUS_SHARES",
                           days[action_ex_index - 1], days[action_ex_index], days[16],
                           None if cash else days[16], None if cash else 2, None if cash else 1,
                           "0.10" if cash else None, "0.02" if cash else None, None, None,
                           local_time(days[notice_index], 10).isoformat(), "synthetic-issuer-notice.txt")
            events = [event]
            refs = [{"event_ids": [event.event_id], "reference_id": "SYNTHETIC-REFERENCE",
                     "cash_per_total_issued_share": "0.10" if cash else "0", "share_multiplier": "1" if cash else "2"}]
        actions = SimpleNamespace(events=events, references=refs, information_mode=MODE,
                                  verify_unchanged=lambda: None, expected_sha256="a" * 64)
        nominal = {"instrument": CODE, "signal_session": days[0], "entry_session": days[1],
                   "nominal_endpoint_session": days[11], "frozen_raw_close": 10,
                   "frozen_source_ready_at": local_time(days[0], 18).isoformat()}
        h10_values(market, {(days[1], CODE): nominal}, days, fees, Decimal("0.10"), actions)
        return market, days, fees, Decimal("0.10"), actions, nominal

    return build


def test_nominal_h10_gross_and_fee_control(make_case):
    market, days, fees, gap, actions, nominal = make_case(denial="none")
    assert nominal["state"] == "RAW_PRICE_AND_FEES_OBSERVED" and nominal["value"] == pytest.approx(0.034744)
    assert nominal["label_endpoint_session"] == days[11]
    with pytest.raises(ValueError, match="DEFERRED_REQUIRES_PENDING_NOMINAL_SLOT"):
        deferred.reconcile_deferred_slot(market, days, fees, gap, actions, nominal, kind="SYNTHETIC")


def test_first_supported_exit_preserves_nominal_null_and_exact_cash(make_case):
    inputs = make_case()
    market, days, _, _, _, nominal = inputs
    original = deepcopy(nominal)
    result = deferred.reconcile_deferred_slot(*inputs, kind="SYNTHETIC")
    assert nominal == original and nominal["value"] is None and nominal["state"] == deferred.NOMINAL_BLOCKED
    assert result["state"] == "RECONCILED" and result["resolved_through_session"] == days[13]
    assert [row["reason"] for row in result["attempts"]] == ["CONFIRMED_HALT", "INSUFFICIENT_NATIVE_FULL_SLOT_CAPACITY",
                                                          "EXECUTABLE_FULL_SLOT"]
    assert result["attempts"][1]["capacity_shares"] == 0
    assert Decimal(result["entry_cost"]["cash_movement_cny"]) == Decimal("2006.02")
    assert Decimal(result["exit_credit"]["cash_movement_cny"]) == Decimal("1833.14")
    assert Decimal(result["net_cny"]) == Decimal("-172.88")
    assert result["net_relative_to_reference_slot"] == "-0.069152"
    assert (CODE, days[14]) not in market.rows
    assert deferred.verify_deferred_disposition(result, *inputs, kind="SYNTHETIC") == result


@pytest.mark.parametrize(("denial", "reason"), [("limit", "RAW_OPEN_AT_SELL_LIMIT"),
                                               ("capacity", "INSUFFICIENT_NATIVE_FULL_SLOT_CAPACITY")])
def test_affirmative_limit_and_capacity_paths(make_case, denial, reason):
    inputs = make_case(denial=denial)
    result = deferred.reconcile_deferred_slot(*inputs, kind="SYNTHETIC")
    assert result["state"] == "RECONCILED" and result["attempts"][0]["reason"] == reason
    assert result["disposition"]["session"] == inputs[1][12]


@pytest.mark.parametrize(("kwargs", "reason"), [({"gap": 12}, "RAW_HFQ_CAPTURE_FILE_UNAVAILABLE"),
                                               ({"early": 12}, "CAPTURE_CLOCK_OUTSIDE_POST_OPEN_OBSERVED_WINDOW")])
def test_unknown_first_possible_session_stops_the_path(make_case, kwargs, reason):
    inputs = make_case(**kwargs)
    market, days = inputs[:2]
    result = deferred.reconcile_deferred_slot(*inputs, kind="SYNTHETIC")
    assert result["state"] == "WAITING" and result["reason"] == reason and result["blocked_session"] == days[12]
    assert (CODE, days[13]) not in market.rows


@pytest.mark.parametrize(("through", "missing", "expected"), [(15, None, "CASH_CREDIT_SESSION_NOT_YET_OBSERVED"),
                                                           (17, 15, "RESOLUTION_SESSION_MARKET_CLOCK_UNVERIFIED"),
                                                           (17, None, None)])
def test_late_cash_uses_sale_fixed_and_actual_credit_session(make_case, through, missing, expected):
    inputs = make_case(cash=True, through=through, no_credit_day=missing)
    result = deferred.reconcile_deferred_slot(*inputs, kind="SYNTHETIC")
    assert result["disposition"]["session"] == inputs[1][13]
    if expected:
        assert result["state"] == "WAITING" and result["reason"] == expected
    else:
        assert result["state"] == "RECONCILED" and result["resolved_through_session"] == inputs[1][16]
        assert Decimal(result["net_cash_entitlement_cny"]) == Decimal("16.00")
        assert Decimal(result["net_cny"]) == Decimal("-156.88")


@pytest.mark.parametrize(("through", "missing", "expected"), [
    (15, None, "CASH_CREDIT_SESSION_NOT_YET_OBSERVED"),
    (17, 16, "CASH_CREDIT_OR_RECOGNITION_SESSION_UNVERIFIED"),
    (17, None, None),
])
def test_nominal_sale_waits_for_late_dividend_without_rescheduling_exit(make_case, through, missing, expected):
    inputs = make_case(denial="none", cash=True, action_ex_index=9, notice_index=8,
                       through=through, no_credit_day=missing)
    _, days, _, _, actions, nominal = inputs
    # A synthetic v3 projection carries the same cash terms as the native v4 archive.
    actions.information_mode = None
    original = deepcopy(nominal)
    assert nominal["state"] == deferred.NOMINAL_CASH_PENDING and nominal["value"] is None
    result = deferred.reconcile_deferred_slot(*inputs, kind="SYNTHETIC")
    assert nominal == original
    assert result["disposition"]["kind"] == "NOMINAL_EXECUTABLE_RAW_OPEN"
    assert result["disposition"]["session"] == days[11]
    assert result["nominal_state"] == nominal["state"] and result["nominal_value"] is None
    if expected:
        assert result["state"] == "WAITING" and result["reason"] == expected
    else:
        assert result["state"] == "RECONCILED" and result["resolved_through_session"] == days[16]
        assert Decimal(result["net_cash_entitlement_cny"]) == Decimal("16.00")
        assert Decimal(result["net_cny"]) == Decimal("102.86")


def test_definitive_synthetic_cash_uses_original_native_contract(make_case, tmp_path):
    inputs = make_case(gap=12)
    market, days = inputs[:2]
    root = tmp_path / "pinned-synthetic-final-settlement"
    source = root / "definitive-source.txt"
    root.mkdir()
    source.write_text("SYNTHETIC independent final cancellation terms", encoding="utf8")
    document = root / "delisting-settlements.json"
    event = {"event_id": "SYNTHETIC-FINAL", "instrument": CODE, "conversion_session": days[12],
             "cash_credit_session": days[14], "final_net_cash_per_raw_share": "8.25",
             "final_rights": "FINAL_NET_CASH_AND_NO_REMAINING_SECURITY_RIGHTS",
             "first_public_at": local_time(days[11], 12).isoformat(), "vendor_published_at": local_time(days[11], 13).isoformat(),
             "system_observed_at": local_time(days[11], 14).isoformat(), "source": source.name}
    pool.write_json(document, {"schema_version": "qtrade.personal-final-cash-cancellation.v1", "purpose": "SOFTWARE_VALIDATION_ONLY",
        "price_basis": "RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES", "rounding": "PER_EVENT_NET_HALF_UP_FEN",
        "files": {source.name: {"sha256": pool.file_hash(source), "bytes": source.stat().st_size}}, "events": [event]})
    reference = {"root": str(root), "sha256": pool.file_hash(document)}
    settlement = deferred.settlement_evidence(reference, days, "SYNTHETIC", market.inputs)
    result = deferred.reconcile_deferred_slot(*inputs, kind="SYNTHETIC", final_settlement=settlement)
    assert result["state"] == "RECONCILED" and result["disposition"]["kind"] == "NATIVE_FINAL_CASH_CANCELLATION"
    assert result["resolved_through_session"] == days[14] and result["exit_credit"]["exchange_fill"] is False
    assert Decimal(result["net_cny"]) == Decimal("-356.02")
    with pytest.raises(ValueError, match="SOFTWARE_ONLY"):
        deferred.settlement_evidence(reference, days, "REAL", market.inputs)


def test_known_share_entitlement_requires_independent_delivery_evidence(make_case):
    inputs = make_case(bonus=True)
    result = deferred.reconcile_deferred_slot(*inputs, kind="SYNTHETIC")
    assert result["state"] == "WAITING" and result["reason"] == "STOCK_OR_UNDELIVERED_RIGHTS_REQUIRE_NATIVE_RECONCILIATION"
    assert result["disposition"]["session"] == inputs[1][13] and result["nominal_value"] is None


def test_cash_terms_seen_after_credit_dates_mature_on_actual_recognition(make_case):
    inputs = make_case(cash=True, notice_index=17)
    result = deferred.reconcile_deferred_slot(*inputs, kind="SYNTHETIC")
    assert result["resolved_through_session"] == inputs[1][17]
    assert result["cash_entitlements"][0]["credit_session"] == inputs[1][16]
    assert result["cash_entitlements"][0]["action_source_available_at"].startswith(inputs[1][17])
    assert result["disposition"]["session"] == inputs[1][13]


def test_label_compute_counts_deferred_separately_from_nominal_value(make_case, tmp_path, monkeypatch):
    import json

    import forward_day_input_pins as calendar_inputs
    from validate_forward_pair import PROTOCOL_SCHEMA, ROLES

    adapter = import_module("prove_label_endpoints")
    market, days, _, _, actions, old = make_case()
    prior = pd.bdate_range(end=pd.Timestamp(days[0]) - pd.offsets.BDay(), periods=59).strftime("%Y-%m-%d").tolist()
    calendar = [*prior, *days]
    proof_path = tmp_path / "calendar-proof.json"
    protocol_path = tmp_path / "prospective-protocol.json"
    request_path = tmp_path / "label-request.json"
    pool.write_json(proof_path, {"output_sha256": {}})
    scope = import_module("label_endpoint_values").FORMAL_COHORT
    pool.write_json(protocol_path, {"schema_version": PROTOCOL_SCHEMA, "evidence_kind": "SYNTHETIC",
        "candidate_label_horizon_sessions": 10, "label_scope_sha256": pool.digest(scope),
        "start_session": calendar[1], "account_ids": {role: role for role in ROLES}})
    pool.write_json(request_path, {"schema_version": adapter.REQUEST_SCHEMA,
        "protocol": {"path": str(protocol_path), "sha256": pool.file_hash(protocol_path)},
        "calendar_proof": {"path": str(proof_path), "sha256": pool.file_hash(proof_path)},
        "market_manifest": {}, "collection_root": "unused-by-fixture"})
    monkeypatch.setattr(calendar_inputs, "load_calendar_proof", lambda *_a, **_kw: SimpleNamespace(sessions=tuple(calendar)))
    monkeypatch.setattr(market_module, "Market", lambda *_a: market)
    monkeypatch.setattr(adapter, "native_lanes", lambda *_a: ({}, {role: {} for role in ROLES},
        {"fees": FEE_TERMS, "max_buy_gap_fraction": "0.10"}, {role: "a" * 64 for role in ROLES}))
    monkeypatch.setattr(adapter, "action_source", lambda *_a: actions)

    def cohort(role, *_args):
        if role.endswith("baseline"):
            return 5, [], {}
        seed = {key: old[key] for key in ("instrument", "signal_session", "entry_session", "nominal_endpoint_session",
                                          "frozen_raw_close", "frozen_source_ready_at")}
        return 10, [{"counts": {"unique_relevant": 1}}], {(days[1], CODE): seed}

    monkeypatch.setattr(adapter, "frozen_cohort", cohort)
    now = local_time(days[-1], 20)
    value, files = adapter.compute(request_path, pool.file_hash(request_path), now=now)
    assert value["state"] == "MATURE" and value["window_sessions"][-1] == days[1]
    assert len(value["window_sessions"]) == 60
    candidate = json.loads(files["receipts/labels/candidate.json"])
    assert candidate["counts"]["nominal_resolved_rows"] == 0
    assert candidate["counts"]["deferred_reconciled_rows"] == 1
    assert candidate["rows"][0]["value"] is None and candidate["last_observed_endpoint_session"] == days[13]
    assert candidate["complete"] is True
