"""Synthetic clocks and quotes exercise the production market and label readers."""

from collections import defaultdict
from datetime import timedelta
from decimal import Decimal
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from qtrade.research import dynamic_pool as pool
from qtrade.research.personal import fees as native_fees


STUDY = Path(__file__).resolve().parents[1] / "scripts/personal_profit_program/long_term"
sys.path[:0] = [str(Path(__file__).resolve().parent), str(STUDY), str(STUDY / "forward")]
Fees = import_module("build_h10_panel").Fees
market_module = import_module("label_endpoint_market")
MANIFEST_SCHEMA, Market, PinnedInputs = market_module.MANIFEST_SCHEMA, market_module.Market, market_module.PinnedInputs
value_module = import_module("label_endpoint_values")
h5_value, h10_values, members = value_module.h5_value, value_module.h10_values, value_module.members
local_time = import_module("validate_forward_pair").local_time


FEE_TERMS = {"status": "RESEARCH_SCENARIO", "aggregation": "PER_EXECUTION_FILL", "rounding": "EACH_COMPONENT_HALF_UP_FEN",
             "historical_basis": "DATE_EFFECTIVE_SCENARIO", "bands": [
                 {"effective_from": "2026-01-01", "effective_until": "2026-12-31", "commission_rate": "0.0005",
                  "minimum_commission_cny": "5", "commission_includes_regulatory_fees": True,
                  "additional_regulatory_rate": "0", "transfer_rate": "0.00001", "sell_stamp_rate": "0.0005"}]}


def fake_capture(root, day, vendor, kind, flag, price, *, halted=False, premature=False):
    raw_price = {key: str(val) for key, val in (("open", price), ("high", price + 0.1), ("low", price - 0.1),
                                               ("close", price), ("preclose", price))}
    rows = [{"date": day, "code": vendor, "adjustflag": flag, "tradestatus": "0" if halted else "1", "isST": "0",
             "volume": "100000", "amount": str(100000 * price), **raw_price}]
    attempt = pool.digest([day, vendor, kind])[:32]
    request = {"code": vendor, "fields": pool.FIELDS, "start_date": day, "end_date": day, "frequency": "d", "adjustflag": flag}
    start = local_time(day, 8 if premature else 16)
    clock = lambda seconds: (start + timedelta(seconds=seconds)).isoformat()
    payload = {"schema_version": "qtrade.dynamic-pool-source.v1", "source": "BaoStock query_history_k_data_plus",
               "request": request, "attempt_id": attempt, "sdk_error_code": "0", "body_complete": True,
               "historical_available_at": None, "historical_pit_certified": False, "query_started_at": clock(0),
               "observed_at": clock(1), "system_available_at": clock(2), "rows": rows}
    receipt = {"attempt_id": attempt, "state": "SUCCEEDED", "request": request, "rows": len(rows),
               "source_content_sha256": pool.digest(payload), "finished_at": clock(3)}
    pool.write_json(root / day / "captures" / vendor / kind / "attempts" / (attempt + ".receipt.json"), receipt)
    return payload


@pytest.fixture
def market(tmp_path):
    days = pd.bdate_range("2026-11-02", periods=12).strftime("%Y-%m-%d").tolist()
    snapshots, source = tmp_path / "native", tmp_path / "collection"
    rows = defaultdict(list)
    masters, files, daily_files = {}, {}, {}
    for i, day in enumerate(days):
        for code, price in (("SH600001", 10.0 + .05 * i), ("SH600002", 30.0), ("SH600003", 13.0), ("SH600004", 9.0)):
            vendor = "sh." + code[2:]
            halted = (code == "SH600003" and i >= 6)
            observations = {kind: fake_capture(source, day, vendor, kind, flag, price, halted=halted,
                                                premature=code == "SH600004" and i == 6)
                            for kind, flag in (("raw", "3"), ("hfq", "1"))}
            record = {"state": "OBSERVED", "session": day, "instrument": vendor, "observations": observations,
                      "observed_at": local_time(day, 17).isoformat()}
            pool.write_json(source / day / (vendor + ".json"), record)
            masters[code] = {"code": vendor, "ipoDate": "2025-01-01", "outDate": ""}
            mini = {"start": day, "end": day, "sessions": [day], "feature_lookback_sessions": 0,
                    "segments": [{"name": "train", "start": day, "end": day}]}
            rows[code].append(pool.build_daily(mini, masters[code], observations["raw"], observations["hfq"])[0])
        etf = "sh.510300"
        etf_raw = fake_capture(source, day, etf, "raw", "3", 4.0)
        pool.write_json(source / day / (etf + ".json"), {"state": "OBSERVED", "instrument": etf, "session": day,
                        "observed_at": local_time(day, 17).isoformat(), "observations": {"raw": etf_raw}})
    for code, values in rows.items():
        name = f"daily/{code}.parquet"
        path = snapshots / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(values).to_parquet(path, index=False)
        daily_files[code] = name
        files[name] = {"sha256": pool.file_hash(path), "bytes": path.stat().st_size}
    manifest = snapshots / "manifest.json"
    pool.write_json(manifest, {"schema_version": MANIFEST_SCHEMA, "sessions": days,
                               "observed_at": local_time(days[-1], 18).isoformat(), "live_trading_enabled": False,
                               "master": masters, "daily_files": daily_files, "files": files})
    inputs = PinnedInputs()
    return days, Market({"path": str(manifest), "sha256": pool.file_hash(manifest)}, source, days,
                        local_time(days[-1], 19), inputs)


def test_membership_freezes_top5_and_native_entry_union():
    predictions = [{"instrument": f"SH60000{i}", "rank": i, "score": 9 - i, "state": "ELIGIBLE"} for i in range(1, 8)]
    predictions.append({"instrument": "SH600008", "rank": None, "score": 20, "state": "UNKNOWN"})
    selected, counts = members({"predictions": predictions}, {"SH600006"},
                               [{"instrument": "SH600007", "direction": 1, "raw_shares": 100},
                                {"instrument": "SH600006", "direction": 1, "raw_shares": 0},
                                {"instrument": "SH600008", "direction": 0, "raw_shares": 100}])
    assert counts == {"scored": 8, "eligible_ranked": 7, "frozen_top5": 5, "native_selected": 1,
                      "native_buy_requested": 2, "native_buy_filled": 1, "unique_relevant": 7}
    assert selected["SH600006"]["membership"] == ["NATIVE_SELECTED", "NATIVE_BUY_REQUEST"]
    assert selected["SH600007"]["membership"] == ["NATIVE_BUY_REQUEST", "NATIVE_BUY_FILL"]


def test_bound_source_h5_and_clock_classification(market):
    days, source = market
    entry, endpoint = days[1], days[6]
    valid = h5_value(source, "SH600001", entry, endpoint)
    assert valid["state"] == "OBSERVED_H5" and valid["value"] == pytest.approx(10.30 / 10.05 - 1)
    no_open = h5_value(source, "SH600003", entry, endpoint)
    assert no_open["state"] == "OBSERVED_UNDEFINED_H5" and no_open["value"] is None
    assert no_open["known_undefined"][endpoint] == "CONFIRMED_OFFICIAL_SESSION_SUSPENSION"
    early = h5_value(source, "SH600004", entry, endpoint)
    assert early["state"] == "WAITING_SOURCE" and early["value"] is None
    assert early["unavailable"][endpoint] == "CAPTURE_CLOCK_OUTSIDE_POST_OPEN_OBSERVED_WINDOW"
    assert source.session_proof(days[-1])["state"] == "OBSERVED"
    assert source.session_proof("2026-11-23")["state"] == "NOMINAL_SESSION_NOT_OBSERVED"
    source.inputs.verify()


def make_work(days):
    return {(days[1], code): {"signal_session": days[0], "entry_session": days[1], "nominal_endpoint_session": days[11],
                              "frozen_raw_close": price, "frozen_source_ready_at": local_time(days[0], 18).isoformat()}
            for code, price in (("SH600001", 10.0), ("SH600002", 30.0), ("SH600003", 13.0))}


def test_native_h10_cost_cash_and_blocked_exit_stay_distinct(market):
    days, source = market
    work = make_work(days)
    fees = Fees(FEE_TERMS, days, native_fees)
    h10_values(source, work, days, fees, Decimal("0.02"), SimpleNamespace(events=[], references=[]))
    priced, cash, blocked = work.values()
    assert priced["state"] == "RAW_PRICE_AND_FEES_OBSERVED" and priced["entered_shares"] == 200
    assert priced["value"] == float((fees.net_leg(1055, 200, 0, 0) - fees.net_leg(1005, 200, 0, 1)) / Decimal(2500))
    assert cash["state"] == "KNOWN_UNAFFORDABLE_PREOPEN" and cash["value"] == 0
    assert cash["label_endpoint_session"] == days[-1]
    assert blocked["state"] == "KNOWN_H10_EXIT_CONSTRAINED" and blocked["entered_shares"] == 100
    assert blocked["value"] is None
    work = make_work(days)
    h10_values(source, work, days, fees, Decimal("0.02"), None)
    assert list(work.values())[0]["state"] == "WAITING_ACTION_EVIDENCE"
    assert list(work.values())[1]["value"] == 0


def test_changed_capture_bytes_cannot_certify_old_snapshot(market):
    days, source = market
    evidence = source.quote("SH600001", days[1])
    with Path(evidence.capture_path).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="LABEL_INPUT_PIN"):
        source.inputs.verify()


def test_receipt_complete_override_cannot_survive_byte_recomputation(tmp_path, monkeypatch):
    adapter = import_module("prove_label_endpoints")
    expected = {"label-endpoints.json": b'{"state":"WAITING"}\n',
                "receipts/labels/candidate.json": b'{"complete":false}\n'}
    monkeypatch.setattr(adapter, "compute", lambda *_args, **_kwargs: ({"state": "WAITING"}, expected))
    for relative, data in expected.items():
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    pin = sha256(expected["label-endpoints.json"]).hexdigest()
    assert adapter.verify_label_endpoints(None, "a" * 64, tmp_path, pin)["state"] == "WAITING"
    (tmp_path / "receipts/labels/candidate.json").write_bytes(b'{"complete":true}\n')
    with pytest.raises(ValueError, match="LABEL_RECOMPUTED_BYTES_DIFFER"):
        adapter.verify_label_endpoints(None, "a" * 64, tmp_path, pin)
