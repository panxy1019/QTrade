"""Exercise the shared-source close adapter without modifying the original bundles."""

import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from test_personal_long_term_forward_pair import (
    CODES, DAYS, SECOND, START, pair, proof_data, raw_pair_request, register, signals_for, stamp, write_json,
)
from prepare_paired_close import prepare_close
from qtrade.research import personal_p3_paper as paper
from qtrade.research.personal.contract import digest


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def shared_capture(root, original_request, day, version, *, revise=None):
    """Mirror the P3 published parquet bundle shape with synthetic RAW values."""
    original = original_request["native_request"]
    source = Path(original["source_root"])
    body = json.loads((source / "manifest.json").read_bytes())
    output = root / "snapshots" / day / version
    (output / "daily").mkdir(parents=True)
    files, rows = {}, {}
    for code in CODES:
        frame = pd.read_json(source / body["daily_files"][code], dtype={"tradestatus": str, "is_st": str})
        frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
        if revise is not None and code == CODES[0]:
            revised = frame["date"] == revise
            fields = ["open", "high", "low", "close"]
            frame.loc[revised, fields + ["hfq_" + name for name in fields]] = 10.02
        name = f"daily/{code}.parquet"
        target = output / name
        frame.to_parquet(target, index=False)
        files[name] = {"bytes": target.stat().st_size, "sha256": pin(target)}
        rows[code] = name
    manifest = output / "manifest.json"
    manifest_pin = write_json(manifest, {**body, "files": files, "daily_files": rows,
                                        "live_trading_enabled": False})
    write_json(output / "bundle.json", {"root": str(output), "manifest_pin": manifest_pin,
                                       "observed_at": body["observed_at"]})
    write_json(root / "state.json", {"last_session": day,
                                    "history_files": {code: str(output / rows[code]) for code in CODES}})
    return manifest


def benchmark(root, through):
    output = root / through
    output.mkdir(parents=True)
    closes = pd.DataFrame({"close": 5.14}, index=pd.DatetimeIndex(DAYS[:DAYS.index(through) + 1]))
    quotes = output / "market-closes.parquet"
    closes.to_parquet(quotes)
    result = output / "result.json"
    pin_value = write_json(result, {"last_session": through, "completed_at": through + "T17:00:00+08:00",
                                    "projection_sha256": {quotes.name: pin(quotes)}})
    return {"path": str(result), "sha256": pin_value}


def test_prepares_real_shaped_source_and_retains_reservation_and_raw_prefix(tmp_path):
    pytest.importorskip("qlib")
    proof, calendar = proof_data(tmp_path, DAYS)
    root, signals = register(tmp_path, proof)
    shared, target = tmp_path / "shared", tmp_path / "prepared"
    first_clock = stamp(START + "T20:00:00")
    prior_day = DAYS[DAYS.index(START) - 1]
    first_benchmark = benchmark(tmp_path / "benchmark", START)
    template = raw_pair_request(tmp_path / "first-template", root, proof, calendar, [START])
    corp = template["native_request"]["corporate_actions"]
    expected = (root, proof, calendar, shared, first_benchmark, corp, target)
    assert prepare_close(*expected, now=first_clock)["state"] == "WAITING_PROSPECTIVE_SEAL"
    assert not target.exists()
    pair.freeze_pair(root, proof, signals, now=stamp(START + "T09:14:00"))
    assert prepare_close(*expected, now=first_clock)["state"] == "WAITING_SHARED_CLOSE"
    assert not target.exists()

    shared_capture(shared, template, START, "wrong-prior-mark", revise=prior_day)
    with pytest.raises(ValueError, match="FROZEN_PRIOR_RAW_MARK_CHANGED"):
        prepare_close(*expected, now=first_clock)
    assert not (target / "requests" / f"{START}.json").exists()

    start_manifest = shared_capture(shared, template, START, "observed")
    database_paths = [root / role / "account.sqlite3" for role in ("control", *pair.ROLES)]
    original_dbs = {path: pin(path) for path in database_paths}
    shared_files = {path: pin(path) for path in shared.rglob("*") if path.is_file()}
    first = prepare_close(*expected, now=first_clock)
    assert first["state"] == "READY" and first["evidence_kind"] == "SYNTHETIC"
    assert first == prepare_close(*expected, now=first_clock)
    assert {path: pin(path) for path in database_paths} == original_dbs
    assert {path: pin(path) for path in shared_files} == shared_files
    request = json.loads(Path(first["request_path"]).read_bytes())
    staged = Path(request["native_request"]["source_root"]) / "manifest.json"
    assert json.loads(staged.read_bytes())["parent_source_manifest_sha256"] == pin(start_manifest)
    assert digest(request) == first["request_content_sha256"]

    native_settle = paper.settle_account
    def interrupt_between_arms(lane, **kwargs):
        if lane.name == "candidate":
            raise ConnectionError("SYNTHETIC_PAIR_INTERRUPTION")
        return native_settle(lane, **kwargs)
    with patch.object(paper, "settle_account", side_effect=interrupt_between_arms):
        with pytest.raises(ConnectionError, match="PAIR_INTERRUPTION"):
            pair.settle_pair(root, proof, request, now=first_clock)
    split_dbs = {path: pin(path) for path in database_paths}
    recovered_path = tmp_path / "recovery-prepared"
    recovered = prepare_close(*expected[:-1], recovered_path, now=first_clock)
    assert recovered["request_content_sha256"] == first["request_content_sha256"]
    assert {path: pin(path) for path in database_paths} == split_dbs
    close = pair.settle_pair(root, proof, request, now=first_clock)
    assert close["state"] == "SETTLED"
    old_receipt = paper.paired_account_snapshot(root / "baseline", START)["settlement"]

    pair.freeze_pair(root, proof, signals_for(DAYS, SECOND), now=stamp(SECOND + "T09:14:00"))
    template = raw_pair_request(tmp_path / "second-template", root, proof, calendar, [START, SECOND])
    second_manifest = shared_capture(shared, template, SECOND, "published-with-later-old-revision", revise=START)
    second_clock = stamp(SECOND + "T20:00:00")
    following = prepare_close(root, proof, calendar, shared, benchmark(tmp_path / "benchmark", SECOND),
                              corp, target, now=second_clock)
    second_request = json.loads(Path(following["request_path"]).read_bytes())
    actual = Path(second_request["native_request"]["source_root"])
    assert json.loads((actual / "manifest.json").read_bytes())["parent_source_manifest_sha256"] == pin(second_manifest)
    assert pd.read_parquet(actual / "daily/SH600000.parquet").set_index("date").loc[START, "close"] == 10.01
    completion = pair.settle_pair(root, proof, second_request, now=second_clock)
    assert completion["completed_sessions"] == [START, SECOND]
    assert paper.paired_account_snapshot(root / "baseline", START)["settlement"] == old_receipt
