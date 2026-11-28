"""Focused arithmetic/binding checks; protocol doubles are NOT native/data evidence."""

from __future__ import annotations

import json
import math
import struct
import sys
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from qtrade.research import market_reference as market
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_publication import verify_signed
from scripts import run_market_reference as cli


@pytest.fixture
def case(tmp_path, monkeypatch):
    """Real binary bytes; explicitly doubled READY and accepted-archive protocols."""
    root = tmp_path / "version"
    calendar = ["2026-09-29", "2026-09-30", "2026-10-08", "2026-10-09"]
    path = root / "provider/calendars/day.txt"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(calendar) + "\n", encoding="utf-8")
    values = {"open": [999, 100, 200, 150], "close": [9999, 90, 220, 120],
              "factor": [1, 1, 2, 1]}

    def write():
        for field, column in values.items():
            path = root / f"provider/features/sh000300/{field}.day.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(struct.pack("<5f", 0, *column))
        files = {path.relative_to(root).as_posix(): file_hash(path)
                 for path in (root / "provider").rglob("*") if path.is_file()}
        (root / "version.json").write_text(json.dumps({"evidence_sha256": "b" * 64,
            "files": files}), encoding="utf-8")

    write()
    accepted, parent, model = (tmp_path / name for name in ("accepted", "parent", "model"))
    for folder in (accepted, parent, model):
        folder.mkdir()
        (folder / "manifest.json").write_text("PROTOCOL_DOUBLE_NOT_REAL_ARCHIVE")
    for name in ("result.json", "contract.json"):
        (accepted / name).write_text("PROTOCOL_DOUBLE_NOT_REAL_ARCHIVE")
    binding = {"manifest_sha256": "b" * 64, "actual_end": calendar[-1]}
    result = {"run_id": "protocol-double", "data_binding": binding,
        "schedule": [{"execution_session": day} for day in calendar[1:]],
        "benchmark": "CASH_ZERO_REFERENCE", "metrics": {"total_return_net": 0.25},
        "total_fees": "12.34", "limitations": ["PROTOCOL_DOUBLE_NOT_NATIVE_EVIDENCE"]}
    calls = []

    def verifier(root, **kwargs):
        calls.append((root, kwargs))
        return deepcopy(result)

    monkeypatch.setattr(market, "ready_dataset", lambda *args: deepcopy(binding))
    monkeypatch.setattr(market.signal, "verify_signal_portfolio", verifier)
    item = market.AcceptedPortfolio(accepted, file_hash(accepted / "manifest.json"),
        parent, "c" * 64, model, "d" * 64)
    return SimpleNamespace(root=root, values=values, write=write, binding=binding,
        result=result, item=item, calls=calls, days=calendar[1:], output=tmp_path / "output",
        database=tmp_path / "readonly.sqlite")


def run(case, **changes):
    return market.run_market_reference(**{"version_root": case.root,
        "data_database": case.database, "inputs": [case.item], "output_root": case.output,
        "source_revision": "e" * 40, **changes})


def test_first_open_and_changing_factor_use_raw_prices(case):
    rows, physical = market._prices(case.root, case.days, case.binding)
    assert [row["raw_open"] for row in rows] == [100, 100, 150]
    assert [row["raw_close"] for row in rows] == [90, 110, 120]
    assert [row["daily_return"] for row in rows] == pytest.approx([-0.1, 110 / 90 - 1,
                                                                  120 / 110 - 1])
    assert [row["equity"] for row in rows] == pytest.approx([0.9, 1.1, 1.2])
    assert len(physical) == 5  # version, calendar and exactly three price/factor bins.
    assert math.prod(1 + row["daily_return"] for row in rows) == pytest.approx(1.2)


def test_drawdown_includes_initial_equity_one(case):
    case.values["close"] = [9999, 90, 160, 85]
    case.write()
    rows, _ = market._prices(case.root, case.days, case.binding)
    assert min(row["drawdown"] for row in rows) == pytest.approx(-0.2)


@pytest.mark.parametrize("field", ["open", "close", "factor"])
@pytest.mark.parametrize("missing", [float("nan"), float("inf"), 0, -1])
def test_missing_or_nonpositive_price_rejected_without_zero_fill(case, field, missing):
    case.values[field][2] = missing
    case.write()
    with pytest.raises(ValueError, match="MARKET_REFERENCE_MISSING_PRICE"):
        run(case)
    assert not case.output.exists()


def test_physically_changed_bin_rejected(case):
    path = case.root / "provider/features/sh000300/close.day.bin"
    raw = bytearray(path.read_bytes())
    struct.pack_into("<f", raw, 8, 91)
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="PROVIDER_PHYSICAL_HASH"):
        run(case)


def test_reference_keeps_original_metrics_fees_binding_and_refuses_overwrite(case):
    report = run(case)
    assert case.calls == [(case.item.root, {"parent_root": case.item.parent_root,
        "parent_specification_sha256": "c" * 64, "model_root": case.item.model_root,
        "model_specification_sha256": "d" * 64})]
    strategy = report["strategies"][0]
    assert strategy["original_benchmark"] == "CASH_ZERO_REFERENCE"
    assert strategy["original_metrics"] == case.result["metrics"]
    assert strategy["original_total_fees_cny"] == "12.34"
    assert strategy["net_return_minus_market_price_return"] == pytest.approx(0.05)
    assert report["reference"]["total_return"] == pytest.approx(0.2)
    assert report["reference"]["max_drawdown"] == pytest.approx(-0.1)
    verify_signed(report)
    manifest_path = case.output / "manifest.json"
    before = manifest_path.read_bytes()
    manifest = json.loads(before)
    verify_signed(manifest)
    assert all(file_hash(case.output / name) == checksum
               for name, checksum in manifest["files"].items())
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        run(case)
    assert manifest_path.read_bytes() == before


def test_explicit_manifest_and_ready_binding_fail_closed(case):
    with pytest.raises(ValueError, match="ACCEPTED_MANIFEST_BINDING"):
        run(case, inputs=[replace(case.item, manifest_sha256="0" * 64)])
    assert case.calls == []
    case.result["data_binding"] = {"manifest_sha256": "f" * 64, "actual_end": case.days[-1]}
    with pytest.raises(ValueError, match="ARCHIVE_DATA_OR_EXECUTION_GRID_BINDING"):
        run(case)
    assert not case.output.exists()


def test_parent_model_verifier_rejection_is_preserved(case, monkeypatch):
    def reject(*args, **kwargs):
        raise ValueError("ORIGINAL_PARENT_OR_MODEL_BINDING_REJECTION")

    monkeypatch.setattr(market.signal, "verify_signal_portfolio", reject)
    with pytest.raises(ValueError, match="ORIGINAL_PARENT_OR_MODEL_BINDING_REJECTION"):
        run(case)
    assert not case.output.exists()


def test_multiple_explicit_archives_share_one_reference_only_on_exact_grid(case, monkeypatch):
    def verifier(root, **kwargs):
        return {**deepcopy(case.result), "run_id": kwargs["parent_specification_sha256"]}

    monkeypatch.setattr(market.signal, "verify_signal_portfolio", verifier)
    second = replace(case.item, parent_specification_sha256="a" * 64)
    report = run(case, inputs=[case.item, second])
    assert len(report["strategies"]) == 2
    assert len(report["reference"]["daily"]) == 3
    case.result["schedule"] = case.result["schedule"][::2]
    with pytest.raises(ValueError, match="COMPLETE_EXECUTION_GRID"):
        run(case, output_root=case.output.with_name("different-grid"))


def test_bin_bound_and_missing_grid_day_fail_closed(case):
    path = case.root / "provider/features/sh000300/factor.day.bin"
    path.write_bytes(b"\0" * (1024**2 + 1))
    with pytest.raises(ValueError, match="ARCHIVE_BYTE_BOUND"):
        run(case)
    case.write()
    case.result["schedule"][0]["execution_session"] = "2026-09-28"
    with pytest.raises(ValueError, match="CALENDAR_GRID"):
        run(case)


def test_distinct_archive_execution_grids_cannot_share_reference(case, monkeypatch):
    def verifier(root, **kwargs):
        result = deepcopy(case.result)
        if kwargs["parent_specification_sha256"] == "a" * 64:
            result["run_id"] = "second-protocol-double"
            result["schedule"] = result["schedule"][1:]
        return result

    monkeypatch.setattr(market.signal, "verify_signal_portfolio", verifier)
    with pytest.raises(ValueError, match="ARCHIVE_DATA_OR_EXECUTION_GRID_BINDING"):
        run(case, inputs=[case.item, replace(case.item, parent_specification_sha256="a" * 64)])
    assert not case.output.exists()


def test_cli_explicit_inputs_create_protocol_double_supplement(case, monkeypatch, capsys):
    specification = case.root.parent / "explicit-inputs.json"
    specification.write_text(json.dumps([{
        "root": str(case.item.root), "manifest_sha256": case.item.manifest_sha256,
        "parent_root": str(case.item.parent_root), "parent_specification_sha256": "c" * 64,
        "model_root": str(case.item.model_root), "model_specification_sha256": "d" * 64,
    }]))
    monkeypatch.setattr(sys, "argv", ["run_market_reference.py",
        "--version-root", str(case.root), "--data-database", str(case.database),
        "--inputs", str(specification), "--output-root", str(case.output),
        "--source-revision", "e" * 40])
    cli.main()
    summary = json.loads(capsys.readouterr().out)
    assert summary["reference"]["total_return"] == pytest.approx(0.2)
    assert (case.output / "manifest.json").is_file()
