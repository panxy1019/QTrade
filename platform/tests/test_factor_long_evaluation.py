"""Bounded long-factor acceptance; sealed synthetic READY inputs, no services."""
# ruff: noqa: F811 -- pytest fixture imports intentionally match fixture parameters.
from __future__ import annotations

import gzip
import json
import subprocess
import sys
from copy import deepcopy
from datetime import UTC, datetime
from decimal import ROUND_UP, Decimal, localcontext

import pyarrow.parquet as pq
import pytest
from test_daily_factor_evaluation import setup  # noqa: F401

from qtrade.research import factor_evaluation as daily
from qtrade.research import factor_long_evaluation as long
from qtrade.research.factor_registry import FactorRegistry
from scripts.run_factor_long_evaluation import run


def _budgets(**changes):
    return {"dependency_cells": 1_000_000, "chunk_sessions": 2, "chunk_seconds": 300,
            "total_seconds": 3000, "output_bytes": 64 * 1024**2,
            "minimum_free_bytes": 1, **changes}


def _segments(request):
    return [{"name": "diagnostic", "start": request["decisions"][0]["session"],
             "end": request["decisions"][-1]["session"]}]


def _run(setup, root, output, *, request=None, budgets=None, segments=None, now=None):
    _, _, original, database, registry, _ = setup
    request = request or original
    return long.evaluate_long(version_root=root, data_database=database,
        registry=FactorRegistry(registry.database, read_only=True), request=request,
        segments=segments or _segments(request), budgets=budgets or _budgets(),
        output_root=output, source_revision="b" * 40, now=now or datetime.now(UTC))


def _children(output, manifest):
    for entry in manifest["chunks"]:
        yield json.loads(gzip.decompress((output / entry["report"]["path"]).read_bytes()))


def _load(output):
    return json.loads((output / "aggregate.json").read_bytes())


def test_forced_chunks_match_original_samples_global_metrics_and_stability(setup, tmp_path):
    build, _, request, database, registry, _ = setup
    root, _ = build()
    now = datetime.now(UTC)
    request = deepcopy(request)
    request["stability_block_sessions"] = 4  # Crosses chunk and nonfull tail boundaries.
    original = daily.evaluate_daily(version_root=root, data_database=database,
        registry=registry, request=request, now=now)["documents"]
    before = {path: path.read_bytes() for path in (database, registry.database)}
    output = tmp_path / "long"
    with localcontext() as context:
        context.prec = 7
        context.rounding = ROUND_UP
        manifest = _run(setup, root, output, request=request, now=now)
    aggregate = _load(output)
    assert len(manifest["chunks"]) == 3
    assert aggregate["summary"] == {key: original["summary"][key]
                                    for key in ("factors", "redundancy")}
    assert aggregate["stability"] == original["stability"]
    assert aggregate["daily_metrics"] == {
        key: [long._scalar(day) for day in days] for key, days in original["daily_metrics"].items()}
    assert aggregate["redundancy_daily"] == [
        {key: value for key, value in row.items() if key != "instruments"}
        for row in original["redundancy_daily"]]
    children = list(_children(output, manifest))
    assert [row for child in children for row in child["documents"]["samples"]] \
        == original["samples"]
    assert [row for child in children for row in child["documents"]["eligibility_ledger"]] \
        == original["eligibility_ledger"]
    assert all(child["documents"]["specification"]["label"]["maturity_barrier"]
               == now.isoformat() for child in children)
    for child, entry in zip(children, manifest["chunks"], strict=True):
        scores = pq.read_table(output / entry["scores"]["path"]).to_pylist()
        assert scores == long._score_rows(child)
    assert long.verify_long_archive(output,
        specification_sha256=manifest["specification_sha256"]) == manifest
    assert {path: path.read_bytes() for path in before} == before
    assert not (output / "failure.json").exists()
    assert not manifest["portfolio_execution_performed"]


def test_cross_chunk_top_changes_invalid_days_and_current_top_denominator(setup, tmp_path):
    build, _, request, database, registry, _ = setup

    def transform(symbol, index, row):
        number = int(symbol[-1])
        row["close"] = str(Decimal(100) + Decimal((index * number * 17) % 29))
        if index == 22:
            row["available_at"] = "2099-01-01T00:00:00+00:00"
        # A single missing label changes current group sizes without filling.
        if index == 25 and number <= 3:
            return None
        return row

    root, _ = build(transform=transform)
    now = datetime.now(UTC)
    request = {**request, "ordered_factor_refs": request["ordered_factor_refs"][1:2]}
    original = daily.evaluate_daily(version_root=root, data_database=database,
        registry=registry, request=request, now=now)["documents"]
    output = tmp_path / "boundaries"
    _run(setup, root, output, request=request, now=now,
         budgets=_budgets(chunk_sessions=1))
    actual = _load(output)
    expected = original["daily_metrics"]["0"]
    assert actual["daily_metrics"]["0"] == [long._scalar(day) for day in expected]
    assert any(day["top_group_turnover"] is not None
               and Decimal(day["top_group_turnover"]) > 0 for day in expected)
    assert any(day["pairs"] == 0 for day in expected)
    assert len({len(day["top_instruments"]) for day in expected
                if day["top_instruments"] is not None}) > 1
    for previous, current in zip(expected, expected[1:], strict=False):
        if previous["top_instruments"] is None:
            assert current["top_group_turnover"] is None
    assert actual["summary"]["factors"] == original["summary"]["factors"]
    assert actual["stability"] == original["stability"]


def test_purge_uses_label_endpoint_keeps_warmup_and_raw_facts(setup, tmp_path):
    build, _, request, _, _, days = setup
    root, _ = build(transform=lambda s, i, row: None if s == "600001" and i == 10 else row)
    request = {**request, "label_horizon_sessions": 2,
               "decisions": [{"session": day, "decision_at": day + "T08:00:00+00:00"}
                             for day in days[:27]]}
    segments = [{"name": "train", "start": days[0], "end": days[20]},
                {"name": "valid", "start": days[21], "end": days[23]},
                {"name": "test", "start": days[24], "end": days[26]}]
    output = tmp_path / "purge"
    manifest = _run(setup, root, output, request=request, segments=segments,
                    budgets=_budgets(chunk_sessions=4))
    result = _load(output)
    expected_days = {days[index] for index in (19, 20, 22, 23, 25, 26)}
    assert {row["session"] for row in result["purge_ledger"]} == expected_days
    children = list(_children(output, manifest))
    ledger = [row for child in children for row in child["documents"]["eligibility_ledger"]]
    assert any(row["feature_reason"] == "INSUFFICIENT_COMMON_CALENDAR_WARMUP" for row in ledger)
    assert any(row["feature_reason"] == "MISSING_COMMON_SESSION_CLOSE" for row in ledger)
    assert any(row["session"] == days[20] and row["label_reason"] is None for row in ledger)
    assert all(day["pairs"] == 0 for key in result["segments"]["train"]["daily_metrics"].values()
               for day in key if day["session"] in expected_days)
    assert result["daily_metrics"]["0"][20]["pairs"] > 0
    # The calendar's next trading session, not a wall-calendar-day offset.
    assert all(row["label_exit_session"] == days[days.index(row["session"]) + 2]
               for row in result["purge_ledger"])
    scores = [row for entry in manifest["chunks"]
              for row in pq.read_table(output / entry["scores"]["path"]).to_pylist()]
    assert any(row["session"] == days[26] for row in scores)
    assert long.verify_long_archive(output) == manifest


@pytest.mark.parametrize("kind", ["source", "data", "maturity", "calendar"])
def test_changed_child_binding_is_rejected_and_retains_failure(setup, tmp_path, monkeypatch, kind):
    build, _, _, _, _, _ = setup
    root, _ = build()
    evaluate = daily.evaluate_daily

    def changed(**kwargs):
        report = evaluate(**kwargs)
        spec = report["documents"]["specification"]
        if kind == "source":
            spec["runtime_source_sha256"]["research/factors.py"] = "0" * 64
        elif kind == "data":
            spec["data_binding"]["data_version_id"] = "0" * 64
        elif kind == "maturity":
            spec["label"]["maturity_barrier"] = "2020-01-01T00:00:00+00:00"
        else:
            spec["calendar"] = spec["calendar"][:-1]
        # Exercise the parent's binding guard independently of v1 integrity.
        return report

    monkeypatch.setattr(daily, "evaluate_daily", changed)
    monkeypatch.setattr(daily, "validate_report", lambda report: report)
    output = tmp_path / kind
    with pytest.raises(ValueError, match="CHILD_FROZEN_BINDING_MISMATCH"):
        _run(setup, root, output)
    assert (output / "failure.json").exists()
    assert not (output / "manifest.json").exists()


def test_outputs_cannot_overwrite_and_registry_must_be_read_only(setup, tmp_path):
    build, _, request, database, registry, _ = setup
    root, _ = build()
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "keep"
    marker.write_bytes(b"preserved")
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        _run(setup, root, output)
    assert marker.read_bytes() == b"preserved"
    with pytest.raises(ValueError, match="OUTPUT_OVERLAPS_PROTECTED_INPUT"):
        _run(setup, root, root / "nested")
    with pytest.raises(ValueError, match="READ_ONLY_FACTOR_REGISTRY_REQUIRED"):
        long.evaluate_long(version_root=root, data_database=database, registry=registry,
            request=request, segments=_segments(request), budgets=_budgets(),
            output_root=tmp_path / "writable", source_revision="b" * 40, now=datetime.now(UTC))


@pytest.mark.parametrize("kind", ["report", "score", "aggregate", "missing", "order", "extra"])
def test_archive_tampering_or_incomplete_chunks_is_rejected(setup, tmp_path, kind):
    build, _, _, _, _, _ = setup
    root, _ = build()
    output = tmp_path / kind
    manifest = _run(setup, root, output)
    entry = manifest["chunks"][0]
    if kind in {"report", "score"}:
        path = output / entry["report" if kind == "report" else "scores"]["path"]
        path.write_bytes(path.read_bytes() + b"tamper")
    elif kind == "aggregate":
        (output / "aggregate.json").write_text("{}")
    elif kind == "missing":
        (output / entry["report"]["path"]).unlink()
    elif kind == "order":
        manifest["chunks"].reverse()
        (output / "manifest.json").write_text(json.dumps(manifest))
    else:
        (output / "undeclared").write_text("unexpected")
    with pytest.raises((ValueError, FileNotFoundError)):
        long.verify_long_archive(output)


@pytest.mark.parametrize("kind", ["time", "output", "disk", "dependency"])
def test_budget_failure_is_explicit_retains_evidence_and_does_not_retry(
    setup, tmp_path, monkeypatch, kind
):
    build, _, _, _, _, _ = setup
    root, _ = build()
    evaluate = daily.evaluate_daily
    calls = 0

    def counted(**kwargs):
        nonlocal calls
        calls += 1
        return evaluate(**kwargs)

    monkeypatch.setattr(daily, "evaluate_daily", counted)
    budgets = _budgets()
    if kind == "time":
        clock = [0]

        def monotonic():
            clock[0] += 100
            return clock[0]

        monkeypatch.setattr(long, "monotonic", monotonic)
        budgets["total_seconds"] = 1
    elif kind == "output":
        budgets["output_bytes"] = 1
    elif kind == "disk":
        budgets["minimum_free_bytes"] = 10**30
    else:
        budgets["dependency_cells"] = 1
    output = tmp_path / kind
    with pytest.raises(ValueError):
        _run(setup, root, output, budgets=budgets)
    failure = json.loads((output / "failure.json").read_bytes())
    assert failure["state"] == "FAILED"
    assert calls <= 1
    assert not (output / "manifest.json").exists()
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        _run(setup, root, output)


def test_cli_run_and_verifier_read_only_explicit_specification(setup, tmp_path):
    build, _, request, database, registry, _ = setup
    root, _ = build()
    output = tmp_path / "cli"
    result = run(version_root=root, data_database=database, factor_database=registry.database,
        specification={"request": request, "segments": _segments(request), "budgets": _budgets()},
        output_root=output, source_revision="b" * 40, maturity_at=datetime.now(UTC))
    command = subprocess.run([sys.executable, "scripts/run_factor_long_evaluation.py", "verify",
        "--output-root", str(output), "--specification-sha256", result["specification_sha256"]],
        capture_output=True, text=True, check=False)
    assert command.returncode == 0, command.stderr
    assert json.loads(command.stdout)["state"] == "VERIFIED"


def test_original_v1_dependency_limit_has_not_changed(setup):
    build, _, request, database, registry, _ = setup
    root, _ = build()
    many = deepcopy(request)
    many["instruments"] = [f"SH{600001 + index:06d}" for index in range(3000)]
    with pytest.raises(ValueError, match="NONPRODUCTION_DEPENDENCY_CELL_BUDGET_EXCEEDED"):
        daily.evaluate_daily(version_root=root, data_database=database,
                             registry=registry, request=many, now=datetime.now(UTC))
