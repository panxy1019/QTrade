"""Actual float32 bin/Parquet bytes, sealed synthetic READY versions, no Qlib skip."""
# ruff: noqa: F811 -- pytest fixture imports intentionally match fixture parameters.
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
from copy import deepcopy
from datetime import UTC, datetime
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from test_daily_factor_evaluation import setup  # noqa: F401

from qtrade.monitoring.data_freshness import signed
from qtrade.research import factor_evaluation as daily
from qtrade.research import research_universe as universe
from qtrade.research.data_versions import DataVersionCatalog, content_id, file_hash
from qtrade.research.factor_registry import FactorRegistry
from scripts.run_factor_long_evaluation import run as run_long
from scripts.select_research_universe import run


def budgets(**changes):
    return {"archive_bytes": 64 * 1024**2, "file_bytes": 4 * 1024**2,
            "quote_cells": 100_000, "parquet_uncompressed_bytes": 16 * 1024**2,
            "decoded_bytes": 16 * 1024**2, "gap_cells": 100_000,
            "total_seconds": 300, "output_bytes": 16 * 1024**2,
            "minimum_free_bytes": 1, **changes}


@pytest.fixture
def case(setup, tmp_path):
    build, evaluate, request, database, registry, days = setup

    def seal(*, change=None, transform=None, nonce="a"):
        original, _ = build(nonce=nonce, transform=transform)
        stage = tmp_path / ("bin-stage-" + nonce)
        shutil.copytree(original, stage)
        for code in request["instruments"]:
            folder = stage / "provider/features" / code.lower()
            folder.mkdir(parents=True)
            for field in universe.QUOTE_FIELDS:
                field = field.removeprefix("$")
                value = {"buy_block": 0, "sell_block": 0, "change": 0,
                         "capacity": 1e5, "volume": 1e7, "amount": 1e9,
                         "factor": 1}.get(field, 20)
                values = [value] * (len(days) - 1) + [float("nan")]
                (folder / (field + ".day.bin")).write_bytes(
                    struct.pack("<" + "f" * (len(values) + 1), 0, *values))
        if change:
            change(stage, request, days)
        version = json.loads((stage / "version.json").read_bytes())
        (stage / "version.json").unlink()
        provider_files = {p.relative_to(stage).as_posix(): file_hash(p)
                          for p in (stage / "provider").rglob("*") if p.is_file()}
        reload = json.loads((stage / "provider-reload.json").read_bytes())
        reload.pop("evidence_sha256")
        reload["provider_sha256"] = content_id(provider_files, {})
        (stage / "provider-reload.json").write_text(json.dumps(signed(reload)))
        files = {p.relative_to(stage).as_posix(): file_hash(p)
                 for p in stage.rglob("*") if p.is_file()}
        version.pop("evidence_sha256")
        identity = content_id(files, version["bindings"])
        (stage / "version.json").write_text(json.dumps(signed(
            {**version, "version_id": identity, "files": files})))
        root = original.parent / identity
        shutil.copytree(stage, root)
        DataVersionCatalog(database, root.parents[1]).admit(identity, now=datetime.now(UTC))
        return root

    def select(root, output, *, spec=None, limits=None, now=None):
        return universe.select_research_universe(version_root=root, data_database=database,
            registry=FactorRegistry(registry.database, read_only=True),
            request=spec or request, budgets=limits or budgets(), output_root=output,
            source_revision="b" * 40, now=now or datetime.now(UTC))

    return SimpleNamespace(seal=seal, select=select, request=request, database=database,
                           registry=registry, days=days, evaluate=evaluate)


def _load(output, name="selection.json"):
    return json.loads((output / name).read_bytes())


def _set_bin(root, code, field, index, value):
    path = root / f"provider/features/{code.lower()}/{field}.day.bin"
    raw = bytearray(path.read_bytes())
    struct.pack_into("<f", raw, 4 * (index + 1), value)
    path.write_bytes(raw)


def test_complete_panel_is_direct_evaluator_request_and_sources_stay_identical(case, tmp_path):
    root = case.seal()
    inputs = [*root.rglob("*"), case.database, case.registry.database]
    before = {str(p): file_hash(p) for p in inputs if p.is_file()}
    output = tmp_path / "panel"
    manifest = case.select(root, output)
    assert manifest["selected_count"] == 6
    assert manifest["excluded_count"] == 0
    assert _load(output, "selected-request.json") == case.request
    spec = _load(output, "specification.json")
    assert spec["window"]["sessions"] == case.days[:27]
    assert spec["window"]["execution_end"] == case.days[26]
    assert spec["uses_window_future_availability"] is True
    assert spec["historical_pit_certified"] is False
    assert "NOT_POINT_IN_TIME_NOT_BLIND_NOT_UNSEEN_NOT_DYNAMIC_LIVE_UNIVERSE" in spec["limitations"]
    assert set(spec["source_sha256"]) == set(universe._SOURCE_FILES)
    entries = _load(output, "input-files.json")
    assert len(entries) == 3 + 6 * 13
    assert all(file_hash(root / item["path"]) == item["sha256"] for item in entries)
    assert before == {str(p): file_hash(p) for p in inputs if p.is_file()}
    assert universe.verify_research_universe_archive(
        output, manifest_sha256=manifest["evidence_sha256"]) == manifest
    # Real existing evaluator consumes emitted request without any adapter change.
    report = case.evaluate(root, _load(output, "selected-request.json"))
    assert report["documents"]["specification"]["request"]["instruments"] == case.request[
        "instruments"]


def test_whole_12_field_bin_gap_retains_all_physical_missing_facts(case, tmp_path):
    def change(stage, request, days):
        for field in universe.QUOTE_FIELDS:
            _set_bin(stage, request["instruments"][0], field[1:], 22, float("nan"))

    root = case.seal(change=change)
    output = tmp_path / "panel"
    case.select(root, output)
    selection = _load(output)
    assert selection["selected_count"] == 5
    gaps = selection["excluded_instruments"][0]
    assert gaps["instrument"] == case.request["instruments"][0]
    assert gaps["gaps"] == [{"field": field[1:], "reason": "BIN_NONFINITE",
                            "sessions": [case.days[22]]} for field in universe.QUOTE_FIELDS]
    assert selection["usage"]["gap_cells"] == 12
    assert _load(output, "selected-request.json")["instruments"] == case.request["instruments"][1:]


@pytest.mark.parametrize("index,role", [(0, "warmup"), (20, "decision"), (26, "execution"),
                                       (27, "label")])
def test_warmup_decision_next_open_and_label_endpoint_all_required(case, tmp_path, index, role):
    def change(stage, request, days):
        _set_bin(stage, request["instruments"][0], "open" if role == "execution" else "close",
                 index, float("nan"))

    root = case.seal(change=change)
    request = {**case.request, "label_horizon_sessions": 2}
    output = tmp_path / "panel"
    case.select(root, output, spec=request)
    gaps = _load(output)["excluded_instruments"][0]["gaps"]
    assert gaps[0]["sessions"] == [case.days[index]]
    assert _load(output, "specification.json")["window"]["label_end"] == case.days[27]


def test_interval_union_allows_split_ranges_and_excludes_one_warmup_hole(case, tmp_path):
    def change(stage, request, days):
        path = stage / "provider/instruments/workflow_supported.txt"
        lines = path.read_text().splitlines()
        code, complete = request["instruments"][:2]
        lines = [line for line in lines if line.split("\t")[0] not in (code, complete)]
        lines += [f"{code}\t{days[0]}\t{days[9]}", f"{code}\t{days[11]}\t{days[-2]}",
                  f"{complete}\t{days[0]}\t{days[9]}",
                  f"{complete}\t{days[10]}\t{days[-2]}"]
        path.write_text("\n".join(lines) + "\n")

    root = case.seal(change=change)
    output = tmp_path / "panel"
    case.select(root, output)
    selection = _load(output)
    assert selection["selected_count"] == 5
    assert selection["excluded_instruments"][0]["gaps"] == [{"field": "qualification",
        "reason": "OUTSIDE_FROZEN_ELIGIBILITY_INTERVAL", "sessions": [case.days[10]]}]


def test_normalized_missing_row_excludes_despite_complete_bins(case, tmp_path):
    root = case.seal(transform=lambda code, index, row:
                     None if code == "600001" and index == 4 else row)
    output = tmp_path / "panel"
    case.select(root, output)
    assert _load(output)["excluded_instruments"][0]["gaps"] == [{"field": "normalized.close",
        "reason": "MISSING_NORMALIZED_CLOSE", "sessions": [case.days[4]]}]


def test_exact_offset_and_truncated_bin_rows_are_not_filled(case, tmp_path):
    def change(stage, request, days):
        folder = stage / "provider/features" / request["instruments"][0].lower()
        # Offset 1 omits warmup day0; last data ends at25, omitting execution26.
        (folder / "close.day.bin").write_bytes(struct.pack("<" + "f" * 26, 1, *([20] * 25)))

    root = case.seal(change=change)
    output = tmp_path / "panel"
    case.select(root, output)
    assert _load(output)["excluded_instruments"][0]["gaps"] == [{"field": "close",
        "reason": "BIN_ROW_MISSING", "sessions": [case.days[0], case.days[26]]}]


@pytest.mark.parametrize("kind", ["warmup", "next-execution", "contiguous", "observed"])
def test_invalid_window_rejected_without_clipping_or_pit_claim(case, tmp_path, kind):
    root = case.seal()
    request = deepcopy(case.request)
    if kind == "warmup":
        request["decisions"] = request["decisions"][:1]
        request["decisions"][0] = {"session": case.days[19],
                                  "decision_at": case.days[19] + "T08:00:00+00:00"}
    elif kind == "next-execution":
        request["decisions"] = [{"session": case.days[-2],
                                 "decision_at": case.days[-2] + "T08:00:00+00:00"}]
    elif kind == "contiguous":
        request["decisions"].pop(2)
    else:
        request["knowledge_mode"] = "OBSERVED_SYSTEM"
    with pytest.raises(ValueError):
        case.select(root, tmp_path / "panel", spec=request)
    assert not (tmp_path / "panel/manifest.json").exists()


def test_no_return_or_ic_selection_prices_change_without_changing_completeness(case, tmp_path):
    def transform(code, index, row):
        return {**row, "close": str((1 + index) ** 2 if code == "600001" else 1 / (index + 1))}

    first = case.seal(nonce="a")
    second = case.seal(nonce="b", transform=transform)
    case.select(first, tmp_path / "panel-a")
    case.select(second, tmp_path / "panel-b")
    assert _load(tmp_path / "panel-a")["selected_instruments"] == _load(
        tmp_path / "panel-b")["selected_instruments"]


@pytest.mark.parametrize("field,value,reason", [("factor", 0, "BIN_NONPOSITIVE_PRICE_OR_FACTOR"),
    ("capacity", -1, "BIN_NEGATIVE_VOLUME_AMOUNT_OR_CAPACITY"),
    ("buy_block", 2, "BIN_INVALID_BLOCK_FLAG"), ("change", float("inf"), "BIN_NONFINITE")])
def test_invalid_native_inputs_are_exact_exclusion_reasons(case, tmp_path, field, value, reason):
    root = case.seal(change=lambda stage, request, days:
                     _set_bin(stage, request["instruments"][0], field, 23, value))
    output = tmp_path / "panel"
    case.select(root, output)
    assert _load(output)["excluded_instruments"][0]["gaps"] == [{"field": field,
        "reason": reason, "sessions": [case.days[23]]}]


@pytest.mark.parametrize("kind", ["source-output", "overwrite", "input-tamper", "source-change"])
def test_source_and_new_output_protection(case, tmp_path, monkeypatch, kind):
    root = case.seal()
    output = tmp_path / "panel"
    if kind == "source-output":
        output = root / "selector-output"
    elif kind == "overwrite":
        output.mkdir()
        (output / "user.txt").write_text("preserve")
    elif kind == "input-tamper":
        _set_bin(root, case.request["instruments"][0], "close", 23, 123)
    else:
        original = universe._sources
        calls = 0

        def changed():
            nonlocal calls
            calls += 1
            return original() if calls == 1 else {"changed": "f" * 64}

        monkeypatch.setattr(universe, "_sources", changed)
    with pytest.raises(ValueError):
        case.select(root, output)
    assert not (output / "manifest.json").exists()
    assert not (root / "selector-output").exists()
    if kind == "overwrite":
        assert (output / "user.txt").read_text() == "preserve"


@pytest.mark.parametrize("name", ["selection.json", "selected-request.json", "input-files.json",
                                  "specification.json", "manifest.json", "extra.txt"])
def test_output_tampering_detected_with_external_manifest_identity(case, tmp_path, name):
    root = case.seal()
    output = tmp_path / "panel"
    manifest = case.select(root, output)
    path = output / name
    path.write_bytes(path.read_bytes() + b" " if path.exists() else b"unexpected")
    # Whitespace alone changes raw bound file hashes; the manifest itself has
    # canonical identity, so mutate an actual field there.
    if name == "manifest.json":
        value = _load(output, name)
        value["selected_count"] = 999
        path.write_text(json.dumps(signed({k: v for k, v in value.items()
                                           if k != "evidence_sha256"})))
    with pytest.raises(ValueError):
        universe.verify_research_universe_archive(output,
            manifest_sha256=manifest["evidence_sha256"])


@pytest.mark.parametrize("name", ["archive_bytes", "file_bytes", "quote_cells",
                                  "parquet_uncompressed_bytes", "decoded_bytes", "gap_cells",
                                  "minimum_free_bytes", "output_bytes"])
def test_explicit_resource_budget_failure_retained_no_automatic_retry(case, tmp_path, name):
    root = case.seal(change=lambda stage, request, days:
                     _set_bin(stage, request["instruments"][0], "close", 23, float("nan")))
    limits = budgets(**{name: 1 if name != "minimum_free_bytes" else 10**30})
    if name == "gap_cells":
        # Two gaps exceed the explicitly bounded retained evidence.
        limits[name] = 1
        root = case.seal(nonce="b", change=lambda stage, request, days:
            [_set_bin(stage, request["instruments"][0], "close", day, float("nan"))
             for day in (22, 23)])
    output = tmp_path / "panel"
    with pytest.raises(ValueError):
        case.select(root, output, limits=limits)
    assert (output / "failure.json").is_file()
    assert not (output / "manifest.json").exists()
    with pytest.raises(ValueError, match="OUTPUT_MUST_BE_NEW"):
        case.select(root, output, limits=limits)


def test_bounded_close_only_parquet_and_per_field_binary_read(case, tmp_path, monkeypatch):
    root = case.seal()
    reads = []
    original = pq.read_table

    def read(path, **kwargs):
        reads.append(kwargs)
        return original(path, **kwargs)

    monkeypatch.setattr(pq, "read_table", read)
    case.select(root, tmp_path / "panel")
    assert len(reads) == 6
    assert all(row["columns"] == ["date", "close"] and row["filters"] == [
        ("date", ">=", case.days[0]), ("date", "<=", case.days[26])] for row in reads)


def test_empty_panel_has_evidence_and_no_invalid_evaluator_request(case, tmp_path):
    def change(stage, request, days):
        for code in request["instruments"]:
            _set_bin(stage, code, "close", 23, float("nan"))

    root = case.seal(change=change)
    output = tmp_path / "panel"
    manifest = case.select(root, output)
    assert manifest["state"] == "EMPTY_COMPLETE_COVERAGE_PANEL"
    assert manifest["selected_count"] == 0
    assert not (output / "selected-request.json").exists()


def test_cli_and_external_manifest_verifier(case, tmp_path):
    root = case.seal()
    output = tmp_path / "panel"
    result = run(version_root=root, data_database=case.database,
        factor_database=case.registry.database, specification={"request": case.request,
        "budgets": budgets()}, output_root=output, source_revision="b" * 40,
        maturity_at=datetime.now(UTC))
    verify = subprocess.run([sys.executable, "-m", "scripts.select_research_universe", "verify",
        "--output-root", str(output), "--manifest-sha256", result["manifest_sha256"]],
        capture_output=True, text=True, check=True)
    assert json.loads(verify.stdout)["state"] == "VERIFIED"
    assert result["selected_count"] == 6
    assert daily._request(_load(output, "selected-request.json"), datetime.now(UTC)) == case.request


def test_selected_request_runs_existing_long_evaluator_without_shared_file_changes(case, tmp_path):
    root = case.seal(change=lambda stage, request, days:
                     _set_bin(stage, request["instruments"][0], "close", 23, float("nan")))
    output = tmp_path / "panel"
    case.select(root, output)
    selected = _load(output, "selected-request.json")
    result = run_long(version_root=root, data_database=case.database,
        factor_database=case.registry.database, specification={"request": selected,
        "segments": [{"name": "diagnostic", "start": case.days[20], "end": case.days[25]}],
        "budgets": {"dependency_cells": 1_000_000, "chunk_sessions": 2,
                    "chunk_seconds": 300, "total_seconds": 3000,
                    "output_bytes": 64 * 1024**2, "minimum_free_bytes": 1}},
        output_root=tmp_path / "evaluation", source_revision="b" * 40,
        maturity_at=datetime.now(UTC))
    assert result["chunks"] == 3
    assert result["state"] == "DIAGNOSTICS_COMPUTED"
    assert _load(tmp_path / "evaluation", "specification.json")["request"] == selected


def test_live_and_mutable_registry_rejected_before_output(case, tmp_path, monkeypatch):
    root = case.seal()
    with pytest.raises(ValueError, match="READ_ONLY_FACTOR_REGISTRY_REQUIRED"):
        universe.select_research_universe(version_root=root, data_database=case.database,
            registry=case.registry, request=case.request, budgets=budgets(),
            output_root=tmp_path / "mutable", source_revision="b" * 40, now=datetime.now(UTC))
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(RuntimeError, match="LIVE_TRADING_MUST_REMAIN_DISABLED"):
        case.select(root, tmp_path / "live")
    assert not (tmp_path / "mutable").exists()
    assert not (tmp_path / "live").exists()
