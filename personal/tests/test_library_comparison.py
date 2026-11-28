"""Format-only files test pin chains/grouping, never native algorithm acceptance.

These engineering fixtures contain explicit prior-verification receipts. They
exercise the offline merger's evidence links and cannot establish any real fit,
score calculation, backtest, account or financial performance result.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import execution_context
from qtrade.research import factor_library_evaluation as factors
from qtrade.research import library_benchmark as benchmark
from qtrade.research import library_comparison as comparison
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_registry import factor_ref
from qtrade.research.library_factors import ALIASES, library_definitions
from qtrade.research.qlib_benchmark_strategies import specification
from qtrade.research.workflow import canonical, digest


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical(value))
    return file_hash(path)


def context(executable="e" * 64):
    body = {"schema_version": execution_context.SCHEMA, "policy": execution_context.POLICY,
            "environment": {"PYTHONHASHSEED": "0"}, "hash_randomization": 0,
            "interpreter": {"implementation": "cpython", "version": "3.11.9",
                            "cache_tag": "cpython-311", "executable_sha256": executable,
                            "machine": "x86_64", "byteorder": "little",
                            "hash_algorithm": "siphash13", "hash_width": 64,
                            "hash_bits": 64, "seed_bits": 128},
            "hash_probes": {name: "123" for name in execution_context.PROBES}}
    body["hash_probes_sha256"] = digest(body["hash_probes"])
    return {**body, "evidence_sha256": digest(body)}


@pytest.fixture
def fixture(tmp_path, monkeypatch, request):
    instrument_count, session_count = getattr(request, "param", (40, 12))
    calendar = pd.bdate_range("2024-01-02", periods=session_count + 1).strftime(
        "%Y-%m-%d").tolist()
    days = calendar[:-1]
    symbols = [f"SH{600000 + index}" for index in range(instrument_count)]
    boundaries = ((0, 242), (242, 485), (485, 678)) if session_count == 678 else (
        (0, 4), (4, 8), (8, 12))
    grid = pd.MultiIndex.from_product([pd.to_datetime(days), symbols],
                                     names=["datetime", "instrument"])
    contract = {"benchmark_id": "b" * 64, "data_binding": {"data_version_id": "a" * 64},
                "instruments": symbols, "sessions": days, "calendar": calendar,
                "segments": [{"name": name, "start": days[start], "end": days[end - 1]}
                             for name, (start, end) in zip(
                                 ("train", "valid", "test"), boundaries, strict=True)],
                "portfolio": benchmark.PORTFOLIO, "execution": benchmark.EXECUTION}
    root = tmp_path / "engineering-benchmark"
    pin = write(root / "contract.json", contract)

    def read_contract(path, expected_sha256=None):
        assert path == root and expected_sha256 == pin
        return contract

    monkeypatch.setattr(benchmark, "read_contract", read_contract)
    definitions = library_definitions(source_revision="f" * 40)
    summary = {"requested_days": 12, "valid_pairs": 360, "candidate_pairs": 480,
               "ic": {"mean": "0.1234567890123456789012345678", "valid_days": 9},
               "rank_ic": {"mean": "0.2345678901234567890123456789", "valid_days": 9},
               "mean_group_spread": "0.01234567890123456789012345678",
               "mean_top_group_turnover": "0.03456789012345678901234567890"}
    correlations = [{"left_factor_index": left, "right_factor_index": right,
                     "train_spearman": {"mean": "0.3456789012345678901234567890",
                                        "valid_days": 4}, "train_redundant": False,
                     "redundancy_action": "KEEP_ALL_PREDECLARED_RESULTS"}
                    for left in range(9) for right in range(left + 1, 9)]
    # Full 9x68 shape checks the small-report budget without rerunning algorithms.
    diagnostic = {"factors": [
        {"factor_index": index, "alias": alias, "summary": summary,
         "coverage": {"requested_rows": 67800, "raw_feature_valid": 67800,
                      "shared_quality_valid": 67800, "feature_valid": 67800,
                      "label_valid": 67500, "pairs": 67500},
         "segments": [{"name": name, "summary": summary, "groups": [
             {"group": group, "valid_days": 241, "sample_count": 4820,
              "mean_daily_label": "0.001234567890123456789012345678"}
             for group in range(1, 6)]} for name in ("train", "valid", "test")],
         "stability": [{"start": days[0], "end": days[-1], **summary} for _ in range(68)]}
        for index, alias in enumerate(ALIASES)], "correlations": correlations}
    factor_root = tmp_path / "format-only-factor-archive"
    factor_root.mkdir()
    raw = [pd.Series([str(number / 100 + index) for number in range(len(grid))],
                     index=grid, dtype=object) for index in range(9)]
    scores = factors._score_frame(grid, raw, pd.Series(True, index=grid))
    factors._write_scores(factor_root / "scores.parquet", scores)
    spec = signed({**AUTHORITY, "schema_version": factors.SCHEMA,
                   "run_id": "format-only-factor-run", "benchmark_id": contract["benchmark_id"],
                   "benchmark_sha256": pin, "factor_definitions": list(definitions),
                   "ordered_factor_refs": [factor_ref(row) for row in definitions]})
    write(factor_root / "specification.json", spec)
    write(factor_root / "diagnostics.json", diagnostic)
    manifest = signed({**AUTHORITY, "schema_version": factors.SCHEMA,
                       "run_id": spec["run_id"], "benchmark_sha256": pin,
                       "specification_sha256": spec["evidence_sha256"],
                       "state": "COMPLETE_NONPRODUCTION_FACTOR_DIAGNOSTIC",
                       "files": {name: file_hash(factor_root / name) for name in (
                           "specification.json", "diagnostics.json", "scores.parquet")}})
    manifest_pin = write(factor_root / "manifest.json", manifest)
    value = SimpleNamespace(root=root, pin=pin, contract=contract, grid=grid, days=days,
                            tmp=tmp_path, factor_root=factor_root, factor_manifest=manifest_pin,
                            refs=[factor_ref(row) for row in definitions], source_entries={},
                            source_scores={}, portfolio_entries=[], source_receipts={},
                            portfolio_receipts={}, failed=[], output=tmp_path / "report.json")
    return value


def add_factor(p, alias):
    index = ALIASES.index(alias)
    score = factors.read_library_scores(p.factor_root, factor_ref=p.refs[index])
    score_path = p.tmp / "exports" / (alias + ".parquet")
    score_path.parent.mkdir(exist_ok=True)
    score.to_frame().to_parquet(score_path)
    entry = {"algorithm_id": alias, "family": "factor", "root": str(p.factor_root),
             "manifest_sha256": p.factor_manifest, "score_path": str(score_path),
             "score_sha256": file_hash(score_path), "factor_ref": p.refs[index]}
    p.source_entries[alias], p.source_scores[alias] = entry, score
    p.source_receipts[p.factor_manifest] = {
        "manifest_sha256": p.factor_manifest, "run_id": "format-only-factor-run",
        "state": "VERIFIED", "verifier": comparison.SOURCE_VERIFIERS["factor"]}
    return entry


def add_model(p, algorithm="ridge"):
    root = p.tmp / ("format-only-model-" + algorithm)
    root.mkdir()
    score = pd.Series([number / 100 for number in range(len(p.grid))],
                      index=p.grid, name="score", dtype="float64")
    score.to_frame().to_parquet(root / "scores.parquet")
    header = {**AUTHORITY, "schema_version": "qtrade.library-model-run.v1",
              "run_id": "format-only-model-run-" + algorithm,
              "algorithm_id": algorithm, "benchmark_id": p.contract["benchmark_id"]}
    frozen = signed({**header, "state": "FROZEN_RESEARCH_ONLY"})
    write(root / "frozen.json", frozen)
    proof = signed({**header, "state": "RESTORE_PARITY_VERIFIED",
                    "frozen_sha256": frozen["evidence_sha256"], "fit_methods_forbidden": True,
                    "pickle_loaded": False, "rows": len(score),
                    "index_sha256": comparison._index_hash(score.index),
                    "maximum_score_difference": 0.0})
    write(root / "independent-restore.json", proof)
    result = signed({**header, "state": "COMPLETE_RESEARCH_MODEL", "train_rows": 120,
                     "model_structure": {"format": "FORMAT_ONLY_ENGINEERING_FIXTURE"},
                     "metrics": {name: {"prediction": {"rows": 160, "finite_rows": 160,
                                                        "unique": 160, "mean": 0.1,
                                                        "std_ddof0": 0.02, "minimum": -0.1,
                                                        "maximum": 0.3}}
                                 for name in ("train", "valid", "test")}})
    write(root / "result.json", result)
    manifest = signed({**header, "state": "COMPLETE_RESEARCH_MODEL", "files": {
        path.name: {"sha256": file_hash(path), "bytes": path.stat().st_size}
        for path in root.iterdir()}})
    manifest_pin = write(root / "manifest.json", manifest)
    entry = {"algorithm_id": algorithm, "family": "model", "root": str(root),
             "manifest_sha256": manifest_pin, "score_path": str(root / "scores.parquet"),
             "score_sha256": file_hash(root / "scores.parquet"), "factor_ref": None}
    p.source_entries[algorithm], p.source_scores[algorithm] = entry, score
    p.source_receipts[manifest_pin] = {"manifest_sha256": manifest_pin,
                                       "run_id": header["run_id"], "state": "VERIFIED",
                                       "verifier": comparison.SOURCE_VERIFIERS["model"]}
    return entry


def add_portfolio(p, algorithm, strategy="topk_dropout", segment="valid", net=0.05, runtime=None,
                  driver_label=None):
    root = p.tmp / ("portfolio-" + algorithm + "-" + strategy + "-" + segment)
    root.mkdir()
    source = p.source_entries[algorithm]
    score_path = Path(source["score_path"])
    (root / "original-score.parquet").write_bytes(score_path.read_bytes())
    schedule = benchmark.schedule(p.contract, segment)
    predictions = p.source_scores[algorithm].loc[
        p.source_scores[algorithm].index.get_level_values("datetime").isin(
            pd.to_datetime([row["session"] for row in schedule]))]
    predictions.to_frame().to_parquet(root / "predictions.parquet")
    run_id = "format-only-portfolio-" + root.name
    label = driver_label or algorithm
    contract = signed({**AUTHORITY, "schema_version": "qtrade.qlib-benchmark-portfolio.v1",
                       "run_id": run_id, "benchmark_id": p.contract["benchmark_id"],
                       "benchmark_contract_sha256": p.pin, "algorithm_id": label,
                       "signal_id": source["score_sha256"], "strategy": specification(strategy),
                       "segment": segment, "schedule": schedule,
                       "execution_context": runtime or context(),
                       "execution_source_sha256": {"format-only-fixture.py": "f" * 64},
                       "provider_inventory_sha256": "d" * 64,
                       "execution": p.contract["execution"], "portfolio": p.contract["portfolio"],
                       "diagnostics_policy": {"minimum_ic_pairs": 30,
                                              "label_endpoint": "WITHIN_SEGMENT",
                                              "aggregate": "MEAN_VALID_DAYS_ONLY"}})
    write(root / "contract.json", contract)
    result = signed({**AUTHORITY, "schema_version": "qtrade.qlib-benchmark-portfolio.v1",
                     "run_id": run_id, "benchmark_id": p.contract["benchmark_id"],
                     "algorithm_id": label, "strategy_id": strategy, "segment": segment,
                     "contract_sha256": contract["evidence_sha256"],
                     "executed_sessions": len(schedule),
                     "state": "COMPLETE_NONPRODUCTION_DIAGNOSTIC",
                     "metrics": {"total_return_net": net, "annual_return_net": net * 2,
                                 "max_drawdown": -0.03, "mean_daily_turnover": 0.2,
                                 "sharpe_net": 0.5, "benchmark_return": 0.0,
                                 "ic": None, "rank_ic": None}, "total_fees": 12.3})
    write(root / "result.json", result)
    return repin_portfolio(p, root)


def repin_portfolio(p, root):
    result = json.loads((root / "result.json").read_bytes())
    manifest = signed({**AUTHORITY, "schema_version": "qtrade.qlib-benchmark-portfolio.v1",
                       "run_id": result["run_id"], "files": {
                           path.name: file_hash(path) for path in root.iterdir()
                           if path.name != "manifest.json"}})
    identity = write(root / "manifest.json", manifest)
    p.portfolio_entries = [entry for entry in p.portfolio_entries if entry["root"] != str(root)]
    p.portfolio_entries.append({"root": str(root), "manifest_sha256": identity})
    p.portfolio_receipts[identity] = {
        "manifest_sha256": identity, "run_id": result["run_id"], "state": "VERIFIED",
        "verifier": comparison.PORTFOLIO_VERIFIER,
        "contract_file_sha256": file_hash(root / "contract.json"),
        "result_file_sha256": file_hash(root / "result.json")}
    return root


def add_failed(p, algorithm):
    root = p.tmp / ("failed-" + algorithm)
    missing = {"mlp": "torch"}.get(algorithm, algorithm)
    value = signed({**AUTHORITY, "schema_version": "qtrade.library-model-run.v1",
                    "run_id": "format-only-failed-" + algorithm,
                    "benchmark_id": p.contract["benchmark_id"], "algorithm_id": algorithm,
                    "state": "FAILED", "metrics": None, "scores": None,
                    "portfolio_performance": None, "error_type": "ModuleNotFoundError",
                    "missing_dependency": missing})
    identity = write(root / "failure.json", value)
    p.failed.append({"root": str(root), "failure_sha256": identity})


def build(p):
    receipt = {"schema_version": comparison.RECEIPT_SCHEMA,
               "benchmark_contract_sha256": p.pin,
               "sources": list(p.source_receipts.values()),
               "portfolios": list(p.portfolio_receipts.values())}
    receipt_path = p.tmp / "operator-prior-verifications.json"
    receipt_pin = write(receipt_path, receipt)
    index = {"benchmark_contract_sha256": p.pin, "sources": list(p.source_entries.values()),
             "portfolios": p.portfolio_entries, "failed_models": p.failed,
             "source_verify_evidence": {"path": str(receipt_path), "sha256": receipt_pin}}
    index_path = p.tmp / "operator-index.json"
    write(index_path, index)
    return comparison.build_comparison(benchmark_root=p.root, index_path=index_path,
                                       output_path=p.output, source_revision="a" * 40)


def test_complete_matrix_exact_source_chain_and_all_blocks_fit_small_report(fixture):
    p = fixture
    for alias in ALIASES:
        add_factor(p, alias)
    for algorithm in comparison.MODELS:
        add_model(p, algorithm)
    for number, (algorithm, strategy, segment) in enumerate(sorted(comparison._expected_matrix())):
        add_portfolio(p, algorithm, strategy, segment, net=number / 100)
    for algorithm in ("xgboost", "catboost", "mlp"):
        add_failed(p, algorithm)
    # Same original ridge Topk refs belong to both matrices and are reused once.
    p.portfolio_entries.extend(deepcopy([row for row in p.portfolio_entries
                                        if "ridge-topk_dropout" in row["root"]]))
    report = build(p)
    assert report["state"] == "COMPLETE_FROZEN_MATRIX"
    assert report["completion"]["verified_unique_portfolios"] == 40
    assert report["completion"]["duplicate_portfolio_references_reused"] == 2
    assert len(report["tables"]["valid"]) == len(report["tables"]["test"]) == 20
    assert len(report["groups"]) == 2 and len(report["sources"]) == 14
    assert all(len(source["diagnostics"]["stability"]["rows"]) == 68
               for source in report["sources"] if source["family"] == "factor")
    assert all(row["metrics"] is row["performance_rank"] is None for row in report["failed_models"])
    assert p.output.stat().st_size <= comparison.MAX_REPORT_BYTES
    assert str(p.tmp) not in p.output.read_text()
    with pytest.raises(ValueError, match="CREATE_ONLY"):
        build(p)


def test_pending_and_failed_values_are_unknown_and_not_zero_ranked(fixture):
    p = fixture
    add_failed(p, "xgboost")
    report = build(p)
    assert report["state"] == "PENDING"
    assert len(report["completion"]["pending_portfolios"]) == 40
    assert report["tables"] == {"valid": [], "test": []}
    assert report["failed_models"][0]["metrics"] is None
    assert report["failed_models"][0]["performance_rank"] is None


def test_original_three_model_matrix_stays_pending_and_prior_failures_never_count_as_success(
        fixture):
    p = fixture
    for alias in ALIASES:
        add_factor(p, alias)
    for algorithm in ("ridge", "lightgbm", "elasticnet"):
        add_model(p, algorithm)
    original = {cell for cell in comparison._expected_matrix()
                if cell[0] not in {"xgboost", "catboost"}}
    for algorithm, strategy, segment in sorted(original):
        add_portfolio(p, algorithm, strategy, segment)
    for algorithm in ("xgboost", "catboost", "mlp"):
        add_failed(p, algorithm)
    report = build(p)
    assert report["state"] == "PENDING"
    assert report["completion"]["required_sources"] == 14
    assert report["completion"]["verified_sources"] == 12
    assert report["completion"]["required_unique_portfolios"] == 40
    assert report["completion"]["verified_unique_portfolios"] == 36
    assert report["completion"]["pending_sources"] == ["catboost", "xgboost"]
    assert len(report["completion"]["pending_portfolios"]) == 4
    assert report["completion"]["pending_failed_attempts"] == []
    assert all(row["metrics"] is None for row in report["failed_models"])


def test_actual_driver_prefixes_bind_factor_model_and_portfolio_sources(fixture):
    p = fixture
    factor = add_factor(p, "momentum20")
    model = add_model(p, "ridge")
    factor["algorithm_id"] = "factor.momentum20"
    model["algorithm_id"] = "model.ridge"
    add_portfolio(p, "momentum20", driver_label="factor.momentum20")
    add_portfolio(p, "ridge", driver_label="model.ridge")
    report = build(p)
    assert [(row["algorithm_id"], row["source_algorithm_label"], row["family"])
            for row in report["sources"]] == [
        ("momentum20", "factor.momentum20", "factor"), ("ridge", "model.ridge", "model")]
    assert {row["algorithm_id"] for row in report["tables"]["valid"]} == {
        "momentum20", "ridge"}
    assert all(row["performance_rank"] is None for row in report["tables"]["valid"])
    p.output.unlink()
    root = Path(next(row["root"] for row in p.portfolio_entries if "ridge-" in row["root"]))
    for name in ("contract.json", "result.json"):
        body = json.loads((root / name).read_bytes())
        body.pop("evidence_sha256")
        body["algorithm_id"] = "factor.ridge"
        if name == "result.json":
            body["contract_sha256"] = json.loads((root / "contract.json").read_bytes())[
                "evidence_sha256"]
        write(root / name, signed(body))
    repin_portfolio(p, root)
    with pytest.raises(ValueError, match="PORTFOLIO_COMPLETE_CONTRACT"):
        build(p)


def test_contexts_separate_ranking_but_strategy_and_algorithm_are_dimensions(fixture):
    p = fixture
    add_factor(p, "momentum20")
    add_factor(p, "momentum60")
    add_portfolio(p, "momentum20", net=0.3)
    add_portfolio(p, "momentum60", net=-0.2, runtime=context("a" * 64))
    add_model(p, "ridge")
    add_portfolio(p, "ridge", net=0.1)
    add_portfolio(p, "ridge", strategy="equal_daily", net=0.4)
    report = build(p)
    rows = report["tables"]["valid"]
    isolated = next(row for row in rows if row["algorithm_id"] == "momentum60")
    assert isolated["performance_rank"] is None
    together = [row for row in rows if row["algorithm_id"] != "momentum60"]
    assert len({row["comparison_group_id"] for row in together}) == 1
    assert all(row["performance_rank"] is None for row in together)


@pytest.mark.parametrize("fault", ["export", "factor_ref", "signal", "prediction", "receipt"])
def test_operator_labels_and_rehashed_bodies_cannot_replace_original_source(fixture, fault):
    p = fixture
    source = add_factor(p, "momentum20")
    root = add_portfolio(p, "momentum20")
    if fault == "export":
        path = Path(source["score_path"])
        frame = pd.read_parquet(path)
        frame.iloc[0, 0] += 1
        frame.to_parquet(path)
        source["score_sha256"] = file_hash(path)
    if fault == "factor_ref":
        source["factor_ref"] = {**source["factor_ref"], "factor_version": "e" * 64}
    if fault == "signal":
        contract = json.loads((root / "contract.json").read_bytes())
        contract.pop("evidence_sha256")
        contract["signal_id"] = "e" * 64
        contract = signed(contract)
        write(root / "contract.json", contract)
        result = json.loads((root / "result.json").read_bytes())
        result.pop("evidence_sha256")
        result["contract_sha256"] = contract["evidence_sha256"]
        write(root / "result.json", signed(result))
        repin_portfolio(p, root)
    if fault == "prediction":
        path = root / "predictions.parquet"
        frame = pd.read_parquet(path)
        frame.iloc[0, 0] += 100
        frame.to_parquet(path)
        repin_portfolio(p, root)
    if fault == "receipt":
        key = p.portfolio_entries[0]["manifest_sha256"]
        p.portfolio_receipts[key]["result_file_sha256"] = "e" * 64
    with pytest.raises(ValueError):
        build(p)
    assert not p.output.exists()


def test_missing_manifest_pin_is_not_implicit_discovery_and_failures_cannot_be_zero(fixture):
    p = fixture
    source = add_factor(p, "momentum20")
    source["manifest_sha256"] = None
    with pytest.raises(ValueError, match="EXPLICIT_MANIFEST_PIN"):
        build(p)
    source["manifest_sha256"] = p.factor_manifest
    add_failed(p, "xgboost")
    path = Path(p.failed[0]["root"]) / "failure.json"
    body = json.loads(path.read_bytes())
    body.pop("evidence_sha256")
    body["metrics"] = {"total_return_net": 0}
    p.failed[0]["failure_sha256"] = write(path, signed(body))
    with pytest.raises(ValueError, match="FAILED_MODEL_MUST_NOT"):
        build(p)


def test_cli_calls_original_builder_and_only_prints_small_pinned_summary(fixture, monkeypatch,
                                                                       capsys):
    from scripts.run_library_comparison import main

    p = fixture
    add_factor(p, "momentum20")
    add_portfolio(p, "momentum20")
    original = build(p)
    output = p.tmp / "cli-report.json"
    monkeypatch.setattr("sys.argv", ["run_library_comparison", "--benchmark-root", str(p.root),
                                    "--index-path", str(p.tmp / "operator-index.json"),
                                    "--output-path", str(output), "--source-revision", "a" * 40])
    main()
    stdout = capsys.readouterr().out
    summary = json.loads(stdout)
    report = json.loads(output.read_bytes())
    assert summary["state"] == report["state"] == original["state"] == "PENDING"
    assert summary["report_sha256"] == file_hash(output)
    assert summary["evidence_sha256"] == report["evidence_sha256"]
    assert summary["verified_sources"] == summary["verified_unique_portfolios"] == 1
    assert len(stdout) <= 512 and str(p.tmp) not in stdout
