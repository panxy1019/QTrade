"""Small offline comparison bound to original factor/model/portfolio artifacts.

No fitting, native backtest, account action or latest discovery occurs. Original
read-only archive audits are reused unless an explicit operator-pinned receipt
binds that already-completed audit to these exact manifest and body bytes. A's
independent native score replay is never repeated by this aggregation step.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import execution_context
from qtrade.research.data_versions import file_hash
from qtrade.research.library_factors import ALIASES, validate_library_definition
from qtrade.research.qlib_publication import verify_signed
from qtrade.research.workflow import canonical, digest

SCHEMA = "qtrade.library-comparison-report.v1"
RECEIPT_SCHEMA = "qtrade.library-comparison-verifications.v1"
MAX_REPORT_BYTES = 256 * 1024
MAX_INDEX_BYTES = 128 * 1024
MAX_FILE_BYTES = 128 * 1024**2
MAX_ARCHIVE_BYTES = 512 * 1024**2
MODELS = ("ridge", "lightgbm", "elasticnet", "xgboost", "catboost")
OPTIONAL_MODELS = ("mlp",)
STRATEGIES = ("topk_dropout", "equal_daily", "score_daily", "inverse_vol_daily",
              "score_capped_daily", "equal_5session", "equal_20session")
SEGMENTS = ("valid", "test")
METRICS = ("total_return_net", "annual_return_net", "max_drawdown", "mean_daily_turnover",
           "sharpe_net", "benchmark_return", "ic", "rank_ic")
SOURCE_VERIFIERS = {
    "factor": "qtrade.research.factor_library_evaluation.verify_library_archive",
    "model": "qtrade.research.library_models.verify_model_archive",
}
PORTFOLIO_VERIFIER = "qtrade.research.qlib_benchmark_portfolio.verify_portfolio"


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("LIBRARY_COMPARISON_" + code)


def _hash(value: Any) -> bool:
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _keys(value: Any, fields: set[str], optional: set[str] | None = None) -> None:
    require(type(value) is dict and fields <= set(value)
            and set(value) <= fields | (optional or set()), "FIELDS")


def _path(value: Any) -> Path:
    require(type(value) is str and 1 <= len(value) <= 4096, "PATH")
    path = Path(value)
    require(path.is_absolute() and not any(p.is_symlink() for p in (path, *path.parents)),
            "ABSOLUTE_PLAIN_PATH")
    return path


def _pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    require(len({key for key, _ in items}) == len(items), "DUPLICATE_JSON_KEY")
    return dict(items)


class _Evidence:
    def __init__(self) -> None:
        self.pins: dict[Path, str] = {}

    def pin(self, path: Path, expected: str, bound: int = MAX_FILE_BYTES) -> None:
        _path(str(path))
        require(_hash(expected) and path.is_file() and path.stat().st_size <= bound,
                "FILE_BOUND_OR_PIN")
        require(self.pins.get(path, expected) == expected and file_hash(path) == expected,
                "PHYSICAL_PIN_MISMATCH")
        self.pins[path] = expected

    def document(self, path: Path, expected: str | None = None,
                 bound: int = MAX_INDEX_BYTES) -> dict[str, Any]:
        _path(str(path))
        require(path.is_file() and path.stat().st_size <= bound, "JSON_BYTE_BOUND")
        with path.open("rb") as handle:
            raw = handle.read(bound + 1)
        require(len(raw) <= bound, "JSON_BYTE_BOUND")
        identity = hashlib.sha256(raw).hexdigest()
        require(expected is None or identity == expected, "JSON_PHYSICAL_PIN")
        require(self.pins.get(path, identity) == identity, "FILE_CHANGED_DURING_READ")
        self.pins[path] = identity
        value = json.loads(raw, object_pairs_hook=_pairs,
                           parse_constant=lambda _: require(False, "NONFINITE_JSON"))
        require(type(value) is dict, "JSON_OBJECT")
        return dict(value)

    def unchanged(self) -> None:
        for path, expected in self.pins.items():
            require(file_hash(path) == expected, "INPUT_CHANGED_DURING_BUILD")


def _authority(value: dict[str, Any], schema: str | None = None) -> None:
    verify_signed(value)
    require(all(type(value.get(key)) is type(expected) and value[key] == expected
                for key, expected in AUTHORITY.items()), "RESEARCH_AUTHORITY")
    require(schema is None or value.get("schema_version") == schema, "SCHEMA")


def _archive(evidence: _Evidence, root: Path, identity: str
              ) -> tuple[dict[str, Any], dict[str, str]]:
    require(_hash(identity), "EXPLICIT_MANIFEST_PIN_REQUIRED")
    require(not (root / "failure.json").exists(), "FAILED_ARCHIVE_NOT_COMPLETE")
    manifest = evidence.document(root / "manifest.json", identity)
    _authority(manifest)
    raw_files = manifest.get("files")
    require(type(raw_files) is dict and 1 <= len(raw_files) <= 1024, "ARCHIVE_INVENTORY_BOUND")
    files = cast(dict[str, Any], raw_files)
    pins, total = {}, 0
    for name, entry in files.items():
        require(type(name) is str and len(name) > 0 and "\\" not in name
                and not Path(name).is_absolute() and ".." not in Path(name).parts,
                "ARCHIVE_RELATIVE_PATH")
        path = root / name
        require(path.resolve().is_relative_to(root.resolve()), "ARCHIVE_PATH_ESCAPE")
        expected = entry["sha256"] if type(entry) is dict else entry
        evidence.pin(path, expected)
        size = path.stat().st_size
        if type(entry) is dict:
            require(entry.get("bytes") == size, "ARCHIVE_FILE_SIZE")
        total += size
        require(total <= MAX_ARCHIVE_BYTES, "ARCHIVE_TOTAL_BOUND")
        pins[name] = expected
    if manifest["schema_version"] != "qtrade.factor-library-evaluation.v1":
        actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
        require(actual == set(pins) | {"manifest.json"}, "ARCHIVE_UNDECLARED_FILE")
    return manifest, pins


def _frame(evidence: _Evidence, path: Path, identity: str) -> Any:
    pq = importlib.import_module("pyarrow.parquet")
    evidence.pin(path, identity)
    parquet = pq.ParquetFile(path)
    require(parquet.metadata.num_rows <= 67800 and parquet.metadata.num_columns == 3
            and parquet.schema_arrow.names == ["score", "datetime", "instrument"],
            "SCORE_FRAME_BOUND")
    require(sum(parquet.metadata.row_group(i).total_byte_size
                for i in range(parquet.metadata.num_row_groups)) <= 32 * 1024**2,
            "SCORE_EXPANDED_BOUND")
    frame = parquet.read().to_pandas()
    require(frame.index.names == ["datetime", "instrument"] and frame.index.is_unique
            and str(frame["score"].dtype) == "float64", "SCORE_INDEX_OR_DTYPE")
    score = frame["score"].sort_index()
    require(all(math.isfinite(float(value)) for value in score), "NONFINITE_SCORE")
    evidence.pin(path, identity)
    return score


def _index_hash(index: Any) -> str:
    return digest([[str(day.date()), str(symbol)] for day, symbol in index])


def _receipt(evidence: _Evidence, index: dict[str, Any], benchmark_pin: str
              ) -> tuple[str | None, dict[str, Any]]:
    reference = index.get("source_verify_evidence")
    if reference is None:
        return None, {"sources": [], "portfolios": []}
    _keys(reference, {"path", "sha256"})
    require(_hash(reference["sha256"]), "EXPLICIT_RECEIPT_PIN_REQUIRED")
    path = _path(reference["path"])
    value = evidence.document(path, reference["sha256"])
    require(value.get("schema_version") == RECEIPT_SCHEMA
            and value.get("benchmark_contract_sha256") == benchmark_pin, "VERIFICATION_RECEIPT")
    for field in ("sources", "portfolios"):
        require(type(value.get(field)) is list and len(value[field]) <= 64,
                "VERIFICATION_RECEIPT_BOUND")
        require(len({row["manifest_sha256"] for row in value[field]}) == len(value[field]),
                "AMBIGUOUS_VERIFICATION_RECEIPT")
    return reference["sha256"], value


def _prior_verified(receipt: dict[str, Any], field: str, manifest_pin: str,
                    run_id: str, verifier: str, body_pins: dict[str, str] | None = None) -> bool:
    rows = [row for row in receipt[field] if row.get("manifest_sha256") == manifest_pin]
    if not rows:
        return False
    require(len(rows) == 1 and rows[0].get("state") == "VERIFIED"
            and rows[0].get("run_id") == run_id and rows[0].get("verifier") == verifier,
            "PRIOR_VERIFICATION_IDENTITY")
    require(all(rows[0].get(key) == value for key, value in (body_pins or {}).items()),
            "PRIOR_VERIFICATION_BODY_PIN")
    return True


def _compact_summary(row: dict[str, Any]) -> dict[str, Any]:
    return {"requested_days": row["requested_days"], "valid_pairs": row["valid_pairs"],
            "candidate_pairs": row["candidate_pairs"],
            "ic": {key: row["ic"][key] for key in ("mean", "valid_days")},
            "rank_ic": {key: row["rank_ic"][key] for key in ("mean", "valid_days")},
            "mean_group_spread": row["mean_group_spread"],
            "mean_top_group_turnover": row["mean_top_group_turnover"]}


def _factor_summary(report: dict[str, Any], index: int) -> dict[str, Any]:
    factor = report["factors"][index]
    require(factor["factor_index"] == index and factor["alias"] == ALIASES[index],
            "FACTOR_DIAGNOSTIC_IDENTITY")
    columns = ["start", "end", "requested_days", "ic", "rank_ic", "spread",
               "member_turnover", "ic_valid_days", "valid_pairs"]
    blocks = [[row["start"], row["end"], row["requested_days"], row["ic"]["mean"],
               row["rank_ic"]["mean"], row["mean_group_spread"], row["mean_top_group_turnover"],
               row["ic"]["valid_days"], row["valid_pairs"]] for row in factor["stability"]]
    return {"coverage": factor["coverage"], "summary": _compact_summary(factor["summary"]),
            "segments": [{"name": row["name"], "summary": _compact_summary(row["summary"]),
                          "groups": row["groups"]} for row in factor["segments"]],
            "stability": {"columns": columns, "rows": blocks},
            "redundancy": {"columns": ["other_factor_index", "train_spearman_mean",
                                        "train_valid_days", "train_redundant"],
                           "rows": [[row["right_factor_index"] if row["left_factor_index"] == index
                                     else row["left_factor_index"], row["train_spearman"]["mean"],
                                     row["train_spearman"]["valid_days"], row["train_redundant"]]
                                    for row in report["correlations"] if index in (
                                        row["left_factor_index"], row["right_factor_index"])],
                           "action": "KEEP_ALL_PREDECLARED_RESULTS"}}


def _source(evidence: _Evidence, entry: dict[str, Any], benchmark_root: Path,
             benchmark: dict[str, Any], benchmark_pin: str, receipt: dict[str, Any],
             archives: dict[tuple[Path, str], tuple[dict[str, Any], dict[str, str]]]
             ) -> tuple[dict[str, Any], Any]:
    _keys(entry, {"algorithm_id", "family", "root", "manifest_sha256", "score_path",
                  "score_sha256", "factor_ref"})
    family = entry["family"]
    original_algorithm = entry["algorithm_id"]
    require(type(original_algorithm) is str and family in {"factor", "model"},
            "SOURCE_ALGORITHM_NAMESPACE")
    algorithm = original_algorithm.removeprefix(family + ".")
    require((family == "factor" and algorithm in ALIASES)
            or (family == "model" and algorithm in MODELS), "SOURCE_ALGORITHM_ALLOWLIST")
    root, score_path = _path(entry["root"]), _path(entry["score_path"])
    key = (root, entry["manifest_sha256"])
    if key not in archives:
        archives[key] = _archive(evidence, *key)
    manifest, files = archives[key]
    score = _frame(evidence, score_path, entry["score_sha256"])
    if family == "factor":
        require(manifest.get("schema_version") == "qtrade.factor-library-evaluation.v1"
                and manifest.get("state") == "COMPLETE_NONPRODUCTION_FACTOR_DIAGNOSTIC",
                "FACTOR_COMPLETE_STATE")
        spec = evidence.document(root / "specification.json", files["specification.json"])
        _authority(spec, "qtrade.factor-library-evaluation.v1")
        require(manifest["specification_sha256"] == spec["evidence_sha256"]
                and manifest["run_id"] == spec["run_id"]
                and manifest["benchmark_sha256"] == spec["benchmark_sha256"] == benchmark_pin
                and spec["benchmark_id"] == benchmark["benchmark_id"], "FACTOR_SOURCE_BINDING")
        require(type(entry["factor_ref"]) is dict
                and spec["ordered_factor_refs"].count(entry["factor_ref"]) == 1,
                "SOURCE_EXACT_FACTOR_REF")
        selected = spec["ordered_factor_refs"].index(entry["factor_ref"])
        definition = validate_library_definition(spec["factor_definitions"][selected])
        require(definition["alias"] == algorithm and all(
            definition[field] == entry["factor_ref"][field]
            for field in ("factor_id", "factor_version", "definition_sha256")),
            "FACTOR_ALIAS_IS_NOT_SOURCE_AUTHENTICATION")
        original = importlib.import_module(
            "qtrade.research.factor_library_evaluation").read_library_scores(
                root, factor_ref=entry["factor_ref"])
        require(original.index.equals(score.index) and original.equals(score),
                "EXPORTED_FACTOR_SCORE_NOT_ORIGINAL")
        diagnostic = evidence.document(root / "diagnostics.json", files["diagnostics.json"],
                                        MAX_FILE_BYTES)
        summary = _factor_summary(diagnostic, selected)
        origin = {"factor_ref": entry["factor_ref"],
                  "specification_sha256": spec["evidence_sha256"]}
        verified = _prior_verified(receipt, "sources", entry["manifest_sha256"],
                                   manifest["run_id"], SOURCE_VERIFIERS[family])
        scope = "PINNED_ORIGINAL_FACTOR_ARCHIVE_AND_EXACT_SCORE_NO_NEW_NATIVE_REPLAY"
    else:
        require(entry["factor_ref"] is None
                and manifest.get("schema_version") == "qtrade.library-model-run.v1"
                and manifest.get("state") == "COMPLETE_RESEARCH_MODEL", "MODEL_COMPLETE_STATE")
        result = evidence.document(root / "result.json", files["result.json"])
        frozen = evidence.document(root / "frozen.json", files["frozen.json"])
        proof = evidence.document(root / "independent-restore.json",
                                   files["independent-restore.json"])
        for value in (result, frozen, proof):
            _authority(value, "qtrade.library-model-run.v1")
            require(value["run_id"] == manifest["run_id"]
                    and value["benchmark_id"] == benchmark["benchmark_id"]
                    and value["algorithm_id"] == algorithm, "MODEL_SOURCE_IDENTITY")
        require(manifest["algorithm_id"] == algorithm
                and manifest["benchmark_id"] == benchmark["benchmark_id"]
                and result["state"] == "COMPLETE_RESEARCH_MODEL"
                and frozen["state"] == "FROZEN_RESEARCH_ONLY"
                and proof["state"] == "RESTORE_PARITY_VERIFIED"
                and proof["frozen_sha256"] == frozen["evidence_sha256"]
                and proof["fit_methods_forbidden"] is True and proof["pickle_loaded"] is False
                and proof["rows"] == len(score)
                and proof["index_sha256"] == _index_hash(score.index)
                and _financial(proof["maximum_score_difference"])
                and 0 <= proof["maximum_score_difference"] <= 1e-10
                and files["scores.parquet"] == entry["score_sha256"], "MODEL_ORIGINAL_SCORE_PIN")
        verified = _prior_verified(receipt, "sources", entry["manifest_sha256"],
                                   manifest["run_id"], SOURCE_VERIFIERS[family])
        if not verified:
            module = importlib.import_module("qtrade.research.library_models")
            checked = module.verify_model_archive(root, benchmark_root=benchmark_root)
            require(checked == result, "MODEL_ORIGINAL_VERIFIER")
        summary = {"prediction_distribution": {
            name: result["metrics"][name]["prediction"] for name in ("train", "valid", "test")},
                   "model_structure": result["model_structure"], "train_rows": result["train_rows"]}
        origin = {"frozen_sha256": frozen["evidence_sha256"],
                  "frozen_file_sha256": files["frozen.json"],
                  "restore_proof_file_sha256": files["independent-restore.json"]}
        scope = "ORIGINAL_READ_ONLY_MODEL_ARCHIVE_AUDIT_PRIOR_NO_FIT_RESTORE_EVIDENCE"
    return {"algorithm_id": algorithm, "source_algorithm_label": original_algorithm,
            "family": family, "run_id": manifest["run_id"],
            "manifest_sha256": entry["manifest_sha256"], "score_sha256": entry["score_sha256"],
            "score_index_sha256": _index_hash(score.index), "score_rows": len(score),
            "origin": origin, "verification_scope": scope,
            "operator_pinned_prior_verification": verified, "diagnostics": summary}, score


def _financial(value: Any, *, nullable: bool = False) -> bool:
    return (nullable and value is None) or (
        type(value) in {int, float} and math.isfinite(value))


def _portfolio(evidence: _Evidence, entry: dict[str, Any], benchmark_root: Path,
                benchmark: dict[str, Any], benchmark_pin: str, receipt: dict[str, Any],
                sources: dict[str, tuple[dict[str, Any], Any]]
                ) -> tuple[dict[str, Any], dict[str, Any]]:
    _keys(entry, {"root", "manifest_sha256"})
    root = _path(entry["root"])
    manifest, files = _archive(evidence, root, entry["manifest_sha256"])
    contract = evidence.document(root / "contract.json", files["contract.json"])
    result = evidence.document(root / "result.json", files["result.json"])
    for value in (manifest, contract, result):
        _authority(value, "qtrade.qlib-benchmark-portfolio.v1")
        require(value["run_id"] == manifest["run_id"], "PORTFOLIO_RUN_IDENTITY")
    original_algorithm = contract["algorithm_id"]
    algorithm = original_algorithm.split(".", 1)[-1]
    require(algorithm in sources, "PORTFOLIO_WITHOUT_AUTHENTICATED_SOURCE")
    source, score = sources[algorithm]
    require(original_algorithm in {algorithm, source["family"] + "." + algorithm}
            and result["algorithm_id"] == original_algorithm
            and result["benchmark_id"] == contract["benchmark_id"] == benchmark["benchmark_id"]
            and contract["benchmark_contract_sha256"] == benchmark_pin
            and result["state"] == "COMPLETE_NONPRODUCTION_DIAGNOSTIC"
            and result["contract_sha256"] == contract["evidence_sha256"]
            and result["segment"] == contract["segment"] in SEGMENTS
            and result["strategy_id"] == contract["strategy"]["strategy_id"] in STRATEGIES,
            "PORTFOLIO_COMPLETE_CONTRACT")
    require(contract["signal_id"] == source["score_sha256"]
            == files["original-score.parquet"], "SIGNAL_ID_NOT_ORIGINAL_ALGORITHM_SCORE")
    archived_score = _frame(evidence, root / "original-score.parquet",
                             files["original-score.parquet"])
    require(archived_score.index.equals(score.index) and archived_score.equals(score),
            "ARCHIVED_SCORE_NOT_AUTHENTICATED_SOURCE")
    schedule = importlib.import_module("qtrade.research.library_benchmark").schedule(
        benchmark, contract["segment"])
    require(contract["schedule"] == schedule and result["executed_sessions"] == len(schedule),
            "ORIGINAL_SCHEDULE")
    predictions = _frame(evidence, root / "predictions.parquet", files["predictions.parquet"])
    selected = score[score.index.get_level_values("datetime").isin(
        importlib.import_module("pandas").to_datetime([row["session"] for row in schedule]))]
    require(predictions.index.equals(selected.index) and predictions.equals(selected),
            "EXECUTED_SCORE_VALUES_OR_INDEX_NOT_SOURCE")
    prior = _prior_verified(receipt, "portfolios", entry["manifest_sha256"], manifest["run_id"],
                            PORTFOLIO_VERIFIER,
                            {"contract_file_sha256": files["contract.json"],
                             "result_file_sha256": files["result.json"]})
    if not prior:
        module = importlib.import_module("qtrade.research.qlib_benchmark_portfolio")
        checked = module.verify_portfolio(root, benchmark_root=benchmark_root)
        require(checked == result, "ORIGINAL_PORTFOLIO_AUDIT")
    metrics = {key: result["metrics"][key] for key in METRICS}
    require(all(_financial(value, nullable=key in {"ic", "rank_ic", "sharpe_net"})
                for key, value in metrics.items())
            and _financial(result["total_fees"]) and result["total_fees"] >= 0,
            "NONFINITE_FINANCIAL_METRICS")
    grouping = {"benchmark_id": benchmark["benchmark_id"], "segment": contract["segment"],
                "benchmark_contract_sha256": benchmark_pin, "schedule_sha256": digest(schedule),
                "execution": contract["execution"], "portfolio": contract["portfolio"],
                "execution_context": execution_context.net_policy(contract["execution_context"]),
                "execution_sources_sha256": digest(contract["execution_source_sha256"]),
                "provider_inventory_sha256": contract["provider_inventory_sha256"],
                "diagnostics_policy": contract["diagnostics_policy"],
                "score_index_sha256": _index_hash(predictions.index)}
    group_id = digest(grouping)
    row = {"algorithm_id": algorithm, "family": source["family"],
           "strategy_id": result["strategy_id"], "segment": result["segment"],
           "run_id": result["run_id"], "manifest_sha256": entry["manifest_sha256"],
           "contract_sha256": result["contract_sha256"], "signal_id": contract["signal_id"],
           "source_run_id": source["run_id"], "source_manifest_sha256": source["manifest_sha256"],
           "comparison_group_id": group_id, "score_rows": len(predictions),
           "executed_sessions": result["executed_sessions"], "metrics": metrics,
           "total_fees": result["total_fees"], "performance_rank": None,
           "operator_pinned_prior_verification": prior}
    return row, {"comparison_group_id": group_id, **grouping}


def _failed(evidence: _Evidence, entry: dict[str, Any], benchmark: dict[str, Any]
             ) -> dict[str, Any]:
    _keys(entry, {"root", "failure_sha256"})
    require(_hash(entry["failure_sha256"]), "EXPLICIT_FAILURE_PIN_REQUIRED")
    root = _path(entry["root"])
    failure = evidence.document(root / "failure.json", entry["failure_sha256"])
    _authority(failure, "qtrade.library-model-run.v1")
    require(failure["state"] == "FAILED" and failure["benchmark_id"] == benchmark["benchmark_id"]
            and failure["algorithm_id"] in (*MODELS, *OPTIONAL_MODELS)
            and failure["metrics"] is None and failure["scores"] is None
            and failure["portfolio_performance"] is None and not (root / "manifest.json").exists(),
            "FAILED_MODEL_MUST_NOT_HAVE_ACCEPTED_PERFORMANCE")
    require(type(failure["error_type"]) is str
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,99}", failure["error_type"]) is not None
            and (failure["missing_dependency"] is None
                 or type(failure["missing_dependency"]) is str
                 and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,99}", failure["missing_dependency"])
                 is not None), "FAILED_MODEL_REASON_FIELDS")
    return {"algorithm_id": failure["algorithm_id"], "run_id": failure["run_id"],
            "state": "FAILED", "failure_sha256": entry["failure_sha256"],
            "error_type": failure["error_type"],
            "missing_dependency": failure["missing_dependency"],
            "metrics": None, "score_rows": None, "portfolio_performance": None,
            "performance_rank": None}


def _expected_matrix() -> set[tuple[str, str, str]]:
    return {(algorithm, "topk_dropout", segment) for algorithm in (*ALIASES, *MODELS)
            for segment in SEGMENTS} | {
                ("ridge", strategy, segment) for strategy in STRATEGIES for segment in SEGMENTS}


def build_comparison(*, benchmark_root: Path, index_path: Path, output_path: Path,
                      source_revision: str) -> dict[str, Any]:
    """Create one <=256KiB signed snapshot; incomplete matrices stay PENDING."""
    require(type(source_revision) is str and re.fullmatch(r"[a-f0-9]{40}", source_revision)
            is not None, "SOURCE_REVISION")
    require(not output_path.exists(), "CREATE_ONLY_REPORT")
    evidence = _Evidence()
    index = evidence.document(index_path)
    _keys(index, {"benchmark_contract_sha256", "sources", "portfolios", "failed_models"},
          {"source_verify_evidence"})
    require(_hash(index["benchmark_contract_sha256"])
            and type(index["sources"]) is list and len(index["sources"]) <= 16
            and type(index["portfolios"]) is list and len(index["portfolios"]) <= 64
            and type(index["failed_models"]) is list and len(index["failed_models"]) <= 6,
            "INDEX_BOUNDS")
    benchmark_pin = index["benchmark_contract_sha256"]
    benchmark = importlib.import_module("qtrade.research.library_benchmark").read_contract(
        benchmark_root, expected_sha256=benchmark_pin)
    evidence.pin(benchmark_root / "contract.json", benchmark_pin)
    receipt_pin, receipt = _receipt(evidence, index, benchmark_pin)
    sources: dict[str, tuple[dict[str, Any], Any]] = {}
    archives: dict[tuple[Path, str], tuple[dict[str, Any], dict[str, str]]] = {}
    protected = [benchmark_root, index_path]
    for entry in index["sources"]:
        source, scores = _source(evidence, entry, benchmark_root, benchmark, benchmark_pin,
                                 receipt, archives)
        require(source["algorithm_id"] not in sources, "DUPLICATE_SOURCE_ALGORITHM")
        sources[source["algorithm_id"]] = (source, scores)
        protected.extend((_path(entry["root"]), _path(entry["score_path"])))
    rows: list[dict[str, Any]] = []
    groups: dict[str, dict[str, Any]] = {}
    cells: dict[tuple[str, str, str], dict[str, Any]] = {}
    duplicate_references = 0
    expected = _expected_matrix()
    for entry in index["portfolios"]:
        row, group = _portfolio(evidence, entry, benchmark_root, benchmark, benchmark_pin,
                                 receipt, sources)
        cell = (row["algorithm_id"], row["strategy_id"], row["segment"])
        require(cell in expected, "UNDECLARED_PORTFOLIO_MATRIX_CELL")
        if cell in cells:
            require(cells[cell]["manifest_sha256"] == row["manifest_sha256"]
                    and cells[cell]["run_id"] == row["run_id"], "AMBIGUOUS_MATRIX_CELL")
            duplicate_references += 1
            continue
        rows.append(row)
        cells[cell] = row
        groups[group["comparison_group_id"]] = group
        protected.append(_path(entry["root"]))
    failed = [_failed(evidence, row, benchmark) for row in index["failed_models"]]
    protected.extend(_path(row["root"]) for row in index["failed_models"])
    pending_sources = sorted(set((*ALIASES, *MODELS)) - set(sources))
    pending_portfolios = [{"algorithm_id": algorithm, "strategy_id": strategy, "segment": segment}
                          for algorithm, strategy, segment in sorted(expected - set(cells))]
    pending_failures = sorted(set(OPTIONAL_MODELS) - {row["algorithm_id"] for row in failed})
    body = {**AUTHORITY, "schema_version": SCHEMA,
            "state": "PENDING" if pending_sources or pending_portfolios or pending_failures
            else "COMPLETE_FROZEN_MATRIX", "created_at": datetime.now(UTC).isoformat(),
            "source_revision": source_revision, "builder_source_sha256": file_hash(Path(__file__)),
            "operator_index_sha256": evidence.pins[index_path],
            "source_verify_evidence_sha256": receipt_pin,
            "benchmark": {"benchmark_id": benchmark["benchmark_id"],
                          "contract_sha256": benchmark_pin,
                          "data_version_id": benchmark["data_binding"]["data_version_id"],
                          "instrument_count": len(benchmark["instruments"]),
                          "instruments_sha256": digest(benchmark["instruments"]),
                          "session_count": len(benchmark["sessions"]),
                          "segments": benchmark["segments"]},
            "historical_test_observed": True, "unseen_test_claim": False,
            "ranking_policy": "NO_RANKING_COMPARE_ONLY_WITHIN_COMPATIBLE_GROUP",
            "comparison_dimensions": ["algorithm_id", "strategy_id"],
            "sources": [sources[key][0] for key in (*ALIASES, *MODELS) if key in sources],
            "groups": [groups[key] for key in sorted(groups)],
            "tables": {segment: sorted((row for row in rows if row["segment"] == segment),
                                       key=lambda row: (row["comparison_group_id"],
                                                        row["algorithm_id"], row["strategy_id"]))
                       for segment in SEGMENTS}, "failed_models": failed,
            "completion": {"required_sources": len(ALIASES) + len(MODELS),
                           "verified_sources": len(sources),
                           "required_unique_portfolios": len(expected),
                           "verified_unique_portfolios": len(rows),
                           "duplicate_portfolio_references_reused": duplicate_references,
                           "pending_sources": pending_sources,
                           "pending_portfolios": pending_portfolios,
                           "pending_failed_attempts": pending_failures},
            "limitations": ["POSTHOC_COMPLETE_UNIVERSE_SORTED_FIRST100_NOT_CERTIFIED_PIT",
                            "OBSERVED_2026_TEST_NOT_UNSEEN_NO_SIGN_OR_MODEL_SELECTION",
                            "CLOSE_LABEL_IC_AND_GROUPS_NOT_NEXT_OPEN_NET_RETURN",
                            "CASH_REFERENCE_ZERO_NOT_EXTERNAL_MARKET_ALPHA",
                            "TOPK_RISK_DEGREE_IS_AVAILABLE_CASH_FRACTION_NOT_80PCT_NAV_CAP",
                            "WEIGHTED_80PCT_SIGNAL_NAV_TARGET_CAN_DRIFT_WITH_LOCKS_FILLS_AND_MARKS",
                            "CAPPED_8PCT_DESIRED_WEIGHT_IS_NOT_REALIZED_POSITION_RISK_LIMIT",
                            "NATIVE_TOPK_CAN_RETAIN_MORE_THAN20_POSITIONS_WITH_HOLD_AGE_RULES",
                            "NO_FUTURE_FORWARD_ACCOUNT_OBSERVATIONS_IN_THIS_MATRIX",
                            "ORIGINAL_ARCHIVE_AUDITS_REUSED_NO_NEW_FIT_BACKTEST_OR_ACCOUNT_ACTION"]}
    report = signed(body)
    raw = canonical(report)
    require(len(raw) <= MAX_REPORT_BYTES, "SMALL_REPORT_BYTE_BOUND")
    target = output_path.resolve()
    for path in protected:
        require(target != path.resolve()
                and (not path.is_dir() or not target.is_relative_to(path.resolve())),
                "OUTPUT_OVERLAPS_SOURCE")
    _path(str(output_path))
    evidence.unchanged()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as handle:
        handle.write(raw)
    return report
