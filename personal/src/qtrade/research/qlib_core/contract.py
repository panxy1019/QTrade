"""Frozen migration references and create-only, physically pinned preparation files.

Reuse audit: the accepted dynamic-pool contract remains the data authority; the
original execution/data adapters remain the numerical reference. vn.py gateways
and account components do not implement retrospective research provenance.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import canonical, digest

SCHEMA = "qtrade.qlib-core-preparation.v1"
BASELINE_SCHEMA = "qtrade.qlib-core-migration-baseline.v1"
BASELINE_RUN = "general-cb118af8eb584b0299d2de9c5cd903db"
SOURCE_FILES = (
    "src/qtrade/research/qlib_core/contract.py",
    "src/qtrade/research/qlib_core/data.py",
    "src/qtrade/research/qlib_core/features.py",
    "src/qtrade/research/qlib_core/reference.py",
    "scripts/prepare_qlib_core.py",
)


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("QLIB_CORE_DATA_" + code)


def plain_path(path: Path, *, exists: bool = True) -> Path:
    path = Path(path)
    require(path.is_absolute(), "ABSOLUTE_PATH")
    require(not any(item.is_symlink() for item in (path, *path.parents)), "PATH_ALIAS")
    require(not exists or path.exists(), "PATH_MISSING")
    return path.resolve()


def read_json(path: Path) -> dict[str, Any]:
    plain_path(path)
    require(path.is_file() and path.stat().st_size <= 64 * 1024**2, "JSON_FILE")

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        require(len(items) == len(dict(items)), "DUPLICATE_JSON_KEY")
        return dict(items)

    value = json.loads(path.read_bytes(), object_pairs_hook=pairs)
    require(type(value) is dict, "JSON_OBJECT")
    return value


def write_once(path: Path, value: dict[str, Any]) -> None:
    plain_path(path.parent)
    with path.open("xb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def inventory(root: Path, *, excluded: tuple[str, ...] = ()) -> dict[str, Any]:
    result = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "ARTIFACT_SYMLINK")
        if path.is_file() and path.relative_to(root).as_posix() not in excluded:
            require(path.stat().st_nlink == 1, "ARTIFACT_HARDLINK")
            result[path.relative_to(root).as_posix()] = {
                "bytes": path.stat().st_size, "sha256": file_hash(path),
            }
    return result


def source_pins() -> dict[str, str]:
    from qtrade.research.combinatorial_execution import SOURCE_FILES as reused

    root = Path(__file__).resolve().parents[4]
    return {name: file_hash(root / name) for name in sorted(set(SOURCE_FILES) | set(reused))}


def freeze_baseline(*, platform_acceptance: Path, verified_result: Path,
                    output: Path) -> dict[str, Any]:
    """Freeze already captured verified reads; this never reloads a model or trains.

    The result argument is either the verified API result itself or the retained
    SSH capture whose stdout contains it. These are evidence inputs, not an
    authorization to load arbitrary Recorder/pickle artifacts.
    """
    accepted = read_json(platform_acceptance)
    captured = read_json(verified_result)
    result = json.loads(captured["stdout"]) if "stdout" in captured else captured
    if "observed_at" in result and "result" in result:
        result = result["result"]
    require(result["run_id"] == BASELINE_RUN == accepted["new_run"]["run_id"], "BASELINE_RUN")
    native = result["result"]
    require(native["train_rows"] == accepted["new_run"]["fit_rows"]
            and native["prediction_rows"] == accepted["new_run"]["predictions"], "BASELINE_COUNTS")
    body = {
        "schema_version": BASELINE_SCHEMA,
        "reference_run_id": BASELINE_RUN,
        "native_run_id": accepted["new_run"]["native_run_id"],
        "profile_sha256": result["profile_sha256"],
        "catalog_sha256": result["catalog_sha256"],
        "original_status": result["status"],
        "business_selection": result["spec"],
        "model_ref": native["model_ref"],
        "comparison_contracts": native["comparison_contracts"],
        "fit_rows": native["train_rows"],
        "prediction_rows": native["prediction_rows"],
        "outcomes": accepted["new_run"]["new_portfolios"],
        "fresh_process_restore": accepted["new_run"]["fresh_process_restore"],
        "evidence": {"platform_acceptance_sha256": file_hash(platform_acceptance),
                     "verified_result_capture_sha256": file_hash(verified_result)},
        "migration_tolerances": {"indices_and_missing_masks": "EXACT",
                                 "legacy9_features_and_labels": "EXACT",
                                 "ridge_scores_absolute": 1e-12,
                                 "ledger_cash_nav_absolute_cny": 1e-6,
                                 "new_native_factor_versions_require_parity": False},
        "required_checks": ["ELIGIBILITY_AND_LABEL_ENDPOINT_PURGE", "TRAIN_ONLY_PROCESSORS",
                            "NO_DOUBLE_SIGNAL_SHIFT", "ORDERS_FILLS_REJECTIONS_CASH_POSITION_NAV",
                            "FRESH_PROCESS_NO_FIT_RESTORE"],
        "historical_point_in_time_certified": False,
        "live_trading_enabled": False, "paper_admission": False,
        "limitations": ["BASELINE_PREVIOUSLY_OBSERVED_HISTORY_NOT_UNSEEN",
                        "FULL4422_ACCEPTANCE_REQUIRES_FULL4422_NATIVE_EXECUTION",
                        "REJECTED_PORTFOLIO_METRICS_REMAIN_NULL"],
    }
    sealed = {**body, "baseline_id": digest(body)}
    write_once(output, sealed)
    return sealed
