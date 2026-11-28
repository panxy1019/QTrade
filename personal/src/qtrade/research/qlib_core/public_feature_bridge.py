"""Admit numerically checked public columns into a new immutable preparation.

Only operator CLI paths are accepted here. HTTP recipes select closed columns;
they cannot select these filesystem paths. Existing prepared files are copied
byte-for-byte; public tables never replace Provider prices, labels or eligibility.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest

from . import contract, data, public_factors

ID = "public10"
NAMES = (
    "momentum252_skip21",
    "amihud20",
    "abnormal_volume20",
    "residual_momentum20_skip5",
    "idiosyncratic_vol60_low",
    "downside_risk20_low",
    "overnight_reversal20",
    "intraday_momentum20",
    "close_location_flow20",
    "high_proximity252",
)
SCHEMA = "qtrade.public-feature-preparation.v1"


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError("PUBLIC_FEATURE_BRIDGE_" + reason)


def descriptor() -> dict[str, Any]:
    catalog = {row["factor_id"]: row for row in public_factors.catalog()}
    body = {
        "id": ID,
        "factor_ids": list(NAMES),
        "schema_version": SCHEMA,
        "expressions": ["PUBLIC_REFERENCE:" + name for name in NAMES],
        "required_fields": sorted({field for name in NAMES for field in catalog[name]["fields"]}),
        "definitions": [catalog[name] for name in NAMES],
        "input_units": public_factors.FIELD_UNITS,
        "numeric_policy": "ORIGINAL_FLOAT64_HFQ_RAW_SHARES_CNY_REFERENCE_CHECKED",
        "historical_pit_certified": False,
        "prospective_inference_admitted": False,
        "missing_policy": "UNAVAILABLE_REMAINS_NAN_TRAIN_ONLY_FEATURE_PROCESSOR_LATER",
    }
    # dataclass fields arrive as tuples in the pure reference catalog. The
    # preparation is JSON; its runtime descriptor must have identical JSON types.
    body = json.loads(json.dumps(body, allow_nan=False))
    version = digest(body)
    return {
        **body,
        "feature_version": version,
        "factor_refs": [
            {
                "factor_id": "qtrade.public10." + name,
                "factor_version": version,
                "definition_sha256": catalog[name]["definition_sha256"],
            }
            for name in NAMES
        ],
    }


def verify_definition(actual: dict[str, Any]) -> dict[str, Any]:
    expected = descriptor()
    require(all(actual.get(key) == value for key, value in expected.items()), "DEFINITION_CHANGED")
    return expected


def augment(
    *,
    preparation_root: Path,
    preparation_sha256: str,
    materialization_root: Path,
    materialization_sha256: str,
    output: Path,
) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    data._disabled()
    base = contract.plain_path(preparation_root)
    materialized = contract.plain_path(materialization_root)
    target = contract.plain_path(output, exists=False)
    require(not target.exists() and target.parent.is_dir(), "CREATE_ONLY_OUTPUT")
    receipt = data.verify_preparation(base, preparation_sha256)
    for other in (
        base,
        materialized,
        Path(receipt["dataset_root"]),
        Path(__file__).resolve().parents[4],
    ):
        require(
            not target.is_relative_to(other) and not other.is_relative_to(target), "DISJOINT_OUTPUT"
        )
    path = materialized / "materialization.json"
    require(file_hash(path) == materialization_sha256, "EXPLICIT_MATERIALIZATION_PIN")
    report = contract.read_json(path)
    require(
        digest({key: value for key, value in report.items() if key != "materialization_id"})
        == report["materialization_id"],
        "MATERIALIZATION_IDENTITY",
    )
    require(
        report["state"] == "MATERIALIZED_REFERENCE_CHECKED"
        and report["numeric_validation"]["all_checks_passed"] is True
        and set(NAMES) <= set(report["numeric_validation"]["finite_verified_factors"])
        and report["numeric_validation"]["minimum_required"] >= 10,
        "TEN_REAL_REFERENCE_COLUMNS_REQUIRED",
    )
    require(
        report["dataset_id"] == receipt["dataset"]["dataset_id"]
        and report["dataset_root"] == receipt["dataset_root"]
        and report["dataset_documents"]
        == {
            "contract.json": receipt["dataset"]["contract_sha256"],
            "manifest.json": receipt["dataset"]["manifest_sha256"],
            "quality-acceptance.json": receipt["dataset"]["acceptance_sha256"],
        },
        "ACCEPTED_DATA_BINDING",
    )
    require(
        report["historical_pit_certified"] is False
        and report["input_filled"] is False
        and report["live_trading_enabled"] is False
        and report["paper_admission"] is False,
        "REFERENCE_AUTHORITY",
    )
    definitions = {row["factor_id"]: row for row in report["coverage"]}
    fixed = {row["factor_id"]: row for row in public_factors.catalog()}
    require(
        all(
            definitions[name]["definition_sha256"] == fixed[name]["definition_sha256"]
            and definitions[name]["finite_reference_checks"] > 0
            and definitions[name]["reference_checks_passed"] is True
            for name in NAMES
        ),
        "REFERENCE_FORMULAS_OR_CHECKS_CHANGED",
    )
    require(
        contract.inventory(materialized, excluded=("materialization.json",)) == report["files"],
        "REFERENCE_PHYSICAL_FILES",
    )
    checks = contract.read_json(materialized / "reference-checks.json")
    require(
        bool(checks["checks"]) and all(row["passed"] is True for row in checks["checks"]),
        "REFERENCE_CHECK_FILE",
    )
    frame = pd.read_parquet(materialized / "public-features.parquet")
    labels = pd.read_parquet(base / "inputs/eligibility-labels.parquet")
    require(
        frame.index.is_unique
        and frame.index.names == labels.index.names == ["datetime", "instrument"]
        and len(frame) == len(labels)
        and frame.index.difference(labels.index).empty
        and labels.index.difference(frame.index).empty,
        "EXACT_COMMON_GRID_NO_FILL_OR_ELIGIBILITY_FILTER",
    )
    # Exact membership has been established above; reordering cannot create rows.
    selected = frame.loc[labels.index, list(NAMES)]
    require(
        selected.index.equals(labels.index) and not np.isinf(selected.to_numpy()).any(),
        "FINITE_OR_MISSING_VALUES_ONLY",
    )
    require(ID not in receipt["feature_sets"], "PUBLIC_COLUMNS_ALREADY_PREPARED")
    target.mkdir()
    for name, pin in receipt["files"].items():
        destination = target / name
        require(destination.resolve().is_relative_to(target), "OUTPUT_PATH")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with (base / name).open("rb") as reader, destination.open("xb") as writer:
            shutil.copyfileobj(reader, writer, length=1024 * 1024)
        require(
            destination.stat().st_nlink == 1 and file_hash(destination) == pin["sha256"],
            "PRESERVED_BASE_BYTES",
        )
    provenance = target / "public-feature-provenance"
    provenance.mkdir()
    for source, name in (
        (base / "preparation.json", "base-preparation.json"),
        (path, "materialization.json"),
        (materialized / "reference-checks.json", "reference-checks.json"),
    ):
        with source.open("rb") as reader, (provenance / name).open("xb") as writer:
            shutil.copyfileobj(reader, writer)
    destination = target / "features/public10.parquet"
    selected.to_parquet(destination)
    definition = {
        **descriptor(),
        "path": "features/public10.parquet",
        "rows": len(selected),
        "feature_nan_counts": {name: int(selected[name].isna().sum()) for name in NAMES},
        "materialization_sha256": materialization_sha256,
        "materialization_id": report["materialization_id"],
    }
    body = {key: value for key, value in receipt.items() if key != "preparation_id"}
    body.update(
        prepared_at=datetime.now(UTC).isoformat(),
        feature_sets={**receipt["feature_sets"], ID: definition},
        public_feature_extension={
            "schema_version": SCHEMA,
            "base_preparation_sha256": preparation_sha256,
            "materialization_sha256": materialization_sha256,
            "historical_pit_certified": False,
            "price_or_label_fill": False,
            "all_original_prepared_bytes_preserved": True,
            "bridge_sha256": file_hash(Path(__file__)),
        },
        files=contract.inventory(target),
    )
    result = {**body, "preparation_id": digest(body)}
    require(
        file_hash(path) == materialization_sha256
        and data.verify_preparation(base, preparation_sha256) == receipt,
        "INPUT_CHANGED_DURING_COPY",
    )
    contract.write_once(target / "preparation.json", result)
    require(data.verify_preparation(target) == result, "FINAL_ORIGINAL_VERIFIER")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation-root", type=Path, required=True)
    parser.add_argument("--preparation-sha256", required=True)
    parser.add_argument("--materialization-root", type=Path, required=True)
    parser.add_argument("--materialization-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    result = augment(**vars(parser.parse_args()))
    print(
        json.dumps(
            {
                "state": result["state"],
                "preparation_id": result["preparation_id"],
                "feature_sets": list(result["feature_sets"]),
            }
        )
    )


if __name__ == "__main__":
    main()
