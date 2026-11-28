"""API metadata and physical admission for controlled prepared-column recipes.

This reader does not import Qlib or evaluate expressions. Preparation authority
is checked by GeneralResearch; the runtime still checks native descriptors and
all values. A recipe never creates a fictitious composed preparation table.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import feature_registry, processor_registry
from qtrade.research.workflow import digest


def require(value: bool, code: str) -> None:
    if not value:
        raise ValueError("GENERAL_RESEARCH_FEATURE_" + code)


def _parent(root: Path, receipt: dict[str, Any], parent: str, *, index: bool) -> tuple[Any, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    definition = receipt["feature_sets"][parent]
    name = definition["path"]
    require(
        name == "features/" + parent + ".parquet" and name in receipt["files"],
        "PINNED_PARENT_TABLE_REQUIRED",
    )
    path = root / name
    require(
        path.is_absolute()
        and not any(p.is_symlink() for p in (path, *path.parents))
        and path.is_file()
        and path.stat().st_nlink == 1,
        "PARENT_TABLE_ALIAS",
    )
    pin = receipt["files"][name]
    require(
        path.stat().st_size == pin["bytes"] and file_hash(path) == pin["sha256"],
        "PARENT_TABLE_CHANGED",
    )
    parquet = pq.ParquetFile(path)
    names = definition["factor_ids"]
    require(
        0 < parquet.metadata.num_rows <= 5_000_000
        and parquet.schema_arrow.names == [*names, "datetime", "instrument"]
        and all(
            pa.types.is_floating(parquet.schema_arrow.field(name).type)
            or pa.types.is_integer(parquet.schema_arrow.field(name).type)
            for name in names
        ),
        "PARENT_TABLE_SCHEMA",
    )
    grid = parquet.read(columns=["datetime", "instrument"]) if index else None
    if grid is not None:
        import pandas as pd

        # Arrow's pandas metadata would restore these two physical columns as
        # an index and leave an empty DataFrame. Validate the actual columns.
        coordinates = grid.to_pandas(ignore_metadata=True)
        ordered = pd.MultiIndex.from_frame(coordinates)
        require(
            not coordinates.isna().any().any()
            and ordered.is_unique
            and ordered.is_monotonic_increasing,
            "PARENT_GRID",
        )
    require(file_hash(path) == pin["sha256"], "PARENT_TABLE_CHANGED_DURING_READ")
    return {"path": name, "bytes": pin["bytes"], "sha256": pin["sha256"]}, grid


def prepared_binding(
    root: Path, receipt: dict[str, Any], spec: dict[str, Any], *, verify_grid: bool = True,
    parent_evidence: CatalogParentEvidence | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve the recipe from pinned metadata and actual original parent files."""
    definition = feature_registry.resolve_prepared_metadata(spec, receipt["feature_sets"])
    sources, previous = {}, None
    for parent in feature_registry.dependencies(spec):
        pin, grid = (_parent(root, receipt, parent, index=verify_grid)
                     if parent_evidence is None else
                     parent_evidence.read(root, receipt, parent, index=verify_grid))
        require(previous is None or grid is None or grid.equals(previous), "PARENT_GRID_MISMATCH")
        previous = grid
        sources[parent] = pin
    binding = {
        "schema_version": feature_registry.SCHEMA,
        "feature_version": definition["feature_version"],
        "factor_ids": definition["factor_ids"],
        "source_tables": sources,
        "digest_kind": "ORDERED_RECIPE_AND_PHYSICAL_PARENT_TABLES_NOT_PARQUET_BYTES",
    }
    return definition, binding


def availability(root: Path, receipt: dict[str, Any], *,
                 parent_evidence: CatalogParentEvidence | None = None) -> dict[str, Any]:
    """Catalog records per-parent availability; mixed exact grids are checked at submit."""
    rows = []
    for parent, names in feature_registry.SETS.items():
        if parent not in receipt["feature_sets"]:
            rows.append({"set": parent, "state": "UNAVAILABLE", "reason": "NOT_PREPARED"})
            continue
        probe = {
            "feature_set_id": feature_registry.COMPOSED_ID,
            "factor_ids": [parent + "." + names[0]],
            "feature_recipe": [{"set": parent, "name": names[0]}],
        }
        try:
            definition, binding = prepared_binding(root, receipt, probe, verify_grid=False,
                                                   parent_evidence=parent_evidence)
            rows.append(
                {
                    "set": parent,
                    "state": "PHYSICAL_PARENT_VERIFIED",
                    "columns": list(names),
                    "column_count": len(names),
                    "dependency_version": definition["dependency_versions"][parent],
                    "table_sha256": binding["source_tables"][parent]["sha256"],
                }
            )
        except (KeyError, TypeError, ValueError, OSError) as error:
            rows.append({"set": parent, "state": "UNAVAILABLE", "reason": type(error).__name__})
    return {
        "dependencies": rows,
        "ready_sets": [row["set"] for row in rows if row["state"] == "PHYSICAL_PARENT_VERIFIED"],
        "composed_table_exists": False,
        "selected_mixed_grid_checked_at_submission": True,
    }


def processor_metadata(identity: dict[str, Any]) -> dict[str, Any]:
    value = identity.get("processor")
    if value == "NATIVE_ZSCORE_PURGED_TRAIN_ONLY_ZERO_FILL_FEATURE_NAN_NOT_PRICE":
        return processor_registry.descriptor()
    require(
        any(value == processor_registry.descriptor(recipe) for recipe in
            (processor_registry.ROBUST, processor_registry.RANK)),
        "FROZEN_PROCESSOR_UNDETERMINED",
    )
    return dict(value)


def label_options() -> list[dict[str, Any]]:
    """Pure descriptors; numerical source projection remains in the Qlib worker."""
    from qtrade.research.qlib_core import label_registry

    return label_registry.catalog()


def check_composed_identity(
    root: Path, receipt: dict[str, Any], identity: dict[str, Any], *,
    parent_evidence: CatalogParentEvidence | None = None,
) -> tuple[list[str], dict[str, Any]]:
    spec = {
        "feature_set_id": feature_registry.COMPOSED_ID,
        "factor_ids": identity["factor_ids"],
        "feature_recipe": identity["feature_recipe"],
    }
    definition, binding = prepared_binding(root, receipt, spec, parent_evidence=parent_evidence)
    require(
        identity["factor_refs"] == definition["factor_refs"]
        and identity["feature_recipe_version"] == definition["feature_version"]
        and identity["feature_values_sha256"] == digest(binding)
        and identity["feature_values_digest_kind"] == binding["digest_kind"],
        "FROZEN_COMPOSED_FEATURE_BINDING",
    )
    return list(definition["factor_ids"]), definition


class CatalogParentEvidence:
    """One catalog response shares verified parents; no cross-request cache.

    The first read retains all existing physical/schema/ordered-grid checks.
    A final physical hash check prevents changed files from entering the response.
    Submission uses the original uncached path and full admission independently.
    """

    def __init__(self) -> None:
        self._parents: dict[str, tuple[dict[str, Any], Any, Path]] = {}

    def read(self, root: Path, receipt: dict[str, Any], parent: str,
             *, index: bool) -> tuple[Any, Any]:
        definition = receipt["feature_sets"][parent]
        name = definition["path"]
        key = digest({"root": str(root), "parent": parent, "definition": definition,
                      "pin": receipt["files"][name]})
        if key not in self._parents:
            pin, grid = _parent(root, receipt, parent, index=True)
            self._parents[key] = (pin, grid, root / name)
        pin, grid, _ = self._parents[key]
        return dict(pin), grid if index else None

    def finish(self) -> None:
        for pin, _, path in self._parents.values():
            require(path.is_absolute() and path.is_file()
                    and not any(p.is_symlink() for p in (path, *path.parents))
                    and path.stat().st_nlink == 1 and path.stat().st_size == pin["bytes"]
                    and file_hash(path) == pin["sha256"], "CATALOG_PARENT_CHANGED")
