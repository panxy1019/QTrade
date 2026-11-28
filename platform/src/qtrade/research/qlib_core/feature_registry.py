"""Closed feature recipes over physically verified prepared feature tables.

Source/gap audit: the existing Alpha158 descriptor already delegates to the
pinned Qlib 0.9.7 loader. Its tables are authoritative; this registry never
implements expressions, computes labels, fills a source gap or registers user
Python. vn.py execution components do not provide feature recipe identities.
The three original feature-set interfaces remain unchanged. New recipes have
their own name, ordered qualified columns and dependency/content identity.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from qtrade.research import library_factors
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest

from . import features
from .contract import plain_path
from .public_feature_bridge import ID as PUBLIC_ID
from .public_feature_bridge import NAMES as PUBLIC_NAMES

SCHEMA = "qtrade.qlib-core-feature-recipe.v1"
COMPOSED_ID = "composed_v1"
FEATURE_SET_IDS = (*features.FEATURE_SET_IDS, COMPOSED_ID)
SOURCE_FILES = ("src/qtrade/research/qlib_core/feature_registry.py",)
WINDOWS = (5, 10, 20, 30, 60)
KBAR = ("KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2")
PRICE = ("OPEN0", "HIGH0", "LOW0", "VWAP0")
ROLLING = (
    "ROC",
    "MA",
    "STD",
    "BETA",
    "RSQR",
    "RESI",
    "MAX",
    "MIN",
    "QTLU",
    "QTLD",
    "RANK",
    "RSV",
    "IMAX",
    "IMIN",
    "IMXD",
    "CORR",
    "CORD",
    "CNTP",
    "CNTN",
    "CNTD",
    "SUMP",
    "SUMN",
    "SUMD",
    "VMA",
    "VSTD",
    "WVMA",
    "VSUMP",
    "VSUMN",
    "VSUMD",
)
ALPHA158_NAMES = (*KBAR, *PRICE, *(f"{prefix}{window}" for prefix in ROLLING for window in WINDOWS))
SETS = MappingProxyType(
    {"native9": library_factors.ALIASES, "alpha158": ALPHA158_NAMES, PUBLIC_ID: PUBLIC_NAMES}
)
THEMES = MappingProxyType(
    {
        "candlestick": KBAR,
        "price_level": PRICE,
        "price_trend": tuple(
            f"{p}{w}" for p in ("ROC", "MA", "BETA", "RSQR", "RESI") for w in WINDOWS
        ),
        "volatility": tuple(f"{p}{w}" for p in ("STD", "VSTD", "WVMA") for w in WINDOWS),
        "price_position": tuple(
            f"{p}{w}"
            for p in ("MAX", "MIN", "QTLU", "QTLD", "RANK", "RSV", "IMAX", "IMIN", "IMXD")
            for w in WINDOWS
        ),
        "return_balance": tuple(
            f"{p}{w}" for p in ("CNTP", "CNTN", "CNTD", "SUMP", "SUMN", "SUMD") for w in WINDOWS
        ),
        "volume": tuple(f"{p}{w}" for p in ("VMA", "VSUMP", "VSUMN", "VSUMD") for w in WINDOWS),
        "price_volume": tuple(f"{p}{w}" for p in ("CORR", "CORD") for w in WINDOWS),
    }
)
MEANINGS = MappingProxyType(
    {
        "KMID": "Close minus open relative to open",
        "KLEN": "High-low range relative to open",
        "KMID2": "Close-open move relative to high-low range",
        "KUP": "Upper candle shadow relative to open",
        "KUP2": "Upper shadow relative to range",
        "KLOW": "Lower candle shadow relative to open",
        "KLOW2": "Lower shadow relative to range",
        "KSFT": "Close location about high-low midpoint relative to open",
        "KSFT2": "Close location about midpoint relative to high-low range",
        "OPEN": "Current open divided by current close",
        "HIGH": "Current high divided by close",
        "LOW": "Current low divided by close",
        "VWAP": "Verified amount/volume VWAP divided by close",
        "ROC": "Historical close divided by current close; not a signed forward return",
        "MA": "Mean close level divided by current close",
        "STD": "Close level dispersion divided by close; not return volatility",
        "BETA": "Close trend slope divided by current close",
        "RSQR": "Close trend regression fit",
        "RESI": "Close trend regression residual divided by current close",
        "MAX": "Rolling high divided by current close",
        "MIN": "Rolling low divided by close",
        "QTLU": "Upper close quantile divided by current close",
        "QTLD": "Lower close quantile divided by current close",
        "RANK": "Time-series close percentile",
        "RSV": "Close position inside rolling high-low range",
        "IMAX": "Relative index of rolling high",
        "IMIN": "Relative index of rolling low",
        "IMXD": "Relative difference between high and low indices",
        "CORR": "Close level and log volume correlation",
        "CORD": "Close ratio and log volume-ratio correlation",
        "CNTP": "Proportion of positive close changes",
        "CNTN": "Proportion of negative close changes",
        "CNTD": "Positive minus negative close-change proportion",
        "SUMP": "Positive close variation share",
        "SUMN": "Negative close variation share",
        "SUMD": "Positive minus negative close variation share",
        "VMA": "Rolling mean volume relative to current volume",
        "VSTD": "Rolling volume dispersion relative to current volume",
        "WVMA": "Dispersion of absolute close-return times volume relative to its mean",
        "VSUMP": "Positive volume variation share",
        "VSUMN": "Negative volume variation share",
        "VSUMD": "Positive minus negative volume variation share",
    }
)


def column_metadata() -> list[dict[str, Any]]:
    """Explain every fixed Alpha158 field without evaluating or rewriting a formula."""
    result = []
    lagged = {
        "ROC",
        "CORD",
        "CNTP",
        "CNTN",
        "CNTD",
        "SUMP",
        "SUMN",
        "SUMD",
        "WVMA",
        "VSUMP",
        "VSUMN",
        "VSUMD",
    }
    for name in ALPHA158_NAMES:
        prefix = name if name in KBAR else re.sub(r"\d+$", "", name)
        window = int(re.search(r"\d+$", name)[0]) if name not in KBAR else 0
        theme = next(key for key, names in THEMES.items() if name in names)
        result.append(
            {
                "set": "alpha158",
                "name": name,
                "qualified_id": "alpha158." + name,
                "theme": theme,
                "description": MEANINGS[prefix],
                "window": window,
                "minimum_history_sessions": max(1, window + (prefix in lagged)),
                "source": "QLIB_0_9_7_DEFAULT_ALPHA158_DESCRIPTOR",
                "profitability_or_independence_claim": False,
            }
        )
    return result


def require(value: bool, code: str) -> None:
    if not value:
        raise ValueError("QLIB_CORE_FEATURE_" + code)


def validate_recipe(value: Any) -> list[dict[str, str]]:
    """Pure JSON grammar; requests cannot supply expressions, versions or paths."""
    require(type(value) is list and 1 <= len(value) <= sum(map(len, SETS.values())), "RECIPE_SIZE")
    result, seen = [], set()
    for row in value:
        require(type(row) is dict and set(row) == {"set", "name"}, "RECIPE_FIELDS")
        parent, name = row["set"], row["name"]
        require(
            type(parent) is str and parent in SETS and type(name) is str and name in SETS[parent],
            "UNKNOWN_COLUMN",
        )
        key = parent + "." + name
        require(key not in seen, "DUPLICATE_COLUMN")
        seen.add(key)
        result.append({"set": parent, "name": name})
    return result


def theme_recipe(theme: str) -> list[dict[str, str]]:
    require(type(theme) is str and theme in THEMES, "UNKNOWN_THEME")
    # Original Alpha158 order, rather than a UI/grouping-specific permutation.
    names = set(THEMES[theme])
    return [{"set": "alpha158", "name": name} for name in ALPHA158_NAMES if name in names]


def validate_feature_selection(spec: dict[str, Any]) -> dict[str, Any]:
    """Validate just feature fields, preserving unrelated future spec extensions."""
    name, selected = spec.get("feature_set_id", "legacy9"), spec.get("factor_ids")
    require(type(name) is str, "FEATURE_SET")
    if name == COMPOSED_ID:
        recipe = validate_recipe(spec.get("feature_recipe"))
        require(
            selected == [row["set"] + "." + row["name"] for row in recipe],
            "ORDERED_QUALIFIED_COLUMNS",
        )
        return {**spec, "feature_recipe": recipe}
    require(name in features.FEATURE_SET_IDS and "feature_recipe" not in spec, "FEATURE_SET")
    if name == "alpha158":
        require(selected == ["Alpha158"], "ALPHA158_COMPLETE")
    else:
        require(
            type(selected) is list
            and bool(selected)
            and all(type(item) is str and item in library_factors.ALIASES for item in selected)
            and len(selected) == len(set(selected)),
            "ORIGINAL_FACTOR_IDS",
        )
    return dict(spec)


def catalog() -> dict[str, Any]:
    """Metadata only: no Qlib import or expression evaluation in the API process."""
    definition = {
        "schema_version": SCHEMA,
        "id": COMPOSED_ID,
        "allowed_sets": {key: list(value) for key, value in SETS.items()},
        "alpha158_fields": column_metadata(),
        "themes": [{"id": name, "feature_recipe": theme_recipe(name)} for name in THEMES],
        "factor_id_format": "SET.NAME",
        "selection_mode": "ORDERED_EXPLICIT_COLUMNS",
        "arbitrary_expressions_allowed": False,
        "original_complete_alpha158_id": "alpha158",
    }
    return {**definition, "registry_version": digest(definition)}


def dependencies(spec: dict[str, Any]) -> list[str]:
    checked = validate_feature_selection(spec)
    if checked.get("feature_set_id", "legacy9") != COMPOSED_ID:
        return [checked.get("feature_set_id", "legacy9")]
    return list(dict.fromkeys(row["set"] for row in checked["feature_recipe"]))


def resolve(spec: dict[str, Any], definitions: dict[str, Any]) -> dict[str, Any]:
    """Resolve only known pinned descriptors; tables themselves are checked by project."""
    checked = validate_feature_selection(spec)
    require(checked.get("feature_set_id") == COMPOSED_ID, "COMPOSED_RECIPE_REQUIRED")
    parents = dependencies(checked)
    defaults = {}
    for parent in parents:
        require(parent in definitions, "DEPENDENCY_NOT_PREPARED")
        actual = definitions[parent]
        if parent == PUBLIC_ID:
            from .public_feature_bridge import verify_definition

            expected = verify_definition(actual)
        else:
            expected = features.descriptor(
                parent
            )  # Alpha158 enforces the original loader source pin.
        require(
            all(actual.get(key) == value for key, value in expected.items()),
            "PREPARED_DEFINITION_CHANGED",
        )
        require(actual["factor_ids"] == list(SETS[parent]), "COMPLETE_PARENT_COLUMN_ORDER")
        defaults[parent] = expected
    return _compose(checked, defaults)


def resolve_prepared_metadata(spec: dict[str, Any], definitions: dict[str, Any]) -> dict[str, Any]:
    """Pure composition of descriptors from an ALREADY VERIFIED preparation.

    Checks closed names, fixed metadata and descriptor/ref self-consistency.
    This does not authenticate preparation authority, its source release, files,
    expression provenance or evaluated values. The caller must verify those
    separately. Runtime resolve additionally checks the actual pinned Qlib
    descriptor; this metadata entry must never replace that runtime check.
    """
    checked = validate_feature_selection(spec)
    require(checked.get("feature_set_id") == COMPOSED_ID, "COMPOSED_RECIPE_REQUIRED")
    defaults = {}
    descriptor_keys = {
        "id",
        "factor_ids",
        "expressions",
        "native_expressions_before_field_alias",
        "input_field_aliases",
        "required_fields",
        "qlib_version",
        "numeric_policy",
        "label",
        "legacy_semantic_change",
        "future_label_validity_used_for_score_mask",
    }
    for parent in dependencies(checked):
        require(parent in definitions, "DEPENDENCY_NOT_PREPARED")
        actual = definitions[parent]
        if parent == PUBLIC_ID:
            from .public_feature_bridge import verify_definition

            defaults[parent] = verify_definition(actual)
            continue
        require(type(actual) is dict and descriptor_keys <= actual.keys(), "PREPARED_METADATA")
        body = {key: actual[key] for key in descriptor_keys}
        names, expressions = body["factor_ids"], body["expressions"]
        aliases = {"$vwap": "$alpha_vwap"} if parent == "alpha158" else {}
        require(
            body["id"] == parent
            and names == list(SETS[parent])
            and type(expressions) is list
            and len(expressions) == len(names)
            and all(type(expression) is str and expression for expression in expressions)
            and type(body["native_expressions_before_field_alias"]) is list
            and all(
                type(expression) is str
                for expression in body["native_expressions_before_field_alias"]
            )
            and expressions
            == [
                expression.replace("$vwap", "$alpha_vwap")
                for expression in body["native_expressions_before_field_alias"]
            ]
            and body["input_field_aliases"] == aliases
            and body["required_fields"]
            == sorted(set(re.findall(r"\$([a-z_]+)", " ".join(expressions))))
            and body["qlib_version"] == "0.9.7"
            and body["numeric_policy"] == "QLIB_FLOAT32_PROVIDER_NATIVE_STD_DDOF1"
            and body["label"] == "PINNED_FLOAT64_HFQ_NEXT_CLOSE_LABEL_AND_ORIGINAL_ENDPOINTS"
            and body["legacy_semantic_change"] is (parent == "native9")
            and body["future_label_validity_used_for_score_mask"] is False
            and all(not re.search(r"Ref\([^,]+,\s*-", expression) for expression in expressions),
            "PREPARED_METADATA",
        )
        version = digest(body)
        refs = [
            {
                "factor_id": f"qtrade.qlib-core.{parent}.{name}",
                "factor_version": version,
                "definition_sha256": digest(
                    {"definition": body, "name": name, "expression": expression}
                ),
            }
            for name, expression in zip(names, expressions, strict=True)
        ]
        require(
            actual.get("feature_version") == version and actual.get("factor_refs") == refs,
            "PREPARED_METADATA_DIGEST",
        )
        defaults[parent] = {**body, "feature_version": version, "factor_refs": refs}
    return _compose(checked, defaults)


def _compose(checked: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    selected = checked["feature_recipe"]
    expressions, references, fields, expressions_seen = [], [], set(), set()
    versions = {parent: definition["feature_version"] for parent, definition in defaults.items()}
    for row in selected:
        definition = defaults[row["set"]]
        offset = definition["factor_ids"].index(row["name"])
        expression = definition["expressions"][offset]
        expression_key = re.sub(r"\s+", "", expression)
        require(expression_key not in expressions_seen, "DUPLICATE_UNDERLYING_EXPRESSION")
        expressions_seen.add(expression_key)
        expressions.append(expression)
        references.append(definition["factor_refs"][offset])
        fields.update(re.findall(r"\$([a-z_]+)", expression))
    body = {
        "schema_version": SCHEMA,
        "id": COMPOSED_ID,
        "feature_recipe": selected,
        "factor_ids": list(checked["factor_ids"]),
        "factor_refs": references,
        "expressions": expressions,
        "required_fields": sorted(fields),
        "dependency_versions": versions,
        "registry_version": catalog()["registry_version"],
        "label_basis": "UNCHANGED_PREPARATION_LABELS_ENDPOINTS_AND_DAILY_ELIGIBILITY",
        "projection": "VERIFIED_PREPARED_COLUMNS_NO_RECOMPUTATION_OR_FILL",
    }
    return {**body, "feature_version": digest(body)}


def project(root: Path, receipt: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Load actual required tables, preserving every row, dtype, NaN and order.

    Caller first verifies preparation authority/source and requested time bounds.
    This additional check binds the selected physical files to that receipt.
    No derived table is written or represented as a pre-existing prepared table.
    """
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    root = plain_path(root)
    definition = resolve(spec, receipt["feature_sets"])
    tables, pins = {}, {}
    for parent in dependencies(spec):
        prepared = receipt["feature_sets"][parent]
        name = prepared["path"]
        require(
            type(name) is str
            and PurePosixPath(name).as_posix() == name
            and name == "features/" + parent + ".parquet",
            "PREPARED_TABLE_PATH",
        )
        path = plain_path(root / name)
        require(name in receipt["files"], "UNPINNED_PREPARED_TABLE")
        expected = receipt["files"][name]
        require(
            path.stat().st_size == expected["bytes"] and file_hash(path) == expected["sha256"],
            "PREPARED_TABLE_BYTES",
        )
        # Validate the complete physical parent before reading only recipe columns.
        # Full-file hashes still bind unselected values and their schema bytes.
        schema = pq.ParquetFile(path).schema_arrow
        metadata = schema.pandas_metadata
        fields = [*prepared["factor_ids"], "datetime", "instrument"]
        require(
            schema.names == fields
            and type(metadata) is dict
            and metadata.get("index_columns") == ["datetime", "instrument"]
            and [
                (column.get("field_name"), column.get("name"))
                for column in metadata.get("columns", [])
            ] == [(field, field) for field in fields],
            "PREPARED_TABLE_GRID",
        )
        selected = [
            row["name"] for row in definition["feature_recipe"] if row["set"] == parent
        ]
        table = pd.read_parquet(path, columns=selected)
        require(
            table.index.is_unique
            and table.index.is_monotonic_increasing
            and table.index.names == ["datetime", "instrument"]
            and table.columns.tolist() == selected,
            "PREPARED_TABLE_GRID",
        )
        require(file_hash(path) == expected["sha256"], "PREPARED_TABLE_CHANGED_DURING_READ")
        if tables:
            previous = next(iter(tables.values()))
            require(
                previous.index.equals(table.index)
                and previous.index.to_frame(index=False).dtypes.tolist()
                == table.index.to_frame(index=False).dtypes.tolist(),
                "DEPENDENCY_GRID_MISMATCH",
            )
        tables[parent], pins[parent] = table, {"path": name, **expected}
    parts = [
        tables[row["set"]][row["name"]].rename(row["set"] + "." + row["name"])
        for row in definition["feature_recipe"]
    ]
    frame = pd.concat(parts, axis=1)
    require(
        all(pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes)
        and not np.isinf(frame.to_numpy(dtype=float)).any(),
        "FEATURE_VALUES",
    )
    binding = {
        "schema_version": SCHEMA,
        "feature_version": definition["feature_version"],
        "factor_ids": definition["factor_ids"],
        "source_tables": pins,
        "digest_kind": "ORDERED_RECIPE_AND_PHYSICAL_PARENT_TABLES_NOT_PARQUET_BYTES",
    }
    return {
        "factors": frame,
        "factor_refs": definition["factor_refs"],
        "feature_definition": definition,
        "feature_binding": binding,
        "feature_values_sha256": digest(binding),
    }
