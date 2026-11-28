"""Reviewed native factors in an isolated extension of the original FactorRegistry.

Reuse audit: inherit its database/link checks, read-only mode, SQLite schema and
transaction/locking implementation. Old definitions and Decimal scorers remain
unchanged; the new expression allowlist has its own schema and source identity.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from qtrade.monitoring.data_freshness import AUTHORITY
from qtrade.research.data_versions import file_hash
from qtrade.research.factor_registry import (
    FactorDefinition,
    FactorRef,
    FactorRegistry,
    _disabled,
    _seal,
    builtin_definitions,
    factor_ref,
    validate_definition,
)
from qtrade.research.workflow import canonical

SCHEMA = "qtrade.library-factor-definition.v1"
SOURCE = "src/qtrade/research/library_factors.py"
NATIVE_SOURCES = {
    "qlib.contrib.data.loader": "814b7f7ab3d418ae3c87ce352220080b239eba2670eac9e38376b794be4075cb",
    "qlib.data.data": "9156bfef585b9e2d22d4d1ba5831efdb63b419d24846ee738eee237090ff6a24",
    "qlib.data.ops": "6f648355725a85a9f17528d864281fc065f8a4f887261a9909f7495d5db42760",
}
REVIEWED = (
    ("momentum60", "$close/Ref($close,60)-1", ("close",), 61),
    ("reversal1", "1-$close/Ref($close,1)", ("close",), 2),
    ("lowvol10", "0-Std($close/Ref($close,1)-1,10)", ("close",), 11),
    ("price_volume_corr20", "0-Corr($close,Log($volume+1),20)", ("close", "volume"), 20),
    ("liquidity_amount20", "Log(Mean($amount,20)+1)", ("amount",), 20),
    ("rsv20", "($close-Min($low,20))/(Max($high,20)-Min($low,20)+1e-12)",
     ("close", "high", "low"), 20),
)
ALIASES = ("momentum20", "reversal5", "lowvol20", *(row[0] for row in REVIEWED))


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("LIBRARY_FACTOR_" + code)


def _sources() -> dict[str, str]:
    return {SOURCE: file_hash(Path(__file__).resolve())}


def _new_definitions(revision: str, sources: dict[str, str]) -> tuple[FactorDefinition, ...]:
    return tuple(_seal({
        **AUTHORITY, "schema_version": SCHEMA, "factor_id": "qtrade.library." + alias,
        "alias": alias, "frequency": "day", "price_basis": "QLIB_NORMALIZED_ADJUSTMENT_UNCERTIFIED",
        "engine": "NATIVE_QLIB_0_9_7_EXPRESSION", "expression": expression,
        "input_fields": list(fields), "required_sessions": required,
        "direction": "HIGH_SCORE_NO_VALID_OR_TEST_SIGN_SELECTION", "dependencies": [],
        "missing_policy": "FULL_COMMON_SESSION_WARMUP_POSITIVE_FIELDS_FINITE_OUTPUT_NO_FILL",
        "time_policy": "NO_FUTURE_FEATURE_DEPENDENCY_RETROSPECTIVE_CLOCKS_DISCLOSED",
        "numeric_policy": "QLIB_PROVIDER_FLOAT32_NATIVE_ROLLING_STD_DDOF1_NOT_OLD_DDOF0",
        "native_sources": NATIVE_SOURCES,
        "source": {"revision": revision, "files": sources,
                   "binding": "EXACT_FILE_BYTES_REVISION_LABEL_NOT_GIT_CERTIFICATION"},
    }) for alias, expression, fields, required in REVIEWED)


def library_definitions(*, source_revision: str) -> tuple[FactorDefinition, ...]:
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION")
    old = builtin_definitions(source_revision=source_revision,
                              price_basis="QLIB_NORMALIZED_ADJUSTMENT_UNCERTIFIED")[:3]
    return (*old, *_new_definitions(source_revision, _sources()))


def validate_library_definition(value: Any, *, verify_runtime_source: bool = True
                                ) -> FactorDefinition:
    require(type(value) is dict, "DEFINITION_REQUIRED")
    if value.get("schema_version") != SCHEMA:
        result = validate_definition(value, verify_runtime_source=verify_runtime_source)
        require(result["alias"] in ALIASES[:3], "LEGACY_FACTOR_NOT_IN_LIBRARY")
        return result
    try:
        encoded = canonical(value)
        result = cast(FactorDefinition, json.loads(encoded))
        source = result["source"]
        revision, sources = source["revision"], source["files"]
        require(type(revision) is str and re.fullmatch(r"[a-f0-9]{40}", revision) is not None,
                "SOURCE_REVISION")
        require(type(sources) is dict and set(sources) == {SOURCE}
                and all(type(item) is str and re.fullmatch(r"[a-f0-9]{64}", item) is not None
                        for item in sources.values()), "SOURCE_FIELDS")
        expected = next((row for row in _new_definitions(revision, sources)
                         if row["alias"] == result["alias"]), None)
        require(expected is not None and canonical(expected) == encoded, "UNREVIEWED_DEFINITION")
        if verify_runtime_source:
            require(sources == _sources(), "SOURCE_BYTES_CHANGED")
    except (KeyError, TypeError, StopIteration, OverflowError, RecursionError) as error:
        raise ValueError("LIBRARY_FACTOR_DEFINITION_INVALID") from error
    return result


class LibraryFactorRegistry(FactorRegistry):
    """One new explicit database; the inherited transaction/schema own persistence."""

    def _register(self, definitions: tuple[FactorDefinition, ...], *,
                  now: datetime) -> tuple[FactorRef, ...]:
        _disabled()
        require(not self.read_only, "REGISTRY_READ_ONLY")
        require(isinstance(now, datetime) and now.tzinfo is not None
                and now.utcoffset() is not None, "REGISTRATION_TIMEZONE")
        checked = tuple(validate_library_definition(value) for value in definitions)
        with self.connect() as connection:
            for value in checked:
                require(value["dependencies"] == [], "UNREVIEWED_DEPENDENCY")
                reference, raw = factor_ref(value), canonical(value).decode()
                prior = connection.execute(
                    "SELECT definition_json FROM factor_definitions "
                    "WHERE factor_id=? AND factor_version=?",
                    (reference["factor_id"], reference["factor_version"]),
                ).fetchone()
                if prior is not None:
                    require(prior["definition_json"] == raw, "IMMUTABLE_VERSION_CONFLICT")
                    continue
                connection.execute("INSERT INTO factor_definitions VALUES(?,?,?,?,?)", (
                    reference["factor_id"], reference["factor_version"],
                    reference["definition_sha256"], raw, now.isoformat(),
                ))
        return tuple(factor_ref(value) for value in checked)

    def register_library(self, *, source_revision: str, now: datetime) -> tuple[FactorRef, ...]:
        return self._register(library_definitions(source_revision=source_revision), now=now)

    def get(self, reference: FactorRef) -> FactorDefinition:
        require(type(reference) is dict and set(reference) == {
            "factor_id", "factor_version", "definition_sha256",
        }, "EXACT_REFERENCE_REQUIRED")
        require(type(reference["factor_id"]) is str and 1 <= len(reference["factor_id"]) <= 100
                and all(type(reference[key]) is str
                        and re.fullmatch(r"[a-f0-9]{64}", reference[key]) is not None
                        for key in ("factor_version", "definition_sha256")), "REFERENCE_FIELDS")
        with self.connect() as connection:
            row = connection.execute(
                "SELECT definition_json FROM factor_definitions "
                "WHERE factor_id=? AND factor_version=? AND definition_sha256=?",
                tuple(reference[key] for key in (
                    "factor_id", "factor_version", "definition_sha256")),
            ).fetchone()
            require(row is not None, "VERSION_NOT_REGISTERED")
            value = validate_library_definition(json.loads(row["definition_json"]),
                                                verify_runtime_source=False)
            require(factor_ref(value) == reference, "REFERENCE_IDENTITY_MISMATCH")
        return value
