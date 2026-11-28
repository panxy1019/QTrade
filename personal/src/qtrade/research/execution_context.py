"""Startup-only CPython hash control for native Qlib tie decisions.

Qlib 0.9.7 Position.get_stock_list converts a set to a list. Environment writes
after interpreter startup cannot control that order. No gateway or fit occurs.
Only explicit nonsecret runtime fields enter the archived context.
"""

from __future__ import annotations

import os
import platform
import re
import sys
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest

SCHEMA = "qtrade.research-execution-context.v1"
POLICY = "CPYTHON_STARTUP_HASHSEED_0_NATIVE_QLIB_TIE_V1"
MARKER = "QTRADE_RESEARCH_EXECUTION_CONTEXT"
SOURCE = "src/qtrade/research/execution_context.py"
LEGACY_LIMITATION = "LEGACY_NATIVE_HASHSEED_UNRECORDED_NO_CROSS_PROCESS_TIE_REPRODUCIBILITY"
PROBES = ("qtrade-native-position-order", "SH600000", "SH600549", "cash", "now_account_value")


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("EXECUTION_CONTEXT_" + code)


def controlled(mode: str | None = None) -> bool:
    marker = os.environ.get(MARKER)
    require(marker in (None, POLICY), "UNKNOWN_WORKER_POLICY")
    if mode is None:
        return marker == POLICY
    require(mode in {"controlled", "legacy"}, "MODE")
    # A workbench child cannot opt out of its operator-approved control policy.
    require(mode != "legacy" or marker is None, "WORKER_CANNOT_DOWNGRADE")
    return mode == "controlled"


def capture() -> dict[str, Any]:
    require(sys.implementation.name == "cpython"
            and os.environ.get("PYTHONHASHSEED") == "0"
            and sys.flags.hash_randomization == 0,
            "REQUIRES_CPYTHON_STARTED_WITH_PYTHONHASHSEED_0")
    # sys.flags proves startup control. Hashes are strings to preserve exact
    # 64-bit values across Python/JSON/JavaScript without unsafe numeric coercion.
    probes = {value: str(hash(value)) for value in PROBES}
    body = {"schema_version": SCHEMA, "policy": POLICY,
            "environment": {"PYTHONHASHSEED": "0"}, "hash_randomization": 0,
            "interpreter": {"implementation": sys.implementation.name,
                            "version": platform.python_version(),
                            "cache_tag": sys.implementation.cache_tag,
                            "executable_sha256": file_hash(Path(sys.executable)),
                            "machine": platform.machine(), "byteorder": sys.byteorder,
                            "hash_algorithm": sys.hash_info.algorithm,
                            "hash_width": sys.hash_info.width,
                            "hash_bits": sys.hash_info.hash_bits,
                            "seed_bits": sys.hash_info.seed_bits},
            "hash_probes": probes, "hash_probes_sha256": digest(probes)}
    return {**body, "evidence_sha256": digest(body)}


def validate(value: Any) -> dict[str, Any]:
    require(type(value) is dict and set(value) == {
        "schema_version", "policy", "environment", "hash_randomization", "interpreter",
        "hash_probes", "hash_probes_sha256", "evidence_sha256"}, "FIELDS")
    require(value["schema_version"] == SCHEMA and value["policy"] == POLICY
            and value["environment"] == {"PYTHONHASHSEED": "0"}
            and type(value["hash_randomization"]) is int and value["hash_randomization"] == 0,
            "STARTUP_POLICY")
    runtime, probes = value["interpreter"], value["hash_probes"]
    require(type(runtime) is dict and set(runtime) == {
        "implementation", "version", "cache_tag", "executable_sha256", "machine", "byteorder",
        "hash_algorithm", "hash_width", "hash_bits", "seed_bits"}
        and runtime["implementation"] == "cpython"
        and all(type(runtime[k]) is str and 1 <= len(runtime[k]) <= 128 for k in (
            "version", "cache_tag", "machine", "byteorder", "hash_algorithm"))
        and re.fullmatch(r"[a-f0-9]{64}", str(runtime["executable_sha256"])) is not None
        and all(type(runtime[k]) is int and runtime[k] > 0
                for k in ("hash_width", "hash_bits", "seed_bits")), "INTERPRETER")
    require(type(probes) is dict and set(probes) == set(PROBES)
            and all(type(number) is str and re.fullmatch(r"-?\d{1,21}", number)
                    for number in probes.values())
            and value["hash_probes_sha256"] == digest(probes)
            and value["evidence_sha256"] == digest({k: v for k, v in value.items()
                                                   if k != "evidence_sha256"}), "HASH_PROBES")
    return dict(value)


def net_policy(value: Any) -> dict[str, Any]:
    checked = validate(value)
    return {key: checked[key] for key in ("policy", "environment", "hash_randomization",
                                         "interpreter", "hash_probes_sha256")}
