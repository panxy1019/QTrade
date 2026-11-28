"""Reuse an accepted C0 source context for isolated paid P2 comparisons.

The original FixedSourceControls methods are retained for all existing callers.
This operator adapter rehydrates its exact accepted identity, checks each used
symbol once and keeps a bounded in-process row cache. Native per-session source,
position, fee, cash, rights, FIFO and risk checks still execute on each path.
"""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import MethodType
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest, mainboard_code
from qtrade.research.personal.fees import require
from qtrade.research.personal.source_controls import FixedSourceControls, SourceControlAudit
from qtrade.research.personal.study import preflight
from qtrade.research.qlib_core.contract import read_json


_CORPORATE_ACTION_SOURCE = "src/qtrade/research/personal/corporate_actions.py"
_TRUNCATED_ACTION_READER_SOURCE_PAIR = (
    "1534c728d66b3f4b7fc2fc2e82cc8a16c89e63937a0d60842176f23ebc601e2d",
    "d2766c66ab4f4f74f6f6c98459152e13f39c4e3e71726863050cd0e6fd11bfa7",
)


def reuse_source_context(
    manifest: dict[str, Any],
    readiness_basis: dict[str, Any],
    *,
    reuse_preparation_binding: bool = False,
    cache_max_symbols: int = 128,
    allow_truncated_action_reader: bool = False,
) -> tuple[Any, dict]:
    """Bind a prior accepted readiness calculation to the identical source facts.

    The basis may name earlier locations of the same two audit files. Their
    content pins and every numerical/data field must agree. Recomputed small
    preflight and source identities must equal the sealed preparation identity.
    P3 may explicitly reuse the single pinned action-reader upgrade. Its fresh
    runtime source identity is recorded separately from the prepared identity.
    """
    from qtrade.research.personal import economic_readiness, source_controls

    require(type(cache_max_symbols) is int and cache_max_symbols > 0, "P2_CACHE_MAX_SYMBOLS")
    require(type(allow_truncated_action_reader) is bool, "P2_ACTION_READER_COMPATIBILITY_OPTION")
    basis = deepcopy(readiness_basis)
    require(
        basis["readiness_id"] == digest({k: v for k, v in basis.items() if k != "readiness_id"}),
        "P2_READINESS_BASIS_ID",
    )
    proposal = deepcopy(manifest["proposal"])
    old_proposal = deepcopy(basis["proposal"])
    for name in ("coverage_audit", "h5_audit"):
        require(
            old_proposal[name]["sha256"] == proposal[name]["sha256"], "P2_AUDIT_CONTENT_CHANGED"
        )
        old_proposal[name]["path"] = proposal[name]["path"]
    require(
        old_proposal == proposal
        and basis["source_verification"]["file_pins"] == manifest["source_original_pins"],
        "P2_REUSED_SOURCE_FACTS_CHANGED",
    )
    study = preflight(proposal)
    root = Path(source_controls.__file__).resolve().parents[4]
    readiness_sources = {
        "src/qtrade/research/personal/economic_readiness.py": file_hash(
            Path(economic_readiness.__file__)
        ),
        "scripts/audit_personal_economic_readiness.py": file_hash(
            root / "scripts/audit_personal_economic_readiness.py"
        ),
    }
    runtime_source_sha256 = {**study["source_sha256"], **readiness_sources}
    runtime_preflight_id = study["preflight_id"]
    source_compatibility = None
    basis.update(
        proposal=proposal,
        preflight_id=study["preflight_id"],
        source_sha256={**study["source_sha256"], **readiness_sources},
    )
    basis["readiness_id"] = digest({k: v for k, v in basis.items() if k != "readiness_id"})
    source = FixedSourceControls.__new__(FixedSourceControls)
    source.proposal = proposal
    source.root = Path(proposal["data_root"])
    source.readiness = basis
    source.pins = deepcopy(basis["source_verification"]["file_pins"])
    contract = read_json(source.root / "contract.json")
    source.parent_instruments = list(contract["instruments"])
    source.calendar = list(contract["sessions"])
    source.offsets = {day: i for i, day in enumerate(source.calendar)}
    source.master = {
        row["code"].replace(".", "").upper(): row
        for row in read_json(source.root / "master.json")["rows"]
    }
    source.instruments = sorted(
        code.replace(".", "").upper()
        for code in source.parent_instruments
        if mainboard_code(code.replace(".", "").upper())
        and source.master[code.replace(".", "").upper()].get("type") == "1"
    )
    source.identity = digest(source.descriptor())
    if source.identity != manifest["source_controls_id"] and allow_truncated_action_reader:
        prepared_action_sha256, compatible_runtime_sha256 = _TRUNCATED_ACTION_READER_SOURCE_PAIR
        runtime_action_sha256 = runtime_source_sha256[_CORPORATE_ACTION_SOURCE]
        require(
            runtime_action_sha256 == compatible_runtime_sha256,
            "P2_ACTION_READER_SOURCE_COMPATIBILITY",
        )
        # The accepted preparation can postdate the raw readiness basis. Rebuild
        # its identity from fresh fields and the single prior reader pin, then
        # require the full descriptor to match the accepted manifest below.
        study = deepcopy(study)
        study["source_sha256"][_CORPORATE_ACTION_SOURCE] = prepared_action_sha256
        study["preflight_id"] = digest({k: v for k, v in study.items() if k != "preflight_id"})
        basis.update(
            preflight_id=study["preflight_id"],
            source_sha256={**study["source_sha256"], **readiness_sources},
        )
        basis["readiness_id"] = digest({k: v for k, v in basis.items() if k != "readiness_id"})
        source.identity = digest(source.descriptor())
        source_compatibility = dict(
            reason="EXPLICIT_TRUNCATED_CORPORATE_ACTION_REFERENCE_READER",
            source_path=_CORPORATE_ACTION_SOURCE,
            prepared_sha256=prepared_action_sha256,
            runtime_sha256=runtime_action_sha256,
        )
    require(
        source.identity == manifest["source_controls_id"]
        and source.calendar == manifest["calendar"]
        and source.instruments == manifest["mainboard_instruments"],
        "P2_ACCEPTED_SOURCE_IDENTITY",
    )
    receipt = dict(
        validation="ACCEPTED_SOURCE_ID_REHYDRATED_USED_SYMBOL_PIN_ONCE",
        source_controls_id=source.identity,
        readiness_id=basis["readiness_id"],
        prepared_source_identity=dict(
            source_controls_id=source.identity,
            readiness_id=basis["readiness_id"],
            preflight_id=basis["preflight_id"],
            source_sha256=deepcopy(basis["source_sha256"]),
        ),
        runtime_preflight_id=runtime_preflight_id,
        runtime_source_sha256=runtime_source_sha256,
        source_compatibility=source_compatibility,
        used_files={},
        full_quote_binding_count=0,
        cache_max_symbols=cache_max_symbols,
        historical_source_reaudit_performed=False,
        reused_quote_preparation_id=manifest["market_preparation_id"]
        if reuse_preparation_binding
        else None,
    )
    signatures: dict[Path, tuple[int, int, int, int]] = {}

    def signature(path: Path) -> tuple[int, int, int, int]:
        stat = path.stat()
        require(path.is_file() and not path.is_symlink(), "P2_REGULAR_INPUT")
        return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def pin_once(name: str) -> Path:
        path = source.root / name
        current = signature(path)
        if path in signatures:
            require(signatures[path] == current, "P2_USED_INPUT_CHANGED")
            return path
        expected = source.pins[name]
        require(
            ("bytes" not in expected or current[1] == expected["bytes"])
            and file_hash(path) == expected["sha256"]
            and signature(path) == current,
            "P2_USED_INPUT_PIN",
        )
        signatures[path] = current
        receipt["used_files"][name] = deepcopy(expected)
        return path

    for name in source.pins:
        if not name.startswith("daily/"):
            pin_once(name)

    @lru_cache(maxsize=cache_max_symbols)
    def load(code: str) -> list[dict]:
        import pyarrow.parquet as pq

        require(code in source.instruments, "P2_SOURCE_INSTRUMENT")
        vendor = code[:2].lower() + "." + code[2:]
        path = pin_once("daily/" + vendor + ".parquet")
        rows = pq.read_table(path).to_pylist()
        require(
            signature(path) == signatures[path]
            and [r["date"] for r in rows] == source.calendar
            and all(r["instrument"] == vendor for r in rows),
            "P2_USED_SOURCE_GRID",
        )
        return rows

    def read_symbol(self: Any, code: str) -> list[dict]:
        pin_once("daily/" + code[:2].lower() + "." + code[2:] + ".parquet")
        return load(code)

    def verify_used(self: Any) -> None:
        require(self.identity == digest(self.descriptor()), "P2_CONTEXT_DESCRIPTOR_CHANGED")
        for path, expected in signatures.items():
            require(signature(path) == expected, "P2_USED_INPUT_CHANGED")
        for field in ("coverage_audit", "h5_audit"):
            require(
                file_hash(Path(proposal[field]["path"])) == proposal[field]["sha256"],
                "P2_AUDIT_CHANGED",
            )

    bound: dict[str, Any] = {}
    original_bind = source.bind

    def bind(
        self: Any,
        calendar: list,
        instruments: list,
        quotes: Any,
        eligibility: dict,
        execution_sessions: list[str],
    ) -> Any:
        if not bound:
            if reuse_preparation_binding:
                require(
                    calendar == self.calendar and instruments == self.instruments,
                    "P2_ACCEPTED_QUOTE_GRID_SCOPE",
                )
                self.verify_unchanged()
                audit = SourceControlAudit(self, execution_sessions)
            else:
                audit = original_bind(
                    calendar, instruments, quotes, eligibility, execution_sessions
                )
                receipt["full_quote_binding_count"] += 1
            bound.update(
                calendar=deepcopy(calendar),
                instruments=deepcopy(instruments),
                quotes=quotes,
                eligibility=eligibility,
            )
            return audit
        require(
            calendar == bound["calendar"]
            and instruments == bound["instruments"]
            and quotes is bound["quotes"]
            and eligibility is bound["eligibility"],
            "P2_CONTEXT_BINDING",
        )
        self.verify_unchanged()
        return SourceControlAudit(self, execution_sessions)

    original_valuation = source.valuation_controls

    @lru_cache(maxsize=2)
    def valuation(days: tuple[str, ...]) -> Any:
        return original_valuation(list(days))

    def valuation_controls(self: Any, days: list[str]) -> Any:
        return valuation(tuple(days))

    source.read_symbol = MethodType(read_symbol, source)
    source.verify_unchanged = MethodType(verify_used, source)
    source.bind = MethodType(bind, source)
    source.valuation_controls = MethodType(valuation_controls, source)
    source.verify_unchanged()
    return source, receipt
