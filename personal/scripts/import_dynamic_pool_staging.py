"""Build a new dataset from immutable baseline/staged pairs; never collect or trade.

The fixed policy prefers a complete baseline raw/HFQ pair. Otherwise it uses
the complete staged pair. A pair and all its annual fragments share one source.
Original alternatives stay in their read-only input roots, pinned in the report.
Independent quality acceptance is a separate command after this import.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qtrade.research import dynamic_pool as pool

REFERENCES = ("contract.json", "master.json", "calendar.json", "universe.json")


def pin(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("POOL_IMPORT_REGULAR_FILE_REQUIRED")
    return {"bytes": path.stat().st_size, "sha256": pool.file_hash(path)}


def copy_exact(source: Path, target: Path) -> dict[str, Any]:
    """Create only, fsync and read back; never hardlink a writable source file."""
    before = pin(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as incoming, target.open("xb") as outgoing:
        for block in iter(lambda: incoming.read(1024 * 1024), b""):
            outgoing.write(block)
        outgoing.flush()
        os.fsync(outgoing.fileno())
    if pin(source) != before or pin(target) != before:
        raise ValueError("POOL_IMPORT_COPY_OR_SOURCE_CHANGED")
    return before


def durable_json(path: Path, value: Any) -> None:
    pool.write_json(path, value)
    with path.open("r+b") as stream:
        os.fsync(stream.fileno())
    if os.name != "nt":
        descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def source_record(
    root: Path, contract: dict[str, Any], code: str, kind: str,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    path = root / "raw" / code / (kind + ".json")
    if not path.exists() and not path.is_symlink():
        return None
    if any(parent.is_symlink() for parent in (path, *path.parents)
           if parent.is_relative_to(root)):
        raise ValueError("POOL_IMPORT_SYMLINK_FORBIDDEN")
    document = pool.read_json(path)
    pool._source_rows(document, code=code, start=contract["start"], end=contract["end"],
                      adjustflag="3" if kind == "raw" else "1")
    # Enforce the same exact fragment paths as the independent quality auditor,
    # including POSIX separators on both Windows and Linux.
    for reference in document.get("fragments", []):
        name = f"fragments/{code}/{kind}/{reference['start'][:4]}.json"
        if reference.get("path") != name:
            raise ValueError("POOL_IMPORT_FRAGMENT_IDENTITY_INVALID")
        fragment = root / name
        if any(parent.is_symlink() for parent in (fragment, *fragment.parents)
               if parent.is_relative_to(root)):
            raise ValueError("POOL_IMPORT_SYMLINK_FORBIDDEN")
    pool.verify_fragments(root, document)
    flag = "3" if kind == "raw" else "1"
    actual_valid_rows = sum(pool.valid_bar(row) and row.get("tradestatus") == "1"
                            and row.get("adjustflag") == flag for row in document["rows"])
    return document, {"path": str(path), **pin(path), "actual_valid_rows": actual_valid_rows,
                      "rows_sha256": pool.digest(document["rows"]),
                      "rows": len(document["rows"])}


def _preflight(
    baseline: Path, staged: Path, staged_contract: Path, output: Path,
    contract_sha256: str, expected_instruments: int,
) -> dict[str, Any]:
    if os.environ.get("LIVE_TRADING_ENABLED", "false").lower() != "false":
        raise ValueError("POOL_IMPORT_LIVE_MUST_REMAIN_FALSE")
    for source in (baseline, staged):
        if (source == output or source.is_relative_to(output)
                or output.is_relative_to(source)):
            raise ValueError("POOL_IMPORT_ROOTS_MUST_BE_DISJOINT")
    if baseline == staged or staged.is_relative_to(baseline) or baseline.is_relative_to(staged):
        raise ValueError("POOL_IMPORT_SOURCE_ROOTS_MUST_BE_DISJOINT")
    if output.exists() or output.is_symlink():
        raise ValueError("POOL_IMPORT_NEW_OUTPUT_REQUIRED")
    if (pin(baseline / "contract.json")["sha256"] != contract_sha256
            or pin(staged_contract)["sha256"] != contract_sha256):
        raise ValueError("POOL_IMPORT_CONTRACT_PIN_MISMATCH")
    contract = pool.read_json(baseline / "contract.json")
    codes = contract["instruments"]
    if (contract.get("dataset_id") != pool.digest(
            {key: value for key, value in contract.items() if key != "dataset_id"})
            or contract.get("target_instruments") != expected_instruments
            or len(codes) != expected_instruments or len(set(codes)) != len(codes)
            or any(re.fullmatch(r"(?:sh|sz)\.\d{6}", code) is None for code in codes)
            or contract.get("benchmark", {}).get("code") != "sh.510300"
            or contract.get("historical_pit_certified") is not False
            or contract.get("execution_admitted") is not False
            or contract.get("live_trading_enabled") is not False):
        raise ValueError("POOL_IMPORT_CONTRACT_SCOPE_INVALID")
    for name, field in (("master.json", "master_sha256"),
                        ("calendar.json", "calendar_sha256")):
        if pin(baseline / name)["sha256"] != contract[field]:
            raise ValueError("POOL_IMPORT_REFERENCE_PIN_MISMATCH")
    if pool.read_json(baseline / "universe.json")["instruments"] != codes:
        raise ValueError("POOL_IMPORT_UNIVERSE_MISMATCH")
    return dict(contract)


def import_dataset(
    *, baseline_root: Path, staged_payload: Path, staged_contract: Path,
    output_root: Path, contract_sha256: str, expected_instruments: int = 4000,
) -> dict[str, Any]:
    """Import into a new root. Failure leaves evidence; the same root cannot retry.

    Callers must exclude concurrent writers and retain both source roots. Old
    attempts, partial captures and unselected conflicting successes stay there;
    this command never consumes an old claim, finalizer or process identity.
    """
    for path in (baseline_root, staged_payload, staged_contract, output_root):
        if path.is_symlink():
            raise ValueError("POOL_IMPORT_SYMLINK_FORBIDDEN")
    baseline, staged, staged_contract, output = (
        path.resolve() for path in (baseline_root, staged_payload, staged_contract, output_root)
    )
    contract = _preflight(baseline, staged, staged_contract, output,
                          contract_sha256, expected_instruments)
    output.mkdir(parents=True, exist_ok=False)
    selections, differences = [], []
    copies: dict[str, dict[str, Any]] = {}
    reference_pins = {name: pin(baseline / name) for name in REFERENCES}
    durable_json(output / "import-intent.json", {
        "schema_version": "qtrade.dynamic-pool-import-intent.v1",
        "created_at": datetime.now(UTC).isoformat(), "baseline_root": str(baseline),
        "staged_payload": str(staged), "staged_contract": str(staged_contract),
        "output_root": str(output), "contract_sha256": contract_sha256,
        "reference_pins": reference_pins,
        "source_policy": "BASELINE_COMPLETE_PAIR_ELSE_STAGED_COMPLETE_PAIR",
        "inputs_must_remain_retained": True, "input_files_written": False,
        "process_or_claim_replayed": False, "live_trading_enabled": False,
        "driver_sha256": pool.file_hash(Path(__file__)),
        "dynamic_pool_sha256": pool.file_hash(Path(pool.__file__)),
    })
    try:
        for name in REFERENCES:
            copies[name] = {"source": str(baseline / name),
                            **copy_exact(baseline / name, output / name)}
        for code in [*contract["instruments"], "sh.510300"]:
            alternatives = {}
            for label, root in (("baseline", baseline), ("staged", staged)):
                alternatives[label] = {
                    kind: source_record(root, contract, code, kind) for kind in ("raw", "hfq")
                }
            if not all(value and value[1]["actual_valid_rows"]
                       for value in alternatives["staged"].values()):
                raise ValueError("POOL_IMPORT_STAGED_PAIR_INCOMPLETE")
            label = "baseline" if all(value and value[1]["actual_valid_rows"]
                                      for value in alternatives["baseline"].values()) else "staged"
            root = baseline if label == "baseline" else staged
            selection: dict[str, Any] = {"code": code, "source": label, "alternatives": {}}
            for origin, records in alternatives.items():
                selection["alternatives"][origin] = {
                    kind: value[1] if value else None for kind, value in records.items()
                }
            for kind in ("raw", "hfq"):
                chosen = alternatives[label][kind]
                assert chosen is not None
                document, _ = chosen
                names = [f"raw/{code}/{kind}.json",
                         *(reference["path"] for reference in document["fragments"])]
                for name in names:
                    copies[name] = {"source": str(root / name),
                                    **copy_exact(root / name, output / name)}
                original, local = alternatives["baseline"][kind], alternatives["staged"][kind]
                # Different observation clocks often change bytes with identical rows.
                if (original is not None and local is not None
                        and original[1]["sha256"] != local[1]["sha256"]):
                    differences.append({
                        "code": code, "basis": kind, "selected_source": label,
                        "rows_differ": original[0]["rows"] != local[0]["rows"],
                        "baseline": original[1], "staged": local[1],
                    })
            selections.append(selection)
            # Recheck the copied aggregate against the selected copied fragments.
            for kind in ("raw", "hfq"):
                source_record(output, contract, code, kind)
            print(json.dumps({"stage": "IMPORTED_PAIR", "code": code, "source": label,
                              "pairs_complete": len(selections)}), flush=True)
        for name in REFERENCES:
            if pin(baseline / name) != reference_pins[name]:
                raise ValueError("POOL_IMPORT_REFERENCE_CHANGED_DURING_IMPORT")
        durable_json(output / "import-provenance.json", {
            "copies": copies, "selections": selections, "differences": differences,
            "unselected_source_records_retained_in_original_roots": True,
            "price_or_clock_rewritten": False,
        })
        for code in contract["instruments"]:
            pool.materialize_symbol(output, code)
        benchmark = pool.materialize_benchmark(output)
        report = {
            "state": "IMPORTED_PENDING_INDEPENDENT_ACCEPTANCE",
            "dataset_id": contract["dataset_id"], "contract_sha256": contract_sha256,
            "stock_count": len(contract["instruments"]), "benchmark": benchmark,
            "selected_source_counts_including_etf": dict(Counter(
                selection["source"] for selection in selections)),
            "different_bytes": len(differences),
            "different_rows": sum(item["rows_differ"] for item in differences),
            "formal_experiments_allowed": False, "historical_pit_certified": False,
            "live_trading_enabled": False, "account_action": False,
        }
        durable_json(output / "import-report.json", report)
        # Seal only after derived files and import provenance exist. The quality
        # auditor is intentionally invoked separately and independently.
        pool.seal_manifest(output)
        return report
    except Exception as error:
        durable_json(output / "import-failed.json", {
            "state": "FAILED_RETAINED_NEW_ROOT_NO_RETRY", "error_type": type(error).__name__,
            "pairs_imported": len(selections), "formal_experiments_allowed": False,
        })
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--staged-payload", type=Path, required=True)
    parser.add_argument("--staged-contract", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    args = parser.parse_args()
    result = import_dataset(**vars(args))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
