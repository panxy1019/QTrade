"""Independent frozen-index price reference for explicit accepted signal archives.

Reuse/gap audit: signal owns archive/parent/model validation; READY owns frozen
data admission; existing bounded readers and create-only writers own artifacts.
vn.py gateways and Qlib's close/Ref(close,1) + fillna(0) benchmark do not supply
this first-open reference. No native execution, fit, grouping or gateway is used.
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import factor_long_evaluation as archive
from qtrade.research import factor_strategy_backtest as native
from qtrade.research import signal_portfolio as signal
from qtrade.research.data_versions import file_hash
from qtrade.research.strategy_contract import ready_dataset
from qtrade.research.workflow import digest
from scripts.factor_research_contracts import bounded_bytes

SOURCES = ("src/qtrade/research/market_reference.py", "scripts/run_market_reference.py")
LIMITATIONS = [
    "NONPRODUCTION_RETROSPECTIVE_PRICE_REFERENCE_ONLY",
    "SH000300_PRICE_INDEX_NOT_TRADABLE_NOT_TOTAL_RETURN",
    "ZERO_REFERENCE_FEES_NO_SLIPPAGE_TRACKING_TAX_OR_FINANCING",
    "FIRST_EXECUTION_OPEN_BUY_AND_HOLD_NO_REBALANCING",
    "NO_CASH_EXPOSURE_UNIVERSE_OR_RISK_MATCHING",
    "ARITHMETIC_RETURN_DIFFERENCE_IS_NOT_TRADABLE_ALPHA",
    "PROVIDER_FLOAT32_INPUTS_FLOAT64_ARITHMETIC",
    "VENDOR_ADJUSTMENT_AND_HISTORICAL_PIT_NOT_INDEPENDENTLY_CERTIFIED",
    "ORIGINAL_STRATEGY_CASH_ZERO_REFERENCE_METRICS_AND_FEES_UNCHANGED",
    "NO_UNSEEN_FORWARD_MODEL_ACTIVATION_PAPER_OR_LIVE_AUTHORITY",
]


@dataclass(frozen=True)
class AcceptedPortfolio:
    root: Path
    manifest_sha256: str
    parent_root: Path
    parent_specification_sha256: str
    model_root: Path | None = None
    model_specification_sha256: str | None = None


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("MARKET_REFERENCE_" + code)


def _verified(item: AcceptedPortfolio) -> dict[str, Any]:
    require(re.fullmatch(r"[a-f0-9]{64}", item.manifest_sha256) is not None
            and file_hash(item.root / "manifest.json") == item.manifest_sha256,
            "ACCEPTED_MANIFEST_BINDING")
    result = signal.verify_signal_portfolio(
        item.root, parent_root=item.parent_root,
        parent_specification_sha256=item.parent_specification_sha256,
        model_root=item.model_root, model_specification_sha256=item.model_specification_sha256,
    )
    require(file_hash(item.root / "manifest.json") == item.manifest_sha256,
            "ACCEPTED_MANIFEST_BINDING")
    return result


def _prices(root: Path, days: list[str], binding: dict[str, Any]
            ) -> tuple[list[dict[str, Any]], dict[str, str]]:
    version = archive._read_json(root / "version.json", 8_000_000)
    require(version["evidence_sha256"] == binding["manifest_sha256"], "VERSION_BINDING")
    calendar_name = "provider/calendars/day.txt"
    raw = bounded_bytes(root / calendar_name, 100_000)
    physical = {calendar_name: sha256(raw).hexdigest()}
    calendar = raw.decode("utf-8").splitlines()
    require(calendar == sorted(set(calendar)) and set(days) <= set(calendar), "CALENDAR_GRID")
    indices = [calendar.index(day) for day in days]
    require(indices == list(range(indices[0], indices[0] + len(days)))
            and days[-1] <= binding["actual_end"], "COMPLETE_EXECUTION_GRID")
    columns = {}
    for field in ("open", "close", "factor"):
        name = f"provider/features/sh000300/{field}.day.bin"
        raw = bounded_bytes(root / name, 1024**2)
        physical[name] = sha256(raw).hexdigest()
        require(len(raw) >= 8 and len(raw) % 4 == 0, "BIN_LENGTH")
        first = struct.unpack_from("<f", raw)[0]
        require(math.isfinite(first) and first >= 0 and first == int(first), "BIN_OFFSET")
        offsets = [index - int(first) + 1 for index in indices]
        require(all(1 <= offset < len(raw) // 4 for offset in offsets), "MISSING_PRICE")
        values = [float(struct.unpack_from("<f", raw, 4 * offset)[0]) for offset in offsets]
        require(all(math.isfinite(value) and value > 0 for value in values), "MISSING_PRICE")
        columns[field] = values
    require(all(version["files"].get(name) == checksum for name, checksum in physical.items()),
            "PROVIDER_PHYSICAL_HASH")
    rows, previous, peak = [], None, 1.0
    initial = columns["open"][0] / columns["factor"][0]
    for index, day in enumerate(days):
        factor = columns["factor"][index]
        opening, close = columns["open"][index] / factor, columns["close"][index] / factor
        equity = close / initial
        daily_return = close / (initial if previous is None else previous) - 1
        peak = max(peak, equity)
        rows.append({"session": day, "provider_open": columns["open"][index],
                     "provider_close": columns["close"][index], "factor": factor,
                     "raw_open": opening, "raw_close": close, "daily_return": daily_return,
                     "equity": equity, "drawdown": equity / peak - 1})
        previous = close
    return rows, {"version.json": file_hash(root / "version.json"), **physical}


def run_market_reference(*, version_root: Path, data_database: Path,
                         inputs: list[AcceptedPortfolio], output_root: Path,
                         source_revision: str) -> dict[str, Any]:
    """One reference covers 1..16 explicitly accepted portfolios on one exact grid."""
    native.disabled()
    require(1 <= len(inputs) <= 16, "INPUT_BOUND")
    require(re.fullmatch(r"[a-f0-9]{40}", source_revision) is not None, "SOURCE_REVISION")
    binding = ready_dataset(version_root, data_database)
    results = [_verified(item) for item in inputs]
    days = [row["execution_session"] for row in results[0]["schedule"]]
    require(1 <= len(days) <= 2520 and len(set(days)) == len(days), "SESSION_BOUND")
    require(all(result["data_binding"] == binding and result["benchmark"] == "CASH_ZERO_REFERENCE"
                and [row["execution_session"] for row in result["schedule"]] == days
                for result in results), "ARCHIVE_DATA_OR_EXECUTION_GRID_BINDING")
    require(len({result["run_id"] for result in results}) == len(results), "DUPLICATE_ARCHIVE")
    rows, physical = _prices(version_root, days, binding)
    total_return = rows[-1]["equity"] - 1
    references, snapshots = [], {}
    for item, result in zip(inputs, results, strict=True):
        paths = [item.root / name for name in ("manifest.json", "result.json", "contract.json")]
        paths.append(item.parent_root / "manifest.json")
        if item.model_root is not None:
            paths.append(item.model_root / "manifest.json")
        hashes = {str(path.resolve()): file_hash(path) for path in paths}
        snapshots.update(hashes)
        references.append({"run_id": result["run_id"], "root": str(item.root.resolve()),
            "manifest_sha256": item.manifest_sha256, "original_artifact_hashes": hashes,
            "parent_root": str(item.parent_root.resolve()),
            "parent_specification_sha256": item.parent_specification_sha256,
            "model_root": str(item.model_root.resolve()) if item.model_root is not None else None,
            "model_specification_sha256": item.model_specification_sha256,
            "original_benchmark": result["benchmark"], "original_metrics": result["metrics"],
            "original_total_fees_cny": result["total_fees"],
            "original_limitations": result["limitations"],
            "net_return_minus_market_price_return":
                float(result["metrics"]["total_return_net"]) - total_return})
    repo = Path(__file__).resolve().parents[3]
    sources = {name: file_hash(repo / name) for name in SOURCES}
    output = archive._isolated_output(output_root, (repo, version_root, data_database,
        *(item.root for item in inputs), *(item.parent_root for item in inputs),
        *(item.model_root for item in inputs if item.model_root is not None)))
    report = signed({**AUTHORITY, "schema_version": "qtrade.market-price-reference.v1",
        "run_id": "market-reference-" + uuid4().hex, "created_at": datetime.now(UTC).isoformat(),
        "data_binding": binding, "execution_sessions": days, "execution_grid_sha256": digest(days),
        "reference": {"instrument": "SH000300", "kind": "BUY_HOLD_PRICE_INDEX_NOT_TRADABLE",
            "fee_cny": "0", "total_return": total_return,
            "max_drawdown": min(row["drawdown"] for row in rows), "initial_equity": 1,
            "first_raw_open": rows[0]["raw_open"], "last_raw_close": rows[-1]["raw_close"],
            "raw_price_policy": "PROVIDER_PRICE_DIVIDED_BY_SAME_SESSION_FACTOR",
            "return_policy": "FIRST_OPEN_TO_CLOSE_THEN_CLOSE_TO_CLOSE", "daily": rows},
        "strategies": references, "provider_physical_sha256": physical,
        "source_revision": source_revision, "source_sha256": sources, "limitations": LIMITATIONS})
    for name, checksum in sources.items():
        raw = bounded_bytes(repo / name, 2_000_000)
        require(sha256(raw).hexdigest() == checksum, "SOURCE_CHANGED")
        target = output / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(raw)
    archive._write_json(output / "report.json", report, 8_000_000)
    require(ready_dataset(version_root, data_database) == binding
            and all(file_hash(version_root / name) == checksum
                    for name, checksum in physical.items())
            and all(file_hash(Path(path)) == checksum for path, checksum in snapshots.items())
            and all(file_hash(repo / name) == checksum for name, checksum in sources.items()),
            "INPUT_OR_SOURCE_CHANGED")
    archive._write_json(output / "manifest.json", signed({**AUTHORITY,
        "schema_version": "qtrade.market-price-reference-archive.v1", "run_id": report["run_id"],
        "files": {path.relative_to(output).as_posix(): file_hash(path)
                  for path in output.rglob("*") if path.is_file()}}))
    return report
