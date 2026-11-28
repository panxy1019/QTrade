"""Select a separately frozen complete-coverage retrospective research panel.

Input JSON has exactly request (existing factor evaluator request) and budgets.
Every budget is a positive explicit integer: archive_bytes, file_bytes,
quote_cells, parquet_uncompressed_bytes, decoded_bytes, gap_cells, total_seconds,
output_bytes, minimum_free_bytes. archive_bytes is the full frozen archive size,
not cumulative IO. READY is fully verified before/after. Time limits are checked
between stages, not hard interrupts. No provider/cache/database is written.

Use output selected-request.json as the request in the existing long evaluator's
{request,segments,budgets} specification. Freeze segments/evaluation budgets
separately. Empty panels have no evaluator request. This is posthoc survivorship
selection for an engineering control, NOT PIT/unseen or dynamic live selection.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from qtrade.research.factor_long_evaluation import _read_json
from qtrade.research.factor_registry import FactorRegistry
from qtrade.research.research_universe import (
    select_research_universe,
    verify_research_universe_archive,
)


def run(*, version_root: Path, data_database: Path, factor_database: Path,
        specification: dict[str, Any], output_root: Path, source_revision: str,
        maturity_at: datetime) -> dict[str, Any]:
    if set(specification) != {"request", "budgets"}:
        raise ValueError("RESEARCH_UNIVERSE_INPUT_FIELDS_INVALID")
    manifest = select_research_universe(version_root=version_root, data_database=data_database,
        registry=FactorRegistry(factor_database, read_only=True), request=specification["request"],
        budgets=specification["budgets"], output_root=output_root, source_revision=source_revision,
        now=maturity_at)
    return {"selection_id": manifest["selection_id"], "state": manifest["state"],
            "manifest_sha256": manifest["evidence_sha256"],
            "specification_sha256": manifest["specification_sha256"],
            "selected_count": manifest["selected_count"],
            "excluded_count": manifest["excluded_count"],
            "manifest": str((output_root / "manifest.json").resolve()),
            "selected_request": str((output_root / "selected-request.json").resolve())
            if manifest["selected_count"] else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run")
    for name in ("version-root", "data-database", "factor-database", "specification",
                 "output-root"):
        execute.add_argument("--" + name, type=Path, required=True)
    execute.add_argument("--source-revision", required=True)
    execute.add_argument("--maturity-at", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--output-root", type=Path, required=True)
    verify.add_argument("--manifest-sha256", required=True,
                        help="Externally retained manifest content identity from run output")
    args = parser.parse_args()
    if args.command == "verify":
        manifest = verify_research_universe_archive(args.output_root,
                                                    manifest_sha256=args.manifest_sha256)
        result = {"selection_id": manifest["selection_id"], "state": "VERIFIED",
                  "selected_count": manifest["selected_count"]}
    else:
        result = run(version_root=args.version_root, data_database=args.data_database,
            factor_database=args.factor_database, specification=_read_json(args.specification),
            output_root=args.output_root, source_revision=args.source_revision,
            maturity_at=datetime.fromisoformat(args.maturity_at))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
