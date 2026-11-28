"""Fit fixed Qlib 0.9.7 Ridge using 1-4 exact registered factor archive refs.

Input JSON: ordered_factor_refs, segments (chronological train/valid/test covering
the parent's requested sessions), budgets (positive explicit feature_rows,
score_rows, input_bytes, max_peak_rss_bytes, total_seconds, output_bytes,
minimum_free_bytes). No tuning, Registry writes, activation or portfolio run.
Time/RSS caps are stage-boundary checks; a caller must supervise hard limits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from qtrade.research.factor_feature_model import fit_factor_model, verify_model_archive
from qtrade.research.factor_registry import FactorRegistry


def run(
    *,
    parent_root: Path,
    parent_specification_sha256: str,
    version_root: Path,
    data_database: Path,
    factor_database: Path,
    specification: dict[str, Any],
    output_root: Path,
    source_revision: str,
) -> dict[str, Any]:
    if set(specification) != {"ordered_factor_refs", "segments", "budgets"}:
        raise ValueError("FACTOR_FEATURE_MODEL_INPUT_FIELDS_INVALID")
    manifest = fit_factor_model(
        parent_root=parent_root,
        parent_specification_sha256=parent_specification_sha256,
        version_root=version_root,
        data_database=data_database,
        registry=FactorRegistry(factor_database, read_only=True),
        ordered_factor_refs=specification["ordered_factor_refs"],
        segments=specification["segments"],
        budgets=specification["budgets"],
        output_root=output_root,
        source_revision=source_revision,
    )
    return {
        "experiment_id": manifest["experiment_id"],
        "state": manifest["state"],
        "specification_sha256": manifest["specification_sha256"],
        "prediction_rows": manifest["prediction_rows"],
        "manifest": str((output_root / "manifest.json").resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run")
    for name in (
        "parent-root",
        "version-root",
        "data-database",
        "factor-database",
        "specification",
        "output-root",
    ):
        execute.add_argument("--" + name, type=Path, required=True)
    execute.add_argument("--parent-specification-sha256", required=True)
    execute.add_argument("--source-revision", required=True)
    verify = commands.add_parser("verify", help="Read-only verification, never unpickles a model")
    verify.add_argument("--output-root", type=Path, required=True)
    verify.add_argument("--specification-sha256", required=True)
    args = parser.parse_args()
    if args.command == "verify":
        manifest = verify_model_archive(
            args.output_root, specification_sha256=args.specification_sha256
        )
        result = {
            "experiment_id": manifest["experiment_id"],
            "state": "VERIFIED",
            "prediction_rows": manifest["prediction_rows"],
        }
    else:
        result = run(
            parent_root=args.parent_root,
            parent_specification_sha256=args.parent_specification_sha256,
            version_root=args.version_root,
            data_database=args.data_database,
            factor_database=args.factor_database,
            specification=json.loads(args.specification.read_bytes()),
            output_root=args.output_root,
            source_revision=args.source_revision,
        )
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
