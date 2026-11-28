"""Create one independent first200 public-factor reference table, without training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.qlib_core.public_factor_materialization import materialize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--acceptance-sha256", required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--scope", choices=("first200", "full"), default="first200")
    parser.add_argument("--decision-start")
    parser.add_argument("--decision-end")
    args = parser.parse_args()
    result = materialize(
        dataset_root=args.dataset_root,
        output=args.output,
        contract_sha256=args.contract_sha256,
        manifest_sha256=args.manifest_sha256,
        acceptance_sha256=args.acceptance_sha256,
        source_revision=args.source_revision,
        scope=args.scope,
        decision_start=args.decision_start,
        decision_end=args.decision_end,
    )
    print(
        json.dumps(
            {
                "state": result["state"],
                "materialization_id": result["materialization_id"],
                "grid_rows": result["grid_rows"],
                "columns": result["column_order"],
                "numeric_validation": result["numeric_validation"],
            }
        )
    )
    if result["state"] != "MATERIALIZED_REFERENCE_CHECKED":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
