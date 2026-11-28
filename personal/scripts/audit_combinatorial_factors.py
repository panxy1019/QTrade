"""Analyze archived factor rows into a new external root; no fit or portfolio replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.combinatorial_factor_analysis import audit_factors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--result-sha256", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-rows", type=int, default=65_536)
    args = parser.parse_args()
    value = audit_factors(run_root=args.run_root, expected_result_sha256=args.result_sha256,
                         expected_run_id=args.run_id, output_root=args.output_root,
                         batch_rows=args.batch_rows)
    print(json.dumps({"state": value["state"], "analysis_id": value["analysis_id"],
                      "source_run_id": value["source_run_id"],
                      "factor_count": len(value["ordered_factor_ids"]),
                      "output_root": str(args.output_root),
                      "whole_archive_unchanged": True, "model_fit_performed": False}))


if __name__ == "__main__":
    main()
