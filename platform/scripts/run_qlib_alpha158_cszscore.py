"""Run/verify the single predeclared bounded Alpha158 label-learning recipe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.qlib_alpha158_cszscore import fit_qlib_model, verify_model_archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run")
    for name in ("version-root", "data-database", "baseline-root", "budgets", "output-root"):
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument("--source-revision", required=True)
    verify = commands.add_parser("verify", help="Read-only; never deserializes model binaries")
    verify.add_argument("--output-root", type=Path, required=True)
    verify.add_argument("--specification-sha256", required=True)
    args = parser.parse_args()
    if args.action == "verify":
        result = verify_model_archive(args.output_root,
                                      specification_sha256=args.specification_sha256)
    else:
        result = fit_qlib_model(version_root=args.version_root, data_database=args.data_database,
                                baseline_root=args.baseline_root,
                                budgets=json.loads(args.budgets.read_bytes()),
                                output_root=args.output_root, source_revision=args.source_revision)
    print(json.dumps({key: result[key] for key in
                      ("experiment_id", "state", "specification_sha256", "prediction_rows")},
                     sort_keys=True))


if __name__ == "__main__":
    main()
