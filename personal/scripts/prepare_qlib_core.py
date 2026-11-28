"""Create-only reusable accepted-data Provider/feature preparation, no training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.qlib_core.contract import freeze_baseline, read_json
from qtrade.research.qlib_core.data import prepare_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--dataset-root", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--spec", type=Path, required=True)
    prepare.add_argument("--source-revision", required=True)
    prepare.add_argument("--scope", choices=("subset200", "full"), default="subset200")
    prepare.add_argument("--feature-set", choices=("all", "legacy9", "native9", "alpha158"),
                         default="all")
    prepare.add_argument("--reference-run", type=Path)
    prepare.add_argument("--reference-result-sha256")
    baseline = sub.add_parser("freeze-baseline")
    baseline.add_argument("--platform-acceptance", type=Path, required=True)
    baseline.add_argument("--verified-result", type=Path, required=True)
    baseline.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze-baseline":
        result = freeze_baseline(platform_acceptance=args.platform_acceptance,
                                 verified_result=args.verified_result, output=args.output)
        print(json.dumps({"baseline_id": result["baseline_id"],
                          "run_id": result["reference_run_id"]}))
    else:
        result = prepare_bundle(dataset_root=args.dataset_root, output=args.output,
                                spec=read_json(args.spec), source_revision=args.source_revision,
                                scope=args.scope, feature_set=args.feature_set,
                                reference_run=args.reference_run,
                                reference_result_sha256=args.reference_result_sha256)
        print(json.dumps({"preparation_id": result["preparation_id"],
                          "scope": result["scope"]["id"],
                          "feature_sets": list(result["feature_sets"]), "state": result["state"]}))


if __name__ == "__main__":
    main()
