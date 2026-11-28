"""Create a new local comparison of explicit verified research archives."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.experiment_comparison import ArchiveInput, compare_archives


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, action="append", default=[],
                        help="Existing factor-v1, legacy comparison or rejected archive; repeat")
    parser.add_argument("--long-run", nargs=3, action="append", default=[],
                        metavar=("RUN", "PARENT", "PARENT_SPEC_SHA256"),
                        help="Explicit long run, verified parent archive and frozen parent spec")
    parser.add_argument("--signal-factor-run", nargs=3, action="append", default=[],
                        metavar=("RUN", "PARENT", "PARENT_SPEC_SHA256"))
    parser.add_argument("--signal-model-run", nargs=5, action="append", default=[],
                        metavar=("RUN", "PARENT", "PARENT_SPEC_SHA256", "MODEL",
                                 "MODEL_SPEC_SHA256"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    args = parser.parse_args()
    inputs = [ArchiveInput(path) for path in args.archive]
    inputs.extend(ArchiveInput(Path(run), Path(parent), identity)
                  for run, parent, identity in args.long_run)
    inputs.extend(ArchiveInput(Path(run), Path(parent), identity)
                  for run, parent, identity in args.signal_factor_run)
    inputs.extend(ArchiveInput(Path(run), Path(parent), identity, Path(model), model_identity)
                  for run, parent, identity, model, model_identity in args.signal_model_run)
    result = compare_archives(inputs, output=args.output, source_revision=args.source_revision)
    print(json.dumps({key: result[key] for key in ("comparison_id", "state")}
                     | {"rows": len(result["rows"]), "groups": len(result["groups"])}))


if __name__ == "__main__":
    main()
