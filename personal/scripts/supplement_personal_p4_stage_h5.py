"""Export a label-only supplement for a pinned P4 twenty-session report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--stage-result", type=Path, required=True)
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src"), str(root)]
    from qtrade.research.personal_p4_stage_h5_supplement import supplement_stage

    result = supplement_stage(
        args.config, args.config_sha256, args.stage_result, args.stage_sha256, args.output
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "state",
                    "supplement_id",
                    "label_evaluation_asof",
                    "last_expected_endpoint",
                    "pending_endpoint_sessions",
                    "newly_evaluated_rows",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
