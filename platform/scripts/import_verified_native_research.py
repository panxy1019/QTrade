"""Import a checked offline native result before serving its new private profile.

The API never exposes this operator-only path. Source archives remain untouched;
the new completion explicitly reports import time and the original run duration.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--result-sha256", required=True)
    parser.add_argument("--dataset-alias", required=True)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    from qtrade.research.general_research_jobs import load_profile
    from qtrade.research.native_archive_import import import_verified

    result = import_verified(
        load_profile(args.profile),
        source=args.source,
        expected_result_sha256=args.result_sha256,
        dataset_alias=args.dataset_alias,
        job_id=args.job_id,
        secret=os.environ["QTRADE_GENERAL_RESEARCH_SECRET"],
    )
    print(
        json.dumps(
            {
                "job_id": result["job_id"],
                "state": result["state"],
                "run_id": result["result"]["run_id"],
                "origin": result["origin"],
            }
        )
    )


if __name__ == "__main__":
    main()
