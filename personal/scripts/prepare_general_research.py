"""Prepare a new accepted4000-only profile and receipt; no service/worker launch.

Run as python -m scripts.prepare_general_research with every explicit pin/path
below. Profile and receipt parents must exist; all four destinations must be new.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research_startup import configure_numeric_startup


def main() -> None:
    configure_numeric_startup()
    from qtrade.research.general_research_preparation import prepare_general_research

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "worker-python", "spool-root", "output-root",
                 "profile-path", "receipt-path", "preparation-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("dataset-alias", "dataset-label", "manifest-sha256",
                 "dataset-contract-sha256", "acceptance-sha256", "source-revision",
                 "preparation-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    value = prepare_general_research(**vars(args))
    print(json.dumps({key: value[key] for key in (
        "state", "profile_path", "profile_sha256", "profile_file_sha256", "receipt_path",
        "source_revision", "runtime_source_sha256", "coverage",
        "service_started", "worker_started", "tasks_submitted",
    )}, sort_keys=True))


if __name__ == "__main__":
    main()
