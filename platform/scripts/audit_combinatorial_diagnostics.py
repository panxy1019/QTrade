"""Read a completed native archive into a fresh, independent diagnostics directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research_startup import configure_numeric_startup


def main() -> None:
    configure_numeric_startup()
    from qtrade.research.combinatorial_diagnostics import audit_archive

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--require-source-reasons", action="store_true")
    args = parser.parse_args()
    report = audit_archive(
        args.run_root,
        args.output_root,
        dataset_root=args.dataset_root,
        require_source_reasons=args.require_source_reasons,
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "state",
                    "run_id",
                    "fit_rows",
                    "prediction_rows",
                    "fit_index_sha256",
                    "score_file_sha256",
                    "source_reason_binding",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
