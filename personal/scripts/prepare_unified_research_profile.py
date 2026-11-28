"""Prepare a create-only research profile bound to the current accepted 4422 stocks.

Reuses the existing formal full-physical-file preparation gate. The original
receipt calls its minimum-4000 gate ACCEPTED4000; the wrapper prints the actual
verified 4422 coverage and does not rewrite that immutable receipt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research_startup import configure_numeric_startup


def main() -> None:
    configure_numeric_startup()
    from qtrade.research.general_research_preparation import prepare_general_research
    from qtrade.research.unified_research_data import accepted_current

    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "service-root",
        "worker-python",
        "spool-root",
        "output-root",
        "profile-path",
        "receipt-path",
        "preparation-root",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--preparation-sha256", required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--expected-version-id", required=True)
    args = parser.parse_args()
    data = accepted_current(args.service_root)
    current = data["current"]
    if current["version_id"] != args.expected_version_id:
        raise ValueError("UNIFIED_PROFILE_CURRENT_VERSION_CHANGED")
    service_root = args.service_root.resolve(strict=True)
    for path in (args.spool_root, args.output_root, args.profile_path, args.receipt_path):
        destination = path.resolve()
        if destination.is_relative_to(service_root) or service_root.is_relative_to(destination):
            raise ValueError("UNIFIED_PROFILE_SERVICE_ROOT_PROTECTED")
    result = prepare_general_research(
        dataset_root=data["root"],
        dataset_alias="unified-a-4422",
        dataset_label="统一A股 · 4,422只",
        manifest_sha256=current["manifest_sha256"],
        dataset_contract_sha256=current["contract_sha256"],
        acceptance_sha256=current["acceptance_sha256"],
        source_revision=args.source_revision,
        worker_python=args.worker_python,
        spool_root=args.spool_root,
        output_root=args.output_root,
        profile_path=args.profile_path,
        receipt_path=args.receipt_path,
        preparation_root=args.preparation_root,
        preparation_sha256=args.preparation_sha256,
    )
    print(
        json.dumps(
            {
                "state": "PREPARED_ACCEPTED_4422_PROFILE",
                "version_id": current["version_id"],
                "data_end": current["data_end"],
                "coverage": result["coverage"],
                "profile_path": result["profile_path"],
                "receipt_path": result["receipt_path"],
                "profile_sha256": result["profile_sha256"],
                "original_receipt_state": result["state"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
