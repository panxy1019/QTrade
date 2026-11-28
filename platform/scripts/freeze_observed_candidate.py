"""Freeze a new explicit knowledge-policy candidate; create no account or target."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import candidate_forward as legacy
from qtrade.research import factor_long_evaluation as archive
from qtrade.research import observed_candidate as observed
from qtrade.research.data_versions import file_hash


def freeze_artifact(
    *,
    base_candidate: Path,
    base_file_sha256: str,
    output_root: Path,
    source_revision: str,
    knowledge_policy: str = observed.ROW_CLOCKS,
) -> dict[str, Any]:
    legacy._disabled()
    repo = Path(__file__).resolve().parents[1]
    observed.require(
        Path(observed.__file__).resolve().parents[3] == repo, "IMPORTED_RELEASE_MISMATCH"
    )
    observed.require(file_hash(base_candidate) == base_file_sha256, "BASE_PHYSICAL_HASH")
    base = legacy.validate_candidate(legacy._read(base_candidate), verify_sources=True)
    sources = observed._sources()
    candidate = observed.freeze_candidate(
        base, source_revision=source_revision, knowledge_policy=knowledge_policy
    )
    output = archive._isolated_output(output_root, (repo, base_candidate.parent))
    legacy._write(output / "candidate.json", candidate)
    observed.require(
        file_hash(base_candidate) == base_file_sha256 and sources == observed._sources(),
        "FREEZE_INPUT_CHANGED",
    )
    receipt = signed(
        {
            **AUTHORITY,
            "schema_version": "qtrade.observed-candidate-freeze.v1",
            "candidate_id": candidate["candidate_id"],
            "candidate_file_sha256": file_hash(output / "candidate.json"),
            "candidate_sha256": candidate["evidence_sha256"],
            "base_candidate_id": base["candidate_id"],
            "base_file_sha256": base_file_sha256,
            "knowledge_policy": knowledge_policy,
            "source_revision": source_revision,
            "actual_account_created": False,
            "actual_account_started": False,
            "daily_target_frozen": False,
            "future_data_admitted": False,
        }
    )
    legacy._write(output / "receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-candidate", type=Path, required=True)
    parser.add_argument("--base-file-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument(
        "--knowledge-policy",
        choices=[observed.ROW_CLOCKS, observed.READY_OBSERVED],
        default=observed.ROW_CLOCKS,
    )
    args = parser.parse_args()
    receipt = freeze_artifact(
        base_candidate=args.base_candidate,
        base_file_sha256=args.base_file_sha256,
        output_root=args.output_root,
        source_revision=args.source_revision,
        knowledge_policy=args.knowledge_policy,
    )
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
