"""Freeze a real accepted factor-Ridge candidate artifact; never open an account."""

from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from qtrade.monitoring.data_freshness import AUTHORITY, signed
from qtrade.research import candidate_forward as documents
from qtrade.research import daily_ridge_signal as daily
from qtrade.research import factor_long_evaluation as archive
from qtrade.research import ridge_candidate as ridge
from qtrade.research.data_versions import file_hash


def freeze_artifact(
    *, output_root: Path, fees_path: Path, fees_sha256: str, **inputs: Any
) -> dict[str, Any]:
    documents._disabled()
    repo = Path(__file__).resolve().parents[1]
    ridge.require(Path(ridge.__file__).resolve().parents[3] == repo, "IMPORTED_RELEASE_MISMATCH")
    ridge.require(file_hash(fees_path) == fees_sha256, "FEES_PIN")
    fees = documents._fees(json.loads(fees_path.read_bytes()))
    candidate = ridge.candidate_from_archive(fees=fees, **inputs)
    output = archive._isolated_output(
        output_root,
        (
            repo,
            fees_path,
            Path(inputs["model_root"]),
            Path(inputs["portfolio_root"]),
            Path(ridge._model(candidate["model"])["parent"]["root"]),
        ),
    )
    ridge.require(file_hash(fees_path) == fees_sha256, "FEES_CHANGED")
    documents._write(output / "candidate.json", ridge.validate_candidate(candidate))
    receipt = signed(
        {
            **AUTHORITY,
            "schema_version": "qtrade.frozen-ridge-candidate-freeze.v1",
            "candidate_id": candidate["candidate_id"],
            "candidate_sha256": candidate["evidence_sha256"],
            "candidate_file_sha256": file_hash(output / "candidate.json"),
            "model_id": candidate["model"]["experiment_id"],
            "actual_account_created": False,
            "actual_account_started": False,
            "daily_target_frozen": False,
            "future_data_admitted": False,
        }
    )
    documents._write(output / "receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-root", "portfolio-root", "output-root", "fees-path"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in (
        "model-specification-sha256",
        "model-manifest-sha256",
        "portfolio-manifest-sha256",
        "fees-sha256",
        "source-revision",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--opening-cash", type=Decimal, required=True)
    parser.add_argument(
        "--knowledge-policy",
        choices=[daily.ROW_CLOCKS, daily.READY_OBSERVED],
        default=daily.ROW_CLOCKS,
    )
    print(json.dumps(freeze_artifact(**vars(parser.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()
