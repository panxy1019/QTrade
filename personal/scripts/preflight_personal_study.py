"""Validate a personal study proposal; never start a task, train or serve HTTP."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from qtrade.research.personal.fees import require
from qtrade.research.personal.study import preflight
from qtrade.research.qlib_core.contract import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "STUDY_LIVE_DISABLED")
    result = preflight(read_json(args.proposal))
    # All evidence roots are retained inputs, including a physical data root
    # which may be remote and unavailable to this local preflight process.
    source = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    require(not output.is_relative_to(source) and
            all(output != Path(p) for p in result["read_evidence"]), "STUDY_OUTPUT_OVERLAPS_INPUT")
    from qtrade.research.qlib_core.contract import plain_path, write_once
    plain_path(args.proposal)
    require(output != args.proposal.resolve(), "STUDY_OUTPUT_OVERLAPS_PROPOSAL")
    dataset = Path(result["proposal"]["data_root"])
    if dataset.is_absolute():
        dataset = plain_path(dataset, exists=False)
        require(not output.is_relative_to(dataset) and not dataset.is_relative_to(output),
                "STUDY_OUTPUT_OVERLAPS_DATA")
    plain_path(args.output, exists=False)
    write_once(args.output, result)
    print(json.dumps({k:result[k] for k in ("preflight_id", "status", "economic_gate_blockers")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
