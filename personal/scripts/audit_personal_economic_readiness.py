"""Recheck fixed originals and emit dated source gaps; never submit research."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from qtrade.research.personal.economic_readiness import audit_readiness
from qtrade.research.personal.fees import require
from qtrade.research.qlib_core.contract import plain_path, read_json, write_once


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    require(os.environ.get("LIVE_TRADING_ENABLED","false").lower() == "false","READINESS_LIVE_DISABLED")
    proposal = plain_path(args.proposal)
    value = read_json(proposal)
    output = plain_path(args.output,exists=False)
    retained = [Path(__file__).resolve().parents[1],proposal,plain_path(Path(value["data_root"]))]
    retained.extend(plain_path(Path(value[key]["path"])) for key in ("coverage_audit","h5_audit"))
    require(all(not output.is_relative_to(path) and not path.is_relative_to(output) for path in retained),
            "READINESS_OUTPUT_OVERLAPS_INPUT")
    result = audit_readiness(value)
    write_once(output,result)
    print(json.dumps({key:result[key] for key in ("readiness_id","status","blockers")},ensure_ascii=False))


if __name__ == "__main__":
    main()
