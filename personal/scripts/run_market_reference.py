"""Create a separate SH000300 price reference; never rerun the source portfolios.

--inputs is a JSON list of explicit AcceptedPortfolio fields. All paths and
accepted manifest/parent/model SHA references must be provided by the caller.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.factor_long_evaluation import _read_json
from qtrade.research.market_reference import AcceptedPortfolio, run_market_reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("version-root", "data-database", "inputs", "output-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    args = parser.parse_args()
    value = _read_json(args.inputs, 100_000)
    if type(value) is not list or not 1 <= len(value) <= 16:
        raise ValueError("MARKET_REFERENCE_INPUT_BOUND")
    inputs = []
    for item in value:
        if type(item) is not dict or set(item) != {
            "root", "manifest_sha256", "parent_root", "parent_specification_sha256",
            "model_root", "model_specification_sha256",
        }:
            raise ValueError("MARKET_REFERENCE_INPUT_FIELDS")
        inputs.append(AcceptedPortfolio(**{**item, "root": Path(item["root"]),
            "parent_root": Path(item["parent_root"]),
            "model_root": Path(item["model_root"]) if item["model_root"] is not None else None}))
    result = run_market_reference(version_root=args.version_root, data_database=args.data_database,
        inputs=inputs, output_root=args.output_root, source_revision=args.source_revision)
    summary = {key: result["reference"][key] for key in ("total_return", "max_drawdown")}
    print(json.dumps({"run_id": result["run_id"], "reference": summary}, sort_keys=True))


if __name__ == "__main__":
    main()
