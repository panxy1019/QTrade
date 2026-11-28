"""Create one operator-pinned offline library comparison snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.data_versions import file_hash
from qtrade.research.library_comparison import build_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--index-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    args = parser.parse_args()
    report = build_comparison(benchmark_root=args.benchmark_root, index_path=args.index_path,
                              output_path=args.output_path, source_revision=args.source_revision)
    print(json.dumps({"state": report["state"], "evidence_sha256": report["evidence_sha256"],
                      "report_sha256": file_hash(args.output_path),
                      "verified_sources": report["completion"]["verified_sources"],
                      "verified_unique_portfolios": report["completion"][
                          "verified_unique_portfolios"]}, sort_keys=True))


if __name__ == "__main__":
    main()
