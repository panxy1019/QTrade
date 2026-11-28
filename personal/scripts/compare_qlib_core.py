"""Compare verified original/native legacy9 Ridge archives without fitting or replay.

Full M1 acceptance:
  python -B -m scripts.compare_qlib_core --legacy-root /original/4422/run \
    --native-root /new/native4422/run --output-root /new/parity-sidecar --mode full
Input-only first200 validation uses --mode subset200-inputs and the pinned native
preparation/source contract (optional explicit mirror paths are supported).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    from qtrade.research.qlib_core.parity import compare_archives

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("full", "subset200-inputs"), default="full")
    parser.add_argument("--native-preparation", type=Path)
    parser.add_argument("--source-contract", type=Path)
    args = parser.parse_args()
    result = compare_archives(
        args.legacy_root,
        args.native_root,
        args.output_root,
        mode=args.mode,
        native_preparation=args.native_preparation,
        source_contract=args.source_contract,
    )
    print(
        json.dumps({key: result[key] for key in ("state", "mode", "report_sha256")}, sort_keys=True)
    )


if __name__ == "__main__":
    main()
