"""Score one explicitly selected READY version using an immutable Ridge archive."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.daily_ridge_signal import READY_OBSERVED, ROW_CLOCKS, run_daily_ridge_signal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-root", "version-root", "data-database", "output-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("model-specification-sha256", "model-manifest-sha256", "source-revision"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--knowledge-policy", choices=[ROW_CLOCKS, READY_OBSERVED],
                        default=ROW_CLOCKS)
    value = run_daily_ridge_signal(**vars(parser.parse_args()))
    print(json.dumps({key: value[key] for key in ("run_id", "state", "session")}, sort_keys=True))


if __name__ == "__main__":
    main()
