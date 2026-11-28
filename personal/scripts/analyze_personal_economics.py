"""Describe a pinned personal C0 path and its fixed-fill fee accounting bridge."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qtrade.research.personal_economic_diagnostics import run_diagnostics  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--verification-report", type=Path)
    args = parser.parse_args()
    report = run_diagnostics(
        args.export,
        args.receipt or args.export.parent / "real-replay-export-done.json",
        args.verification_report
        or args.export.parent / "real-replay-independent-verification.json",
        args.output_dir,
    )
    print(
        json.dumps(
            dict(
                diagnostics_id=report["diagnostics_id"],
                output_dir=str(args.output_dir),
                verified_export_pins=report["provenance"]["all_export_pins_verified"],
                verified_recorder_triples=report["provenance"]["recorder_triples_verified"],
                segments={
                    key: {
                        name: segment[name]
                        for name in (
                            "filled_orders",
                            "fee_components_cny",
                            "minimum_commission_increment_cny",
                            "gross_trade_value_cny",
                        )
                    }
                    for key, segment in report["segments"].items()
                },
                native_zero_fee_replay_run=False,
            )
        )
    )


if __name__ == "__main__":
    main()
