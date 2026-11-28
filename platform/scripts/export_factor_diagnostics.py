"""Create a new bounded lowvol display report from explicit original pins."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research.factor_diagnostics_export import (
    from_archive,
    from_prior_extraction,
    write_report,
)
from qtrade.research.factor_diagnostics_view import PIN_FIELDS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive-root", type=Path)
    source.add_argument("--prior-extraction", type=Path)
    parser.add_argument("--prior-extraction-sha256")
    for field in PIN_FIELDS:
        parser.add_argument("--" + field.replace("_", "-"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pins = {field: getattr(args, field) for field in PIN_FIELDS}
    if args.archive_root:
        if args.prior_extraction_sha256:
            parser.error("prior extraction hash requires --prior-extraction")
        report = from_archive(args.archive_root.resolve(), pins)
    else:
        if not args.prior_extraction_sha256:
            parser.error("--prior-extraction-sha256 is required")
        report = from_prior_extraction(args.prior_extraction.resolve(),
                                       args.prior_extraction_sha256, pins)
    identity = write_report(args.output, report)
    print(json.dumps({"report_sha256": identity, "groups_available": report["groups"] is not None,
                      "stability_blocks": len(report["stability_blocks"])}))


if __name__ == "__main__":
    main()
