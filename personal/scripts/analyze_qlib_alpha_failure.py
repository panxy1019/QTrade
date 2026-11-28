"""Create-only read-only alpha diagnostic sidecar; never fit or rerun a portfolio."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qtrade.research.qlib_core.alpha_diagnostics import (
    PinnedReader,
    analyze_archives,
    disabled,
    projection_summary,
    require,
)
from qtrade.research.workflow import canonical, digest


def run(*, projection: Path, projection_sha256: str, output: Path,
        archive_base: Path | None = None, preparation_root: Path | None = None) -> dict[str, Any]:
    disabled()
    require((archive_base is None) == (preparation_root is None), "BOTH_ARCHIVE_INPUTS_REQUIRED")
    protected = [projection, Path(__file__).resolve().parents[1]]
    protected.extend(p for p in (archive_base, preparation_root) if p is not None)
    require(output.is_absolute() and not output.exists()
            and not any(p.is_symlink() for p in (output, *output.parents)), "NEW_OUTPUT")
    require(not any(output.resolve().is_relative_to(p.resolve())
                    or p.resolve().is_relative_to(output.resolve()) for p in protected),
            "OUTPUT_OVERLAPS_INPUT")
    reader = PinnedReader()
    source = reader.document(projection, projection_sha256)
    report = projection_summary(source) if archive_base is None else analyze_archives(
        source, archive_base, preparation_root, reader)
    reader.recheck()
    from qtrade.research.data_versions import file_hash
    from qtrade.research.qlib_core import alpha_diagnostics

    report.update(computed_at=datetime.now(UTC).isoformat(), projection_sha256=projection_sha256,
                  input_pins=dict(reader.pins), sources={
                      "alpha_diagnostics.py": file_hash(Path(alpha_diagnostics.__file__)),
                      "analyze_qlib_alpha_failure.py": file_hash(Path(__file__))})
    report["report_id"] = digest(report)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "diagnostics.json").open("xb") as stream:
        stream.write(canonical(report) + b"\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--projection-sha256", required=True)
    parser.add_argument("--archive-base", type=Path)
    parser.add_argument("--preparation-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(projection=args.projection, projection_sha256=args.projection_sha256,
                 archive_base=args.archive_base, preparation_root=args.preparation_root,
                 output=args.output)
    print(json.dumps({key: result[key] for key in ("report_id", "state", "slot_counts")},
                     sort_keys=True))


if __name__ == "__main__":
    main()
