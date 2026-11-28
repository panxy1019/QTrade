"""Offline extraction of original lowvol metrics, with no fit or portfolio run.

Reuse audit: use the unchanged factor-long full verifier and bounded child-report
loader. Groups are original recorded memberships/mean labels, never reselected;
the supplementary pooled tails use those same labels after the original purge.
"""

from __future__ import annotations

import hashlib
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

from qtrade.research import factor_diagnostics_view as view
from qtrade.research.workflow import canonical, digest

MAX_CHUNKS = 678
MAX_TOTAL_GZIP_BYTES = 512 * 1024**2
MAX_TOTAL_EXPANDED_BYTES = 4 * 1024**3


def _chunk_budget(manifest: dict[str, Any]) -> None:
    """Fixed pre-read bounds; no user knob expands original per-child limits."""
    view.require(type(manifest["chunks"]) is list and 1 <= len(manifest["chunks"]) <= MAX_CHUNKS)
    compressed = expanded = 0
    for entry in manifest["chunks"]:
        compressed_bytes, expanded_bytes = entry["report"]["bytes"], entry["expanded_report_bytes"]
        view.require(type(compressed_bytes) is int and 0 < compressed_bytes <= 8_000_000
                     and type(expanded_bytes) is int and 0 < expanded_bytes <= 256_000_000)
        compressed += compressed_bytes
        expanded += expanded_bytes
    view.require(compressed <= MAX_TOTAL_GZIP_BYTES and expanded <= MAX_TOTAL_EXPANDED_BYTES)


def _correlations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for other in (0, 1, 3):
        matched = [row for row in rows if {
            row["left_factor_index"], row["right_factor_index"],
        } == {2, other}]
        view.require(len(matched) == 1)
        result.append({"other_factor_alias": view.ALIASES[other],
                       **{key: matched[0][key] for key in ("pearson", "spearman")}})
    return result


def from_prior_extraction(path: Path, extraction_sha256: str,
                          pins: dict[str, str]) -> dict[str, Any]:
    """Preserve the old extraction's limited verification and absent group data."""
    original = view.read_pinned(path, extraction_sha256, 512 * 1024)
    view.require(all(original[key] == pins[key] for key in view.PIN_FIELDS)
                 and original["full_archive_reverified_in_this_read"] is False
                 and original["manifest_bound_specification_and_aggregate_physically_verified"]
                 is True and original["model_fit_or_portfolio_rerun"] is False
                 and original["actual_account_created"] is False
                 and original["metric_policy"]["quantiles"] == 5
                 and original["stability_block_sessions"] == 10)
    factors = [row for row in original["factors"] if row["factor_index"] == 2]
    view.require(len(factors) == 1 and factors[0]["alias"] == "lowvol20")
    factor = factors[0]
    result = {"schema_version": view.REPORT_SCHEMA,
              "source": {**pins, "extraction_file_sha256": extraction_sha256,
                         "verification": "PINNED_PRIOR_EXTRACTION"},
              "data_version_id": original["data_binding"]["data_version_id"],
              "instrument_count": 795, "session_count": 678, "factor_alias": "lowvol20",
              "global_summary": factor["global_summary"],
              "segments": [{"name": name, "start": start, "end": end,
                            "summary": factor["purged_segments"][name]["summary"]}
                           for name, (start, end, _) in view.SEGMENTS.items()],
              "stability_blocks": factor["stability_blocks"],
              "correlations": _correlations(original["redundancy"]),
              "groups": None, "limitations": view.LIMITATIONS}
    return view.validate_report(result, pins)


def _quantile(ordered: list[Decimal], numerator: int, denominator: int) -> str | None:
    """Fixed linear interpolation at (n-1)*p; no outcome-dependent choice."""
    if not ordered:
        return None
    offset = Decimal(len(ordered) - 1) * numerator / denominator
    left = int(offset)
    fraction = offset - left
    right = min(left + 1, len(ordered) - 1)
    return str(ordered[left] + fraction * (ordered[right] - ordered[left]))


def _group_rows(root: Path, manifest: dict[str, Any], aggregate: dict[str, Any]
                ) -> list[dict[str, Any]]:
    from qtrade.research import factor_long_evaluation as archive

    buckets: dict[tuple[str, int], dict[str, Any]] = {
        (name, group): {"labels": [], "daily": [], "max": None}
        for name in view.SEGMENTS for group in range(1, 6)
    }
    # Original aggregate already applies label-endpoint purge. Its membership in
    # a split and its zero-pair purged rows, not a newly selected date, control use.
    allowed = {day["session"]: name for name in view.SEGMENTS
               for day in aggregate["segments"][name]["daily_metrics"]["2"] if day["pairs"]}
    seen: set[str] = set()
    for entry in manifest["chunks"]:
        report_path = root / "chunks" / f"{entry['ordinal']:04d}" / "report.json.gz"
        report = archive._load_report(report_path, entry["report"], entry["expanded_report_bytes"])
        documents = report["documents"]
        labels = {(row["session"], row["instrument"]): row["raw_label"]
                  for row in documents["samples"]
                  if row["factor_index"] == 2 and row["raw_label"] is not None}
        for day in documents["daily_metrics"]["2"]:
            session = day["session"]
            view.require(session not in seen and len(seen) < 678)
            seen.add(session)
            if session not in allowed:
                continue
            view.require([row["group"] for row in day["groups"]] == [1, 2, 3, 4, 5])
            for group in day["groups"]:
                bucket = buckets[(allowed[session], group["group"])]
                bucket["daily"].append(Decimal(group["mean_label"]))
                view.require(group["count"] == len(group["instruments"]))
                for instrument in group["instruments"]:
                    raw_label = labels[(session, instrument)]
                    label = Decimal(raw_label)
                    bucket["labels"].append(label)
                    maximum = bucket["max"]
                    # Stable tie rule: earliest (session, instrument), matching
                    # the fixed original date/id ordering, never choose by sign.
                    if maximum is None or abs(label) > abs(Decimal(maximum["raw_label"])) or (
                        abs(label) == abs(Decimal(maximum["raw_label"]))
                        and (session, instrument) < (maximum["session"], maximum["instrument"])
                    ):
                        bucket["max"] = {"session": session, "instrument": instrument,
                                         "raw_label": raw_label}
                    view.require(len(bucket["labels"]) <= 795 * view.SEGMENTS[allowed[session]][2])
        del report, documents, labels
    view.require(len(seen) == 678)
    result = []
    for (name, group), bucket in buckets.items():
        ordered, daily = sorted(bucket["labels"]), bucket["daily"]
        result.append({"segment": name, "group": group, "valid_days": len(daily),
                       "sample_count": len(ordered),
                       "mean_daily_label": str(sum(daily, Decimal(0)) / len(daily))
                       if daily else None,
                       "median_sample_label": _quantile(ordered, 1, 2),
                       "p05_sample_label": _quantile(ordered, 5, 100),
                       "p95_sample_label": _quantile(ordered, 95, 100),
                       "max_abs_sample": bucket["max"]})
    return result


def from_archive(root: Path, pins: dict[str, str]) -> dict[str, Any]:
    """Full original offline verification, then bounded original child extraction."""
    from qtrade.research import factor_long_evaluation as archive

    manifest = view.read_pinned(root / "manifest.json", pins["manifest_file_sha256"],
                                archive.MAX_PARENT_BYTES)
    view.require(manifest["specification_sha256"] == pins["specification_sha256"])
    spec = view.read_pinned(root / "specification.json", manifest["specification"]["sha256"],
                           archive.MAX_PARENT_BYTES)
    aggregate = view.read_pinned(root / "aggregate.json", pins["aggregate_file_sha256"],
                                archive.MAX_PARENT_BYTES)
    view.require(digest(spec) == pins["specification_sha256"]
                 and manifest["aggregate"]["sha256"] == pins["aggregate_file_sha256"]
                 and len(spec["request"]["instruments"]) == 795
                 and len(spec["request"]["decisions"]) == 678
                 and spec["request"]["quantiles"] == 5
                 and spec["request"]["stability_block_sessions"] == 10
                 and [row["alias"] for row in spec["factor_definitions"]]
                 == list(view.ALIASES.values()))
    _chunk_budget(manifest)
    checked = archive.verify_long_archive(root, specification_sha256=pins["specification_sha256"])
    view.require(checked == manifest)
    with localcontext(archive._context()):
        groups = _group_rows(root, manifest, aggregate)
    result = {"schema_version": view.REPORT_SCHEMA,
              "source": {**pins, "extraction_file_sha256": pins["manifest_file_sha256"],
                         "verification": "OFFLINE_FULL_ARCHIVE_VERIFIED"},
              "data_version_id": spec["data_binding"]["data_version_id"],
              "instrument_count": 795, "session_count": 678, "factor_alias": "lowvol20",
              "global_summary": aggregate["summary"]["factors"]["2"],
              "segments": [{"name": name, "start": start, "end": end,
                            "summary": aggregate["segments"][name]["summary"]["2"]}
                           for name, (start, end, _) in view.SEGMENTS.items()],
              "stability_blocks": aggregate["stability"]["2"],
              "correlations": _correlations(aggregate["summary"]["redundancy"]),
              "groups": groups, "limitations": view.LIMITATIONS}
    view.validate_report(result, pins)
    # Retain explicit parent pins across the read; never claim live certification.
    view.read_pinned(root / "manifest.json", pins["manifest_file_sha256"], archive.MAX_PARENT_BYTES)
    view.read_pinned(root / "aggregate.json", pins["aggregate_file_sha256"],
                     archive.MAX_PARENT_BYTES)
    return result


def write_report(path: Path, report: dict[str, Any]) -> str:
    raw = canonical(report)
    view.require(len(raw) <= view.REPORT_LIMIT)
    with path.open("xb") as handle:
        handle.write(raw)
    return hashlib.sha256(raw).hexdigest()
