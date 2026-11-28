"""Read-only localization of independent historical price-limit drift.

Writes JSON to stdout only. This is a diagnostic, never quality acceptance.
Run against the retained failed root using its exact frozen source libraries.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Any

from qtrade.research import dynamic_pool as pool
from qtrade.research import research_dataset_acceptance as auditor


def diagnose(
    root: Path, *, maximum: int = 1, recent_prewindow_only: bool = False,
) -> dict[str, Any]:
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    if maximum < 1:
        raise ValueError("DIAGNOSTIC_MAXIMUM_INVALID")
    contract = pool.read_json(root / "contract.json")
    securities = {row["code"]: row for row in pool.read_json(root / "master.json")["rows"]}
    days, mismatches, scanned = contract["sessions"], [], 0
    candidates = contract["instruments"]
    if recent_prewindow_only:
        candidates = [code for code in candidates if securities[code].get("ipoDate")
                      and 0 < (date.fromisoformat(days[0]) - date.fromisoformat(
                          securities[code]["ipoDate"])).days < 30]
    for code in candidates:
        security = securities[code]
        ipo, out = security.get("ipoDate"), security.get("outDate")
        baseline_age = 5 if ipo and ipo < days[0] else 0
        elapsed = (date.fromisoformat(days[0]) - date.fromisoformat(ipo)).days if ipo else None
        generated_age = 5 if ipo and ipo < days[0] and elapsed is not None and elapsed >= 30 else 0
        record = pool.read_json(root / "raw" / code / "raw.json")
        raw = pool._source_rows(record, code=code, start=contract["start"],
                                end=contract["end"], adjustflag="3")
        path = root / "daily" / (code + ".parquet")
        columns = ["date", "instrument", "candidate", "raw_valid", "buy_eligible",
                   "sell_eligible", "limit_up", "limit_down", "limit_rule", "exclusion_reasons"]
        rows = pq.read_table(path, columns=columns).to_pylist()
        if recent_prewindow_only:
            rows = rows[:5]
        for row in rows:
            scanned += 1
            day, source = row["date"], raw.get(row["date"])
            candidate = bool(ipo and ipo <= day and (not out or day < out))
            valid = bool(candidate and source and source.get("tradestatus") == "1"
                         and auditor._bar_valid(source))
            up, down = auditor._independent_limits(code, day, source, baseline_age)
            expected_before_anomaly = [up, down]
            anomaly = bool(valid and up is not None and down is not None and source
                           and (float(source["high"]) > up + 0.011
                                or float(source["low"]) < down - 0.011))
            if anomaly:
                up, down = None, None
            if row["limit_up"] != up or row["limit_down"] != down:
                generated = pool.price_limits(
                    code, day, preclose=source.get("preclose") if source else None,
                    is_st=source.get("isST") if source else None,
                    ipo_date=ipo or "", listing_session_age=generated_age,
                )
                mismatches.append({
                    "code": code, "day": day, "security": security,
                    "first_session": days[0], "ipo_calendar_days_before_window": elapsed,
                    "auditor_listing_age_before_day": baseline_age,
                    "materializer_listing_age_before_day": generated_age,
                    "expected_before_anomaly": expected_before_anomaly,
                    "expected_after_anomaly": [up, down], "posthoc_anomaly": anomaly,
                    "materializer_rule_recomputed": list(generated), "actual_daily_row": row,
                    "source_row": source, "daily_sha256": pool.file_hash(path),
                    "raw_aggregate_sha256": pool.file_hash(root / "raw" / code / "raw.json"),
                })
                if len(mismatches) >= maximum:
                    break
            if candidate:
                baseline_age += 1
                generated_age += 1
        if len(mismatches) >= maximum:
            break
    return {"schema_version": "qtrade.dynamic-pool-price-limit-diagnostic.v1",
            "read_only": True, "quality_acceptance": False, "rows_scanned": scanned,
            "recent_prewindow_only": recent_prewindow_only, "candidate_codes": candidates,
            "dataset_root": str(root), "mismatches": mismatches,
            "contract_sha256": pool.file_hash(root / "contract.json"),
            "materializer_source_sha256": pool.file_hash(Path(pool.__file__)),
            "auditor_source_sha256": pool.file_hash(Path(auditor.__file__)),
            "diagnostic_source_sha256": pool.file_hash(Path(__file__))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--maximum", type=int, default=1)
    parser.add_argument("--recent-prewindow-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(diagnose(args.dataset_root, maximum=args.maximum,
                              recent_prewindow_only=args.recent_prewindow_only),
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
