"""Read archived research inputs; never fit, predict, initialize Qlib or backtest.

Decision counts use t's observed close and the task's own split. Quote gates use
the next observed session's archived open only as retrospective diagnostics.
They do not establish cash, holdings, T+1, order size or an executable fill.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from qtrade.research.combinatorial_execution import prepare_views, validate_selection
from qtrade.research.data_versions import file_hash
from qtrade.research.library_models import _distribution, _index_hash
from qtrade.research.workflow import canonical, digest

SCHEMA = "qtrade.combinatorial-archive-diagnostics.v1"
QUOTE_FIELDS = ("open", "close", "volume", "factor", "buy_block", "sell_block", "capacity")


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("COMBINATORIAL_DIAGNOSTICS_" + code)


def _json(path: Path) -> dict[str, Any]:
    require(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), "JSON_PATH")
    value = json.loads(path.read_bytes())
    require(type(value) is dict, "JSON_OBJECT")
    return cast(dict[str, Any], value)


def _pin(root: Path, name: str, pins: dict[str, Any]) -> dict[str, Any]:
    path = root / name
    require(path.resolve().is_relative_to(root), "INPUT_PATH")
    require(not any(p.is_symlink() for p in (path, *path.parents)), "INPUT_SYMLINK")
    pin = pins.get(name)
    require(type(pin) is dict and path.is_file(), "INPUT_PIN_REQUIRED")
    pin = cast(dict[str, Any], pin)
    require(path.stat().st_size == pin["bytes"] and file_hash(path) == pin["sha256"], "INPUT_BYTES")
    return dict(pin)


def _boolean(values: Any) -> Any:
    import numpy as np
    import pandas as pd  # type: ignore[import-untyped]

    return values.map(lambda x: bool(x) if isinstance(x, (bool, np.bool_)) else pd.NA).astype(
        "boolean"
    )


def _count(values: Any) -> dict[str, int | None]:
    unknown = int(values.isna().sum())
    known_true = int(values.sum())
    return {
        "rows": None if unknown else known_true,
        "known_true_rows": known_true,
        "unknown_rows": unknown,
    }


def _sum_counts(values: list[dict[str, Any]]) -> dict[str, int | None]:
    unknown = sum(row["unknown_rows"] for row in values)
    known = sum(row["known_true_rows"] for row in values)
    return {"rows": None if unknown else known, "known_true_rows": known, "unknown_rows": unknown}


def _reasons(values: Any) -> dict[str, Any]:
    import numpy as np

    counts: dict[str, int] = {}
    unknown = 0
    for items in values:
        if not isinstance(items, (list, tuple, np.ndarray)):
            unknown += 1
            continue
        require(all(type(item) is str for item in items), "SOURCE_REASON_VALUES")
        for item in set(items):
            counts[item] = counts.get(item, 0) + 1
    return {
        "counts": None if unknown else counts,
        "known_reason_counts": counts,
        "unknown_rows": unknown,
        "overlap": True,
    }


def _quote_gates(status: Any, quotes: Any) -> tuple[Any, Any]:
    """Quote-level gates; zero capacity blocks, absent fields remain unknown."""
    import numpy as np
    import pandas as pd

    candidate = _boolean(status["candidate"])
    listed = status["list_state"].map({"LISTED": True, "PRE_IPO": False, "DELISTED": False})
    trading = status["tradestatus"].map({"1": True, "0": False})
    common = candidate & listed.astype("boolean") & trading.astype("boolean")
    for field in ("open", "close", "volume", "factor", "capacity"):
        known = quotes["known_" + field]
        valid = (np.isfinite(quotes[field]) & (quotes[field] > 0)).astype("boolean")
        common &= valid.where(known, pd.NA)
    buy = common & quotes["buy_block"].eq(0).astype("boolean").where(
        quotes["known_buy_block"] & quotes["buy_block"].isin([0, 1]), pd.NA
    )
    sell = common & quotes["sell_block"].eq(0).astype("boolean").where(
        quotes["known_sell_block"] & quotes["sell_block"].isin([0, 1]), pd.NA
    )
    return buy, sell


def diagnose_frames(
    spec: dict[str, Any],
    factors: Any,
    fields: Any,
    status: Any,
    scores: Any,
    calendar: list[str],
    quotes: Any,
    source_reasons: Any | None = None,
) -> dict[str, Any]:
    """Pure replay of masks/statistics from frozen inputs, without numerical model work."""
    import numpy as np
    import pandas as pd

    require(factors.index.equals(fields.index), "MATERIALIZED_GRID")
    require(status.index.is_unique and quotes.index.equals(status.index), "STATUS_QUOTE_GRID")
    require(scores.index.is_unique and scores.index.is_monotonic_increasing, "SCORE_GRID")
    bundle = {
        "factors": factors,
        "labels": fields["label"],
        "label_endpoints": fields["label_endpoint"],
        "score_eligible": fields["score_eligible"],
        "train_eligible": fields["train_eligible"],
    }
    if "learning_eligible" in fields:
        bundle["learning_eligible"] = fields["learning_eligible"]
    views = prepare_views(bundle, spec)
    require(scores.index.equals(views["score_index"]), "ACTUAL_SCORE_INDEX")
    require((status.index.get_indexer(fields.index) >= 0).all(), "STATUS_COVERAGE")
    field_days = fields.groupby(level="datetime", sort=False).indices
    status_days = status.groupby(level="datetime", sort=False).indices
    score_days = scores.groupby(level="datetime", sort=False).indices
    fit_days = views["fit_frame"].groupby(level="datetime", sort=False).indices
    buy, sell = _quote_gates(status, quotes)
    following = dict(zip(calendar[:-1], calendar[1:], strict=True))
    train_start, train_end = spec["segments"]["train"]
    daily = []
    segments = {}
    for segment, (start, end) in sorted(spec["segments"].items(), key=lambda item: item[1][0]):
        selected_scores = scores.loc[
            (scores.index.get_level_values("datetime") >= pd.Timestamp(start))
            & (scores.index.get_level_values("datetime") <= pd.Timestamp(end))
        ]
        segment_days = [day for day in calendar if start <= day <= end]
        for day in segment_days:
            stamp = pd.Timestamp(day)
            positions = field_days.get(stamp, [])
            f = fields.iloc[positions]
            require(len(f) > 0, "DECISION_SESSION_COVERAGE")
            s = status.reindex(f.index)
            forecast = f["score_eligible"]
            actual = scores.index.take(score_days.get(stamp, []))
            fits = views["fit_frame"].index.take(fit_days.get(stamp, []))
            candidate = _count(_boolean(s["candidate"]))
            # One primary exclusion per current train row makes counts additive.
            fit_reasons: dict[str, int] = {}
            if train_start <= day <= train_end:
                endpoint = pd.to_datetime(f["label_endpoint"])
                learning = f.get("learning_eligible", f["train_eligible"])
                masks = [
                    ("FORECAST_INELIGIBLE", ~forecast),
                    ("LABEL_NONFINITE", ~np.isfinite(f["label"].astype(float))),
                    ("LABEL_ENDPOINT_MISSING", endpoint.isna()),
                    ("LABEL_ENDPOINT_NOT_AFTER_DECISION", endpoint <= stamp),
                    ("LABEL_ENDPOINT_AFTER_SELECTED_TRAIN_END", endpoint > pd.Timestamp(train_end)),
                    ("LEARNING_INELIGIBLE", ~learning),
                ]
                excluded = ~f.index.isin(fits)
                for reason, mask in masks:
                    chosen = excluded & mask.to_numpy()
                    fit_reasons[reason] = int(chosen.sum())
                    excluded &= ~chosen
                require(not excluded.any(), "UNCLASSIFIED_TRAIN_EXCLUSION")
                require(len(fits) + sum(fit_reasons.values()) == len(f), "DAILY_FIT_SUM")
            execution_day = following.get(day)
            execution: dict[str, Any] = {
                "session": execution_day,
                "buy": None,
                "sell": None,
                "scored_buy": None,
                "scored_sell": None,
            }
            if execution_day is not None:
                e = pd.Timestamp(execution_day)
                at_open = status.index.take(status_days.get(e, []))
                require(len(at_open) > 0, "EXECUTION_STATUS_COVERAGE")
                if len(at_open):
                    scored_codes = set(actual.get_level_values("instrument"))
                    scored_open = at_open[at_open.get_level_values("instrument").isin(scored_codes)]
                    execution.update(
                        buy=_count(buy.reindex(at_open)),
                        sell=_count(sell.reindex(at_open)),
                        scored_buy=_count(buy.reindex(scored_open)),
                        scored_sell=_count(sell.reindex(scored_open)),
                    )
            original_reasons = (
                _reasons(source_reasons.reindex(f.index)) if source_reasons is not None else None
            )
            unscorable_reasons = (
                _reasons(source_reasons.reindex(f.index)[~forecast])
                if source_reasons is not None
                else None
            )
            q = quotes.reindex(f.index)
            missing_price = (~np.isfinite(q["close"]) | q["close"].le(0)).astype("boolean")
            archived_reasons = {
                "LISTING_EXCLUDED": int((s["list_state"].isin(["PRE_IPO", "DELISTED"])).sum()),
                "CONFIRMED_SUSPENSION": int(s["tradestatus"].eq("0").sum()),
                "TRADE_STATUS_UNKNOWN": int((~s["tradestatus"].isin(["0", "1"])).sum()),
                "ST_EXCLUDED_FROM_FORECAST": int(s["is_st"].eq("1").sum()),
                "ST_STATUS_UNKNOWN": int((~s["is_st"].isin(["0", "1"])).sum()),
            }
            daily.append(
                {
                    "segment": segment,
                    "session": day,
                    "universe_rows": len(f),
                    "candidate": candidate,
                    "forecast_eligible_rows": int(forecast.sum()),
                    "actual_scored_rows": len(actual),
                    "finite_scored_rows": int(np.isfinite(scores.reindex(actual)).sum()),
                    "fit_rows": len(fits),
                    "fit_primary_exclusion_counts": fit_reasons,
                    "in_selected_train_split": train_start <= day <= train_end,
                    "feature_nan_rows": int(factors.iloc[positions].isna().any(axis=1).sum()),
                    "reference_train_eligible_rows": int(f["reference_train_eligible"].sum())
                    if "reference_train_eligible" in f
                    else None,
                    "archived_status_observations": archived_reasons,
                    "archived_close_missing_or_invalid": _count(
                        missing_price.where(q["known_close"], pd.NA)
                    ),
                    "adapter_61_close_history_incomplete": _count(~q["history_complete61"]),
                    "original_source_reasons": original_reasons,
                    "unscorable_original_source_reasons": unscorable_reasons,
                    "execution_quote_gates": execution,
                }
            )
        rows = [row for row in daily if row["segment"] == segment]
        segments[segment] = {
            "bounds": [start, end],
            "observed_decision_sessions": len(rows),
            "universe_rows": sum(row["universe_rows"] for row in rows),
            "forecast_eligible_rows": sum(row["forecast_eligible_rows"] for row in rows),
            "actual_scored_rows": len(selected_scores),
            "finite_scored_rows": int(np.isfinite(selected_scores).sum()),
            "fit_rows": sum(row["fit_rows"] for row in rows),
            "candidate": _sum_counts([row["candidate"] for row in rows]),
            "execution_quote_gates": {
                name: _sum_counts(
                    [
                        row["execution_quote_gates"][name]
                        for row in rows
                        if row["execution_quote_gates"][name] is not None
                    ]
                )
                for name in ("buy", "sell", "scored_buy", "scored_sell")
            },
            "unexecuted_tail_decision_sessions": sum(
                row["execution_quote_gates"]["session"] is None for row in rows
            ),
            "prediction_distribution": _distribution(selected_scores),
        }
    require(sum(row["actual_scored_rows"] for row in daily) == len(scores), "GLOBAL_SCORE_SUM")
    require(sum(row["fit_rows"] for row in daily) == len(views["fit_frame"]), "GLOBAL_FIT_SUM")
    totals: dict[str, Any] = {
        key: sum(row[key] for row in daily)
        for key in (
            "universe_rows",
            "forecast_eligible_rows",
            "actual_scored_rows",
            "finite_scored_rows",
            "fit_rows",
        )
    }
    totals["candidate"] = _sum_counts([row["candidate"] for row in daily])
    totals["selected_train_universe_rows"] = sum(
        row["universe_rows"] for row in daily if row["in_selected_train_split"]
    )
    totals["execution_quote_gates"] = {
        name: _sum_counts(
            [
                row["execution_quote_gates"][name]
                for row in daily
                if row["execution_quote_gates"][name] is not None
            ]
        )
        for name in ("buy", "sell", "scored_buy", "scored_sell")
    }
    return {
        "fit_rows": len(views["fit_frame"]),
        "fit_index_sha256": views["fit_index_sha256"],
        "prediction_rows": len(scores),
        "score_index_sha256": _index_hash(scores.index),
        "prediction_distribution": _distribution(scores),
        "segments": segments,
        "totals": totals,
        "daily": daily,
    }


def _provider(
    run_root: Path, pins: dict[str, Any], status: Any, calendar: list[str], used: dict[str, Any]
) -> tuple[Any, list[dict[str, str]]]:
    import numpy as np
    import pandas as pd

    result = pd.DataFrame(index=status.index)
    missing = []
    for field in QUOTE_FIELDS:
        result[field], result["known_" + field] = np.nan, False
    result["history_complete61"] = pd.Series(pd.NA, index=status.index, dtype="boolean")
    for code, rows in status.groupby(level="instrument", sort=False).indices.items():
        index = status.index.take(rows)
        positions = pd.Index(calendar).get_indexer(
            index.get_level_values("datetime").strftime("%Y-%m-%d")
        )
        require((positions >= 0).all(), "PROVIDER_CALENDAR_COVERAGE")
        for field in QUOTE_FIELDS:
            name = f"inputs/provider/features/{code.lower()}/{field}.day.bin"
            if name not in pins:
                missing.append({"instrument": code, "field": field, "reason": "UNARCHIVED_FIELD"})
                continue
            used[name] = _pin(run_root, name, pins)
            array = np.fromfile(run_root / name, dtype="<f4")
            require(
                len(array) > 1 and np.isfinite(array[0]) and array[0] == int(array[0]),
                "PROVIDER_HEADER",
            )
            offset = int(array[0])
            require(
                0 <= offset < len(calendar) and len(array) - 1 <= len(calendar) - offset,
                "PROVIDER_OBSERVED_BOUNDARY",
            )
            available = (positions >= offset) & (positions < offset + len(array) - 1)
            values = np.full(len(index), np.nan)
            values[available] = array[1:][positions[available] - offset]
            result.loc[index, field] = values
            result.loc[index, "known_" + field] = available
            if field == "close":
                full = np.full(len(calendar), np.nan)
                full[offset : offset + len(array) - 1] = array[1:]
                history = (
                    pd.Series(np.isfinite(full) & (full > 0))
                    .rolling(61, min_periods=61)
                    .sum()
                    .eq(61)
                )
                result.loc[index, "history_complete61"] = history.to_numpy()[positions]
    return result, missing


def _source_reasons(
    dataset_root: Path | None,
    materialization: dict[str, Any],
    status: Any,
) -> tuple[Any | None, dict[str, Any]]:
    import pandas as pd
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    if dataset_root is None:
        return None, {"state": "NOT_PROVIDED", "reason_scope": "ARCHIVED_STATUS_ONLY"}
    if not dataset_root.is_dir():
        return None, {"state": "SOURCE_PATH_UNAVAILABLE", "reason_scope": "ARCHIVED_STATUS_ONLY"}
    root = dataset_root.resolve(strict=True)
    manifest, contract = root / "manifest.json", root / "contract.json"
    require(not any(p.is_symlink() for p in (root, *root.parents)), "SOURCE_SYMLINK")
    observed = {"manifest_sha256": file_hash(manifest), "contract_sha256": file_hash(contract)}
    if (
        observed["manifest_sha256"] != materialization["manifest_sha256"]
        or observed["contract_sha256"] != materialization["contract_sha256"]
    ):
        return None, {
            "state": "PIN_MISMATCH",
            "observed": observed,
            "reason_scope": "ARCHIVED_STATUS_ONLY",
        }
    inventory, contract_value = _json(manifest), _json(contract)
    require(
        inventory["dataset_id"] == contract_value["dataset_id"] == materialization["dataset_id"]
        and inventory["contract_sha256"] == observed["contract_sha256"],
        "SOURCE_BINDING",
    )
    require(
        digest({k: v for k, v in contract_value.items() if k != "dataset_id"})
        == contract_value["dataset_id"],
        "SOURCE_CONTRACT_IDENTITY",
    )
    columns = [
        "date",
        "instrument",
        "candidate",
        "list_state",
        "tradestatus",
        "is_st",
        "score_eligible",
        "exclusion_reasons",
    ]
    parts, files, unavailable = [], {}, []
    for code, rows in status.groupby(level="instrument", sort=False).indices.items():
        vendor = code[:2].lower() + "." + code[2:]
        name = f"daily/{vendor}.parquet"
        files[name] = _pin(root, name, inventory["files"])
        if not set(columns) <= set(pq.read_schema(root / name).names):
            unavailable.append(code)
            continue
        frame = pd.read_parquet(root / name, columns=columns)
        require(frame["instrument"].eq(vendor).all(), "SOURCE_SYMBOL")
        frame["datetime"], frame["instrument"] = pd.to_datetime(frame["date"]), code
        frame = frame.set_index(["datetime", "instrument"])
        wanted = status.index.take(rows)
        require(
            frame.index.is_unique and (frame.index.get_indexer(wanted) >= 0).all(), "SOURCE_GRID"
        )
        selected = frame.reindex(wanted)
        for column in ("candidate", "list_state", "tradestatus", "is_st"):
            archived = status.loc[wanted, column]
            equal = selected[column].eq(archived) | (selected[column].isna() & archived.isna())
            require(equal.all(), "SOURCE_STATUS_CHANGED")
        parts.append(selected["exclusion_reasons"])
        require(_pin(root, name, inventory["files"]) == files[name], "SOURCE_CHANGED_DURING_READ")
    require(
        file_hash(manifest) == observed["manifest_sha256"]
        and file_hash(contract) == observed["contract_sha256"],
        "SOURCE_METADATA_CHANGED",
    )
    reasons = pd.concat(parts).reindex(status.index) if parts else None
    return reasons, {
        "state": "BOUND" if not unavailable else "MISSING_REASON_COLUMNS",
        "reason_scope": "PHYSICALLY_PINNED_ORIGINAL_SOURCE_REASON_LISTS",
        **observed,
        "daily_files": files,
        "unavailable_symbols": unavailable,
        "reference_train_reasons_used_for_current_fit": False,
    }


def _output_path(run_root: Path, output_root: Path, dataset_root: Path | None) -> Path:
    output = output_root.absolute()
    require(
        not output.exists() and not any(p.is_symlink() for p in (output, *output.parents)),
        "OUTPUT_CREATE_ONLY",
    )
    output = output.resolve()
    protected = [run_root, Path(__file__).resolve().parents[3]]
    if dataset_root is not None:
        protected.append(dataset_root.resolve())
    require(not any(output.is_relative_to(path) for path in protected), "OUTPUT_PROTECTED_ROOT")
    for parent in output.parents:
        require(
            not ((parent / "contract.json").is_file() and (parent / "manifest.json").is_file()),
            "OUTPUT_DATASET_ROOT",
        )
        require(
            not ((parent / "pyproject.toml").is_file() and (parent / "src/qtrade").is_dir()),
            "OUTPUT_SOURCE_ROOT",
        )
    return output


def audit_archive(
    run_root: Path,
    output_root: Path,
    *,
    dataset_root: Path | None = None,
    require_source_reasons: bool = False,
) -> dict[str, Any]:
    """Create one independent report, binding selected physical input artifacts."""
    import pandas as pd

    require(not any(p.is_symlink() for p in (run_root, *run_root.parents)), "RUN_SYMLINK")
    root = run_root.resolve(strict=True)
    output = _output_path(root, output_root, dataset_root)
    source_root = Path(__file__).resolve().parents[3]
    source_names = [
        "src/qtrade/research/combinatorial_diagnostics.py",
        "scripts/audit_combinatorial_diagnostics.py",
        "src/qtrade/research/combinatorial_execution.py",
        "src/qtrade/research/library_models.py",
    ]
    sources = {name: file_hash(source_root / name) for name in source_names}
    original_result_sha = file_hash(root / "result.json")
    result = _json(root / "result.json")
    body = {k: v for k, v in result.items() if k != "result_sha256"}
    require(digest(body) == result["result_sha256"], "RESULT_IDENTITY")
    require(
        result["state"] in {"COMPLETE_RESEARCH_ONLY", "COMPLETE_WITH_REJECTIONS"},
        "COMPLETED_ARCHIVE_REQUIRED",
    )
    used: dict[str, Any] = {}
    names = [
        "spec.json",
        "attempt.json",
        "model/frozen.json",
        "scores.parquet",
        "inputs/factors.parquet",
        "inputs/eligibility-labels.parquet",
        "inputs/execution-status.parquet",
        "inputs/materialization.json",
        "inputs/provider/calendars/day.txt",
    ]
    for name in names:
        used[name] = _pin(root, name, result["files"])
    spec = validate_selection(_json(root / "spec.json"))
    frozen, materialization = (
        _json(root / name) for name in ("model/frozen.json", "inputs/materialization.json")
    )
    require(
        digest({k: v for k, v in frozen.items() if k != "model_id"}) == frozen["model_id"],
        "MODEL_IDENTITY",
    )
    identity = frozen["identity"]
    for name, key in (
        ("inputs/factors.parquet", "feature_values_sha256"),
        ("inputs/eligibility-labels.parquet", "eligibility_labels_sha256"),
        ("inputs/execution-status.parquet", "execution_status_sha256"),
    ):
        require(used[name]["sha256"] == identity[key], "MODEL_INPUT_IDENTITY")
    require(
        spec["segments"] == identity["segments"] and spec["factor_ids"] == identity["factor_ids"],
        "MODEL_SELECTION_IDENTITY",
    )
    require(
        spec["dataset_id"] == materialization["dataset_id"] == identity["dataset_id"],
        "MATERIALIZATION_IDENTITY",
    )
    fields = pd.read_parquet(root / "inputs/eligibility-labels.parquet")
    factors = pd.read_parquet(root / "inputs/factors.parquet")
    status = pd.read_parquet(root / "inputs/execution-status.parquet")
    frame = pd.read_parquet(root / "scores.parquet")
    require(list(frame.columns) == ["score"], "SCORE_COLUMN")
    scores = frame["score"]
    calendar = (root / "inputs/provider/calendars/day.txt").read_text().splitlines()
    require(calendar == sorted(set(calendar)), "OBSERVED_CALENDAR")
    quotes, missing = _provider(root, result["files"], status, calendar, used)
    reasons, source_binding = _source_reasons(dataset_root, materialization, status)
    if require_source_reasons or not spec.get("wiring_only", False):
        require(source_binding["state"] == "BOUND", "BOUND_SOURCE_REASONS_REQUIRED")
    report = diagnose_frames(spec, factors, fields, status, scores, calendar, quotes, reasons)
    require(report["fit_index_sha256"] == identity["fit_index_sha256"], "FIT_INDEX_IDENTITY")
    require(
        report["fit_rows"] == result["train_rows"]
        and report["prediction_rows"] == result["prediction_rows"],
        "RESULT_ROW_COUNTS",
    )
    for name, pin in used.items():
        require(_pin(root, name, result["files"]) == pin, "INPUT_CHANGED_DURING_AUDIT")
    require(file_hash(root / "result.json") == original_result_sha, "RESULT_CHANGED_DURING_AUDIT")
    require(
        all(file_hash(source_root / name) == pin for name, pin in sources.items()),
        "DIAGNOSTICS_SOURCE_CHANGED",
    )
    attempt = _json(root / "attempt.json")
    value = {
        "schema_version": SCHEMA,
        "state": "COMPLETE_READ_ONLY_DIAGNOSTIC",
        "run_id": result["run_id"],
        "model_ref": frozen["model_id"],
        "original_source_revision": attempt["source_revision"],
        "diagnostics_sources": sources,
        "original_algorithm_sources": attempt["sources"],
        "input_pins": used,
        "result_file_sha256": original_result_sha,
        "archive_verification_scope": "RESULT_CONTENT_ID_AND_SELECTED_INPUT_PINS; NOT_QUEUE_HMAC",
        "score_file_sha256": used["scores.parquet"]["sha256"],
        "source_reason_binding": source_binding,
        "missing_provider_fields": missing,
        "clock_definitions": {
            "candidate": "HISTORICAL_LISTING_STATUS_AT_DECISION_T; NOT_PIT_CERTIFIED",
            "forecast": "T_CLOSE_ARCHIVED_SCORE_MASK; FUTURE_LABEL_NOT_USED",
            "fit": "TASK_TRAIN_SPLIT_ONLY; ENDPOINT_AFTER_T_AND_AT_OR_BEFORE_TRAIN_END",
            "reference_train": "SOURCE_REFERENCE_STATISTIC_ONLY; NEVER_CURRENT_FIT_MASK",
            "execution_quote_gates": "NEXT_OBSERVED_SESSION_OPEN_RETROSPECTIVE_ONLY",
            "potential": "DIRECTIONAL_BLOCK_PLUS_POSITIVE_OPEN_CLOSE_VOLUME_FACTOR_CAPACITY",
            "not_evaluated": ["CASH", "HELD_SHARES", "T_PLUS_ONE", "ORDER_SIZE", "LOT_ROUNDING"],
            "source_reasons": "OVERLAPPING_SOURCE_OBSERVATIONS; NOT_EVERY_REASON_BLOCKS_FORECAST",
        },
        "wiring_only": spec.get("wiring_only", False),
        "formal_4000_acceptance": False,
        "fit_called": False,
        "predict_called": False,
        "backtest_called": False,
        "live_trading_enabled": False,
        **report,
    }
    output.mkdir(parents=True, exist_ok=False)
    with (output / "diagnostics.json").open("xb") as handle:
        handle.write(canonical(value) + b"\n")
    return value
