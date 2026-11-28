"""Closed label recipes over original float64 source prices, never Provider prices.

Default labels are passed through untouched. The optional five-session label is
an independently pinned projection; feature/score masks and market prices are
never changed. All numerical imports are local so the API can read descriptors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest

from . import execution_alignment

DEFAULT = "hfq_next_close_v1"
FIVE = "hfq_close_5session_v1"
IDS = (DEFAULT, FIVE, *execution_alignment.LABEL_HORIZONS)
SOURCE_FILE = "src/qtrade/research/qlib_core/label_registry.py"


def require(value: bool, code: str) -> None:
    if not value:
        raise ValueError("QLIB_CORE_LABEL_" + code)


def label_id(spec: dict[str, Any]) -> str:
    value = spec.get("label_id", DEFAULT)
    require(type(value) is str and value in IDS, "UNKNOWN_RECIPE")
    return value


def descriptor(identity: str = DEFAULT) -> dict[str, Any]:
    identity = label_id({"label_id": identity})
    if identity in execution_alignment.LABEL_HORIZONS:
        return execution_alignment.label_descriptor(identity)
    horizon = 1 if identity == DEFAULT else 5
    body = {
        "id": identity,
        "schema_version": "qtrade.qlib-core-label-recipe.v1",
        "horizon_sessions": horizon,
        "expression": f"HFQ_CLOSE(t+{horizon})/HFQ_CLOSE(t)-1",
        "calendar": "COMMON_SOURCE_TRADING_SESSIONS_NOT_NONMISSING_ROWS",
        "price_basis": "ORIGINAL_FLOAT64_HFQ_NOT_NORMALIZED_PROVIDER_FLOAT32",
        "endpoint_eligibility": "BOTH_ENDPOINTS_CANDIDATE_AND_ADJUSTMENT_VALID_FINITE_POSITIVE",
        "intermediate_prices_required": False,
        "price_fill_performed": False,
        "future_label_validity_used_for_score_mask": False,
        "maturity": "ENDPOINT_AFTER_DECISION_AND_AT_OR_BEFORE_SEGMENT_END",
        "execution": "NEXT_SESSION_OPEN_SEPARATE_FROM_CLOSE_LABEL_RETURN",
        "label_basis": (
            "ORIGINAL_FLOAT64_HFQ_NEXT_CLOSE_RETURN"
            if horizon == 1
            else "ORIGINAL_FLOAT64_HFQ_5SESSION_CLOSE_RETURN"
        ),
    }
    return {**body, "label_version": digest(body)}


def catalog() -> list[dict[str, Any]]:
    return [
        {
            **descriptor(identity),
            "label": ({DEFAULT: "下一会话收盘收益", FIVE: "未来5会话收盘收益"}.get(identity)
                      or f"次日开盘后{execution_alignment.LABEL_HORIZONS[identity]}会话开盘收益"),
            "state": "AVAILABLE",
            "selectable": True,
            "selection_mode": "PINNED_PREPARATION_PASSTHROUGH"
            if identity == DEFAULT
            else "PINNED_ORIGINAL_DAILY_PROJECTION",
        }
        for identity in IDS
    ]


def project_symbol(rows: Any, calendar: list[str], horizon: int) -> Any:
    """One explicit instrument/session grid; endpoint gaps never compress time."""
    import numpy as np
    import pandas as pd

    require(type(horizon) is int and horizon in (1, 5), "HORIZON")
    require(bool(calendar) and calendar == sorted(set(calendar)), "CALENDAR")
    require(
        set(("date", "hfq_close", "candidate", "adjustment_valid")) <= set(rows.columns),
        "SOURCE_COLUMNS",
    )
    require(rows["date"].tolist() == calendar, "EXPLICIT_SOURCE_CALENDAR")
    for name in ("candidate", "adjustment_valid"):
        require(str(rows[name].dtype) == "bool" and rows[name].notna().all(), "SOURCE_FLAGS")
    values = rows["hfq_close"].to_numpy(dtype="float64")
    valid = rows["candidate"].to_numpy() & rows["adjustment_valid"].to_numpy()
    valid &= np.isfinite(values) & (values > 0)
    future_values = np.full(len(rows), np.nan)
    future_valid = np.zeros(len(rows), dtype=bool)
    endpoint = pd.Series(pd.NaT, index=rows.index, dtype="datetime64[ns]")
    if len(rows) > horizon:
        future_values[:-horizon] = values[horizon:]
        future_valid[:-horizon] = valid[horizon:]
        endpoint.iloc[:-horizon] = pd.to_datetime(calendar[horizon:]).to_numpy()
    labels = np.full(len(rows), np.nan)
    mask = valid & future_valid
    labels[mask] = future_values[mask] / values[mask] - 1
    require(not np.isinf(labels).any(), "NONFINITE_RETURN")
    return pd.DataFrame(
        {"label": labels, "label_endpoint": endpoint.to_numpy()},
        index=pd.DatetimeIndex(pd.to_datetime(calendar), name="datetime"),
    )


def apply_bundle(
    bundle: dict[str, Any], spec: dict[str, Any], dataset_root: Path
) -> dict[str, Any]:
    """Default is object-identical. New recipes only change the label projection."""
    selected_label = label_id(spec)
    if selected_label == DEFAULT:
        return bundle
    open_target = selected_label in execution_alignment.LABEL_HORIZONS

    import hashlib

    import numpy as np
    import pandas as pd

    from qtrade.research.combinatorial_data import qlib_code
    from qtrade.research.qlib_core.contract import plain_path, read_json

    source = plain_path(dataset_root)
    contract_path, manifest_path = source / "contract.json", source / "manifest.json"
    require(file_hash(contract_path) == spec["dataset_contract_sha256"], "SOURCE_CONTRACT_PIN")
    contract, manifest = read_json(contract_path), read_json(manifest_path)
    require(
        contract["dataset_id"] == spec["dataset_id"] == manifest["dataset_id"]
        and manifest["contract_sha256"] == spec["dataset_contract_sha256"],
        "SOURCE_BINDING",
    )
    preparation = read_json(Path(bundle["preparation_root"]) / "preparation.json")
    manifest_pin = preparation["dataset"]["manifest_sha256"]
    require(file_hash(manifest_path) == manifest_pin, "SOURCE_MANIFEST_PIN")
    calendar = bundle["calendar"]
    require(calendar == contract["sessions"], "SOURCE_CALENDAR_BINDING")
    selected = set(bundle["instruments"])
    codes = [code for code in contract["instruments"] if qlib_code(code) in selected]
    require(
        len(codes) == len(selected) and len(selected) == len(bundle["instruments"]),
        "SOURCE_MEMBERSHIP",
    )
    original = pd.read_parquet(Path(bundle["input_root"]) / "eligibility-labels.parquet")
    require(original.index.equals(bundle["factors"].index), "PREPARATION_GRID")
    decisions = original.index.get_level_values("datetime").unique()
    daily_pins, parts = {}, []
    for code in codes:
        relative = "daily/" + code + ".parquet"
        require(relative in manifest["files"], "DAILY_NOT_PINNED")
        pin = manifest["files"][relative]
        path = plain_path(source / relative)
        require(
            path.is_file()
            and path.stat().st_nlink == 1
            and path.stat().st_size == pin["bytes"]
            and file_hash(path) == pin["sha256"],
            "DAILY_PHYSICAL_CHANGED",
        )
        price = "hfq_open" if open_target else "hfq_close"
        rows = pd.read_parquet(path, columns=["date", price, "candidate", "adjustment_valid"])
        projected = (execution_alignment.project_symbol(
            rows, calendar, execution_alignment.LABEL_HORIZONS[selected_label]
        ) if open_target else project_symbol(rows, calendar, 5)).loc[decisions].copy()
        projected["instrument"] = qlib_code(code)
        parts.append(projected.reset_index().set_index(["datetime", "instrument"]))
        require(file_hash(path) == pin["sha256"], "DAILY_CHANGED_DURING_READ")
        daily_pins[relative] = pin
    labels = pd.concat(parts).sort_index()
    require(labels.index.equals(original.index), "LABEL_GRID")
    fields = original.copy()
    fields["label"], fields["label_endpoint"] = labels["label"], labels["label_endpoint"]
    if open_target:
        fields["label_entry"] = labels["label_entry"]
    learning = (
        fields["score_eligible"] & np.isfinite(fields["label"]) & fields["label_endpoint"].notna()
    )
    fields["learning_eligible"] = learning
    fields["train_eligible"] = learning
    if "reference_train_eligible" in fields:
        start, end = preparation["segments"]["train"]
        dates = fields.index.get_level_values("datetime")
        fields["reference_train_eligible"] = (
            learning
            & (dates >= pd.Timestamp(start))
            & (dates <= pd.Timestamp(end))
            & (fields["label_endpoint"] <= pd.Timestamp(end))
        )
    require(fields["score_eligible"].equals(original["score_eligible"]), "SCORE_MASK_CHANGED")
    raw = fields.to_parquet()
    projection_pin = hashlib.sha256(raw).hexdigest()
    binding = {
        "schema_version": "qtrade.qlib-core-label-binding.v1",
        "recipe": descriptor(selected_label),
        "source_contract_sha256": spec["dataset_contract_sha256"],
        "source_manifest_sha256": manifest_pin,
        "original_eligibility_labels_sha256": bundle["eligibility_labels_sha256"],
        "source_daily_files_digest": digest(daily_pins),
        "source_daily_files_count": len(codes),
        "projection_sha256": projection_pin,
        "projection_rows": len(fields),
        "finite_label_rows": int(np.isfinite(fields["label"]).sum()),
        "score_eligible_rows": int(fields["score_eligible"].sum()),
        "price_fill_performed": False,
        "future_label_validity_used_for_score_mask": False,
    }
    require(
        file_hash(contract_path) == spec["dataset_contract_sha256"]
        and file_hash(manifest_path) == manifest_pin,
        "SOURCE_CHANGED_DURING_READ",
    )
    return {
        **bundle,
        "labels": fields["label"],
        "label_endpoints": fields["label_endpoint"],
        "train_eligible": fields["train_eligible"],
        "learning_eligible": fields["learning_eligible"],
        "eligibility_labels_sha256": projection_pin,
        "label_fields_bytes": raw,
        "label_binding": binding,
    }
