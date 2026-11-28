"""Personal H5 preparation views reusing the frozen label/processor functions.

This in-memory software adapter does not certify a physical preparation or fit
a model. TopK constrains portfolio selection; it never truncates training names.
"""

from __future__ import annotations

import hashlib
from importlib import import_module
from typing import Any

from qtrade.research.combinatorial_execution import prepare_views
from qtrade.research.qlib_core import execution_alignment, processor_registry
from qtrade.research.qlib_core.data import normalize_segments

from .contract import digest, mainboard_code
from .fees import require


def frame_pin(frame: Any) -> str:
    import pandas as pd

    identity = (str(frame.index.names), list(frame.columns) if hasattr(frame, "columns") else frame.name,
                str(frame.dtypes))
    return hashlib.sha256(repr(identity).encode() +
                          pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()


def prepare_personal_views(*, factors: Any, daily: Any, calendar: list[str],
                           segments: dict[str, list[str]], factor_ids: list[str],
                           processor_recipe_id: str) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    segments = normalize_segments(segments)
    processor_registry.recipe_id({"processor_recipe_id": processor_recipe_id})
    require(factors.index.names == ["datetime", "instrument"] and factors.index.is_unique and
            factors.index.is_monotonic_increasing and factors.columns.is_unique and
            factor_ids and len(factor_ids) == len(set(factor_ids)) and set(factor_ids) <= set(factors.columns),
            "PREPARATION_FEATURE_GRID")
    columns = {"date", "instrument", "hfq_open", "candidate", "adjustment_valid", "raw_valid",
               "score_eligible", "is_st", "tradestatus", "initial_listing"}
    require(columns <= set(daily.columns), "PREPARATION_DAILY_COLUMNS")
    require(all(str(daily[name].dtype) == "bool" and daily[name].notna().all() for name in (
        "candidate", "adjustment_valid", "raw_valid", "score_eligible", "initial_listing")),
        "PREPARATION_DAILY_FLAGS")
    all_codes = factors.index.get_level_values("instrument").unique().tolist()
    require(set(all_codes) == set(daily["instrument"]), "PREPARATION_MEMBERSHIP")
    selected = sorted(code for code in all_codes if mainboard_code(code))
    require(bool(selected), "PREPARATION_MAINBOARD_PANEL")
    index = pd.MultiIndex.from_product([pd.to_datetime(calendar), all_codes], names=["datetime", "instrument"]).sort_values()
    require(factors.index.equals(index), "PREPARATION_FULL_FACTOR_GRID")
    parts = []
    daily_by_code = dict(tuple(daily.groupby("instrument", sort=False)))
    for code in all_codes:
        rows = daily_by_code[code]
        require(rows["date"].tolist() == calendar, "PREPARATION_EXPLICIT_DAILY_CALENDAR")
        if code not in selected:
            continue
        part = execution_alignment.project_symbol(rows, calendar, 5)
        part["score_eligible"] = (rows["candidate"].to_numpy() & rows["adjustment_valid"].to_numpy() &
            rows["raw_valid"].to_numpy() & rows["score_eligible"].to_numpy() & ~rows["initial_listing"].to_numpy() &
            (rows["is_st"].to_numpy() == "0") & (rows["tradestatus"].to_numpy() == "1"))
        part["instrument"] = code
        parts.append(part.reset_index().set_index(["datetime", "instrument"]))
    fields = pd.concat(parts).sort_index()
    features = factors.loc[fields.index, factor_ids].astype("float64")
    learning = fields["score_eligible"] & np.isfinite(fields["label"]) & fields["label_endpoint"].notna()
    bundle = {"factors": features, "labels": fields["label"], "label_endpoints": fields["label_endpoint"],
              "score_eligible": fields["score_eligible"], "train_eligible": learning, "learning_eligible": learning}
    spec = {"factor_ids": factor_ids, "segments": segments, "processor_recipe_id": processor_recipe_id}
    views = prepare_views(bundle, spec)
    body = {"schema_version": "qtrade.personal-prepared-views-software.v1", "purpose": "SOFTWARE_VALIDATION_ONLY",
            "training_universe": "ALL_ELIGIBLE_MAINBOARD_PANEL_NEVER_TOPK_SELECTION",
            "mainboard_instruments": selected, "excluded_nonmainboard_instruments": sorted(set(all_codes)-set(selected)),
            "calendar": calendar, "segments": segments, "factor_ids": factor_ids,
            "processor": processor_registry.descriptor(processor_recipe_id),
            "label": execution_alignment.label_descriptor("hfq_next_open_5session_v1"),
            "source_feature_values_sha256": frame_pin(factors), "source_daily_values_sha256": frame_pin(daily),
            "frame_sha256": frame_pin(views["frame"]), "fit_frame_sha256": frame_pin(views["fit_frame"]),
            "raw_label_values_sha256": frame_pin(views["raw_labels"].rename("raw_label")),
            "endpoint_values_sha256": frame_pin(views["label_endpoints"].rename("label_endpoint")),
            "fit_index_sha256": views["fit_index_sha256"], "fit_rows": len(views["fit_frame"]),
            "score_rows": len(views["score_index"]), "physical_preparation_admission": False,
            "personal_economic_admission": False, "trained_or_predicted": False, "live_trading_enabled": False}
    return {"views": views, "spec": spec, "receipt": {**body, "prepared_views_id": digest(body)}}


def validate_views(prepared: dict[str, Any]) -> None:
    """Bind both model frames and full evaluation labels/endpoints before use."""
    receipt, views = prepared["receipt"], prepared["views"]
    require(receipt["prepared_views_id"] == digest({k:v for k,v in receipt.items() if k != "prepared_views_id"}) and
            receipt["purpose"] == "SOFTWARE_VALIDATION_ONLY" and
            frame_pin(views["frame"]) == receipt["frame_sha256"] and
            frame_pin(views["fit_frame"]) == receipt["fit_frame_sha256"] and
            frame_pin(views["raw_labels"].rename("raw_label")) == receipt["raw_label_values_sha256"] and
            frame_pin(views["label_endpoints"].rename("label_endpoint")) == receipt["endpoint_values_sha256"] and
            views["raw_labels"].index.equals(views["frame"].index) and
            views["label_endpoints"].index.equals(views["frame"].index) and
            views["score_index"].equals(views["frame"].index) and
            views["fit_index_sha256"] == receipt["fit_index_sha256"] and
            prepared["spec"] == {"factor_ids": receipt["factor_ids"], "segments": receipt["segments"],
                                 "processor_recipe_id": receipt["processor"]["id"]},
            "PREPARATION_VIEW_MUTATION")
    processor_registry._validate_views(views, prepared["spec"])


def native_datasets(prepared: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Fit only train processors; no model/trainer/recorder or order is created."""
    validate_views(prepared)
    require(import_module("qlib").__version__ == "0.9.7", "PREPARATION_QLIB097")
    return processor_registry.native_datasets(prepared["views"], prepared["spec"])
