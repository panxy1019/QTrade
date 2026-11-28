"""Two controlled native processor recipes and safe state admission.

Source/gap audit: the historical narrow helper uses native ZScoreNorm,
Fillna(feature,0), DropnaLabel and DatasetH with a pre-purged fit_frame. Preserve
that path unchanged. RobustZScoreNorm already exists in pinned Qlib 0.9.7; its
gap is explicit selection, identity, safe export and restore, not mathematics.
No user classes, processor pipelines, label normalization or price fill enter.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

from qtrade.research import library_models
from qtrade.research.data_versions import file_hash
from qtrade.research.workflow import digest

from .contract import read_json, write_once

SCHEMA = "qtrade.qlib-core-processor-recipe.v1"
DEFAULT = "zscore_train_v1"
ROBUST = "robust_zscore_train_clip3_v1"
RANK = "zscore_train_cs_rank_label_v1"
RECIPE_IDS = (DEFAULT, ROBUST, RANK)
SOURCE_FILES = ("src/qtrade/research/qlib_core/processor_registry.py",)
STATE_RECEIPT = "processor-recipe.json"


def require(value: bool, code: str) -> None:
    if not value:
        raise ValueError("QLIB_CORE_PROCESSOR_" + code)


def recipe_id(spec: dict[str, Any]) -> str:
    value = spec.get("processor_recipe_id", DEFAULT)
    require(type(value) is str and value in RECIPE_IDS, "UNKNOWN_RECIPE")
    return value


def descriptor(value: str = DEFAULT) -> dict[str, Any]:
    require(type(value) is str and value in RECIPE_IDS, "UNKNOWN_RECIPE")
    if value == RANK:
        body = {k: v for k, v in descriptor(DEFAULT).items() if k != "recipe_version"}
        body.update(id=RANK,
                    learn_processors=[{"class": "DropnaLabel"},
                                      {"class": "CSRankNorm", "fields_group": "label"}],
                    label_normalization="NATIVE_CSRANK_PCT_MINUS0_5_TIMES3_46_PURGED_TRAIN_ONLY")
        return {**body, "recipe_version": digest(body)}
    body = {
        "schema_version": SCHEMA,
        "id": value,
        "qlib_version": "0.9.7",
        "normalizer": "ZScoreNorm" if value == DEFAULT else "RobustZScoreNorm",
        "normalizer_kwargs": {
            "fields_group": "feature",
            **({"clip_outlier": True} if value == ROBUST else {}),
        },
        "infer_after_norm": [{"class": "Fillna", "fields_group": "feature", "fill_value": 0}],
        "learn_processors": [{"class": "DropnaLabel"}],
        "fit_scope": "ONLY_PREPURGED_ELIGIBLE_TRAIN_ROWS_WITH_MATURE_ENDPOINTS",
        "validation_in_fit": False,
        "test_in_fit": False,
        "price_fill_performed": False,
        "label_normalization": None,
        "epsilon": 1e-12 if value == ROBUST else None,
        "mad_scale_multiplier": 1.4826 if value == ROBUST else None,
        "clip_bounds": [-3, 3] if value == ROBUST else None,
        "numeric_policy": (
            "NATIVE_NANMEAN_NANSTD_DDOF0_CONSTANT_COLUMNS_PASSTHROUGH"
            if value == DEFAULT
            else "NATIVE_MEDIAN_DIV_MAD_PLUS_QLIB_EPS_TIMES_1_4826_CLIP_MINUS3_PLUS3"
        ),
        "safe_state_slots": {
            "mean": "mean_train",
            "scale": "std_train",
            "ignore": "native_constant_mask"
            if value == DEFAULT
            else "ALL_FALSE_EXPORT_COMPATIBILITY_SLOT_NOT_ROBUST_MATH",
        },
    }
    return {**body, "recipe_version": digest(body)}


def catalog() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA,
        "default_recipe_id": DEFAULT,
        "recipes": [descriptor(value) for value in RECIPE_IDS],
    }


def identity(spec: dict[str, Any]) -> dict[str, Any]:
    """Use only for new identity fields; never rewrite an older frozen identity."""
    return descriptor(recipe_id(spec))


def _validate_views(views: dict[str, Any], spec: dict[str, Any]) -> list[str]:
    import numpy as np
    import pandas as pd

    frame, fit = views["frame"], views["fit_frame"]
    names = list(frame["feature"].columns)
    require(names == spec["factor_ids"] and len(names) == len(set(names)), "FEATURE_ORDER")
    require(
        not fit.empty
        and fit.index.is_unique
        and frame.index.is_unique
        and frame.index.names == fit.index.names == ["datetime", "instrument"]
        and fit.columns.equals(frame.columns)
        and fit.index.isin(frame.index).all(),
        "FIT_GRID",
    )
    require(fit.equals(frame.loc[fit.index]), "FIT_VALUES_CHANGED")
    days = fit.index.get_level_values("datetime")
    start, end = spec["segments"]["train"]
    require(((days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))).all(), "TRAIN_ONLY_FIT")
    require(library_models._index_hash(fit.index) == views["fit_index_sha256"], "FIT_INDEX")
    # prepare_views already purges endpoints and uses NaN labels for all non-fit
    # rows. Verify that boundary here rather than refiltering/fitting on inference.
    learning = frame["label"].notna().all(axis=1)
    require(frame.index[learning].equals(fit.index), "PURGED_LEARNING_GRID")
    require(
        np.isfinite(fit["label"].to_numpy()).all()
        and not np.isinf(frame["feature"].to_numpy()).any(),
        "FINITE_INPUTS",
    )
    endpoints = views["label_endpoints"].reindex(fit.index)
    require(
        endpoints.notna().all()
        and (pd.to_datetime(endpoints).to_numpy() > days.to_numpy()).all()
        and (pd.to_datetime(endpoints).to_numpy() <= pd.Timestamp(end).to_datetime64()).all(),
        "PURGED_LABEL_ENDPOINTS",
    )
    return names


def state_receipt(root: Path, spec: dict[str, Any], fit_index: str) -> dict[str, Any]:
    """Read JSON/hash only; robust state can never be inferred from legacy arrays."""
    value = read_json(root / STATE_RECEIPT)
    require(
        set(value)
        == {
            "schema_version",
            "recipe",
            "feature_order",
            "fit_index_sha256",
            "state_sha256",
            "validation_in_fit",
            "label_or_price_fill",
            "receipt_id",
        }
        and value.get("schema_version") == SCHEMA
        and value.get("validation_in_fit") is False
        and value.get("label_or_price_fill") is False
        and value.get("receipt_id") == digest({k: v for k, v in value.items() if k != "receipt_id"})
        and value.get("recipe") == identity(spec)
        and value.get("feature_order") == spec["factor_ids"]
        and value.get("fit_index_sha256") == fit_index
        and value.get("state_sha256") == file_hash(root / "processor-state.npz"),
        "STATE_RECIPE_BINDING",
    )
    return value


def write_state_receipt(
    norm: Any, root: Path, spec: dict[str, Any], fit_index: str
) -> dict[str, Any]:
    """After the existing safe model exporter writes arrays, bind their recipe."""
    import numpy as np

    description = identity(spec)
    require(type(norm).__name__ == description["normalizer"], "NORMALIZER_CLASS")
    arrays = library_models._arrays(root / "processor-state.npz", {"mean", "scale", "ignore"})
    for key, attribute in (("mean", "mean_train"), ("scale", "std_train"), ("ignore", "ignore")):
        require(
            np.array_equal(arrays[key], getattr(norm, attribute), equal_nan=True),
            "EXPORTED_STATE_CHANGED",
        )
    body = {
        "schema_version": SCHEMA,
        "recipe": description,
        "feature_order": list(spec["factor_ids"]),
        "fit_index_sha256": fit_index,
        "state_sha256": file_hash(root / "processor-state.npz"),
        "validation_in_fit": False,
        "label_or_price_fill": False,
    }
    value = {**body, "receipt_id": digest(body)}
    write_once(root / STATE_RECEIPT, value)
    return value


def _rank_native_datasets(views: dict[str, Any], spec: dict[str, Any],
                          restored: Path | None) -> tuple[Any, Any, Any]:
    """Reuse native ZScore state; rank only mature train labels in the learn view."""
    import numpy as np

    from qtrade.research.combinatorial_execution import native_datasets as original

    _validate_views(views, spec)
    require(import_module("qlib").__version__ == "0.9.7", "AUDITED_QLIB097_REQUIRED")
    if restored is not None:
        state_receipt(restored, spec, views["fit_index_sha256"])
    _, _, norm = original(views, spec, restored)
    processors = import_module("qlib.data.dataset.processor")
    Handler = import_module("qlib.data.dataset.handler").DataHandlerLP
    Loader = import_module("qlib.data.dataset.loader").StaticDataLoader
    Dataset = import_module("qlib.data.dataset").DatasetH
    handler = Handler(
        data_loader=Loader(views["frame"]), init_data=False,
        infer_processors=[norm, processors.Fillna(fields_group="feature", fill_value=0)],
        learn_processors=[processors.DropnaLabel(), processors.CSRankNorm(fields_group="label")],
    )
    with import_module("joblib").parallel_backend("sequential", n_jobs=1):
        handler.setup_data(init_type=Handler.IT_LS)
    inference = Dataset(handler=handler, segments=spec["segments"])
    training = Dataset(handler=handler, segments={"train": spec["segments"]["train"]})
    fit = training.prepare("train", col_set=["feature", "label"], data_key="learn")
    require(fit.index.equals(views["fit_frame"].index) and np.isfinite(fit.to_numpy()).all(),
            "NATIVE_RANK_TRAIN_GRID")
    raw = views["fit_frame"]["label"]
    expected = (raw.groupby("datetime", group_keys=False).rank(pct=True)-0.5)*3.46
    require(np.array_equal(fit["label"].to_numpy(), expected.to_numpy()), "NATIVE_RANK_VALUES")
    return inference, training, norm


def native_datasets(
    views: dict[str, Any], spec: dict[str, Any], restored: Path | None = None
) -> tuple[Any, Any, Any]:
    """Native processor execution; no alternative NumPy normalizer is implemented."""
    import numpy as np

    selected = recipe_id(spec)
    if selected == RANK:
        return _rank_native_datasets(views, spec, restored)
    if selected == DEFAULT:
        if restored is not None and (restored / STATE_RECEIPT).exists():
            state_receipt(restored, spec, views["fit_index_sha256"])
        # Identity is already checked by the Dataset/Model frozen admission.
        from qtrade.research.combinatorial_execution import native_datasets as original

        return original(views, spec, restored)
    require(import_module("qlib").__version__ == "0.9.7", "AUDITED_QLIB097_REQUIRED")
    names = _validate_views(views, spec)
    processors = import_module("qlib.data.dataset.processor")
    require(processors.EPS == 1e-12, "AUDITED_ROBUST_EPS")
    start, end = spec["segments"]["train"]
    norm = processors.RobustZScoreNorm(
        fit_start_time=start, fit_end_time=end, fields_group="feature", clip_outlier=True
    )
    if restored is None:
        norm.fit(views["fit_frame"])
        # The existing model exporters have a closed mean/scale/ignore array
        # interface. Robust has no constant-column bypass. This false mask only
        # fills that export slot; native RobustZScoreNorm never reads it.
        norm.ignore = np.zeros(len(names), dtype=bool)
    else:
        state_receipt(restored, spec, views["fit_index_sha256"])
        state = library_models._arrays(
            restored / "processor-state.npz", {"mean", "scale", "ignore"}
        )
        require(all(value.shape == (len(names),) for value in state.values()), "STATE_DIMENSIONS")
        require(state["ignore"].dtype == bool and not state["ignore"].any(), "ROBUST_IGNORE_SLOT")
        norm.mean_train, norm.std_train, norm.ignore = (
            state["mean"],
            state["scale"],
            state["ignore"],
        )
        norm.cols = views["frame"]["feature"].columns.map(lambda name: ("feature", name))
    require(
        np.isfinite(norm.mean_train).all()
        and np.isfinite(norm.std_train).all()
        and (norm.std_train > 0).all(),
        "ALL_MISSING_OR_INVALID_TRAIN_FACTOR",
    )
    Handler = import_module("qlib.data.dataset.handler").DataHandlerLP
    Loader = import_module("qlib.data.dataset.loader").StaticDataLoader
    Dataset = import_module("qlib.data.dataset").DatasetH
    handler = Handler(
        data_loader=Loader(views["frame"]),
        init_data=False,
        infer_processors=[norm, processors.Fillna(fields_group="feature", fill_value=0)],
        learn_processors=[processors.DropnaLabel()],
    )
    with import_module("joblib").parallel_backend("sequential", n_jobs=1):
        handler.setup_data(init_type=Handler.IT_LS)
    inference = Dataset(handler=handler, segments=spec["segments"])
    training = Dataset(handler=handler, segments={"train": spec["segments"]["train"]})
    fit = training.prepare("train", col_set=["feature", "label"], data_key="learn")
    require(
        fit.index.equals(views["fit_frame"].index) and np.isfinite(fit.to_numpy()).all(),
        "NATIVE_TRAIN_GRID",
    )
    return inference, training, norm
