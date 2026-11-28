"""Code-reviewed native components; request JSON cannot register Python objects.

The existing numerical recipes and policy builders remain frozen adapters. A new
component is registered here with its own adapter and controlled source files;
it does not extend a historical executor's enum or execute user module paths.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from qtrade.research import library_models

from . import adaptive_policies, cash_reserved_turnover, execution_alignment


class ModelAdapter(Protocol):
    def configuration(self) -> dict[str, Any]: ...
    def runtime(self) -> dict[str, Any]: ...
    def create(self) -> Any: ...
    def fit(self, model: Any, training: Any, history: dict[str, Any]) -> None: ...
    def predict(self, model: Any, dataset: Any, segment: Any) -> Any: ...
    def export(self, model: Any, norm: Any, root: Path) -> dict[str, Any]: ...
    def load(self, root: Path, feature_count: int) -> Any: ...


@dataclass(frozen=True)
class LegacyModelAdapter:
    """Keep the five reviewed recipes, formats and train-only semantics unchanged."""

    algorithm: str

    def configuration(self) -> dict[str, Any]:
        return library_models.configuration(self.algorithm)

    def runtime(self) -> dict[str, Any]:
        return library_models._runtime(self.algorithm)

    def create(self) -> Any:
        if self.algorithm not in {"xgboost", "catboost"}:
            return library_models._model(self.algorithm)
        params = dict(self.configuration()["parameters"])
        if self.algorithm == "xgboost":
            params.pop("num_boost_round")
            return importlib.import_module("qlib.contrib.model.xgboost").XGBModel(**params)
        params.pop("loss_function")
        return importlib.import_module("qlib.contrib.model.catboost_model").CatBoostModel(**params)

    def fit(self, model: Any, training: Any, history: dict[str, Any]) -> None:
        library_models._fit(model, training, self.algorithm, history)

    def predict(self, model: Any, dataset: Any, segment: Any) -> Any:
        if self.algorithm not in {"xgboost", "catboost"}:
            return model.predict(dataset, segment=segment)
        import pandas as pd  # type: ignore[import-untyped]

        frame = dataset.prepare(segment, col_set="feature", data_key="infer")
        if self.algorithm == "xgboost":
            matrix = importlib.import_module("xgboost").DMatrix(frame, nthread=2)
            values = model.model.predict(matrix)
        else:
            values = model.model.predict(frame.to_numpy(), thread_count=2, task_type="CPU")
        return pd.Series(values, index=frame.index, dtype="float64")

    def export(self, model: Any, norm: Any, root: Path) -> dict[str, Any]:
        return library_models._freeze(model, self.algorithm, norm, root)

    def load(self, root: Path, feature_count: int) -> Any:
        model = self.create()
        if self.algorithm == "lightgbm":
            model.model = importlib.import_module("lightgbm").Booster(
                model_file=str(root / "model.txt")
            )
        elif self.algorithm == "xgboost":
            model.model = importlib.import_module("xgboost").Booster(params={"nthread": 2})
            model.model.load_model(root / "model.json")
        elif self.algorithm == "catboost":
            model.model = importlib.import_module("catboost").CatBoost()
            model.model.load_model(str(root / "model.cbm"))
        else:
            state = library_models._arrays(root / "model-state.npz", {"coefficients", "intercept"})
            if state["coefficients"].shape != (feature_count,) or state["intercept"].shape != ():
                raise ValueError("QLIB_CORE_MODEL_DIMENSIONS")
            model.coef_, model.intercept_ = state["coefficients"], float(state["intercept"])
        return model


@dataclass(frozen=True)
class ModelComponent:
    identity: str
    adapter: ModelAdapter
    source_files: tuple[str, ...] = ()


StrategyFactory = Callable[[str, Any, Any, Any, list[dict[str, Any]]], Any]


def legacy_strategy(
    identity: str,
    prediction: Any,
    quotes: Any,
    raw_closes: Any,
    decision_audit: list[dict[str, Any]],
) -> Any:
    from qtrade.research import qlib_benchmark_strategies

    return qlib_benchmark_strategies.build_strategy(
        identity, prediction, quotes, raw_closes, decision_audit
    )


@dataclass(frozen=True)
class PolicyComponent:
    identity: str
    factory: StrategyFactory
    inverse_volatility_history: bool = False
    uses_weight_order_generator: bool = True
    source_files: tuple[str, ...] = ()
    requires_planning_marks: bool = False
    requires_buy_cash_reserve: bool = False


MODELS: Mapping[str, ModelComponent] = MappingProxyType(
    {
        name: ModelComponent(name, LegacyModelAdapter(name))
        for name in (
            "ridge",
            "lightgbm",
            "elasticnet",
            "xgboost",
            "catboost",
        )
    }
)
POLICIES: Mapping[str, PolicyComponent] = MappingProxyType(
    {
        name: PolicyComponent(
            name,
            legacy_strategy,
            inverse_volatility_history=name == "inverse_vol_daily",
            uses_weight_order_generator=name != "topk_dropout",
        )
        for name in (
            "topk_dropout",
            "equal_daily",
            "score_daily",
            "inverse_vol_daily",
            "score_capped_daily",
            "equal_5session",
            "equal_20session",
        )
    }
    | {
        name: PolicyComponent(
            name,
            adaptive_policies.build_strategy,
            uses_weight_order_generator=True,
            source_files=("src/qtrade/research/qlib_core/adaptive_policies.py",),
            requires_planning_marks=True,
        )
        for name in adaptive_policies.IDS
    }
    | {name: PolicyComponent(name, execution_alignment.build_strategy,
                              uses_weight_order_generator=False,
                              source_files=(execution_alignment.SOURCE,))
       for name in execution_alignment.POLICY_HORIZONS}
    | {
        cash_reserved_turnover.ID: PolicyComponent(
            cash_reserved_turnover.ID,
            cash_reserved_turnover.build_strategy,
            source_files=(
                "src/qtrade/research/qlib_core/cash_reserved_turnover.py",
                "src/qtrade/research/qlib_core/prior_close_cash_reserve.py",
            ),
            requires_planning_marks=True,
            requires_buy_cash_reserve=True,
        )
    }
)


def model(identity: str) -> ModelComponent:
    if type(identity) is not str or identity not in MODELS:
        raise ValueError("QLIB_CORE_MODEL_ID")
    component = MODELS[identity]
    if component.identity != identity:
        raise ValueError("QLIB_CORE_MODEL_REGISTRATION")
    return component


def policy(identity: str) -> PolicyComponent:
    if type(identity) is not str or identity not in POLICIES:
        raise ValueError("QLIB_CORE_POLICY_IDS")
    component = POLICIES[identity]
    if component.identity != identity:
        raise ValueError("QLIB_CORE_POLICY_REGISTRATION")
    return component


def source_files() -> tuple[str, ...]:
    entries: tuple[ModelComponent | PolicyComponent, ...] = (*MODELS.values(), *POLICIES.values())
    paths = tuple(dict.fromkeys(path for component in entries for path in component.source_files))
    for raw in paths:
        path = Path(raw)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".py":
            raise ValueError("QLIB_CORE_COMPONENT_SOURCE")
    return paths


def fit_model(identity: str, native: Any, training: Any, history: dict[str, Any]) -> None:
    """Single reviewed fit dispatch, also disabled by the fresh-process probe."""
    model(identity).adapter.fit(native, training, history)


def model_identity(
    bundle: dict[str, Any],
    spec: dict[str, Any],
    views: dict[str, Any],
    runtime: dict[str, Any],
    sources: dict[str, str],
    numeric_environment: dict[str, str],
) -> dict[str, Any]:
    """Preserve the identity contract while resolving configuration natively."""
    identity = {
        "dataset_id": spec["dataset_id"],
        "dataset_contract_sha256": spec["dataset_contract_sha256"],
        "factor_ids": spec["factor_ids"],
        "factor_refs": bundle["factor_refs"],
        "model_id": spec["model_id"],
        "configuration": model(spec["model_id"]).adapter.configuration(),
        "segments": spec["segments"],
        "fit_index_sha256": views["fit_index_sha256"],
        "feature_values_sha256": bundle["feature_values_sha256"],
        "eligibility_labels_sha256": bundle["eligibility_labels_sha256"],
        "execution_status_sha256": bundle["execution_status_sha256"],
        "processor": "NATIVE_ZSCORE_PURGED_TRAIN_ONLY_ZERO_FILL_FEATURE_NAN_NOT_PRICE",
        "runtime": runtime,
        "numeric_startup_environment": numeric_environment,
        "source_sha256": sources,
    }
    from . import processor_registry

    if processor_registry.recipe_id(spec) != processor_registry.DEFAULT:
        identity["processor"] = processor_registry.identity(spec)
    if "feature_binding" in bundle:
        identity["feature_recipe"] = bundle["feature_definition"]["feature_recipe"]
        identity["feature_recipe_version"] = bundle["feature_definition"]["feature_version"]
        identity["feature_values_digest_kind"] = bundle["feature_binding"]["digest_kind"]
    if "label_binding" in bundle:
        if bundle["label_binding"]["recipe"]["id"] in execution_alignment.LABEL_HORIZONS:
            identity["configuration"] = {**identity["configuration"],
                "label": bundle["label_binding"]["recipe"]["label_basis"]}
            if processor_registry.recipe_id(spec) == processor_registry.RANK:
                identity["configuration"]["label"] = "NATIVE_CSRANK_OF_" + identity["configuration"]["label"]
        identity.update(label_id=bundle["label_binding"]["recipe"]["id"],
                        label_recipe=bundle["label_binding"]["recipe"],
                        label_binding=bundle["label_binding"])
    return identity


def recipe_result_metadata(bundle: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Expose only explicitly new recipe identities; leave original results alone."""
    from . import processor_registry

    metadata = {}
    if "feature_binding" in bundle:
        metadata.update(
            feature_recipe=bundle["feature_definition"]["feature_recipe"],
            feature_recipe_version=bundle["feature_definition"]["feature_version"],
            feature_binding=bundle["feature_binding"],
        )
    if processor_registry.recipe_id(spec) != processor_registry.DEFAULT:
        metadata.update(
            processor_recipe_id=processor_registry.recipe_id(spec),
            processor_recipe=processor_registry.identity(spec),
        )
    if "label_binding" in bundle:
        metadata.update(label_id=bundle["label_binding"]["recipe"]["id"],
                        label_recipe=bundle["label_binding"]["recipe"],
                        label_binding=bundle["label_binding"])
    from . import policy_parameters

    if spec.get("policy_parameters"):
        metadata["policy_parameters"] = spec["policy_parameters"]
        metadata["policy_parameter_bindings"] = {
            policy: binding for policy in spec["policy_ids"]
            if (binding := policy_parameters.metadata(spec, policy)) is not None
        }
    alignment = execution_alignment.metadata(spec)
    if alignment is not None:
        metadata["execution_alignment"] = alignment
    return metadata
