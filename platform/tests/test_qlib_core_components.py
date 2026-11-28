"""Component admission/adapter probes, not empirical algorithm or Qlib results."""

from __future__ import annotations

import importlib.util
import pickle
import sys
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qtrade.research import combinatorial_execution as old
from qtrade.research import library_factors, library_models
from qtrade.research.qlib_core import components, runner
from qtrade.research.workflow import digest


@pytest.fixture
def spec():
    return {
        "dataset_id": "component-probe",
        "factor_ids": ["momentum20", "reversal5"],
        "model_id": "ridge",
        "policy_ids": ["topk_dropout"],
        "segments": {
            "train": ["2022-01-01", "2023-12-31"],
            "valid": ["2024-01-01", "2024-12-31"],
            "test": ["2025-01-01", "2025-12-31"],
        },
        "portfolio_segments": ["valid", "test"],
        "costs": {"buy_cost_bps": "8", "sell_cost_bps": 13, "min_cost": 5},
        "model_mode": "FIT_NEW",
        "frozen_model_id": None,
        "dataset_contract_sha256": "a" * 64,
        "acceptance_sha256": "b" * 64,
        "preparation_root": "/immutable/prepared",
        "preparation_sha256": "c" * 64,
    }


@pytest.mark.parametrize("model", tuple(components.MODELS))
@pytest.mark.parametrize("policy", old.policies.STRATEGIES)
@pytest.mark.parametrize("feature_set", ("legacy9", "native9", "alpha158"))
def test_all_existing_component_selections_match_frozen_normalization(
    spec, model, policy, feature_set
):
    spec.update(model_id=model, policy_ids=[policy], feature_set_id=feature_set)
    if feature_set == "alpha158":
        spec["factor_ids"] = ["Alpha158"]
    before = deepcopy(spec)
    extras = {"feature_set_id", "preparation_root", "preparation_sha256", "execution_backend"}
    legacy = {key: value for key, value in spec.items() if key not in extras}
    if feature_set == "alpha158":
        legacy["factor_ids"] = [next(iter(library_factors.ALIASES))]
    expected = old.validate_selection(legacy)
    expected.update({key: value for key, value in spec.items() if key in extras})
    expected.update(feature_set_id=feature_set, execution_backend="qlib_core")
    if feature_set == "alpha158":
        expected["factor_ids"] = ["Alpha158"]
    actual = runner.validate_selection(spec)
    assert actual == expected
    assert runner.validate_selection(actual) == actual
    assert spec == before


@pytest.mark.parametrize("mode", ("FIT_NEW", "REUSE_FROZEN"))
def test_complete_policy_selection_preserves_frozen_defaults_and_identity(spec, mode):
    spec.update(
        model_mode=mode,
        frozen_model_id="d" * 64 if mode == "REUSE_FROZEN" else None,
        policy_ids=list(old.policies.STRATEGIES),
    )
    for key in ("preparation_root", "preparation_sha256"):
        spec.pop(key)
    expected = old.validate_selection(spec)
    assert runner.validate_selection(spec) == {
        **expected,
        "feature_set_id": "legacy9",
        "execution_backend": "qlib_core",
    }


@pytest.mark.parametrize("identity", components.adaptive_policies.IDS)
def test_new_controlled_policies_register_without_widening_frozen_executor(
    spec, identity, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("New policy admission called the frozen validator")

    monkeypatch.setattr(old, "validate_selection", forbidden)
    checked = runner.validate_selection({**spec, "policy_ids": [identity]})
    assert checked["policy_ids"] == [identity]
    assert runner.validate_selection(checked) == checked
    component = components.policy(identity)
    assert component.factory is components.adaptive_policies.build_strategy
    assert component.uses_weight_order_generator is True
    assert component.source_files == ("src/qtrade/research/qlib_core/adaptive_policies.py",)
    assert component.source_files[0] in runner.source_hashes()
    for previous in old.policies.STRATEGIES:
        assert components.policy(previous).factory is components.legacy_strategy


def test_native_admission_does_not_call_historical_catalog_or_validator(spec, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("historical admission used")

    monkeypatch.setattr(old, "catalog", forbidden)
    monkeypatch.setattr(old, "validate_selection", forbidden)
    monkeypatch.setattr(old, "MODEL_IDS", ())
    assert runner.catalog()["model_ids"] == list(components.MODELS)
    assert runner.validate_selection(spec)["model_id"] == "ridge"


@pytest.mark.parametrize(
    "change, code",
    (
        ({"model_id": "external.Model"}, "MODEL_ID"),
        ({"policy_ids": ["external.Policy"]}, "POLICY_IDS"),
        ({"module_path": "uploaded"}, "SPEC_FIELDS"),
        ({"policy_ids": ["topk_dropout", "topk_dropout"]}, "POLICY_IDS"),
        ({"costs": {"buy_cost_bps": True, "sell_cost_bps": 0, "min_cost": 0}}, "COST_VALUE"),
        ({"preparation_sha256": "unbound"}, "PREPARATION_PIN"),
        ({"wiring_only": 1}, "WIRING_FLAG"),
    ),
)
def test_native_schema_remains_closed(spec, change, code):
    with pytest.raises(ValueError, match=code):
        runner.validate_selection({**spec, **change})


@pytest.mark.parametrize("identity", tuple(components.MODELS))
def test_existing_model_identity_and_configuration_are_unchanged(spec, identity, monkeypatch):
    spec.update(model_id=identity)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(name, "2")
    bundle = {
        name: name
        for name in (
            "factor_refs",
            "feature_values_sha256",
            "eligibility_labels_sha256",
            "execution_status_sha256",
        )
    }
    views, runtime, sources = {"fit_index_sha256": "purged"}, {"observed": True}, {"a": "pin"}
    assert components.model_identity(
        bundle, spec, views, runtime, sources, old._numeric_environment()
    ) == old._reuse_identity(bundle, spec, views, runtime, sources)
    assert components.model(identity).adapter.configuration() == library_models.configuration(
        identity
    )


class ProbeBase:
    pass


class ProbeNative:
    """A test control-flow object, not a sixth production algorithm."""

    coefficient = 0.0

    def fit(self, training):
        self.coefficient = float(training["train_marker"])


class ProbeAdapter:
    def configuration(self):
        return {"test_control_flow_only": True, "validation_in_fit": False}

    def runtime(self):
        return {"test_control_flow_only": True}

    def create(self):
        return ProbeNative()

    def fit(self, model, training, history):
        model.fit(training)
        history["test_control_flow_only"] = True

    def predict(self, model, dataset, segment):
        return pd.Series(model.coefficient, index=pd.Index([segment]), name="score")

    def export(self, model, norm, root):
        np.savez(root / "probe.npz", coefficient=np.array(model.coefficient))
        return {"format": "TEST_NUMERIC_PROBE_NO_PICKLE"}

    def load(self, root, feature_count):
        state = library_models._arrays(root / "probe.npz", {"coefficient"})
        assert state["coefficient"].shape == () and feature_count == 2
        model = ProbeNative()
        model.coefficient = float(state["coefficient"])
        return model


@pytest.fixture
def wrapper_without_qlib(monkeypatch):
    """Test the actual wrapper with a fake base only; no native fit claim."""
    base = ModuleType("qlib.model.base")
    base.Model = ProbeBase
    monkeypatch.setitem(sys.modules, "qlib.model.base", base)
    name = "qtrade.research.qlib_core.models"
    path = Path(components.__file__).with_name("models.py")
    module_spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(module_spec)
    monkeypatch.setitem(sys.modules, name, module)
    module_spec.loader.exec_module(module)
    return module


def test_reviewed_model_extension_uses_native_adapter_fit_export_and_no_fit_restore(
    spec, tmp_path, monkeypatch, wrapper_without_qlib
):
    component = components.ModelComponent(
        "test_model_probe", ProbeAdapter(), source_files=("tests/test_qlib_core_components.py",)
    )
    monkeypatch.setattr(components, "MODELS", {**components.MODELS, component.identity: component})
    spec["model_id"] = component.identity

    def forbidden(*args, **kwargs):
        pytest.fail("new model called a historical model dispatcher or fit on restore")

    for name in ("configuration", "_runtime", "_model", "_fit", "_freeze"):
        monkeypatch.setattr(library_models, name, forbidden)
    monkeypatch.setattr(old, "validate_selection", forbidden)
    selected = runner.validate_selection(spec)
    task = runner.compile_task(Path("/data"), Path("/prep"), selected, tmp_path, "a" * 40)
    assert task["model"]["kwargs"]["algorithm"] == component.identity
    assert component.identity in runner.catalog()["model_ids"]
    assert "tests/test_qlib_core_components.py" in components.source_files()
    assert "tests/test_qlib_core_components.py" in runner.source_hashes()
    model_identity = components.model_identity(
        {
            name: name
            for name in (
                "factor_refs",
                "feature_values_sha256",
                "eligibility_labels_sha256",
                "execution_status_sha256",
            )
        },
        selected,
        {"fit_index_sha256": "purged"},
        component.adapter.runtime(),
        {"controlled_probe_source": "pin"},
        {"OMP_NUM_THREADS": "2"},
    )
    assert model_identity["configuration"] == component.adapter.configuration()
    assert model_identity["runtime"] == {"test_control_flow_only": True}
    dataset = SimpleNamespace(training={"train_marker": 7}, feature_spec={"factor_ids": ["a", "b"]})
    wrapper = wrapper_without_qlib.TrainOnlyModel(component.identity)
    wrapper.fit(dataset)
    assert wrapper.fit_called and wrapper.history["test_control_flow_only"]
    expected = wrapper.predict(dataset)
    root = tmp_path / "model"
    root.mkdir()
    structure = component.adapter.export(wrapper.native, None, root)
    identity = {"test_control_flow_only": True}
    body = {
        "schema_version": runner.MODEL_SCHEMA,
        "identity": identity,
        "structure": structure,
        "files": runner.inventory(root),
    }
    frozen = {**body, "model_id": digest(body)}
    old._write(root / "frozen.json", frozen)
    dataset.identity = identity
    dataset.spec = {"frozen_model_id": frozen["model_id"]}
    monkeypatch.setattr(components, "fit_model", forbidden)
    restored = wrapper_without_qlib.TrainOnlyModel(component.identity, str(root))
    restored.fit(dataset)
    assert restored.fit_called is False
    monkeypatch.setattr(ProbeNative, "fit", forbidden)
    pd.testing.assert_series_equal(expected, restored.predict(dataset))
    pd.testing.assert_series_equal(expected, pickle.loads(pickle.dumps(wrapper)).predict(dataset))
    assert runner.verify_frozen(root, identity)["model_id"] == frozen["model_id"]
    (root / "probe.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="FROZEN_PHYSICAL_BYTES"):
        wrapper_without_qlib.TrainOnlyModel(component.identity, str(root)).fit(dataset)


def test_component_source_declarations_cannot_escape_controlled_repository(monkeypatch):
    bad = components.ModelComponent("bad", ProbeAdapter(), source_files=("../outside.py",))
    monkeypatch.setattr(components, "MODELS", {"bad": bad})
    with pytest.raises(ValueError, match="COMPONENT_SOURCE"):
        components.source_files()
