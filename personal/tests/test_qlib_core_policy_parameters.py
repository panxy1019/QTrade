"""Admission/native-boundary components; no market or strategy-performance proof."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from qtrade.research.qlib_core import policy_parameters as parameters

REPOSITORY = Path(__file__).resolve().parents[1]


def test_actual_frozen_factory_defaults_are_20_2_2_point8_and_flags_are_directional():
    # Static source inspection does not import Qlib or execute a backtest.
    source = REPOSITORY / "src/qtrade/research/qlib_benchmark_strategies.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), feature_version=(3, 11))
    call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "NativeTopk"
    )
    actual = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords if kw.arg != "signal"}
    assert {key: actual[key] for key in parameters.DEFAULTS} == dict(parameters.DEFAULTS)
    assert actual["only_tradable"] is actual["forbid_all_trade_at_limit"] is False


def test_catalog_and_validation_import_no_qlib_or_model_runtime():
    code = """
import sys
from qtrade.research.qlib_core import policy_parameters as p
assert p.catalog()['parameters']['n_drop']['default']==2
assert p.normalize_parameters('topk_dropout',{'topk':30})=={'topk':30}
assert 'qlib' not in sys.modules
assert 'qtrade.research.qlib_core.models' not in sys.modules
"""
    child = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert child.returncode == 0, child.stderr


@pytest.mark.parametrize("policy", ["topk_dropout", "equal_daily", "turnover_target_10pct"])
def test_no_parameters_never_create_an_identity_or_default_fields(policy):
    assert parameters.normalize_parameters(policy) == {}
    assert parameters.normalize_parameters(policy, {}) == {}
    assert parameters.identity(policy) is parameters.identity(policy, {}) is None


def test_explicit_default_is_a_new_identity_and_equivalent_explicit_effective_values_match():
    first = parameters.identity("topk_dropout", {"topk": 20})
    full = parameters.identity("topk_dropout", dict(parameters.DEFAULTS))
    assert first == full
    assert first["parameters"] == dict(parameters.DEFAULTS)
    assert (
        first["parameter_version"]
        != parameters.identity("topk_dropout", {"topk": 30})["parameter_version"]
    )
    assert parameters.identity("topk_dropout", json.loads(json.dumps({"topk": 20}))) == first


@pytest.mark.parametrize(
    "key,value",
    [
        ("topk", True),
        ("topk", "20"),
        ("topk", 20.0),
        ("topk", 0),
        ("topk", 101),
        ("n_drop", False),
        ("n_drop", 0),
        ("n_drop", -1),
        ("n_drop", 21),
        ("hold_thresh", True),
        ("hold_thresh", 0),
        ("hold_thresh", 61),
        ("hold_thresh", 2.0),
        ("risk_degree", True),
        ("risk_degree", "0.8"),
        ("risk_degree", None),
        ("risk_degree", math.nan),
        ("risk_degree", math.inf),
        ("risk_degree", -math.inf),
        ("risk_degree", 0),
        ("risk_degree", -0.1),
        ("risk_degree", 0.8000001),
    ],
)
def test_unsafe_or_ambiguous_types_and_bounds_fail_closed(key, value):
    with pytest.raises(ValueError):
        parameters.normalize_parameters("topk_dropout", {key: value})


def test_zero_drop_is_not_mislabelled_no_turnover():
    # Actual Qlib0.9.7 only_tradable=False helper uses list(li)[-n:].
    assert list(["A", "B"])[-0:] == ["A", "B"]
    with pytest.raises(ValueError, match="N_DROP"):
        parameters.normalize_parameters("topk_dropout", {"n_drop": 0})


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        "topk=20",
        {"module_path": "external"},
        {"__class__": "external.Strategy"},
        {"factory": "eval"},
        {"only_tradable": True},
        {"deal_price": "close"},
        {"forbid_all_trade_at_limit": True},
        {"LIVE_TRADING_ENABLED": True},
    ],
)
def test_no_arbitrary_pipeline_modules_flags_or_explicit_null(value):
    with pytest.raises(ValueError):
        parameters.normalize_parameters("topk_dropout", value)


def test_partial_selection_must_still_satisfy_default_completed_relationship():
    with pytest.raises(ValueError, match="N_DROP_EXCEEDS_TOPK"):
        parameters.normalize_parameters("topk_dropout", {"topk": 1})
    assert parameters.normalize_parameters("topk_dropout", {"topk": 1, "n_drop": 1}) == {
        "topk": 1,
        "n_drop": 1,
    }
    source = {"risk_degree": 0.4, "hold_thresh": 60, "n_drop": 100, "topk": 100}
    before = deepcopy(source)
    assert parameters.normalize_parameters("topk_dropout", source) == before
    assert source == before
    assert parameters.normalize_parameters("topk_dropout", {"risk_degree": 1e-6}) == {
        "risk_degree": 1e-6
    }


@pytest.mark.parametrize(
    "policy", ["equal_daily", "topk_buffer_20_30", "turnover_target_10pct", "external.Strategy"]
)
def test_parameters_do_not_widen_other_policy_or_quarantine_admission(policy):
    with pytest.raises(ValueError, match="UNSUPPORTED_POLICY"):
        parameters.normalize_parameters(policy, {"topk": 20})


@pytest.mark.parametrize(
    "mapping,selected,code",
    [
        ({"external.Strategy": {}}, ["external.Strategy"], "UNSUPPORTED_POLICY"),
        ({"equal_daily": {}}, ["equal_daily"], "UNSUPPORTED_POLICY"),
        ({"turnover_target_10pct": {}}, ["turnover_target_10pct"], "UNSUPPORTED_POLICY"),
        ({"topk_dropout": {"topk": 20}}, ["equal_daily"], "UNSELECTED_POLICY"),
        ({"topk_dropout": {}}, ["equal_daily"], "UNSELECTED_POLICY"),
        ({"topk_dropout": None}, ["topk_dropout"], "OBJECT"),
        (None, ["topk_dropout"], "POLICY_MAP"),
        ([], ["topk_dropout"], "POLICY_MAP"),
    ],
)
def test_spec_mapping_rejects_unknown_unselected_and_malformed_policy_entries(
    mapping, selected, code
):
    with pytest.raises(ValueError, match=code):
        parameters.validate({"policy_ids": selected, "policy_parameters": mapping})


def test_spec_metadata_preserves_omitted_bytes_and_partial_json_roundtrip():
    from qtrade.research.workflow import canonical

    for spec in (
        {"policy_ids": ["topk_dropout", "equal_daily"]},
        {"policy_ids": ["topk_dropout"], "policy_parameters": {}},
        {"policy_ids": ["topk_dropout"], "policy_parameters": {"topk_dropout": {}}},
    ):
        before = canonical(spec)
        assert parameters.validate(spec) is None
        assert parameters.metadata(spec, "topk_dropout") is None
        assert canonical(spec) == before
    explicit = {
        "policy_ids": ["topk_dropout", "equal_daily"],
        "policy_parameters": {"topk_dropout": {"topk": 20}},
        "future_label_field": "untouched",
    }
    before = canonical(explicit)
    assert parameters.metadata(explicit, "topk_dropout") == parameters.metadata(
        json.loads(json.dumps(explicit)), "topk_dropout"
    )
    assert parameters.metadata(explicit, "equal_daily") is None
    assert canonical(explicit) == before
    with pytest.raises(ValueError, match="UNSELECTED_POLICY"):
        parameters.metadata(explicit, "score_daily")


class NativeProbe:
    """Four native public-attribute protocol only; not a Qlib execution fixture."""

    def __init__(self):
        self.__dict__.update(parameters.DEFAULTS)
        self.only_tradable = self.forbid_all_trade_at_limit = False
        self.signal = object()

    def declared_decision_inputs(self, holding_age):
        return {
            "desired_name_count": self.topk,
            "drop_count": self.n_drop,
            "can_sell_by_age": holding_age >= self.hold_thresh,
            "native_buy_cash_fraction": self.risk_degree,
        }


@pytest.fixture
def boundary(monkeypatch):
    modules = {
        "qlib": SimpleNamespace(__version__="0.9.7"),
        "qlib.contrib.strategy.signal_strategy": SimpleNamespace(TopkDropoutStrategy=NativeProbe),
    }
    imports = []

    def load(name):
        imports.append(name)
        return modules[name]

    monkeypatch.setattr(parameters, "import_module", load)
    return SimpleNamespace(modules=modules, imports=imports)


def test_default_apply_leaves_factory_object_completely_uninspected_and_unchanged(boundary):
    class Untouchable:
        def __getattribute__(self, name):
            raise AssertionError("Default factory result was inspected")

        def __setattr__(self, name, value):
            raise AssertionError("Default factory result was changed")

    strategy = Untouchable()
    for spec in (
        {"policy_ids": ["topk_dropout"]},
        {"policy_ids": ["topk_dropout"], "policy_parameters": {}},
        {"policy_ids": ["topk_dropout"], "policy_parameters": {"topk_dropout": {}}},
    ):
        assert parameters.apply(strategy, spec, "topk_dropout") is strategy
    assert boundary.imports == []


def test_explicit_four_values_reach_existing_native_attribute_reads_only(boundary):
    strategy = NativeProbe()
    previous = dict(strategy.__dict__)
    spec = {
        "policy_ids": ["topk_dropout"],
        "policy_parameters": {
            "topk_dropout": {"topk": 10, "n_drop": 3, "hold_thresh": 5, "risk_degree": 0.4}
        },
    }
    assert parameters.apply(strategy, spec, "topk_dropout") is strategy
    assert strategy.declared_decision_inputs(4) == {
        "desired_name_count": 10,
        "drop_count": 3,
        "can_sell_by_age": False,
        "native_buy_cash_fraction": 0.4,
    }
    assert strategy.declared_decision_inputs(5)["can_sell_by_age"] is True
    assert strategy.only_tradable is strategy.forbid_all_trade_at_limit is False
    assert strategy.signal is previous["signal"]
    assert set(strategy.__dict__) == set(previous)


def test_invalid_parameters_fail_before_native_imports_or_strategy_mutation(boundary):
    strategy = NativeProbe()
    before = dict(strategy.__dict__)
    with pytest.raises(ValueError):
        parameters.apply(
            strategy,
            {"policy_ids": ["topk_dropout"], "policy_parameters": {"topk_dropout": {"n_drop": 0}}},
            "topk_dropout",
        )
    assert boundary.imports == [] and strategy.__dict__ == before


@pytest.mark.parametrize(
    "drift,code",
    [
        ("version", "AUDITED_QLIB097"),
        ("class", "NATIVE_TOPK_CLASS"),
        ("default", "ORIGINAL_DEFAULTS_CHANGED"),
        ("flags", "ORIGINAL_DIRECTION_FLAGS_CHANGED"),
    ],
)
def test_native_boundary_drift_fails_before_execution(boundary, drift, code):
    modules = boundary.modules
    strategy = NativeProbe()
    if drift == "version":
        modules["qlib"].__version__ = "future"
    elif drift == "class":
        modules["qlib.contrib.strategy.signal_strategy"].TopkDropoutStrategy = str
    else:
        if drift == "default":
            strategy.n_drop = 5
        else:
            strategy.forbid_all_trade_at_limit = True
    before = dict(strategy.__dict__)
    with pytest.raises(ValueError, match=code):
        parameters.apply(
            strategy,
            {"policy_ids": ["topk_dropout"], "policy_parameters": {"topk_dropout": {"topk": 30}}},
            "topk_dropout",
        )
    assert strategy.__dict__ == before


def test_real_native_factory_attribute_adapter_when_qlib_is_already_available():
    qlib = pytest.importorskip(
        "qlib", reason="Local environment has no Qlib; no installation allowed"
    )
    assert qlib.__version__ == "0.9.7"
    import pandas as pd
    from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy

    from qtrade.research.qlib_core import components

    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2024-01-02", "2024-01-03"]), ["SH600000", "SH600004"]],
        names=["datetime", "instrument"],
    )
    prediction = pd.Series([2.0, 1.0, 1.0, 2.0], index=index)
    quotes = pd.DataFrame({"$close": 10.0}, index=index.reorder_levels(["instrument", "datetime"]))
    strategy = components.policy("topk_dropout").factory(
        "topk_dropout", prediction, quotes, None, []
    )
    parameters.apply(
        strategy,
        {
            "policy_ids": ["topk_dropout"],
            "policy_parameters": {
                "topk_dropout": {"topk": 2, "n_drop": 1, "hold_thresh": 3, "risk_degree": 0.4}
            },
        },
        "topk_dropout",
    )
    assert isinstance(strategy, TopkDropoutStrategy)
    assert (strategy.topk, strategy.n_drop, strategy.hold_thresh, strategy.risk_degree) == (
        2,
        1,
        3,
        0.4,
    )
    assert strategy.get_risk_degree() == 0.4
    assert strategy.only_tradable is strategy.forbid_all_trade_at_limit is False
