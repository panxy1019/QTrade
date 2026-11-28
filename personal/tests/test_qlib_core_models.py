"""Actual Qlib/native-library serialization checks in the audited research env.

Run in the existing Linux environment, without upgrading Qlib:
  LIVE_TRADING_ENABLED=false PYTHONHASHSEED=0 OMP_NUM_THREADS=2 \
  OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest tests/test_qlib_core_models.py
"""

from __future__ import annotations

import importlib.util
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qtrade.research import combinatorial_execution as adapters
from qtrade.research import library_models

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("qlib") is None,
    reason="audited Qlib research runtime is separate from API Python",
)


@pytest.fixture
def dataset(tmp_path):
    import qlib

    qlib.init(
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
        joblib_backend="sequential",
        exp_manager={
            "class": "MLflowExpManager",
            "module_path": "qlib.workflow.expm",
            "kwargs": {"uri": str(tmp_path / "tracking"), "default_exp_name": "native-test"},
        },
    )
    days = pd.bdate_range("2024-01-02", periods=25)
    index = pd.MultiIndex.from_product(
        [days[:-1], ["SH600000", "SH600001"]], names=["datetime", "instrument"]
    )
    random = np.random.default_rng(15)
    factors = pd.DataFrame(
        random.normal(size=(len(index), 3)),
        index=index,
        columns=["momentum20", "reversal5", "volatility20"],
    )
    spec = {
        "factor_ids": list(factors),
        "segments": {
            name: [str(days[start].date()), str(days[start + 7].date())]
            for name, start in (("train", 0), ("valid", 8), ("test", 16))
        },
    }
    bundle = {
        "factors": factors,
        "labels": factors.iloc[:, 0] * 0.01,
        "label_endpoints": pd.Series(np.repeat(days[1:], 2), index=index),
        "score_eligible": pd.Series(True, index=index),
        "train_eligible": pd.Series(True, index=index),
    }
    views = adapters.prepare_views(bundle, spec)
    inference, training, norm = adapters.native_datasets(views, spec)
    return SimpleNamespace(
        training=training,
        prepare=inference.prepare,
        views=views,
        spec=spec,
        norm=norm,
        inference=inference,
    )


@pytest.mark.parametrize("algorithm", adapters.MODEL_IDS)
def test_top_level_native_model_fits_train_only_and_pickle_restores_without_fit(
    dataset,
    algorithm,
    monkeypatch,
):
    from qtrade.research.qlib_core.models import TrainOnlyModel

    model = TrainOnlyModel(algorithm)
    model.fit(dataset)
    before = library_models._predict(model, dataset)
    restored = pickle.loads(pickle.dumps(model))
    assert type(restored) is TrainOnlyModel
    assert "<locals>" not in type(restored.native).__qualname__
    assert model.fit_called is True
    monkeypatch.setattr(library_models, "_fit", lambda *a, **k: pytest.fail("fit during restore"))
    monkeypatch.setattr(
        restored.native, "fit", lambda *a, **k: pytest.fail("native fit on predict")
    )
    pd.testing.assert_series_equal(before, library_models._predict(restored, dataset))
    assert before.index.equals(dataset.views["score_index"])
    assert np.isfinite(before).all()
    assert list(dataset.training.segments) == ["train"]


def test_native_trainer_serializes_importable_model_and_native_dataset(dataset):
    from qlib.model.trainer import TrainerR

    # The full runner supplies PreparedResearchDataset. This narrow integration
    # check gives native TrainerR the same train-only model-facing interface.
    inference = dataset.inference
    inference.training = dataset.training
    task = {
        "model": {
            "class": "TrainOnlyModel",
            "module_path": "qtrade.research.qlib_core.models",
            "kwargs": {"algorithm": "ridge"},
        },
        "dataset": inference,
        "record": [{"class": "SignalRecord", "module_path": "qlib.workflow.record_temp"}],
    }
    recorder = TrainerR(experiment_name="native-test")([task])[0]
    restored = recorder.load_object("params.pkl")
    assert restored.fit_called is True
    expected = restored.predict(inference)
    pd.testing.assert_series_equal(
        expected, recorder.load_object("pred.pkl")["score"], check_names=False
    )
    assert recorder.client.get_run(recorder.id).info.status == "FINISHED"
