"""Standalone real Qlib/CPU fit and native serialization assertions, without pytest.

Use only the existing audited Python 3.11 / Qlib 0.9.7 research environment:
  LIVE_TRADING_ENABLED=false PYTHONHASHSEED=0 python -B -m scripts.smoke_qlib_core \
    --output-root /new/create-only/smoke
The synthetic dataset checks framework integration; it is not M1 market evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace

from qtrade.research_startup import configure_numeric_startup


def main() -> None:
    configure_numeric_startup()
    import numpy as np
    import pandas as pd
    from qlib.model.trainer import TrainerR

    from qtrade.research import combinatorial_execution as adapters
    from qtrade.research import library_models
    from qtrade.research.qlib_core.models import TrainOnlyModel
    from qtrade.research.qlib_core.runner import _initialize
    from qtrade.research.workflow import digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("LIVE_TRADING_ENABLED", "false").lower() != "false":
        raise ValueError("QLIB_CORE_SMOKE_LIVE_DISABLED")
    root = args.output_root.resolve()
    if root.exists():
        raise ValueError("QLIB_CORE_SMOKE_OUTPUT_MUST_BE_NEW")
    root.mkdir(parents=True)
    provider = root / "provider"
    provider.mkdir()
    _initialize(provider, root / "tracking")
    days = pd.bdate_range("2024-01-02", periods=25)
    index = pd.MultiIndex.from_product(
        [days[:-1], [f"SH600{number:03d}" for number in range(32)]],
        names=["datetime", "instrument"],
    )
    random = np.random.default_rng(20261103)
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
        "labels": factors.iloc[:, 0] * 0.01 + factors.iloc[:, 1] * 0.003,
        "label_endpoints": pd.Series(np.repeat(days[1:], 32), index=index),
        "score_eligible": pd.Series(True, index=index),
        "train_eligible": pd.Series(True, index=index),
    }
    views = adapters.prepare_views(bundle, spec)
    inference, training, norm = adapters.native_datasets(views, spec)
    dataset = SimpleNamespace(training=training, prepare=inference.prepare)
    if list(training.segments) != ["train"] or len(views["fit_frame"]) != 7 * 32:
        raise AssertionError("train-only endpoint purge")
    rows = []
    original_fit = library_models._fit

    def forbidden(*args, **kwargs):
        raise AssertionError("fit called during restored inference")

    for algorithm in adapters.MODEL_IDS:
        library_models._fit = original_fit
        model = TrainOnlyModel(algorithm)
        model.fit(dataset)
        before = library_models._predict(model, dataset)
        restored = pickle.loads(pickle.dumps(model))
        if type(restored) is not TrainOnlyModel or "<locals>" in type(restored.native).__qualname__:
            raise AssertionError("model is not an importable top-level class")
        library_models._fit = forbidden
        restored.native.fit = forbidden
        after = library_models._predict(restored, dataset)
        pd.testing.assert_series_equal(before, after)
        if not before.index.equals(views["score_index"]) or not np.isfinite(before).all():
            raise AssertionError("incomplete or nonfinite prediction grid")
        rows.append(
            {
                "model_id": algorithm,
                "train_rows": len(views["fit_frame"]),
                "prediction_rows": len(before),
                "fit_called": model.fit_called,
                "pickle_roundtrip": True,
                "restored_fit_called": False,
                "max_prediction_difference": 0,
                "native_class": type(restored.native).__module__
                + "."
                + type(restored.native).__qualname__,
            }
        )
    library_models._fit = original_fit
    # The standalone LightGBM recipe logs through R, which can start an implicit
    # sandbox Recorder. Close that native experiment before TrainerR owns its run.
    from qlib.workflow import R

    R.end_exp()
    inference.training = training
    task = {
        "model": {
            "class": "TrainOnlyModel",
            "module_path": "qtrade.research.qlib_core.models",
            "kwargs": {"algorithm": "ridge"},
        },
        "dataset": inference,
        "record": [{"class": "SignalRecord", "module_path": "qlib.workflow.record_temp"}],
    }
    recorder = TrainerR(experiment_name="qlib-core-native-smoke")([task])[0]
    restored_model = recorder.load_object("params.pkl")
    restored_dataset = recorder.load_object("dataset")
    if (
        type(restored_dataset) is not type(inference)
        or restored_dataset.segments != spec["segments"]
    ):
        raise AssertionError("native Dataset artifact did not restore its split contract")
    expected = restored_model.predict(inference)
    pd.testing.assert_series_equal(
        expected, recorder.load_object("pred.pkl")["score"], check_names=False
    )
    state = recorder.client.get_run(recorder.id).info.status
    if state != "FINISHED" or restored_model.fit_called is not True:
        raise AssertionError("native TrainerR did not fit and naturally finish")
    norm_root = root / "processor-export"
    norm_root.mkdir()
    library_models._freeze(restored_model.native, "ridge", norm, norm_root)
    processor = __import__("qlib.data.dataset.processor", fromlist=["ZScoreNorm"])
    processor.ZScoreNorm.fit = forbidden
    restored_inference, _, _ = adapters.native_datasets(views, spec, norm_root)
    pd.testing.assert_series_equal(expected, restored_model.predict(restored_inference))
    report = {
        "schema_version": "qtrade.qlib-core-native-smoke.v1",
        "state": "PASSED",
        "scope": "SYNTHETIC_FRAMEWORK_INTEGRATION_NOT_MARKET_ACCEPTANCE",
        "models": rows,
        "trainer": "qlib.model.trainer.TrainerR",
        "recorder_id": recorder.id,
        "recorder_status": state,
        "native_model_and_dataset_deserialized": True,
        "processor_restore_without_fit": True,
        "live_trading_enabled": False,
    }
    adapters._write(root / "smoke.json", {**report, "report_sha256": digest(report)})
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
