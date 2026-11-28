"""Real no-fit native forward-adapter restoration over five historical archive rows.

This standalone check needs the existing Python3.11/Qlib0.9.7 runtime, not pytest.
It creates only a new diagnostic sidecar. It never creates a candidate, target,
account, READY admission or observed future session.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qtrade.research_startup import configure_numeric_startup


def main() -> None:
    configure_numeric_startup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--scope", required=True, help="Five pre-fixed sorted main-board codes")
    parser.add_argument(
        "--candidate",
        type=Path,
        help="Optional existing new candidate; it must bind this exact model",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    from unittest.mock import patch

    import numpy as np
    import pandas as pd
    from qlib.data.dataset.processor import ZScoreNorm

    from qtrade.research import library_models
    from qtrade.research.data_versions import file_hash
    from qtrade.research.qlib_core import data, forward, runner
    from qtrade.research.qlib_core.contract import inventory, write_once
    from qtrade.research.qlib_core.models import TrainOnlyModel
    from qtrade.research.workflow import digest

    forward._disabled()
    data._runtime()
    scope = forward._scope(args.scope.split(","))
    forward.require(len(scope) == 5, "SMOKE_EXACT_FIVE_PREDECLARED_SCOPE")
    run = args.run_root.resolve(strict=True)
    model = forward._native_reference(run)
    candidate = {"model": model}
    candidate_reference = None
    if args.candidate is not None:
        candidate = forward.read_candidate(args.candidate)
        forward.require(
            candidate["model"] == model and candidate["scope"] == scope,
            "SMOKE_EXISTING_CANDIDATE_MODEL_AND_SCOPE",
        )
        candidate_reference = {
            "path": str(args.candidate.resolve()),
            "sha256": file_hash(args.candidate),
            "candidate_id": candidate["candidate_id"],
        }
    original = runner.verify_result(run)
    original_result_pin = file_hash(run / "result.json")
    model_pin = file_hash(run / "model/frozen.json")
    script_pin = file_hash(Path(__file__))
    archived_scores = pd.read_parquet(run / "scores.parquet")["score"]
    last = archived_scores.index.get_level_values("datetime").max()
    selected = archived_scores.loc[
        (archived_scores.index.get_level_values("datetime") == last)
        & archived_scores.index.get_level_values("instrument").isin(scope)
    ].sort_index()
    forward.require(
        len(selected) == 5 and selected.index.get_level_values("instrument").tolist() == scope,
        "SMOKE_FIXED_SCOPE_NOT_SCORE_ELIGIBLE_LAST_DAY",
    )
    order = model["identity"]["factor_ids"]
    frame = pd.read_parquet(
        run / "inputs/factors.parquet",
        columns=order,
        filters=[("datetime", "==", last), ("instrument", "in", scope)],
    ).sort_index()
    forward.require(
        frame.index.equals(selected.index) and frame.columns.tolist() == order,
        "SMOKE_ACTUAL_ARCHIVED_FEATURE_GRID",
    )
    output = forward._new_root(args.output_root, (run,))
    output.mkdir()
    request = {
        "classification": "HISTORICAL_RESTORE_ONLY_NOT_FORWARD",
        "run_id": original["run_id"],
        "run_root": str(run),
        "model_id": model["model_id"],
        "source_result_sha256": original_result_pin,
        "source_frozen_sha256": model_pin,
        "script_sha256": script_pin,
        "session": str(last.date()),
        "scope": scope,
        "ordered_factor_ids": order,
        "ordered_factor_refs": model["identity"]["factor_refs"],
        "existing_candidate_reference": candidate_reference,
        "exact_score_tolerance": 0,
        "new_candidate_created": False,
        "account_created": False,
        "target_created": False,
        "ready_event_created": False,
    }
    write_once(output / "request.json", request)

    def forbidden(*unused_args: object, **unused_kwargs: object) -> None:
        raise ValueError("QLIB_CORE_FORWARD_SMOKE_FIT_FORBIDDEN")

    try:
        with (
            patch.object(TrainOnlyModel, "fit", forbidden),
            patch.object(library_models, "_fit", forbidden),
            patch.object(ZScoreNorm, "fit", forbidden),
        ):
            restored = forward._restore_scores(candidate, frame).rename("score").sort_index()
        forward.require(restored.index.equals(selected.index), "SMOKE_RESTORED_SCORE_INDEX")
        difference = np.abs(restored.to_numpy(dtype=float) - selected.to_numpy(dtype=float))
        maximum = float(difference.max())
        frame.to_parquet(output / "archived-features.parquet")
        selected.rename("score").to_frame().to_parquet(output / "archived-scores.parquet")
        restored.to_frame().to_parquet(output / "restored-scores.parquet")
        write_once(
            output / "parity.json",
            {
                "rows": len(selected),
                "max_difference": maximum,
                "exact_zero_difference": bool(
                    np.array_equal(restored.to_numpy(), selected.to_numpy())
                ),
                "fit_called": False,
                "fit_methods_forbidden": True,
            },
        )
        forward.require(
            maximum == 0 and np.array_equal(restored.to_numpy(), selected.to_numpy()),
            "SMOKE_EXACT_ZERO_SCORE_PARITY",
        )
        forward.require(
            runner.verify_result(run) == original
            and file_hash(run / "result.json") == original_result_pin
            and file_hash(run / "model/frozen.json") == model_pin
            and file_hash(Path(__file__)) == script_pin,
            "SMOKE_ARCHIVE_OR_SOURCE_CHANGED",
        )
        if args.candidate is not None:
            forward.require(
                forward.read_candidate(args.candidate) == candidate, "SMOKE_CANDIDATE_CHANGED"
            )
        body = {
            "schema_version": "qtrade.qlib-core-forward-restore-smoke.v1",
            "state": "PASSED_HISTORICAL_RESTORE_ONLY_NOT_FORWARD",
            **request,
            "score_rows": len(selected),
            "max_difference": maximum,
            "fit_called": False,
            "fit_methods_forbidden": True,
            "forbidden_methods": ["TrainOnlyModel.fit", "library_models._fit", "ZScoreNorm.fit"],
            "archive_unchanged": True,
            "new_labels_read": False,
            "account_started": False,
            "book_observe_called": False,
            "future_session_accepted": False,
            "live_trading_enabled": False,
            "limitations": [
                "ACTUAL_HISTORICAL_MODEL_RESTORE_NOT_PROSPECTIVE_SIGNAL_OR_RETURN",
                "NO_NEW_NATIVE_DAILY_DATA_OR_CONSTRAINT_ADMISSION_PROVEN",
                "M5_REAL_FUTURE_MULTIDAY_ACCOUNT_ACCEPTANCE_REMAINS_PENDING",
            ],
            "files": inventory(output),
        }
        receipt = {**body, "smoke_id": digest(body)}
        write_once(output / "receipt.json", receipt)
        print(
            json.dumps(
                {
                    key: receipt[key]
                    for key in (
                        "state",
                        "smoke_id",
                        "run_id",
                        "model_id",
                        "score_rows",
                        "max_difference",
                    )
                },
                sort_keys=True,
            )
        )
    except Exception as error:
        message = str(error)
        write_once(
            output / "failure.json",
            {
                "state": "FAILED_HISTORICAL_RESTORE_CHECK",
                "error_type": type(error).__name__,
                "code": message
                if message.startswith("QLIB_CORE_")
                else "RESTORE_DEPENDENCY_FAILURE",
                "automatic_retry": False,
                "account_started": False,
                "future_session_accepted": False,
            },
        )
        raise


if __name__ == "__main__":
    main()
