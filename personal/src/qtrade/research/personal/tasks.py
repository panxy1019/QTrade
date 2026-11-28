"""Closed personal H5 native training/execution task; legacy Top20 is not used.

Source/gap audit: reuse components' fixed Ridge recipe, immutable preparation
restore, native MLflowRecorder and the real personal 30k driver. This software
task contract has no market-data promotion, Python class registration, broker,
service startup, or legacy queue identity.
"""

from __future__ import annotations

from copy import deepcopy
from importlib import import_module
from importlib.metadata import version
import inspect
from pathlib import Path
from typing import Any

from qtrade.research import library_factors
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core import components
from qtrade.research.qlib_core.contract import inventory, plain_path, read_json, write_once

from .contract import digest
from .corporate_actions import ActionEvidence
from .data_audit import canonical_day
from .delisting import SettlementEvidence
from .exchange import native_source_fingerprint
from .fees import require
from .identity import disjoint
from .portfolio import run_personal_portfolio
from .prepared_storage import StorageScope, load_preparation
from .study import economic_contract
from .account_scope import flat_account_view

SCHEMA = "qtrade.personal-h5-task-software.v2"
FIELDS = {"schema_version","purpose","namespace","comparison_id","model_id","feature_set_id",
          "processor_recipe_id","preparation_root","preparation_id","execution_root","execution_id",
          "economics","theme_budget_mode","execution_segments","source_sha256","model_runtime"}
EXECUTION_FILES = {"calendar.json","quotes.parquet","eligibility.json"}


def model_runtime() -> dict[str,Any]:
    # Same native model/runtime inventory as the existing adapter, narrowed to
    # Ridge. Pin the loaded MLflow version: this environment supplies the native
    # file Recorder via mlflow-skinny, without the legacy `mlflow` distribution.
    modules = ("qlib.contrib.model.linear","qlib.data.dataset","qlib.data.dataset.handler",
               "qlib.data.dataset.loader","qlib.data.dataset.processor","qlib.utils.paral","qlib.workflow.recorder")
    return {"configuration":components.model("ridge").adapter.configuration(),
            "packages":{**{name:version(name) for name in
                ("pyqlib","numpy","pandas","scikit-learn","pyarrow","joblib")},
                "mlflow":import_module("mlflow").__version__},
            "native_source_sha256":{name:file_hash(Path(inspect.getfile(import_module(name)))) for name in modules}}


def source_pins() -> dict[str,str]:
    from .prepared_storage import source_pins as prepared_pins

    root = Path(__file__).resolve().parents[4]
    names = {p.relative_to(root).as_posix() for p in Path(__file__).parent.glob("*.py")}
    names |= {"src/qtrade/research/qlib_core/components.py","src/qtrade/research/workflow_queue.py"}
    names.add("scripts/run_personal_worker.py")
    names.add("plans/personal/PERSONAL_HOLDING_EXPIRY_SPEC_20261106.json")
    names.add("plans/personal/PERSONAL_REGULATORY_RISK_CONTRACT_SPEC_20261110.json")
    # Include the whole existing preparation/feature/model source closure.
    return {**prepared_pins(),**{name:file_hash(root/name) for name in sorted(names)}}


def execution_input(root: Path, expected_id: str, scope: StorageScope) -> dict[str,Any]:
    import pandas as pd

    root = scope.input_path(root)
    manifest = read_json(root/"execution-manifest.json")
    require(set(manifest) == {"schema_version","purpose","files","corporate_actions","settlements","execution_id"} and
            manifest["schema_version"] == "qtrade.personal-execution-input-software.v1" and
            manifest["purpose"] == "SYNTHETIC_SOFTWARE_FIXTURE_NOT_MARKET_DATA" and
            manifest["execution_id"] == expected_id == digest({k:v for k,v in manifest.items() if k != "execution_id"}) and
            inventory(root,excluded=("execution-manifest.json",)) == manifest["files"],"TASK_EXECUTION_INPUT_SEAL")
    names = set(manifest["files"])
    require(EXECUTION_FILES <= names and all(name in EXECUTION_FILES or name.startswith(("provider/","actions/","settlements/"))
                for name in names),"TASK_EXECUTION_INPUT_FILES")
    control = read_json(root/"calendar.json")
    require(set(control) == {"calendar","instruments"},"TASK_CALENDAR_FIELDS")
    calendar,instruments = control["calendar"],control["instruments"]
    require(type(calendar) is list and calendar == sorted(set(calendar)) and bool(calendar) and
            type(instruments) is list and instruments == sorted(set(instruments)) and bool(instruments),"TASK_INPUT_CALENDAR")
    observed_calendar = (root/"provider/calendars/day.txt").read_text().splitlines()
    future_calendar = (root/"provider/calendars/day_future.txt").read_text().splitlines()
    require(observed_calendar == calendar and future_calendar == sorted(set(future_calendar)) and
            future_calendar[:len(calendar)] == calendar and len(future_calendar) > len(calendar) and
            all(canonical_day(day) == day for day in future_calendar),"TASK_NATIVE_CALENDAR_RIGHT_BOUNDARY")
    eligibility_rows = read_json(root/"eligibility.json")
    require(set(eligibility_rows) == {"rows"} and type(eligibility_rows["rows"]) is list,"TASK_ELIGIBILITY_FIELDS")
    rows = eligibility_rows["rows"]
    require(all(set(row) == {"session","instrument","record"} for row in rows) and
            len({(r["session"],r["instrument"]) for r in rows}) == len(rows),"TASK_ELIGIBILITY_GRID")
    eligibility = {(row["session"],row["instrument"]):row["record"] for row in rows}
    require(set(eligibility) == {(day,code) for day in calendar for code in instruments},"TASK_FULL_ELIGIBILITY_GRID")
    quotes = pd.read_parquet(root/"quotes.parquet")
    grid = pd.MultiIndex.from_product([instruments,pd.to_datetime(calendar)],names=["instrument","datetime"])
    require(quotes.index.equals(grid) and (quotes["$factor"].dropna() == 1.0).all(),"TASK_RAW_QUOTE_GRID")
    def evidence(reference: Any, name: str, cls: Any) -> Any:
        if reference is None:
            return None
        require(type(reference) is dict and set(reference) == {"sha256"},"TASK_ACTION_REFERENCE")
        loaded=cls(root/name,reference["sha256"],calendar)
        if cls is ActionEvidence:
            require(loaded.information_mode == 'SOFTWARE_VALIDATION_ONLY','TASK_OBSERVED_HISTORY_REQUIRES_MARKET_CONTRACT')
        return loaded
    return dict(root=root,provider_root=plain_path(root/"provider"),calendar=calendar,instruments=instruments,
        quotes=quotes,eligibility=eligibility,actions=evidence(manifest["corporate_actions"],"actions",ActionEvidence),
        settlements=evidence(manifest["settlements"],"settlements",SettlementEvidence))


def validate_task(value: dict[str,Any],scope: StorageScope) -> dict[str,Any]:
    require(type(value) is dict and set(value) == FIELDS and value["schema_version"] == SCHEMA and
            value["purpose"] == "SOFTWARE_VALIDATION_ONLY" and value["namespace"] == "personal-30k-five-stock" and
            value["comparison_id"] == "C0" and value["model_id"] == "ridge" and value["feature_set_id"] == "native9" and
            value["processor_recipe_id"] == "zscore_train_cs_rank_label_v1" and
            value["theme_budget_mode"] == "C0_UNKNOWN_ALL_NAMES_CORRELATED" and
            type(value["execution_segments"]) is list and value["execution_segments"] and
            value["execution_segments"] in (["valid"],["test"],["valid","test"]),"TASK_CLOSED_CONTRACT")
    require(value["source_sha256"] == source_pins(),"TASK_SOURCE_CHANGED")
    require(value["model_runtime"] == model_runtime(),"TASK_NATIVE_RUNTIME_CHANGED")
    contract = economic_contract(value["economics"])
    require(contract.topk == 5 and contract.label_id == "hfq_next_open_5session_v1","TASK_INITIAL_TOP5_H5")
    require(contract.native_source_sha256 == native_source_fingerprint(),"TASK_NATIVE_EXECUTION_PINS")
    loaded = load_preparation(Path(value["preparation_root"]),value["preparation_id"],scope)
    spec = loaded["prepared"]["spec"]
    require(spec["factor_ids"] == list(library_factors.ALIASES) and
            spec["processor_recipe_id"] == value["processor_recipe_id"],"TASK_NATIVE9_PREPARATION")
    inputs = execution_input(Path(value["execution_root"]),value["execution_id"],scope)
    receipt = loaded["prepared"]["receipt"]
    require(receipt["calendar"] == inputs["calendar"] and receipt["mainboard_instruments"] == inputs["instruments"],
            "TASK_PREPARATION_EXECUTION_BINDING")
    calendar = inputs["calendar"]
    for name in value["execution_segments"]:
        start,end = spec["segments"][name]
        days = [day for day in calendar if start <= day <= end]
        require(days and days[0] > calendar[0],"TASK_EXECUTION_SEGMENT")
        for day in days:
            contract.fees.calculate("0",1,day)
    return dict(contract=contract,loaded=loaded,inputs=inputs,task_id=digest(value))


def _record_task(output: Path, files: list[Path]) -> dict[str,Any]:
    """Native artifact transport, explicit local client, no global run manager."""
    uri = (output/"mlruns").as_uri()
    client = import_module("mlflow.tracking").MlflowClient(tracking_uri=uri,registry_uri=uri)
    exp = client.create_experiment("personal-h5-software-task",artifact_location=(output/"artifacts").as_uri())
    run = client.create_run(exp,tags={"mlflow.runName":"synthetic-personal-h5-ridge",
                                    "qtrade.purpose":"SOFTWARE_VALIDATION_ONLY","qtrade.namespace":"personal-30k-five-stock"})
    recorder = import_module("qlib.workflow.recorder").MLflowRecorder(exp,uri,mlflow_run=run)
    readback = output/"readback"
    readback.mkdir()
    pins = {}
    try:
        for path in files:
            relative = path.relative_to(output).as_posix()
            parent = Path(relative).parent.as_posix()
            recorder.save_objects(local_path=str(path),artifact_path=None if parent == "." else parent)
            downloaded = Path(recorder.download_artifact(relative,str(readback)))
            require(downloaded.resolve().is_relative_to(output) and file_hash(downloaded) == file_hash(path),"TASK_RECORDER_HASH")
            pins[relative] = file_hash(path)
    except BaseException:
        client.set_terminated(run.info.run_id,status="FAILED")
        raise
    client.set_terminated(run.info.run_id,status="FINISHED")
    return {"recorder_id":run.info.run_id,"experiment_id":exp,"tracking_uri":uri,"artifact_sha256":pins,
            "native_recorder_roundtrip_verified":True}


def run_task(value: dict[str,Any],output: Path,scope: StorageScope) -> dict[str,Any]:
    """Train one fixed native Ridge on synthetic purged train; execute 30k/Top5."""
    import numpy as np
    import pandas as pd

    value = deepcopy(value)
    admitted = validate_task(value,scope)
    output = scope.destination(output,fresh=True)
    require(disjoint(output,Path(value["preparation_root"])) and disjoint(output,Path(value["execution_root"])),
            "TASK_OUTPUT_INPUT_OVERLAP")
    loaded,inputs,contract = (admitted[key] for key in ("loaded","inputs","contract"))
    output.mkdir()
    write_once(output/"task.json",value)
    model_recipe = components.model("ridge").adapter
    model = model_recipe.create()
    history: dict[str,Any] = {}
    model_recipe.fit(model,loaded["training"],history)
    parts = [model_recipe.predict(model,loaded["inference"],segment).rename("score") for segment in ("train","valid","test")]
    scores = pd.concat(parts).sort_index()
    require(scores.index.equals(loaded["prepared"]["views"]["score_index"]) and
            np.isfinite(scores.to_numpy()).all(),"TASK_NATIVE_PREDICTION_GRID")
    scores.to_frame().to_parquet(output/"predictions.parquet")
    model_root = output/"model"
    model_root.mkdir()
    model_recipe.export(model,loaded["normalizer"],model_root)
    restored = model_recipe.load(model_root,len(library_factors.ALIASES))
    restored_scores = pd.concat([model_recipe.predict(restored,loaded["inference"],segment).rename("score")
                                for segment in ("train","valid","test")]).sort_index()
    require(np.array_equal(scores.to_numpy(),restored_scores.to_numpy()),"TASK_SAFE_MODEL_RESTORE_PREDICTIONS")
    results = {}
    for segment in value["execution_segments"]:
        start,end = loaded["prepared"]["spec"]["segments"][segment]
        sessions = [day for day in inputs["calendar"] if start <= day <= end]
        results[segment] = run_personal_portfolio(provider_root=inputs["provider_root"],calendar=inputs["calendar"],
            execution_sessions=sessions,instruments=inputs["instruments"],
            quotes=inputs["quotes"],scores=scores,eligibility=inputs["eligibility"],themes={},contract=contract,
            output=output/segment,theme_budget_mode=value["theme_budget_mode"],
            action_evidence=flat_account_view(inputs["actions"],inputs["calendar"],sessions),
            settlement_evidence=flat_account_view(inputs["settlements"],inputs["calendar"],sessions))
        require(results[segment].get("state") == "COMPLETE_SOFTWARE_VALIDATION_ONLY","TASK_PERSONAL_ACCOUNT_REJECTED")
    validate_task(value,scope)  # Source/input bytes must remain pinned throughout.
    modules = ("qlib.contrib.model.linear","qlib.data.dataset.processor","qlib.workflow.recorder")
    report = {"schema_version":"qtrade.personal-h5-task-result-software.v1","task_id":admitted["task_id"],
        "purpose":"SOFTWARE_VALIDATION_ONLY","input_kind":"SYNTHETIC_SOFTWARE_FIXTURE_NOT_MARKET_DATA",
        "capital_cny":contract.initial_cash_cny,"max_positive_positions":contract.max_positive_positions,
        "topk":contract.topk,"model_id":"ridge","feature_set_id":"native9",
        "processor_recipe_id":value["processor_recipe_id"],"preparation_id":value["preparation_id"],
        "execution_id":value["execution_id"],"economics_contract_id":contract.identity,"model_fit_count":1,
        "fit_rows":len(loaded["prepared"]["views"]["fit_frame"]),"prediction_rows":len(scores),
        "safe_model_restore_predictions_match":True,"source_sha256":source_pins(),
        "native_source_sha256":{name:file_hash(Path(inspect.getfile(import_module(name)))) for name in modules},
        "model_runtime":value["model_runtime"],
        "segments":results,"fee_status":"RESEARCH_SCENARIO_NOT_VERIFIED_PERSONAL",
        "risk_status":"RESEARCH_SCENARIO_NOT_USER_APPROVED","personal_economic_admission":False,
        "market_model_fitted_or_predicted":False,"market_portfolio_run":False,"paper_admission":False,"live_trading_enabled":False}
    write_once(output/"result.json",report)
    files = [path for path in sorted(output.rglob("*")) if path.is_file()]
    recording = _record_task(output,files)
    require(value["source_sha256"] == source_pins(),"TASK_SOURCE_CHANGED")
    require(value["model_runtime"] == model_runtime(),"TASK_NATIVE_RUNTIME_CHANGED")
    accepted = {**report,"recorder":recording}
    accepted["result_id"] = digest(accepted)
    write_once(output/"acceptance.json",accepted)
    return accepted
