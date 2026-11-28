"""Real-clock, frozen-model, append-only personal forward signal prototype.

Reuse audit: native9 definitions and the Ridge safe-array adapter are inherited.
Native Qlib ZScoreNorm/Fillna execute inference from training state without fit.
Only used input files are pinned here. No historical full-source audit is run.
"""

from __future__ import annotations

import hashlib
import math
import os
from datetime import datetime, time, timedelta, timezone
from importlib import import_module
from pathlib import Path
from typing import Any
from uuid import uuid4

from qtrade.research.personal_source_observations import (
    clock_now,
    digest,
    publish_once,
    read_pinned,
    require,
    safe_path,
)

SHANGHAI = timezone(timedelta(hours=8))
SCHEMA = "qtrade.personal-forward-signal.v1"


def timestamp(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(result.tzinfo is not None, "TIMEZONE_REQUIRED")
    return result


def session_time(session: str, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(
        datetime.strptime(session, "%Y-%m-%d").date(), time(hour, minute), SHANGHAI
    )


def calendar_sessions(value: Any) -> list[str]:
    """Accept an explicit date list or the accepted BaoStock calendar response."""
    if isinstance(value, list) and all(isinstance(day, str) for day in value):
        sessions = value
    elif isinstance(value, dict) and "valid_from" in value and "valid_through" in value:
        from qtrade.monitoring.data_freshness import Calendar

        calendar = Calendar(value)
        day = calendar.start
        sessions = []
        while day <= calendar.end:
            if calendar.is_open(day):
                sessions.append(day.isoformat())
            day += timedelta(days=1)
    else:
        require(isinstance(value, dict), "CALENDAR_DOCUMENT")
        rows = value.get("rows", value.get("data", []))
        fields = value.get("fields", ["calendar_date", "is_trading_day"])
        records = [
            dict(zip(fields, row, strict=True)) if isinstance(row, list) else row for row in rows
        ]
        sessions = [row["calendar_date"] for row in records if str(row["is_trading_day"]) == "1"]
    require(bool(sessions) and sessions == sorted(set(sessions)), "CALENDAR_ORDER")
    for day in sessions:
        require(datetime.strptime(day, "%Y-%m-%d").strftime("%Y-%m-%d") == day, "CALENDAR_DATE")
    return sessions


def _file_pin(path: Path, expected: str) -> str:
    path = safe_path(path)
    require(path.is_file(), "INPUT_UNAVAILABLE")
    result = hashlib.sha256(path.read_bytes()).hexdigest()
    require(result == expected, "USED_INPUT_CHANGED")
    return result


def prepare_forward_features(request: dict[str, Any], output: Path) -> dict[str, Any]:
    """Use accepted daily shards and the original native9 calculation functions.

    The existing accepted manifest is read once. Only shards used for these
    features are opened, with size, explicit date grid, and original price checks.
    Their accepted hashes are retained without repeating a historical full hash
    audit. Providers and outputs are separate from the frozen source/model roots.
    """
    import csv

    import numpy as np
    import pandas as pd

    from qtrade.research import library_factors
    from qtrade.research.combinatorial_data import (
        _write_provider_calendars,
        _write_provider_symbol,
        legacy_factors,
        normalize_quotes,
    )
    from qtrade.research.personal.market_preparation import _native_values
    from qtrade.research.personal_source_observations import classify_member

    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")
    source = safe_path(Path(request["data_root"]))
    output = safe_path(output)
    require(
        not output.exists()
        and not output.is_relative_to(source)
        and not source.is_relative_to(output),
        "FEATURE_OUTPUT_NEW_DISJOINT",
    )
    contract, _ = read_pinned(source / "contract.json", request["contract_sha256"])
    manifest, _ = read_pinned(source / "manifest.json", request["manifest_sha256"])
    require(
        manifest["contract_sha256"] == request["contract_sha256"]
        and manifest["dataset_id"] == contract["dataset_id"],
        "ACCEPTED_MANIFEST_BINDING",
    )
    session = request["session"]
    days = contract["sessions"]
    require(
        days == sorted(set(days)) and days[-1] == session == contract["end"],
        "FEATURE_SOURCE_WINDOW",
    )
    require(clock_now() >= session_time(session, 15), "FEATURE_SOURCE_CLOSE_FUTURE")
    latest = Path(request["latest_csv"])
    _file_pin(latest, request["latest_csv_sha256"])
    rows = list(csv.DictReader(latest.read_text(encoding="utf-8-sig").splitlines()))
    witness, _ = read_pinned(Path(request["lifecycle"]), request["lifecycle_sha256"])
    require(
        len(rows) == witness["fixed_mainboard_members"]
        and {r["session"] for r in rows} == {session},
        "FEATURE_FIXED_POOL",
    )
    exclusions = {(r["instrument"], r["session"]): r for r in witness["excluded_candidate_rows"]}
    definitions = library_factors.library_definitions(source_revision=request["source_revision"])
    legacy = [d for d in definitions if d["alias"] in library_factors.ALIASES[:3]]
    native = [d for d in definitions if d["alias"] not in library_factors.ALIASES[:3]]
    boundary, _ = read_pinned(
        Path(request["boundary_calendar"]["path"]), request["boundary_calendar"]["sha256"]
    )
    future = [day for day in calendar_sessions(boundary) if day > session][:3]
    require(len(future) == 3, "FEATURE_VERIFIED_BOUNDARY_CALENDAR_REQUIRED")
    output.mkdir(parents=True)
    provider = output / "feature-provider"
    _write_provider_calendars(provider, days, future)
    (provider / "instruments").mkdir()
    codes = sorted(row["instrument"].replace(".", "").upper() for row in rows)
    require(len(set(codes)) == len(codes), "FEATURE_MEMBER_UNIQUENESS")
    (provider / "instruments/all.txt").write_text(
        "".join(f"{code}\t{days[0]}\t{session}\n" for code in codes), encoding="ascii"
    )
    candidates, parts, used_shards = [], [], {}
    observed_at = clock_now().isoformat()
    for row in rows:
        vendor = row["instrument"]
        code = vendor.replace(".", "").upper()
        name = "daily/" + vendor + ".parquet"
        path = safe_path(source / name)
        accepted = manifest["files"][name]
        before = path.stat()
        require(before.st_size == accepted["bytes"], "FEATURE_USED_SHARD_SIZE")
        daily = pd.read_parquet(path)
        require(
            daily["date"].tolist() == days and set(daily["instrument"]) == {vendor},
            "FEATURE_USED_SHARD_GRID",
        )
        last = daily.iloc[-1]
        if bool(last["raw_valid"]):
            prices = [float(last[field]) for field in ("open", "high", "low", "close")]
            require(
                all(math.isfinite(p) and p > 0 for p in prices)
                and prices[2]
                <= min(prices[0], prices[3])
                <= max(prices[0], prices[3])
                <= prices[1],
                "FEATURE_USED_RAW_PRICES",
            )
        _write_provider_symbol(provider, code, normalize_quotes(daily, days))
        part = legacy_factors(daily, days, legacy, [session])
        part["instrument"] = code
        parts.append(part.reset_index().set_index(["datetime", "instrument"]))
        member = classify_member(row, exclusions, observed_at)
        initial = bool(
            row.get("ipo_date")
            and row["ipo_date"] >= days[0]
            and sum(row["ipo_date"] <= day <= session for day in days) <= 5
        )
        clean = all(
            bool(last[field])
            for field in ("candidate", "score_eligible", "adjustment_valid", "raw_valid")
        )
        if member["state"] == "ELIGIBLE" and (not clean or initial):
            member.update(state="INELIGIBLE", reasons=["C0_SCORE_OR_INITIAL_LISTING_GUARD"])
        member.update(
            instrument=code,
            vendor_instrument=vendor,
            raw_close=float(last["close"]) if bool(last["raw_valid"]) else None,
        )
        candidates.append(member)
        after = path.stat()
        require(
            (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            "FEATURE_USED_SHARD_CHANGED",
        )
        used_shards[name] = accepted
    native_values = _native_values(provider, codes, [session], native)
    features = pd.concat([pd.concat(parts).sort_index(), native_values], axis=1).reindex(
        columns=library_factors.ALIASES
    )
    require(
        features.index.is_unique
        and len(features) == len(codes)
        and not np.isinf(features.to_numpy()).any(),
        "FORWARD_FEATURE_VALUES",
    )
    features.to_parquet(output / "features.parquet")
    publish_once(output / "candidates.json", candidates)
    _file_pin(source / "contract.json", request["contract_sha256"])
    _file_pin(source / "manifest.json", request["manifest_sha256"])
    files = {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest()
        for name in ("features.parquet", "candidates.json")
    }
    body = dict(
        schema_version="qtrade.personal-forward-feature-preparation.v1",
        observed_at=clock_now().isoformat(),
        source_data_pin=request["contract_sha256"],
        dataset_id=contract["dataset_id"],
        session=session,
        rows=len(features),
        feature_order=list(library_factors.ALIASES),
        feature_definitions=definitions,
        source_root=str(source),
        source_revision=request["source_revision"],
        boundary_calendar=request["boundary_calendar"],
        accepted_manifest_sha256=request["manifest_sha256"],
        used_daily_shards=used_shards,
        files=files,
        validation="ACCEPTED_MANIFEST_PIN_SHARD_SIZE_GRID_BASIC_PRICE_NO_FULL_REHASH",
        model_fit_count=0,
        processor_fit_count=0,
        future_label_rows_read=0,
        live_trading_enabled=False,
        rolling_enabled=False,
        paper_admission=False,
    )
    record = {**body, "preparation_id": digest(body)}
    return publish_once(output / "preparation.json", record)


def predict_frozen(
    request: dict[str, Any], candidates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Restore the same nine features, native normalizer, and Ridge coefficients."""
    import numpy as np
    import pandas as pd

    from qtrade.research import library_factors, library_models
    from qtrade.research.qlib_core import components

    model = request["model"]
    root = Path(model["root"])
    for name in ("model-state.npz", "processor-state.npz"):
        _file_pin(root / name, model["files"][name])
    features = request["features"]
    require(features["source_data_pin"] == request["source"]["data_pin"], "FEATURE_SOURCE_BINDING")
    _file_pin(Path(features["path"]), features["sha256"])
    frame = pd.read_parquet(features["path"]).astype("float64")
    names = list(library_factors.ALIASES)
    require(
        frame.index.names == ["datetime", "instrument"]
        and frame.index.is_unique
        and list(frame.columns) == names
        and not np.isinf(frame.to_numpy()).any(),
        "FEATURE_GRID",
    )
    require(
        set(frame.index.get_level_values("datetime"))
        == {pd.Timestamp(request["source"]["last_expected_close"])},
        "FEATURE_SESSION",
    )
    require(
        set(frame.index.get_level_values("instrument")) == {r["instrument"] for r in candidates},
        "FEATURE_CANDIDATE_BINDING",
    )
    require(import_module("qlib").__version__ == "0.9.7", "NATIVE_QLIB097")
    processors = import_module("qlib.data.dataset.processor")
    state = library_models._arrays(root / "processor-state.npz", {"mean", "scale", "ignore"})
    require(
        all(v.shape == (9,) for v in state.values())
        and state["ignore"].dtype == bool
        and np.isfinite(state["mean"]).all()
        and np.isfinite(state["scale"]).all()
        and (state["scale"][~state["ignore"]] > 0).all(),
        "FROZEN_PROCESSOR_STATE",
    )
    normalizer = processors.ZScoreNorm(
        fields_group="feature", fit_start_time="2000-01-01", fit_end_time="2000-01-01"
    )
    normalizer.mean_train, normalizer.std_train, normalizer.ignore = (
        state["mean"],
        state["scale"],
        state["ignore"],
    )
    normalizer.cols = pd.MultiIndex.from_product([["feature"], names])
    frame.columns = normalizer.cols
    Handler = import_module("qlib.data.dataset.handler").DataHandlerLP
    handler = Handler(
        data_loader=import_module("qlib.data.dataset.loader").StaticDataLoader(frame),
        init_data=False,
        infer_processors=[normalizer, processors.Fillna(fields_group="feature", fill_value=0)],
        learn_processors=[],
    )
    with import_module("joblib").parallel_backend("sequential", n_jobs=1):
        handler.setup_data(init_type=Handler.IT_LS)
    close = request["source"]["last_expected_close"]
    dataset = import_module("qlib.data.dataset").DatasetH(
        handler=handler, segments={"forward": [close, close]}
    )
    adapter = components.model("ridge").adapter
    restored = adapter.load(root, 9)
    scores = adapter.predict(restored, dataset, "forward")
    require(scores.index.equals(frame.index) and np.isfinite(scores.to_numpy()).all(), "SCORE_GRID")
    result = [
        {**row, "score": float(scores.loc[(pd.Timestamp(close), row["instrument"])])}
        for row in candidates
    ]
    # Re-read only the small model and actually used feature files after inference.
    for name in ("model-state.npz", "processor-state.npz"):
        _file_pin(root / name, model["files"][name])
    _file_pin(Path(features["path"]), features["sha256"])
    return result


def _readiness(request: dict[str, Any], sessions: list[str], now: datetime) -> list[str]:
    source = request["source"]
    decision, close = request["decision_session"], source["last_expected_close"]
    reasons = []
    if source.get("state") != "READY/FRESH":
        reasons.append("SOURCE_" + str(source.get("state", "UNKNOWN")))
    if decision not in sessions or close not in sessions:
        reasons.append("CALENDAR_SESSION_UNAVAILABLE")
    elif sessions.index(decision) != sessions.index(close) + 1:
        reasons.append("STALE_OR_GAPPED_SOURCE_SESSION")
    if now >= session_time(decision, 9, 30):
        reasons.append("DECISION_SESSION_ALREADY_OPEN")
    if now < session_time(close, 15):
        reasons.append("SOURCE_CLOSE_NOT_YET_OCCURRED")
    ready = source.get("ready_at")
    if ready is None or timestamp(ready) > now:
        reasons.append("SOURCE_NOT_YET_AVAILABLE")
    elif timestamp(ready) < session_time(close, 15):
        reasons.append("SOURCE_AVAILABILITY_PRECEDES_CLOSE")
    if request.get("features") is None:
        reasons.append("FROZEN_FEATURES_UNAVAILABLE")
    if not request.get("model", {}).get("files"):
        reasons.append("FROZEN_MODEL_STATE_UNAVAILABLE")
    if not source.get("used_inputs"):
        reasons.append("ACCEPTED_SOURCE_BINDING_UNAVAILABLE")
    return reasons


def archive_forward(
    request: dict[str, Any],
    output: Path,
    *,
    predictor: Any = None,
    policy_id: str = "C0",
    feature_set_id: str = "native9",
) -> dict[str, Any]:
    """Idempotent model/data/session/policy publication, real generation clock."""
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")
    now = clock_now()
    require(
        request["schema_version"] == SCHEMA and request["policy_id"] == policy_id,
        "REQUEST_SCHEMA_POLICY",
    )
    key = dict(
        model_id=request["model"]["model_id"],
        data_pin=request["source"]["data_pin"],
        decision_session=request["decision_session"],
        policy_id=request["policy_id"],
    )
    signal_id = digest(key)
    output = safe_path(output)
    final = output / "signals" / (signal_id + ".json")
    binding = digest(request)
    if final.exists():
        existing, _ = read_pinned(final)
        require(
            existing["request_binding"] == binding and existing["key"] == key,
            "RETRY_BINDING_CONFLICT",
        )
        require(
            existing.get("content_hash")
            == digest({k: v for k, v in existing.items() if k != "content_hash"})
            and existing.get("signal_run_id") == signal_id,
            "SIGNAL_CONTENT_HASH",
        )
        return existing
    attempts = output / "attempts"
    try:
        calendar, _ = read_pinned(Path(request["calendar"]["path"]), request["calendar"]["sha256"])
        sessions = calendar_sessions(calendar)
        reasons = _readiness(request, sessions, now)
        if reasons:
            return _attempt(attempts, key, binding, now, reasons)
        for path, pin in request["source"]["used_inputs"].items():
            _file_pin(Path(path), pin)
        candidates, _ = read_pinned(
            Path(request["candidates"]["path"]), request["candidates"]["sha256"]
        )
        require(
            isinstance(candidates, list)
            and bool(candidates)
            and len({r["instrument"] for r in candidates}) == len(candidates),
            "CANDIDATES_UNIQUE",
        )
        for row in candidates:
            require(row["state"] in {"ELIGIBLE", "INELIGIBLE", "UNKNOWN"}, "CANDIDATE_STATE")
            if row["state"] == "ELIGIBLE":
                require(
                    math.isfinite(float(row["raw_close"])) and float(row["raw_close"]) > 0,
                    "CANDIDATE_RAW_PRICE",
                )
        ranked = (predictor or predict_frozen)(request, candidates)
        for path, pin in request["source"]["used_inputs"].items():
            _file_pin(Path(path), pin)
        _file_pin(Path(request["candidates"]["path"]), request["candidates"]["sha256"])
        eligible = sorted(
            (r for r in ranked if r["state"] == "ELIGIBLE"),
            key=lambda row: (-row["score"], row["instrument"]),
        )
        rank = {row["instrument"]: i + 1 for i, row in enumerate(eligible)}
        for row in ranked:
            row["rank"] = rank.get(row["instrument"])
        # Generation must finish before the decision open too.
        generated = clock_now()
        if generated >= session_time(request["decision_session"], 9, 30):
            return _attempt(
                attempts, key, binding, generated, ["INFERENCE_FINISHED_AFTER_DECISION_OPEN"]
            )
        close_offset = sessions.index(request["source"]["last_expected_close"])
        endpoint = sessions[close_offset + 6] if close_offset + 6 < len(sessions) else None
        body = dict(
            schema_version=SCHEMA,
            mode="FORWARD_SIGNAL_ONLY",
            key=key,
            signal_run_id=signal_id,
            request_binding=binding,
            state="READY",
            generated_at=generated.isoformat(),
            first_seen_at=generated.isoformat(),
            decision_available_at=generated.isoformat(),
            effective_session=request["decision_session"],
            source=request["source"],
            model=request["model"],
            feature_input=request["features"],
            calendar_input=request["calendar"],
            candidate_input=request["candidates"],
            feature_set_id=feature_set_id,
            processor_recipe_id="zscore_train_cs_rank_label_v1",
            model_fit_count=0,
            processor_fit_count=0,
            pickle_loaded=False,
            predictions=ranked,
            proposed_targets=dict(
                status="UNAVAILABLE",
                reason=policy_id + "_CONFIRMED_ACCOUNT_RISK_AND_NEXT_OPEN_INPUTS_UNAVAILABLE",
            ),
            proposed_orders=dict(
                status="UNAVAILABLE",
                reason=policy_id + "_CONFIRMED_ACCOUNT_RISK_AND_NEXT_OPEN_INPUTS_UNAVAILABLE",
            ),
            label=dict(
                id="hfq_next_open_5session_v1",
                entry_session=request["decision_session"],
                endpoint_session=endpoint,
                state="WAITING_MATURITY",
                values=None,
            ),
            operational_acceptance="WAITING_FUTURE_SESSIONS",
            required_future_sessions=20,
            live_trading_enabled=False,
            rolling_enabled=False,
            paper_admission=False,
            execution_admitted=False,
        )
        record = {**body, "content_hash": digest(body)}
        committed = publish_once(final, record)
        require(
            committed["request_binding"] == binding and committed["key"] == key,
            "CONCURRENT_BINDING_CONFLICT",
        )
        return committed
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        # Preserve a terminal attempt without reserving the daily publication key.
        return _attempt(
            attempts, key, binding, now, [type(error).__name__ + ":" + str(error)[:500]]
        )


def _attempt(
    output: Path, key: dict[str, str], binding: str, now: datetime, reasons: list[str]
) -> dict[str, Any]:
    body = dict(
        schema_version=SCHEMA,
        mode="FORWARD_SIGNAL_ONLY",
        state="NOT_READY",
        key=key,
        request_binding=binding,
        attempt_id=uuid4().hex,
        observed_at=now.isoformat(),
        reasons=reasons,
        live_trading_enabled=False,
        rolling_enabled=False,
        paper_admission=False,
    )
    return publish_once(
        output / (body["attempt_id"] + ".json"), {**body, "content_hash": digest(body)}
    )


def append_evaluation(
    signal_path: Path, labels_path: Path, expected_pin: str, output: Path
) -> dict[str, Any]:
    """Append H5 endpoint returns only after all source/time/membership checks."""
    signal, signal_pin = read_pinned(signal_path)
    labels, _ = read_pinned(labels_path, expected_pin)
    now = clock_now()
    require(
        signal.get("state") == "READY" and signal.get("mode") == "FORWARD_SIGNAL_ONLY",
        "SIGNAL_READY",
    )
    body = {k: v for k, v in signal.items() if k != "content_hash"}
    require(signal.get("content_hash") == digest(body), "SIGNAL_CONTENT_HASH")
    require(signal["signal_run_id"] == digest(signal["key"]), "SIGNAL_KEY_HASH")
    endpoint = signal["label"]["endpoint_session"]
    require(endpoint is not None and now >= session_time(endpoint, 15), "LABEL_NOT_MATURE")
    require(
        labels["signal_run_id"] == signal["signal_run_id"]
        and labels["endpoint_session"] == endpoint
        and labels["entry_session"] == signal["label"]["entry_session"],
        "LABEL_BINDING",
    )
    available = timestamp(labels["available_at"])
    first_seen = timestamp(labels["first_seen_at"])
    require(session_time(endpoint, 9, 30) <= first_seen <= available <= now, "LABEL_CLOCK")
    scored = {row["instrument"] for row in signal["predictions"] if row["rank"] is not None}
    values = labels["rows"]
    require(
        len({row["instrument"] for row in values}) == len(values)
        and {row["instrument"] for row in values} == scored,
        "LABEL_MEMBER_GRID",
    )
    evaluated = []
    for row in values:
        entry, exit_price = row.get("entry_hfq_open"), row.get("endpoint_hfq_open")
        valid = row.get("entry_eligible") is True and row.get("endpoint_eligible") is True
        valid = valid and all(
            type(p) in {int, float} and math.isfinite(p) and p > 0 for p in (entry, exit_price)
        )
        evaluated.append(
            dict(
                instrument=row["instrument"],
                status="MATURE" if valid else "UNAVAILABLE",
                gross_h5_return=exit_price / entry - 1 if valid else None,
            )
        )
    value = dict(
        schema_version="qtrade.personal-forward-evaluation.v1",
        signal_run_id=signal["signal_run_id"],
        signal_file_sha256=signal_pin,
        label_input_sha256=expected_pin,
        first_seen_at=labels["first_seen_at"],
        evaluated_at=now.isoformat(),
        endpoint_session=endpoint,
        rows=evaluated,
        live_trading_enabled=False,
    )
    evaluation_id = digest(
        dict(signal_run_id=signal["signal_run_id"], label_input_sha256=expected_pin)
    )
    return publish_once(
        output / "evaluations" / signal["signal_run_id"] / (evaluation_id + ".json"),
        {**value, "evaluation_id": evaluation_id, "content_hash": digest(value)},
    )
