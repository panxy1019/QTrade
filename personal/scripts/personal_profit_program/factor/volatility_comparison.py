"""Freeze and run one native M4 plus low-volatility historical comparison."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


FACTOR_NAME = "M4_lowvol20_75_25"


def volatility_scores(frozen, daily, calendar):
    import numpy as np

    accepted = (
        daily["adjustment_valid"].eq(True)
        & daily["raw_valid"].eq(True)
        & daily["tradestatus"].eq("1")
        & daily["hfq_open"].gt(0)
        & np.isfinite(daily["hfq_open"])
    )
    prices = daily.assign(hfq_open=daily["hfq_open"].where(accepted)).pivot(
        index="date", columns="instrument", values="hfq_open"
    ).reindex(calendar)
    volatility = np.log(prices).diff().rolling(20, min_periods=20).std(ddof=1)
    long_volatility = volatility.rename_axis(index="datetime").stack(future_stack=True)
    # The original Parquet uses normalized, timezone-naive daily timestamps.
    matches = long_volatility.reindex(frozen.index)
    dates = frozen.index.get_level_values("datetime")
    model_rank = frozen.groupby(dates).rank(method="average", pct=True)
    low_vol_rank = (-matches).groupby(dates).rank(method="average", pct=True)
    scores = (0.75 * model_rank + 0.25 * low_vol_rank.fillna(0.5)).rename("score")
    if len(scores) != len(frozen) or not scores.index.equals(frozen.index) or not np.isfinite(scores).all():
        raise ValueError("Volatility overlay changed the score grid")
    return scores, matches


def self_check():
    import numpy as np
    import pandas as pd

    calendar = pd.date_range("2025-01-02", periods=23)
    daily = pd.DataFrame(
        [(day, code, (100 + i if code == "x" else 100 + 2 * (-1)**i), "1", True, True)
         for i, day in enumerate(calendar) for code in ("x", "y")],
        columns=["date", "instrument", "hfq_open", "tradestatus", "raw_valid", "adjustment_valid"],
    )
    frozen = pd.Series(
        1.0, index=pd.MultiIndex.from_product(
            [calendar, ["x", "y"]], names=["datetime", "instrument"]
        ), name="score"
    )
    baseline, available = volatility_scores(frozen, daily, calendar)
    assert available.xs(calendar[19]).isna().all()
    assert baseline.loc[(calendar[20], "x")] > baseline.loc[(calendar[20], "y")]
    later = daily.copy()
    later.loc[later["date"] == calendar[22], "hfq_open"] = 123456
    changing_future, _ = volatility_scores(frozen, later, calendar)
    assert baseline.loc[:calendar[21]].equals(changing_future.loc[:calendar[21]])
    invalid = daily.copy()
    invalid.loc[(invalid["date"] == calendar[19]) & (invalid["instrument"] == "y"), "raw_valid"] = False
    with_gap, missing = volatility_scores(frozen, invalid, calendar)
    assert np.isnan(missing.loc[(calendar[20], "y")])
    assert with_gap.loc[(calendar[20], "y")] == 0.75 * 0.75 + 0.25 * 0.5


def prepare(p4_root, source, output):
    import numpy as np
    import pandas as pd
    from scripts import run_personal_p3_stages as stages

    if not all(p.is_absolute() for p in (p4_root, source, output)):
        raise ValueError("Absolute research paths required")
    accepted = stages.read_json(p4_root / "research/reversal-repair-v3/summary-base/result.json")
    parent, = [row for row in accepted["runs"] if row["model_id"] == "M4"]
    portfolio = Path(parent["portfolio_root"])
    acceptance_path = portfolio / "acceptance.json"
    acceptance = stages.read_json(acceptance_path)
    reqpath = portfolio / "request.json"
    request = stages.read_json(reqpath)
    if not (acceptance["state"] == "COMPLETED" and acceptance["result_id"] == parent["acceptance_id"]
            and request["model_id"] == "M4" and request["policy_ids"] == ["S1"]
            and request["market_filter"] is True and len(request["execution_sessions"]) == 440):
        raise ValueError("Original M4 S1/MA60 identity required")
    prep = Path(request["preparation_root"])
    manifest_path = prep / "market-preparation.json"
    manifest_sha = stages.sha256(manifest_path)
    manifest = stages.read_json(manifest_path)
    daily_path = prep / "daily-inputs.parquet"
    prediction_path = Path(request["prediction_path"])
    daily_sha = stages.sha256(daily_path)
    model_sha = stages.sha256(prediction_path)
    if (manifest_sha != request["preparation_sha256"]
            or daily_sha != manifest["files"]["daily-inputs.parquet"]["sha256"]
            or model_sha != request["prediction_sha256"] or model_sha != acceptance["prediction_sha256"]):
        raise ValueError("Frozen feature or score pin changed")
    frozen = pd.read_parquet(prediction_path)["score"]
    if not frozen.index.is_unique or not np.isfinite(frozen).all():
        raise ValueError("Original finite, unique score grid required")
    all_sessions = manifest["calendar"]
    first, last = (frozen.index.get_level_values("datetime").min().date().isoformat(),
                   frozen.index.get_level_values("datetime").max().date().isoformat())
    begin = all_sessions[all_sessions.index(first) - 20]
    calendar = pd.to_datetime([day for day in all_sessions if begin <= day <= last])
    daily = pd.read_parquet(
        daily_path, filters=[("date", ">=", begin), ("date", "<=", last)],
        columns=["date", "instrument", "hfq_open", "adjustment_valid", "raw_valid", "tradestatus"],
    )
    daily["date"] = pd.to_datetime(daily["date"])
    scores, volatility = volatility_scores(frozen, daily, calendar)
    retained = [source, portfolio, prediction_path.parent, prep, Path(request["corporate_actions"]["root"]),
                Path(request["readiness_path"]).parent, Path(request["regulatory_risk"]["root"]),
                Path(request["market_closes_path"]).parent]
    if any(output.is_relative_to(root) or root.is_relative_to(output) for root in retained):
        raise ValueError("Research output overlaps the original")
    output.mkdir()
    for name in ("scores", "requests", "logs", "jobs", "runtime", "paths"):
        (output / name).mkdir()
    score_path = output / f"scores/{FACTOR_NAME}.parquet"
    scores.to_frame().to_parquet(score_path)
    score_sha = stages.sha256(score_path)
    plan = dict(
        schema_version="qtrade.personal-profit-volatility-comparison.v1",
        source=str(source), output=str(output), qpy=sys.executable, parallelism=1,
        read_only_roots=[str(p) for p in retained], created_at=stages.now(),
        input_sha256={str(reqpath):stages.sha256(reqpath), str(acceptance_path):stages.sha256(acceptance_path),
                      str(daily_path):daily_sha, str(manifest_path):manifest_sha, str(prediction_path):model_sha,
                      str(score_path):score_sha},
        factor={"id":FACTOR_NAME, "lookback_open_returns":20, "model_weight":0.75,
                "low_volatility_weight":0.25, "missing_factor_percentile":0.5},
        score_rows=len(scores), observed_volatility_rows=int(volatility.count()),
        dated_score_rows=volatility.groupby(level="datetime").count().size,
        actual_fit_count=0, live_trading_enabled=False, broker_orders_enabled=False,
    )
    own = dict(request, model_id=FACTOR_NAME, prediction_path=str(score_path), prediction_sha256=score_sha)
    plan["jobs"] = [stages.stage_job(plan, FACTOR_NAME, "portfolio", own, output / "paths" / FACTOR_NAME,
                                     expected_result="acceptance.json")]
    job_path = plan["jobs"][0]["job_path"]
    plan["input_sha256"][job_path] = stages.sha256(Path(job_path))
    stages.create_json(output / "plan.json", plan)
    return plan


def run(plan_path):
    from scripts import run_personal_p3_stages as stages

    plan = stages.read_json(plan_path)
    if plan["schema_version"] != "qtrade.personal-profit-volatility-comparison.v1":
        raise ValueError("Unknown comparative plan format")
    if any(stages.sha256(Path(path)) != digest for path, digest in plan["input_sha256"].items()):
        raise ValueError("Comparison plan inputs changed")
    status = {"stage":"LOW_VOLATILITY_NATIVE_COMPARISON", "jobs":{},
              "controller_pid":os.getpid(), "actual_fit_count":0}
    stages.run_jobs(plan, plan["jobs"], status)
    if status["jobs"][FACTOR_NAME]["state"] != "COMPLETED":
        raise SystemExit(1)


def prepare_action_replay(previous, actions, output):
    """Keep the frozen ranking and execution settings while adding public action evidence."""
    from scripts import run_personal_p3_stages as stages

    previous, actions, output = (path.resolve() for path in (previous, actions, output))
    plan = stages.read_json(previous)
    if plan["schema_version"] != "qtrade.personal-profit-volatility-comparison.v1":
        raise ValueError("Unknown comparative plan format")
    if any(stages.sha256(Path(path)) != digest for path, digest in plan["input_sha256"].items()):
        raise ValueError("Original comparison plan inputs changed")
    job_ref, = plan["jobs"]
    old_job = stages.read_json(Path(job_ref["job_path"]))
    old_request = Path(old_job["request"])
    if stages.sha256(old_request) != old_job["request_sha256"]:
        raise ValueError("Original action replay request changed")
    request = stages.read_json(old_request)
    previous_path = Path(old_job["output"])
    prior = stages.read_json(previous_path / "S1/rejection.json")
    if prior["reason"] != "HELD_ACTION_SOURCE_UNKNOWN":
        raise ValueError("Action replay requires a prior missing corporate action rejection")
    descriptor = stages.read_json(actions)
    if set(descriptor) != {"root", "sha256"} or descriptor == request["corporate_actions"]:
        raise ValueError("New action descriptor required")
    action_root = Path(descriptor["root"]).resolve()
    retained = [Path(path) for path in plan["read_only_roots"]]
    retained.extend([previous.parent, action_root, actions.parent])
    if any(output.is_relative_to(root) or root.is_relative_to(output) for root in retained):
        raise ValueError("Replay output overlaps original research or action evidence")
    prefix = previous_path / "S1/completed-close-prefix.json"
    replay = dict(plan, output=str(output), created_at=stages.now(),
                  read_only_roots=[str(path) for path in retained],
                  input_sha256=dict(plan["input_sha256"]),
                  prior_path=str(previous_path))
    replay["input_sha256"].update({
        str(previous): stages.sha256(previous),
        str(old_request): stages.sha256(old_request),
        str(actions): stages.sha256(actions),
        str(prefix): stages.sha256(prefix),
    })
    output.mkdir()
    for name in ("requests", "logs", "jobs", "runtime", "paths"):
        (output / name).mkdir()
    request["corporate_actions"] = descriptor
    replay["jobs"] = [stages.stage_job(replay, FACTOR_NAME, "portfolio", request,
                                      output / "paths" / FACTOR_NAME,
                                      expected_result="acceptance.json")]
    job_path = Path(replay["jobs"][0]["job_path"])
    replay["input_sha256"][str(job_path)] = stages.sha256(job_path)
    stages.create_json(output / "plan.json", replay)
    return replay


def verify_action_replay(plan_path):
    from scripts import run_personal_p3_stages as stages

    plan = stages.read_json(plan_path)
    old = Path(plan["prior_path"]) / "S1"
    output = Path(plan["output"])
    new = output / "paths" / FACTOR_NAME / "S1"
    name = "completed-close-prefix.json"
    prior = stages.read_json(old / name)["positions"]
    replay = stages.read_json(new / name)["positions"]
    if not prior or replay[:len(prior)] != prior:
        raise ValueError("Earlier completed native positions changed during the replay")
    receipt = {
        "session_count": len(prior), "through": prior[-1]["session"],
        "old_prefix_sha256": stages.sha256(old / name),
        "new_prefix_sha256": stages.sha256(new / name),
        "scope": "NATIVE_COMPLETED_CLOSE_POSITIONS",
    }
    stages.create_json(output / "prefix-verification.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("self-check")
    preparation = commands.add_parser("prepare")
    for name in ("p4-root", "source", "output"):
        preparation.add_argument("--" + name, type=Path, required=True)
    runner = commands.add_parser("run")
    runner.add_argument("--plan", type=Path, required=True)
    retry = commands.add_parser("prepare-action-replay")
    for name in ("previous", "actions", "output"):
        retry.add_argument("--" + name, type=Path, required=True)
    verify = commands.add_parser("verify-action-replay")
    verify.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "self-check":
        self_check()
        print("Volatility score arithmetic, known window and missing-data cases verified")
    elif args.command == "prepare":
        plan = prepare(args.p4_root, args.source, args.output)
        print(f"Plan frozen with {plan['score_rows']} scores and {plan['observed_volatility_rows']} valid observations")
    elif args.command == "prepare-action-replay":
        replay = prepare_action_replay(args.previous, args.actions, args.output)
        print(f"Action replay frozen with {replay['score_rows']} unchanged scores")
    elif args.command == "verify-action-replay":
        print(verify_action_replay(args.plan))
    elif args.command == "run":
        run(args.plan)


if __name__ == "__main__":
    main()
