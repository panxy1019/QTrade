"""Reconcile a late observed close against one already frozen Top20 mark-only target."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copytree
import sqlite3
from tempfile import TemporaryDirectory

from qtrade.research import daily_top20_paper as paper
from qtrade.research.forward_paper import ForwardMarkOnlyTarget


def require(condition, code):
    if not condition:
        raise ValueError(code)


def review(root, day):
    import pandas as pd

    config_path, state_path = root / "config.json", root / "state.json"
    config, state = paper.read(config_path), paper.read(state_path)
    require(config["live_trading_enabled"] is False and config["broker_orders_enabled"] is False,
            "TOP20_LATE_MARK_PAPER_ONLY")
    calendar = config["calendar"]
    index = calendar.index(day)
    require(0 < index < len(calendar) - 1, "TOP20_LATE_MARK_CALENDAR")
    previous = calendar[index - 1]
    completed = state["completed_sessions"]
    pending = [value for value in config["sessions"] if value not in completed]
    require(completed and completed[-1] == previous and pending and pending[0] == day,
            "TOP20_LATE_MARK_SEQUENCE")
    target_path = root / "targets" / (day + ".json")
    payload = paper.read(target_path)
    target = paper.parse_target(payload)
    require(isinstance(target, ForwardMarkOnlyTarget) and target.strategy_id == config["account_id"]
            and target.execution_at == paper.session_time(day, 9, 30), "TOP20_LATE_MARK_TARGET")

    database = Path(config["runtime_root"]) / "forward.sqlite"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        require(db.execute("PRAGMA quick_check").fetchone() == ("ok",), "TOP20_LATE_MARK_DB")
        frozen = db.execute("SELECT payload,frozen_at FROM targets WHERE id=?", (target.identity,)).fetchone()
        require(frozen and sha256(frozen[0].encode()).hexdigest() == target.identity
                and json.loads(frozen[0]) == payload
                and target.generated_at <= datetime.fromisoformat(frozen[1]) < target.execution_at,
                "TOP20_LATE_MARK_FROZEN_TARGET")
        rows = db.execute("SELECT day,status FROM sessions ORDER BY day").fetchall()
        expected = [(value, "COMPLETE") for value in completed]
        require(rows in (expected, [*expected, (day, "COMPLETE")]), "TOP20_LATE_MARK_DB_SEQUENCE")
        raw, previous_input = db.execute(
            "SELECT result,input_payload FROM sessions WHERE day=?", (previous,),
        ).fetchone()
    prior, prior_market = json.loads(raw), json.loads(previous_input)
    require(prior == paper.read(root / "sessions" / (previous + ".json"))
            and prior_market["trading_day"] == previous and prior["net_asset_value"] is not None,
            "TOP20_LATE_MARK_PRIOR_CLOSE")
    holdings = prior["holdings"]
    cash = Decimal(prior["cash"])
    prior_nav = cash + sum(
        Decimal(prior_market["securities"][symbol]["raw_close"]) * shares
        for symbol, shares in holdings.items()
    )
    require(prior_nav == Decimal(prior["net_asset_value"]), "TOP20_LATE_MARK_PRIOR_NAV")

    shared = Path(config["shared_daily_root"])
    bundle = paper.latest_bundle(shared)
    require(bundle and bundle["history_sessions"][-1] == day
            and Path(bundle["root"]).resolve().is_relative_to((shared / "snapshots" / day).resolve()),
            "TOP20_LATE_MARK_SHARED_BUNDLE")
    observed = datetime.fromisoformat(bundle["observed_at"])
    require(observed.astimezone(paper.ZONE).date().isoformat() > day,
            "TOP20_LATE_MARK_LATE_OBSERVATION_REQUIRED")
    market, evidence = paper.market_from_bundle(
        bundle, day, calendar, config["universe"], late_mark_target=target,
    )
    invalid = sorted(symbol for symbol in holdings if symbol not in market.securities
                     or market.securities[symbol].corporate_action_clear is not True)
    require(not invalid, "TOP20_LATE_MARK_HELD_MARKS_REQUIRE_RECONCILIATION:" + ",".join(invalid))
    for symbol in holdings:
        shard = Path(bundle["root"]) / evidence[symbol]["file"]
        frame = pd.read_parquet(shard, columns=["date", "close", "raw_valid"])
        reference = frame.loc[frame["date"].eq(previous)]
        require(len(reference) == 1 and reference.iloc[0]["raw_valid"]
                and Decimal(str(reference.iloc[0]["close"]))
                == Decimal(prior_market["securities"][symbol]["raw_close"]),
                "TOP20_LATE_MARK_PRIOR_QUOTE_CHANGED:" + symbol)
    nav = cash + sum(market.securities[symbol].raw_close * shares for symbol, shares in holdings.items())
    plan = {
        "schema_version": "qtrade.top20-late-mark.v1",
        "session": day,
        "prior_session": previous,
        "account_id": config["account_id"],
        "profile_id": config["profile_id"],
        "config_sha256": paper.file_hash(config_path),
        "state_sha256": paper.file_hash(state_path),
        "target_id": target.identity,
        "target_sha256": paper.file_hash(target_path),
        "target_frozen_at": frozen[1],
        "source_manifest_sha256": market.market_evidence,
        "observed_at": market.observed_at.isoformat(),
        "prior_result_sha256": sha256(raw.encode()).hexdigest(),
        "cash_cny": str(cash),
        "holdings": holdings,
        "prior_quotes_verified": len(holdings),
        "prior_nav_cny": str(prior_nav),
        "nav_cny": str(nav),
        "net_pnl_cny": str(nav - prior_nav),
        "orders": 0,
        "fills": 0,
        "live_trading_enabled": False,
    }
    return plan, bundle, target, market, evidence


def check_result(result, plan):
    require(result["status"] == "PAPER_MARK_ONLY" and result["target_id"] == plan["target_id"]
            and result["session"] == plan["session"]
            and datetime.fromisoformat(result["observed_at"]) == datetime.fromisoformat(plan["observed_at"])
            and result["market_evidence"] == plan["source_manifest_sha256"]
            and result["holdings"] == plan["holdings"] and Decimal(result["cash"]) == Decimal(plan["cash_cny"])
            and result["net_asset_value"] is not None
            and Decimal(result["net_asset_value"]) == Decimal(plan["nav_cny"])
            and not result["orders"] and not result["fills"] and result["LIVE_TRADING_ENABLED"] is False,
            "TOP20_LATE_MARK_REHEARSAL_OR_LEDGER_MISMATCH")


def rehearse(root, target, market, plan):
    config = paper.read(root / "config.json")
    with TemporaryDirectory(prefix="qtrade-top20-late-mark-") as path:
        copy = Path(path)
        runtime = copy / "ledger"
        runtime.mkdir()
        for name in ("forward.sqlite", "operations.sqlite"):
            source = Path(config["runtime_root"]) / name
            with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as inbound:
                with closing(sqlite3.connect(runtime / name)) as outbound:
                    inbound.backup(outbound)
        copytree(root / "sessions", copy / "sessions")
        paper.once(copy / "state.json", paper.read(root / "state.json"))
        paper.once(copy / "config.json", {**config, "runtime_root": str(runtime)})
        account = paper.DailyTop20Paper(copy, actor="top20-late-mark-isolated-rehearsal")
        try:
            check_result(account.book.observe(target, market), plan)
        finally:
            account.book.db.close()


def apply(root, day, lock, lock_inode, actor, expected_pin):
    import fcntl

    with lock.open("r+b") as stream:
        require(os.fstat(stream.fileno()).st_ino == lock_inode, "TOP20_LATE_MARK_WRITER_LOCK_CHANGED")
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, bundle, target, market, evidence = review(root, day)
        require(paper.digest(plan) == expected_pin, "TOP20_LATE_MARK_APPROVED_PLAN_CHANGED")
        rehearse(root, target, market, plan)
        account = paper.DailyTop20Paper(root, actor=actor)
        try:
            result = account.record_observed_close(day, bundle, target, market, evidence)
            check_result(result, plan)
            receipt = {
                **plan,
                "state": "LATE_MARK_ONLY_RECONCILED",
                "plan_sha256": expected_pin,
                "actor": actor,
                "booked_at": datetime.now(UTC).isoformat(),
            }
            paper.once(root / "sessions" / (day + "-late-reconciliation.json"), receipt)
            account.phase = "WAITING_NEXT_SIGNAL"
            account.publish_status()
            return receipt
        finally:
            account.book.db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--plan-sha256")
    parser.add_argument("--writer-lock", type=Path)
    parser.add_argument("--writer-lock-inode", type=int)
    parser.add_argument("--actor")
    args = parser.parse_args()
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "TOP20_LATE_MARK_LIVE")
    root = args.root.resolve(strict=True)
    if args.apply:
        if not (args.actor and args.actor.strip() and args.plan_sha256 and args.writer_lock
                and args.writer_lock_inode):
            parser.error("apply requires the reviewed plan, native writer lock and explicit actor")
        result = apply(root, args.session, args.writer_lock.resolve(strict=True),
                       args.writer_lock_inode, args.actor, args.plan_sha256)
    else:
        plan, _, _, _, _ = review(root, args.session)
        result = {**plan, "state": "REVIEWED_LATE_MARK_ONLY", "plan_sha256": paper.digest(plan)}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
