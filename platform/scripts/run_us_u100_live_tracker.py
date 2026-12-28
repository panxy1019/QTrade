"""CLI runner for Clean US $100,000 U100 Short-Term Quant Paper Pool (`LIVE_TRADING_ENABLED=false`).

Modes:
  --mode scan : Refresh 107-ticker U100 daily panel, compute tonight's strict T-1 U100_ST_Top8_3d_TrendGLD plan
  --mode live : Run 3-second real-time read-only paper tracking on clean $100,000.00 ledger
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from qtrade.research.strategy_optimization import assert_simulation_safety
from qtrade.research.us_quant_engine import fetch_us_live_quotes_with_vwap
from qtrade.research.us_u100_shortterm_engine import (
    USU100CleanPaperEngine,
    USU100ShortTermConfig,
    compute_us_u100_shortterm_plan,
)

ET_TZ = timezone(timedelta(hours=-5))
BJT_TZ = timezone(timedelta(hours=8))


def main() -> None:
    assert_simulation_safety()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("scan", "live"), default="scan")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runtime/us_live/cache",
    )
    parser.add_argument(
        "--pool-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runtime/paper_live_env/us_100k",
    )
    parser.add_argument("--poll-seconds", type=int, default=3)
    parser.add_argument("--max-polls", type=int, default=0)
    parser.add_argument("--no-refresh-daily", action="store_true")
    args = parser.parse_args()

    args.pool_dir.mkdir(parents=True, exist_ok=True)
    plan_path = args.pool_dir / "latest_plan.json"
    ledger_path = args.pool_dir / "ledger.json"
    cfg = USU100ShortTermConfig()
    eng = USU100CleanPaperEngine(ledger_path, cfg)

    if args.mode == "scan":
        held_longs = [
            p["ticker"]
            for p in eng.state.get("open_positions", [])
            if int(p.get("shares", 0)) > 0 and p["ticker"] not in ("QQQ", "SPY", "GLD")
        ]
        plan = compute_us_u100_shortterm_plan(
            cache_dir=args.cache_dir,
            cfg=cfg,
            current_held_longs=held_longs,
            refresh_daily=not args.no_refresh_daily,
            fetch_live_hf=True,
            fetch_earnings_shield=True,
        )
        plan_path.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        # Also initialize clean $100,000 ledger on disk if not created yet
        eng.state["regime"] = plan["regime"]
        eng.save()
        print(f"=== US $100k U100 Short-Term Plan Frozen ({plan['signal_date']}) ===")
        print(
            f"Strategy : {plan['strategy_id']} | Universe: {plan['universe_size']} stocks | HF: {plan['hf_source']}"
        )
        rd = plan["regime_diagnostics"]
        print(
            f"Regime   : {plan['regime']} (QQQ={rd['qqq_close']} MA20={rd['qqq_ma20']} MA60={rd['qqq_ma60']} | "
            f"GLD={rd['gld_close']} up={rd['gold_uptrend']})"
        )
        print(f"Shielded : {plan['earn_shield_skipped']}")
        print(f"Targets  : {plan['target_weights']}")
        print(f"Saved    -> {plan_path} & {ledger_path}")
        return

    if not plan_path.is_file():
        raise FileNotFoundError(f"Run --mode scan first: missing {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    print(
        f"Starting Clean US $100k U100 Short-Term 3s Live Tracker (LIVE_TRADING_ENABLED=false) -> {ledger_path}"
    )
    polls = 0
    while True:
        tickers = sorted(
            set(plan.get("target_weights", {}).keys())
            | {p["ticker"] for p in eng.state.get("open_positions", [])}
            | {"QQQ", "SPY", "GLD"}
        )
        quotes = fetch_us_live_quotes_with_vwap(tickers)
        now_et = datetime.now(ET_TZ)
        st = eng.step_live(
            plan=plan,
            quotes=quotes,
            session_date_et=now_et.strftime("%Y-%m-%d"),
            et_hhmm=now_et.strftime("%H%M"),
        )
        bjt = datetime.now(BJT_TZ).strftime("%H:%M:%S")
        print(
            f"[{bjt} BJT | {st['regime']}] US_100k NAV=${st['nav_usd']:,.2f} "
            f"({st['total_pnl_usd']:+,.2f} / {st['total_return_pct']:+.2f}%) "
            f"QQQ:{st['qqq_chg_pct']:+.2f}% SPY:{st['spy_chg_pct']:+.2f}% GLD:{st['gld_chg_pct']:+.2f}% "
            f"NetEq:{st['net_equity_exposure'] * 100:+.1f}% Pos:{len(st['open_positions'])}",
            flush=True,
        )
        polls += 1
        if args.max_polls > 0 and polls >= args.max_polls:
            break
        if now_et.strftime("%H%M") >= "1606":
            print(
                "US Regular Session closed (16:06 ET). Incrementing session counter & exiting cleanly."
            )
            eng.state["sessions_since_rebalance"] = (
                int(eng.state.get("sessions_since_rebalance", 0)) + 1
            )
            eng.save()
            break
        time.sleep(max(1, args.poll_seconds))


if __name__ == "__main__":
    main()
