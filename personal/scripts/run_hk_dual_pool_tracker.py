"""CLI runner for Clean HK Dual-Pool Paper Tracking (HK$1,000,000 + HK$50,000, 1s r_hk live).

Modes:
  --mode scan : Refresh HK daily bars, freeze next-open plans for BOTH HK 100w & HK 5w pools
  --mode live : Run 3-second real-time read-only paper tracking (1s r_hk quotes, LIVE_TRADING_ENABLED=false)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from qtrade.research.hk_dual_pool_engine import (
    HK_5W_CFG,
    HK_100W_CFG,
    HKCleanPoolPaperEngine,
    compute_hk_dual_pool_plans,
    poll_hk_dual_pools_once,
)
from qtrade.research.strategy_optimization import assert_simulation_safety

HK_TZ = timezone(timedelta(hours=8))


def main() -> None:
    assert_simulation_safety()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("scan", "live"), default="scan")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runtime/hk_live/cache",
    )
    parser.add_argument(
        "--pools-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runtime/paper_live_env",
    )
    parser.add_argument("--poll-seconds", type=int, default=3)
    parser.add_argument("--max-polls", type=int, default=0)
    parser.add_argument("--no-refresh-daily", action="store_true")
    args = parser.parse_args()

    p100_dir = args.pools_root / "hk_100w"
    p5_dir = args.pools_root / "hk_5w"
    p100_dir.mkdir(parents=True, exist_ok=True)
    p5_dir.mkdir(parents=True, exist_ok=True)

    plan_path = args.pools_root / "hk_dual_latest_plan.json"
    l100_path = p100_dir / "ledger.json"
    l5_path = p5_dir / "ledger.json"

    eng100 = HKCleanPoolPaperEngine(l100_path, HK_100W_CFG)
    eng5 = HKCleanPoolPaperEngine(l5_path, HK_5W_CFG)

    if args.mode == "scan":
        held100 = [p["ticker"] for p in eng100.state.get("open_positions", [])]
        held5 = [p["ticker"] for p in eng5.state.get("open_positions", [])]
        plan = compute_hk_dual_pool_plans(
            cache_dir=args.cache_dir,
            held_100w=held100,
            held_5w=held5,
            nav_100w=float(eng100.state.get("nav_hkd", 1_000_000.0)),
            nav_5w=float(eng5.state.get("nav_hkd", 50_000.0)),
            refresh_daily=not args.no_refresh_daily,
        )
        plan_path.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        eng100.state["regime"] = plan["regime"]
        eng5.state["regime"] = plan["regime"]
        eng100.save()
        eng5.save()
        print(f"=== HK Dual-Pool Plans Frozen ({plan['signal_date']} | {plan['regime']}) ===")
        for key in ("hk_100w", "hk_5w"):
            pp = plan["pools"][key]
            print(f"\n[{pp['display_name']}] ({pp['strategy_id']})")
            for row in pp["planned_allocations"]:
                print(
                    f"  {row['ticker']:<8} {row['name']:<10} [{row['sector']:<14}] "
                    f"w={row['target_weight'] * 100:5.1f}% | lot={row['lot_size']:>4} "
                    f"px={row['last_close']:>7.3f} | est={row['est_shares']:>7}sh (HK${row['est_notional_hkd']:>9,.1f})"
                )
        print(f"\nSaved -> {plan_path}")
        return

    if not plan_path.is_file():
        raise FileNotFoundError(f"Run --mode scan first: missing {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    print(
        "Starting Clean HK Dual-Pool 3s Real-Time Tracker (r_hk 1s feed, LIVE_TRADING_ENABLED=false)"
    )
    polls = 0
    while True:
        st100, st5 = poll_hk_dual_pools_once(
            plan=plan, ledger_100w_path=l100_path, ledger_5w_path=l5_path
        )
        now_hk = datetime.now(HK_TZ)
        print(
            f"[{now_hk.strftime('%H:%M:%S')} HKT | {st100['regime']}] "
            f"HK100w=HK${st100['nav_hkd']:,.2f} ({st100['total_return_pct']:+.2f}%) | "
            f"HK5w=HK${st5['nav_hkd']:,.2f} ({st5['total_return_pct']:+.2f}%) | "
            f"HSI:{st100['hsi_2800_chg_pct']:+.2f}% HSTECH:{st100['hstech_3033_chg_pct']:+.2f}%",
            flush=True,
        )
        polls += 1
        if args.max_polls > 0 and polls >= args.max_polls:
            break
        if now_hk.strftime("%H%M") >= "1612":
            print("HK Session closed (16:12 HKT). Incrementing session counters & exiting cleanly.")
            for p_eng in (
                HKCleanPoolPaperEngine(l100_path, HK_100W_CFG),
                HKCleanPoolPaperEngine(l5_path, HK_5W_CFG),
            ):
                p_eng.state["sessions_since_rebalance"] = (
                    int(p_eng.state.get("sessions_since_rebalance", 0)) + 1
                )
                p_eng.save()
            break
        time.sleep(max(1, args.poll_seconds))


if __name__ == "__main__":
    main()
