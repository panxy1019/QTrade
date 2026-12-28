"""CLI runner for Clean A-Share Dual-Pool Paper Tracking (¥1,000,000 + ¥50,000, LIVE_TRADING=false).

Modes:
  --mode scan : Compute next-open frozen plans for BOTH A-share 100w & 5w clean pools
  --mode live : Run 3-second real-time Exec_v5d paper tracker on BOTH A-share 100w & 5w clean pools
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from qtrade.research.ashare_dual_pool_engine import (
    CN_5W_CFG,
    CN_100W_CFG,
    AShareCleanPoolPaperEngine,
    compute_ashare_dual_pool_plans,
    fetch_ashare_tencent_quotes,
)
from qtrade.research.gcs_object_store import GCSResearchStore
from qtrade.research.strategy_optimization import assert_simulation_safety

BJT_TZ = timezone(timedelta(hours=8))


def main() -> None:
    assert_simulation_safety()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("scan", "live"), default="scan")
    parser.add_argument(
        "--opt-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runtime/opt_backtest",
    )
    parser.add_argument(
        "--pools-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runtime/paper_live_env",
    )
    parser.add_argument("--poll-seconds", type=int, default=3)
    parser.add_argument("--max-polls", type=int, default=0)
    args = parser.parse_args()

    p100_dir = args.pools_root / "cn_100w"
    p5_dir = args.pools_root / "cn_5w"
    p100_dir.mkdir(parents=True, exist_ok=True)
    p5_dir.mkdir(parents=True, exist_ok=True)

    plan_path = args.pools_root / "cn_dual_latest_plan.json"
    l100_path = p100_dir / "ledger.json"
    l5_path = p5_dir / "ledger.json"

    eng100 = AShareCleanPoolPaperEngine(l100_path, CN_100W_CFG)
    eng5 = AShareCleanPoolPaperEngine(l5_path, CN_5W_CFG)

    if args.mode == "scan":
        store = GCSResearchStore.create_local_mirror(
            mirror_root=args.opt_dir / "gcs_mirror",
            bucket_name="qtrade-local-mirror",
            prefix="qtrade_research",
            writable=False,
        )
        stock_df, _ = store.load_live_panel_if_exists("ashare_bundle_2759_daily")
        pit_df, _ = store.load_live_panel_if_exists("external_sw_pit_industry_hist")
        if stock_df is None:
            raise FileNotFoundError("Missing cached ashare_bundle_2759_daily panel")
        plan = compute_ashare_dual_pool_plans(
            stock_df=stock_df,
            scores_parquet_path=args.opt_dir / "cached_multicycle_scores_2020_2026.parquet",
            pit_df=pit_df,
            state_100w=eng100.state,
            state_5w=eng5.state,
        )
        plan_path.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        eng100.save()
        eng5.save()
        print(f"=== A-Share Dual-Pool Plans Frozen (signal={plan['signal_date']}) ===")
        for key in ("cn_100w", "cn_5w"):
            pp = plan["pools"][key]
            etf_t = pp.get("target_defensive_etf") or {}
            print(
                f"\n[{pp['display_name']}] ({pp['strategy_id']}) | regime={pp['regime']} | "
                f"bond_etf={etf_t.get('symbol', '')}:{float(etf_t.get('target_weight', 0.0)) * 100:.1f}%"
            )
            print(
                f"  Planned Sells ({len(pp['planned_sells'])}): {[x['symbol'] for x in pp['planned_sells']]} | "
                f"Decoupled Risk Sells ({len(pp.get('decoupled_risk_sells', []))}) / Buys ({len(pp.get('decoupled_risk_buys', []))})"
            )
            print(f"  Planned Buys  ({len(pp['planned_buys'])}):")
            for b in pp["planned_buys"][:10]:
                print(
                    f"    {b['symbol']} {b['name']:<8} [{b['industry']:<6}] "
                    f"qty={b['quantity']:>6} @ {b['ref_close']:>6.2f} "
                    f"(¥{b['est_notional_cny']:>8,.0f} / {b['target_weight'] * 100:4.1f}%)"
                )
            if len(pp["planned_buys"]) > 10:
                print(f"    ... (+{len(pp['planned_buys']) - 10} more)")
        print(f"\nSaved -> {plan_path}")
        return

    if not plan_path.is_file():
        raise FileNotFoundError(f"Run --mode scan first: missing {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    print("Starting Clean A-Share Dual-Pool 3s Real-Time Tracker (LIVE_TRADING_ENABLED=false)")
    polls = 0
    while True:
        now_cn = datetime.now(BJT_TZ)
        d_str = now_cn.strftime("%Y-%m-%d")
        hhmm = now_cn.strftime("%H%M")
        syms = sorted(
            {
                x["symbol"]
                for x in plan["pools"]["cn_100w"]["planned_buys"]
                + plan["pools"]["cn_100w"]["planned_sells"]
                + plan["pools"]["cn_100w"].get("decoupled_risk_buys", [])
                + plan["pools"]["cn_100w"].get("decoupled_risk_sells", [])
            }
            | {
                x["symbol"]
                for x in plan["pools"]["cn_5w"]["planned_buys"]
                + plan["pools"]["cn_5w"]["planned_sells"]
                + plan["pools"]["cn_5w"].get("decoupled_risk_buys", [])
                + plan["pools"]["cn_5w"].get("decoupled_risk_sells", [])
            }
            | {p["symbol"] for p in eng100.state.get("open_positions", [])}
            | {p["symbol"] for p in eng5.state.get("open_positions", [])}
            | {"sh000300", "sh000001", CN_100W_CFG.bond_etf_symbol, CN_5W_CFG.bond_etf_symbol}
        )
        quotes = fetch_ashare_tencent_quotes(syms)
        st100 = eng100.step_live(
            pool_plan=plan["pools"]["cn_100w"], quotes=quotes, session_date_cn=d_str, bjt_hhmm=hhmm
        )
        st5 = eng5.step_live(
            pool_plan=plan["pools"]["cn_5w"], quotes=quotes, session_date_cn=d_str, bjt_hhmm=hhmm
        )
        csi = quotes.get("sh000300", {}).get("chg_pct", 0.0)
        print(
            f"[{now_cn.strftime('%H:%M:%S')} BJT] "
            f"CN100w=¥{st100['nav_cny']:,.2f} ({st100['total_return_pct']:+.2f}%, pos={len(st100['open_positions'])}) | "
            f"CN5w=¥{st5['nav_cny']:,.2f} ({st5['total_return_pct']:+.2f}%, pos={len(st5['open_positions'])}) | "
            f"CSI300:{csi:+.2f}%",
            flush=True,
        )
        polls += 1
        if args.max_polls > 0 and polls >= args.max_polls:
            break
        if hhmm >= "1505":
            print("A-share session closed (15:05 BJT). Rolling T+1 & settling EOD cleanly.")
            eng100.settle_end_of_day(d_str)
            eng5.settle_end_of_day(d_str)
            break
        time.sleep(max(1, args.poll_seconds))


if __name__ == "__main__":
    main()
