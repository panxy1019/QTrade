"""Single-Shot Idempotent 5-Pool Clean Cloud Checkpoint Runner for GitHub Actions ($0/month).

Strictly enforces `LIVE_TRADING_ENABLED=false` (read-only paper simulation only) and operates
exclusively on the isolated `platform/runtime/paper_live_env/` 5-pool environment:
  - US $100k   (`us_100k`) : `US_U100_ST_Top8_3d_InstCore_HFExt3_CC82_SM20_GLD45_BullDip75_DRDB13`
  - CN ¥100w   (`cn_100w`) : `CN100w_Top20_8d_Drop2_A36MM_DB60bm07_EMA3_CSB50_65_Bond511090_L2P50`
  - CN ¥5w     (`cn_5w`)   : `CN5w_Top7_8d_Drop1_A36A48_ST20_EMA3_SMP275_VCdv10_CSB75_70_Bond511090_L2P50`
  - HK HK$100w (`hk_100w`) : `HK100w_BI50_DB30_MDD120_12_Top5_8d_Drop2_ConvSqrt_BM7552S50_Vol32_TNX5_SB10_GLD2025`
  - HK HK$5w   (`hk_5w`)   : `HK5w_BI40_DB30_MDD120_12_AffordTop4_8d_Drop2_BM7552S50_Vol32_TNX5_SB10_GLD2025`

Every checkpoint finishes by updating:
  1) `platform/runtime/paper_live_env/dashboard_snapshot.json` (synced to Cloudflare KV)
  2) `LIVE_DASHBOARD.md` at repository root
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from qtrade.research.ashare_dual_pool_engine import (
    CN_5W_CFG,
    CN_100W_CFG,
    AShareCleanPoolPaperEngine,
    compute_ashare_dual_pool_plans,
    fetch_ashare_tencent_quotes,
    refresh_ashare_cloud_waterfall_plan,
)
from qtrade.research.gcs_object_store import GCSResearchStore
from qtrade.research.hk_dual_pool_engine import (
    HK_5W_CFG,
    HK_100W_CFG,
    HKCleanPoolPaperEngine,
    compute_hk_dual_pool_plans,
    poll_hk_dual_pools_once,
)
from qtrade.research.hk_quant_engine import fetch_hk_live_quotes_with_vwap
from qtrade.research.strategy_optimization import assert_simulation_safety
from qtrade.research.us_quant_engine import fetch_us_live_quotes_with_vwap
from qtrade.research.us_u100_shortterm_engine import (
    USU100CleanPaperEngine,
    USU100ShortTermConfig,
    compute_us_u100_shortterm_plan,
)

NY_TZ = ZoneInfo("America/New_York")
BJT_TZ = ZoneInfo("Asia/Shanghai")
HK_TZ = ZoneInfo("Asia/Hong_Kong")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def extract_quote_date(quote_ts: str | None) -> str:
    """Normalize exchange quote_ts ('2026-12-24 13:00:00', '2026/12/24 11:59:59', '20261225161409') -> 'YYYY-MM-DD'."""
    if not quote_ts:
        return ""
    digits = "".join(ch for ch in str(quote_ts) if ch.isdigit())
    if len(digits) < 8:
        return ""
    return f"{digits[0:4]}-{digits[4:6]}-{digits[6:8]}"


def is_market_session_active(
    quotes: dict[str, dict[str, Any]],
    benchmark_keys: tuple[str, ...],
    expected_date: str,
) -> tuple[bool, str]:
    """Exchange-truth holiday/closure guard using live benchmark quote timestamps.

    Returns (True, quote_date) only if at least one benchmark quote carries today's exchange
    session date `expected_date`, preventing holiday fills & bogus EOD session increments
    on stale prior-session quotes (Christmas, New Year, Spring Festival, HK typhoons, etc.).
    """
    seen_dates: list[str] = []
    for key in benchmark_keys:
        q = quotes.get(key)
        if isinstance(q, dict):
            qd = extract_quote_date(q.get("quote_ts"))
            if qd:
                seen_dates.append(qd)
                if qd == expected_date:
                    return True, qd
    latest_seen = max(seen_dates) if seen_dates else "unavailable"
    return False, latest_seen


def run_us_step(repo_root: Path, *, postclose: bool = False) -> dict[str, Any]:
    """Run one idempotent US $100k U100 checkpoint (open fill, anti-gap, MTM, or post-close)."""
    assert_simulation_safety()
    paper_dir = repo_root / "platform/runtime/paper_live_env"
    pool_dir = paper_dir / "us_100k"
    cache_dir = repo_root / "platform/runtime/us_live/cache"
    plan_path = pool_dir / "latest_plan.json"
    ledger_path = pool_dir / "ledger.json"

    cfg = USU100ShortTermConfig()
    eng = USU100CleanPaperEngine(ledger_path, cfg)

    if not plan_path.is_file():
        held_longs = [
            p["ticker"]
            for p in eng.state.get("open_positions", [])
            if int(p.get("shares", 0)) > 0 and p["ticker"] not in ("QQQ", "SPY", "GLD")
        ]
        plan = compute_us_u100_shortterm_plan(
            cache_dir=cache_dir,
            cfg=cfg,
            current_held_longs=held_longs,
            refresh_daily=True,
            fetch_live_hf=True,
            fetch_earnings_shield=True,
        )
        _write_json_atomic(plan_path, plan)
    else:
        plan = _read_json(plan_path)

    tickers = sorted(
        set(plan.get("target_weights", {}).keys())
        | {p["ticker"] for p in eng.state.get("open_positions", [])}
        | {"QQQ", "SPY", "GLD"}
    )
    quotes = fetch_us_live_quotes_with_vwap(tickers)
    now_ny = datetime.now(NY_TZ)
    session_date_et = now_ny.strftime("%Y-%m-%d")
    real_et_hhmm = now_ny.strftime("%H%M")
    next_plan_date = str(plan.get("signal_date", ""))

    us_open, us_quote_date = is_market_session_active(quotes, ("QQQ", "SPY"), session_date_et)
    if not us_open:
        print(
            f"[US holiday/closed guard] Market closed on {session_date_et} "
            f"(latest benchmark quote_ts={us_quote_date}); skipping step_live & postclose."
        )
        return {
            "ledger": eng.state,
            "next_plan_date": next_plan_date,
            "skipped_closed_market": True,
            "benchmark_quote_date": us_quote_date,
        }

    st = eng.step_live(
        plan=plan,
        quotes=quotes,
        session_date_et=session_date_et,
        et_hhmm=real_et_hhmm,
    )

    if postclose and now_ny.weekday() < 5 and real_et_hhmm >= "1600":
        st = eng.settle_end_of_day(session_date_et, et_hhmm=real_et_hhmm)
        held_longs = [
            p["ticker"]
            for p in eng.state.get("open_positions", [])
            if int(p.get("shares", 0)) > 0 and p["ticker"] not in ("QQQ", "SPY", "GLD")
        ]
        next_plan = compute_us_u100_shortterm_plan(
            cache_dir=cache_dir,
            cfg=cfg,
            current_held_longs=held_longs,
            refresh_daily=True,
            fetch_live_hf=True,
            fetch_earnings_shield=True,
        )
        _write_json_atomic(plan_path, next_plan)
        eng.state["next_plan_regime"] = next_plan["regime"]
        if not eng.state.get("active_regime"):
            reb_hist = eng.state.get("rebalance_history") or []
            eng.state["active_regime"] = (
                str(reb_hist[-1]["regime"])
                if reb_hist and reb_hist[-1].get("regime")
                else str(eng.state.get("regime", next_plan["regime"]))
            )
            eng.state["regime"] = eng.state["active_regime"]
        eng.save()
        next_plan_date = str(next_plan.get("signal_date", ""))

    return {"ledger": st, "next_plan_date": next_plan_date}


def run_hk_step(repo_root: Path, *, postclose: bool = False) -> dict[str, Any]:
    """Run one idempotent HK dual-pool (HK$100w + HK$5w) checkpoint."""
    assert_simulation_safety()
    paper_dir = repo_root / "platform/runtime/paper_live_env"
    cache_dir = repo_root / "platform/runtime/hk_live/cache"
    plan_path = paper_dir / "hk_dual_latest_plan.json"
    l100_path = paper_dir / "hk_100w/ledger.json"
    l5_path = paper_dir / "hk_5w/ledger.json"

    eng100 = HKCleanPoolPaperEngine(l100_path, HK_100W_CFG)
    eng5 = HKCleanPoolPaperEngine(l5_path, HK_5W_CFG)

    if not plan_path.is_file():
        plan = compute_hk_dual_pool_plans(
            cache_dir=cache_dir,
            held_100w=[p["ticker"] for p in eng100.state.get("open_positions", [])],
            held_5w=[p["ticker"] for p in eng5.state.get("open_positions", [])],
            nav_100w=float(eng100.state.get("nav_hkd", 1_000_000.0)),
            nav_5w=float(eng5.state.get("nav_hkd", 50_000.0)),
            refresh_daily=True,
        )
        _write_json_atomic(plan_path, plan)
    else:
        plan = _read_json(plan_path)

    now_hk = datetime.now(HK_TZ)
    today_hk = now_hk.strftime("%Y-%m-%d")
    real_hk_hhmm = now_hk.strftime("%H%M")
    next_plan_date = str(plan.get("signal_date", ""))

    hk_bm_quotes = fetch_hk_live_quotes_with_vwap(["2800.HK", "3033.HK"], prefer_yahoo=False)
    hk_open, hk_quote_date = is_market_session_active(
        hk_bm_quotes, ("2800.HK", "3033.HK"), today_hk
    )
    if not hk_open:
        print(
            f"[HK holiday/closed guard] Market closed on {today_hk} "
            f"(latest benchmark quote_ts={hk_quote_date}); skipping tick & postclose."
        )
        return {
            "hk_100w": eng100.state,
            "hk_5w": eng5.state,
            "next_plan_date": next_plan_date,
            "skipped_closed_market": True,
            "benchmark_quote_date": hk_quote_date,
        }

    st100, st5 = poll_hk_dual_pools_once(
        plan=plan, ledger_100w_path=l100_path, ledger_5w_path=l5_path
    )

    if postclose and now_hk.weekday() < 5 and real_hk_hhmm >= "1600":
        eng100 = HKCleanPoolPaperEngine(l100_path, HK_100W_CFG)
        eng5 = HKCleanPoolPaperEngine(l5_path, HK_5W_CFG)
        st100 = eng100.settle_end_of_day(today_hk, hk_hhmm=real_hk_hhmm)
        st5 = eng5.settle_end_of_day(today_hk, hk_hhmm=real_hk_hhmm)
        next_plan = compute_hk_dual_pool_plans(
            cache_dir=cache_dir,
            held_100w=[p["ticker"] for p in eng100.state.get("open_positions", [])],
            held_5w=[p["ticker"] for p in eng5.state.get("open_positions", [])],
            nav_100w=float(eng100.state.get("nav_hkd", 1_000_000.0)),
            nav_5w=float(eng5.state.get("nav_hkd", 50_000.0)),
            refresh_daily=True,
        )
        _write_json_atomic(plan_path, next_plan)
        for eng_i in (eng100, eng5):
            eng_i.state["next_plan_regime"] = next_plan["regime"]
            if not eng_i.state.get("active_regime"):
                reb_hist = eng_i.state.get("rebalance_history") or []
                eng_i.state["active_regime"] = (
                    str(reb_hist[-1]["regime"])
                    if reb_hist and reb_hist[-1].get("regime")
                    else str(eng_i.state.get("regime", next_plan["regime"]))
                )
                eng_i.state["regime"] = eng_i.state["active_regime"]
            eng_i.save()
        next_plan_date = str(next_plan.get("signal_date", ""))

    return {"hk_100w": st100, "hk_5w": st5, "next_plan_date": next_plan_date}


def run_cn_step(repo_root: Path, *, postclose: bool = False) -> dict[str, Any]:
    """Run one idempotent A-share dual-pool (¥100w + ¥5w) checkpoint."""
    assert_simulation_safety()
    paper_dir = repo_root / "platform/runtime/paper_live_env"
    opt_dir = repo_root / "platform/runtime/opt_backtest"
    plan_path = paper_dir / "cn_dual_latest_plan.json"
    l100_path = paper_dir / "cn_100w/ledger.json"
    l5_path = paper_dir / "cn_5w/ledger.json"

    eng100 = AShareCleanPoolPaperEngine(l100_path, CN_100W_CFG)
    eng5 = AShareCleanPoolPaperEngine(l5_path, CN_5W_CFG)
    plan = _read_json(plan_path)
    if not plan or "pools" not in plan:
        raise FileNotFoundError(f"Missing frozen A-share dual-pool plan: {plan_path}")

    now_cn = datetime.now(BJT_TZ)
    d_str = now_cn.strftime("%Y-%m-%d")
    real_cn_hhmm = now_cn.strftime("%H%M")

    syms = sorted(
        {
            x["symbol"]
            for x in plan["pools"]["cn_100w"].get("planned_buys", [])
            + plan["pools"]["cn_100w"].get("planned_sells", [])
            + plan["pools"]["cn_100w"].get("decoupled_risk_buys", [])
            + plan["pools"]["cn_100w"].get("decoupled_risk_sells", [])
        }
        | {
            x["symbol"]
            for x in plan["pools"]["cn_5w"].get("planned_buys", [])
            + plan["pools"]["cn_5w"].get("planned_sells", [])
            + plan["pools"]["cn_5w"].get("decoupled_risk_buys", [])
            + plan["pools"]["cn_5w"].get("decoupled_risk_sells", [])
        }
        | {p["symbol"] for p in eng100.state.get("open_positions", [])}
        | {p["symbol"] for p in eng5.state.get("open_positions", [])}
        | {"sh000300", "sh000001", CN_100W_CFG.bond_etf_symbol, CN_5W_CFG.bond_etf_symbol}
    )
    quotes = fetch_ashare_tencent_quotes(syms)
    cn_open, cn_quote_date = is_market_session_active(
        quotes, ("sh000300", "sh000001"), d_str
    )
    if not cn_open:
        print(
            f"[CN holiday/closed guard] Market closed on {d_str} "
            f"(latest benchmark quote_ts={cn_quote_date}); skipping tick & postclose."
        )
        return {
            "cn_100w": eng100.state,
            "cn_5w": eng5.state,
            "rescanned": False,
            "waterfall_monitor": {},
            "skipped_closed_market": True,
            "benchmark_quote_date": cn_quote_date,
        }

    st100 = eng100.step_live(
        pool_plan=plan["pools"]["cn_100w"], quotes=quotes, session_date_cn=d_str, bjt_hhmm=real_cn_hhmm
    )
    st5 = eng5.step_live(
        pool_plan=plan["pools"]["cn_5w"], quotes=quotes, session_date_cn=d_str, bjt_hhmm=real_cn_hhmm
    )

    rescanned = False
    waterfall_meta: dict[str, Any] = {}
    if postclose and now_cn.weekday() < 5 and real_cn_hhmm >= "1500":
        st100 = eng100.settle_end_of_day(d_str, bjt_hhmm=real_cn_hhmm)
        st5 = eng5.settle_end_of_day(d_str, bjt_hhmm=real_cn_hhmm)
        scores_p = opt_dir / "cached_multicycle_scores_2020_2026.parquet"
        mirror_p = opt_dir / "gcs_mirror"
        if scores_p.is_file() and mirror_p.is_dir():
            store = GCSResearchStore.create_local_mirror(
                mirror_root=mirror_p,
                bucket_name="qtrade-local-mirror",
                prefix="qtrade_research",
                writable=False,
            )
            stock_df, _ = store.load_live_panel_if_exists("ashare_bundle_2759_daily")
            pit_df, _ = store.load_live_panel_if_exists("external_sw_pit_industry_hist")
            if stock_df is not None:
                next_plan = compute_ashare_dual_pool_plans(
                    stock_df=stock_df,
                    scores_parquet_path=scores_p,
                    pit_df=pit_df,
                    state_100w=eng100.state,
                    state_5w=eng5.state,
                )
                _write_json_atomic(plan_path, next_plan)
                eng100.state["next_plan_regime"] = next_plan["pools"]["cn_100w"]["regime"]
                eng5.state["next_plan_regime"] = next_plan["pools"]["cn_5w"]["regime"]
                eng100.save()
                eng5.save()
                rescanned = True
        else:
            # Cloud fallback: lightweight 225-stock Tencent breadth & waterfall panic monitor
            breadth_p = paper_dir / "cn_breadth_cache.parquet"
            updated_plan, waterfall_meta = refresh_ashare_cloud_waterfall_plan(
                plan=plan,
                breadth_cache_path=breadth_p,
                state_100w=eng100.state,
                state_5w=eng5.state,
            )
            if waterfall_meta.get("updated"):
                _write_json_atomic(plan_path, updated_plan)
                eng100.state["next_plan_regime"] = updated_plan["pools"]["cn_100w"]["regime"]
                eng5.state["next_plan_regime"] = updated_plan["pools"]["cn_5w"]["regime"]
                eng100.save()
                eng5.save()

    return {
        "cn_100w": st100,
        "cn_5w": st5,
        "rescanned": rescanned,
        "waterfall_monitor": waterfall_meta,
    }


def _build_us_plan_view(us_plan: dict[str, Any]) -> dict[str, Any]:
    """Convert raw us_100k/latest_plan.json into compact dashboard plan structure."""
    us_rows_plan: list[dict[str, Any]] = []
    tw = us_plan.get("target_weights", {})
    top20_px = {r["ticker"]: r["close"] for r in us_plan.get("top20_ranked", [])}
    rd = us_plan.get("regime_diagnostics", {})
    if "QQQ" in tw:
        us_rows_plan.append(
            {
                "symbol": "QQQ",
                "name": "纳指100空头对冲",
                "role": "做空对冲",
                "target_weight_pct": round(float(tw["QQQ"]) * 100.0, 2),
                "ref_px": rd.get("qqq_close", 0.0),
            }
        )
    if "GLD" in tw and float(tw["GLD"]) > 0:
        us_rows_plan.append(
            {
                "symbol": "GLD",
                "name": "黄金避险ETF",
                "role": "黄金避险",
                "target_weight_pct": round(float(tw["GLD"]) * 100.0, 2),
                "ref_px": rd.get("gld_close", 0.0),
            }
        )
    for tk, wt in sorted(tw.items(), key=lambda x: -float(x[1])):
        if tk in ("QQQ", "GLD"):
            continue
        us_rows_plan.append(
            {
                "symbol": tk,
                "name": "U100 防守龙头",
                "role": "多头目标",
                "target_weight_pct": round(float(wt) * 100.0, 2),
                "ref_px": top20_px.get(tk, 0.0),
            }
        )
    merged = {k: v for k, v in us_plan.items() if k not in ("top20_ranked", "config")}
    merged["planned_rows"] = us_rows_plan
    return merged


def rebuild_dashboard_snapshot_json(repo_root: Path, *, task_name: str) -> dict[str, Any]:
    """Refresh `paper_live_env/dashboard_snapshot.json` from all 5 live ledgers & plans."""
    paper_dir = repo_root / "platform/runtime/paper_live_env"
    snap_path = paper_dir / "dashboard_snapshot.json"
    snap_obj = _read_json(snap_path)
    manifest = _read_json(paper_dir / "env_manifest.json")

    us_ledger = _read_json(paper_dir / "us_100k/ledger.json")
    cn100_ledger = _read_json(paper_dir / "cn_100w/ledger.json")
    cn5_ledger = _read_json(paper_dir / "cn_5w/ledger.json")
    hk100_ledger = _read_json(paper_dir / "hk_100w/ledger.json")
    hk5_ledger = _read_json(paper_dir / "hk_5w/ledger.json")

    us_plan = _read_json(paper_dir / "us_100k/latest_plan.json")
    cn_plan = _read_json(paper_dir / "cn_dual_latest_plan.json")
    hk_plan = _read_json(paper_dir / "hk_dual_latest_plan.json")

    now_bjt = datetime.now(BJT_TZ).isoformat()
    snap_obj["schema_version"] = "clean_5pools_live.v2"
    snap_obj["environment"] = "PAPER_LIVE_SIMULATION_ONLY"
    snap_obj["backtest_isolated"] = True
    snap_obj["mode"] = "READ_ONLY_PAPER_SIMULATION"
    snap_obj["live_trading_enabled"] = False
    snap_obj["generated_at_shanghai"] = now_bjt
    if manifest:
        snap_obj["manifest"] = manifest

    pools = snap_obj.get("pools") or {}
    for k in ("us_100k", "cn_100w", "cn_5w", "hk_100w", "hk_5w"):
        pools.setdefault(k, {})

    if us_ledger:
        pools["us_100k"]["ledger"] = us_ledger
    if cn100_ledger:
        pools["cn_100w"]["ledger"] = cn100_ledger
    if cn5_ledger:
        pools["cn_5w"]["ledger"] = cn5_ledger
    if hk100_ledger:
        pools["hk_100w"]["ledger"] = hk100_ledger
    if hk5_ledger:
        pools["hk_5w"]["ledger"] = hk5_ledger

    if us_plan:
        pools["us_100k"]["plan"] = _build_us_plan_view(us_plan)
    if cn_plan.get("pools"):
        pools["cn_100w"]["plan"] = {
            k: v for k, v in cn_plan["pools"]["cn_100w"].items() if k != "config"
        }
        pools["cn_5w"]["plan"] = {
            k: v for k, v in cn_plan["pools"]["cn_5w"].items() if k != "config"
        }
    if hk_plan.get("pools"):
        pools["hk_100w"]["plan"] = {
            k: v for k, v in hk_plan["pools"]["hk_100w"].items() if k != "config"
        }
        pools["hk_5w"]["plan"] = {
            k: v for k, v in hk_plan["pools"]["hk_5w"].items() if k != "config"
        }

    snap_obj["pools"] = pools
    snap_obj["cloud_sync_meta"] = {
        "runner": "github_actions" if os.environ.get("GITHUB_ACTIONS") == "true" else "local",
        "last_task": task_name,
        "synced_at_shanghai": now_bjt,
        "github_run_id": os.environ.get("GITHUB_RUN_ID", ""),
    }

    _write_json_atomic(snap_path, snap_obj)
    return snap_obj


def render_live_dashboard_markdown(repo_root: Path) -> str:
    """Render unified 5-Pool Clean Paper Markdown dashboard at repo root."""
    now_sh = datetime.now(BJT_TZ).strftime("%Y-%m-%d %H:%M:%S Asia/Shanghai")
    paper_dir = repo_root / "platform/runtime/paper_live_env"

    us = _read_json(paper_dir / "us_100k/ledger.json")
    cn100 = _read_json(paper_dir / "cn_100w/ledger.json")
    cn5 = _read_json(paper_dir / "cn_5w/ledger.json")
    hk100 = _read_json(paper_dir / "hk_100w/ledger.json")
    hk5 = _read_json(paper_dir / "hk_5w/ledger.json")

    lines = [
        "# QTrade 24×7 Cloud 5-Pool Clean Paper Dashboard (US + CN + HK)",
        "",
        f"> **Updated**: `{now_sh}` | **Environment**: `PAPER_LIVE_SIMULATION_ONLY` | "
        "**Safety**: `LIVE_TRADING_ENABLED=false` (Backtest Isolated)",
        "",
        "## 1. Five Clean Paper Pools Summary",
        "",
        "| Pool | Strategy | Regime | NAV | Total P&L | Open Pos | Last Sync |",
        "|---|---|---|---:|---:|---:|---|",
    ]

    if us:
        lines.append(
            f"| **US $100k** | `{us.get('strategy', '-')}` | `{us.get('regime', '-')}` | "
            f"`${us.get('nav_usd', 0):,.2f}` | "
            f"`{us.get('total_pnl_usd', 0):+,.2f} ({us.get('total_return_pct', 0):+.2f}%)` | "
            f"{len(us.get('open_positions', []))} | `{str(us.get('updated_at_shanghai', ''))[:19]}` |"
        )
    if cn100:
        lines.append(
            f"| **CN ¥100w** | `{cn100.get('strategy', '-')}` | `{cn100.get('regime', '-')}` | "
            f"`¥{cn100.get('nav_cny', 0):,.2f}` | "
            f"`{cn100.get('total_pnl_cny', 0):+,.2f} ({cn100.get('total_return_pct', 0):+.2f}%)` | "
            f"{len(cn100.get('open_positions', []))} | `{str(cn100.get('updated_at_shanghai', ''))[:19]}` |"
        )
    if cn5:
        lines.append(
            f"| **CN ¥5w** | `{cn5.get('strategy', '-')}` | `{cn5.get('regime', '-')}` | "
            f"`¥{cn5.get('nav_cny', 0):,.2f}` | "
            f"`{cn5.get('total_pnl_cny', 0):+,.2f} ({cn5.get('total_return_pct', 0):+.2f}%)` | "
            f"{len(cn5.get('open_positions', []))} | `{str(cn5.get('updated_at_shanghai', ''))[:19]}` |"
        )
    if hk100:
        lines.append(
            f"| **HK HK$100w** | `{hk100.get('strategy', '-')}` | `{hk100.get('regime', '-')}` | "
            f"`HK${hk100.get('nav_hkd', 0):,.2f}` | "
            f"`{hk100.get('total_pnl_hkd', 0):+,.2f} ({hk100.get('total_return_pct', 0):+.2f}%)` | "
            f"{len(hk100.get('open_positions', []))} | `{str(hk100.get('updated_at_hk', ''))[:19]}` |"
        )
    if hk5:
        lines.append(
            f"| **HK HK$5w** | `{hk5.get('strategy', '-')}` | `{hk5.get('regime', '-')}` | "
            f"`HK${hk5.get('nav_hkd', 0):,.2f}` | "
            f"`{hk5.get('total_pnl_hkd', 0):+,.2f} ({hk5.get('total_return_pct', 0):+.2f}%)` | "
            f"{len(hk5.get('open_positions', []))} | `{str(hk5.get('updated_at_hk', ''))[:19]}` |"
        )

    for title, ledger, sym_k, qty_k, entry_k, pnl_k, cur in [
        ("2. US $100k Positions", us, "ticker", "shares", "entry_px", "unrealized_pnl_usd", "$"),
        ("3. CN ¥100w Positions", cn100, "symbol", "quantity", "avg_cost", "unrealized_pnl_cny", "¥"),
        ("4. CN ¥5w Positions", cn5, "symbol", "quantity", "avg_cost", "unrealized_pnl_cny", "¥"),
        ("5. HK HK$100w Positions", hk100, "ticker", "shares", "entry_px", "unrealized_pnl_hkd", "HK$"),
        ("6. HK HK$5w Positions", hk5, "ticker", "shares", "entry_px", "unrealized_pnl_hkd", "HK$"),
    ]:
        pos = ledger.get("open_positions", []) if ledger else []
        if not pos:
            continue
        lines += [
            "",
            f"## {title}",
            "",
            "| Symbol | Shares | Entry | Last | Unrealized P&L |",
            "|---|---:|---:|---:|---:|",
        ]
        for p in pos:
            lines.append(
                f"| `{p.get(sym_k, '-')}` | {int(p.get(qty_k, 0)):+,} | "
                f"{float(p.get(entry_k, 0)):.3f} | {float(p.get('last_px', 0)):.3f} | "
                f"{cur}{float(p.get(pnl_k, 0)):+,.2f} |"
            )

    all_logs: list[dict[str, Any]] = []
    for label, lg in [
        ("US $100k", us),
        ("CN ¥100w", cn100),
        ("CN ¥5w", cn5),
        ("HK HK$100w", hk100),
        ("HK HK$5w", hk5),
    ]:
        for item in (lg or {}).get("trade_log", []):
            all_logs.append({**item, "_pool_label": label})
    all_logs.sort(key=lambda x: str(x.get("ts", "")), reverse=True)
    if all_logs:
        lines += [
            "",
            "## 7. Recent Rebalance & Execution Trade Log (Latest 30)",
            "",
            "| Time (BJT) | Pool | Action | Symbol | Delta | Exec Px | Fee | Realized P&L | Reason |",
            "|---|---|---|---|---:|---:|---:|---:|---|",
        ]
        for r in all_logs[:30]:
            rpnl = f"{float(r['realized_pnl']):+,.2f}" if r.get("realized_pnl") is not None else "-"
            lines.append(
                f"| `{str(r.get('ts', ''))[:19]}` | {r['_pool_label']} | `{r.get('action', '-')}` | "
                f"`{r.get('symbol', '-')}` {r.get('name', '')} | {int(r.get('delta_shares', 0)):+,} | "
                f"{float(r.get('exec_px', 0)):.3f} | {float(r.get('fee', 0)):.2f} | {rpnl} | "
                f"`{r.get('reason', '-')}` |"
            )

    md = "\n".join(lines) + "\n"
    (repo_root / "LIVE_DASHBOARD.md").write_text(md, encoding="utf-8")
    return md


def plan_auto_catchup_tasks(
    repo_root: Path,
    *,
    now_bjt: datetime | None = None,
    now_ny: datetime | None = None,
) -> list[str]:
    """Choose market checkpoint tasks from real wall-clock time + ledger state.

    Completely immune to GitHub Actions free-tier cron queue delays (even 6-10h late):
    whichever runner wakes up runs the market that is *actually* open or awaiting EOD
    settlement right now instead of blindly obeying a stale schedule string.
    """
    bjt = now_bjt.astimezone(BJT_TZ) if now_bjt is not None else datetime.now(BJT_TZ)
    ny = now_ny.astimezone(NY_TZ) if now_ny is not None else bjt.astimezone(NY_TZ)
    paper_dir = repo_root / "platform/runtime/paper_live_env"
    tasks: list[str] = []

    if bjt.weekday() < 5:
        d_cn = bjt.strftime("%Y-%m-%d")
        hhmm_cn = bjt.strftime("%H%M")
        cn100 = _read_json(paper_dir / "cn_100w/ledger.json")
        cn5 = _read_json(paper_dir / "cn_5w/ledger.json")
        cn_settled = (
            str(cn100.get("last_settled_date", "")) >= d_cn
            and str(cn5.get("last_settled_date", "")) >= d_cn
        )
        if "0930" <= hhmm_cn < "1502":
            tasks.append("cn_tick")
        elif hhmm_cn >= "1502" and not cn_settled:
            tasks.append("cn_postclose")

        d_hk = bjt.strftime("%Y-%m-%d")
        hhmm_hk = bjt.strftime("%H%M")
        hk100 = _read_json(paper_dir / "hk_100w/ledger.json")
        hk5 = _read_json(paper_dir / "hk_5w/ledger.json")
        hk_settled = (
            str(hk100.get("last_settled_date", "")) >= d_hk
            and str(hk5.get("last_settled_date", "")) >= d_hk
        )
        if "0930" <= hhmm_hk < "1602":
            tasks.append("hk_tick")
        elif hhmm_hk >= "1602" and not hk_settled:
            tasks.append("hk_postclose")

    if ny.weekday() < 5:
        d_us = ny.strftime("%Y-%m-%d")
        hhmm_us = ny.strftime("%H%M")
        us_lg = _read_json(paper_dir / "us_100k/ledger.json")
        us_settled = str(us_lg.get("last_settled_date", "")) >= d_us
        if "0930" <= hhmm_us < "1600":
            tasks.append("us_tick")
        elif hhmm_us >= "1605" and not us_settled:
            tasks.append("us_postclose")

    return tasks


def main() -> None:
    assert_simulation_safety()
    parser = argparse.ArgumentParser(
        description="QTrade $0 GitHub Actions 5-Pool Clean Cloud Checkpoint Runner"
    )
    parser.add_argument(
        "--task",
        choices=(
            "us_tick",
            "us_postclose",
            "hk_tick",
            "hk_postclose",
            "cn_tick",
            "cn_postclose",
            "asia_tick",
            "auto_catchup",
            "all_mtm",
            "sync_snapshot_only",
        ),
        required=True,
    )
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    root = args.repo_root.resolve()

    if args.task == "us_tick":
        res = run_us_step(root, postclose=False)
        lg = res["ledger"]
        print(
            f"US tick complete: nav=${lg['nav_usd']:,.2f} ({lg['total_return_pct']:+.2f}%) "
            f"pos={len(lg.get('open_positions', []))}"
        )
    elif args.task == "us_postclose":
        res = run_us_step(root, postclose=True)
        lg = res["ledger"]
        print(
            f"US postclose complete: nav=${lg['nav_usd']:,.2f} pos={len(lg.get('open_positions', []))} "
            f"next_plan={res['next_plan_date']}"
        )
    elif args.task == "hk_tick":
        res = run_hk_step(root, postclose=False)
        print(
            f"HK tick complete: 100w=HK${res['hk_100w']['nav_hkd']:,.2f} "
            f"(pos={len(res['hk_100w'].get('open_positions', []))}) | "
            f"5w=HK${res['hk_5w']['nav_hkd']:,.2f} (pos={len(res['hk_5w'].get('open_positions', []))})"
        )
    elif args.task == "hk_postclose":
        res = run_hk_step(root, postclose=True)
        print(
            f"HK postclose complete: 100w=HK${res['hk_100w']['nav_hkd']:,.2f} | "
            f"5w=HK${res['hk_5w']['nav_hkd']:,.2f} | next_plan={res['next_plan_date']}"
        )
    elif args.task == "cn_tick":
        res = run_cn_step(root, postclose=False)
        print(
            f"CN tick complete: 100w=¥{res['cn_100w']['nav_cny']:,.2f} "
            f"(pos={len(res['cn_100w'].get('open_positions', []))}) | "
            f"5w=¥{res['cn_5w']['nav_cny']:,.2f} (pos={len(res['cn_5w'].get('open_positions', []))})"
        )
    elif args.task == "cn_postclose":
        res = run_cn_step(root, postclose=True)
        wf = res.get("waterfall_monitor") or {}
        wf_str = (
            f" wf_cloud={wf.get('wf_breadth_pct')}%/r5={wf.get('wf_ret5_pct')}%/panic={wf.get('panic_pools')}"
            if wf.get("updated")
            else ""
        )
        print(
            f"CN postclose complete: 100w=¥{res['cn_100w']['nav_cny']:,.2f} | "
            f"5w=¥{res['cn_5w']['nav_cny']:,.2f} | rescanned={res['rescanned']}{wf_str}"
        )
    elif args.task == "asia_tick":
        cn_res = run_cn_step(root, postclose=False)
        hk_res = run_hk_step(root, postclose=False)
        print(
            f"Asia tick complete: CN100w=¥{cn_res['cn_100w']['nav_cny']:,.2f} "
            f"CN5w=¥{cn_res['cn_5w']['nav_cny']:,.2f} | "
            f"HK100w=HK${hk_res['hk_100w']['nav_hkd']:,.2f} "
            f"HK5w=HK${hk_res['hk_5w']['nav_hkd']:,.2f}"
        )
    elif args.task == "auto_catchup":
        due_tasks = plan_auto_catchup_tasks(root)
        print(f"Auto-catchup resolved due tasks: {due_tasks}")
        for sub_task in due_tasks:
            if sub_task == "cn_tick":
                res = run_cn_step(root, postclose=False)
                print(
                    f"[auto_catchup] CN tick: 100w=¥{res['cn_100w']['nav_cny']:,.2f} | "
                    f"5w=¥{res['cn_5w']['nav_cny']:,.2f}"
                )
            elif sub_task == "cn_postclose":
                res = run_cn_step(root, postclose=True)
                wf = res.get("waterfall_monitor") or {}
                wf_str = (
                    f" wf_cloud={wf.get('wf_breadth_pct')}%/r5={wf.get('wf_ret5_pct')}%/panic={wf.get('panic_pools')}"
                    if wf.get("updated")
                    else ""
                )
                print(
                    f"[auto_catchup] CN postclose: 100w=¥{res['cn_100w']['nav_cny']:,.2f} | "
                    f"5w=¥{res['cn_5w']['nav_cny']:,.2f}{wf_str}"
                )
            elif sub_task == "hk_tick":
                res = run_hk_step(root, postclose=False)
                print(
                    f"[auto_catchup] HK tick: 100w=HK${res['hk_100w']['nav_hkd']:,.2f} | "
                    f"5w=HK${res['hk_5w']['nav_hkd']:,.2f}"
                )
            elif sub_task == "hk_postclose":
                res = run_hk_step(root, postclose=True)
                print(
                    f"[auto_catchup] HK postclose: 100w=HK${res['hk_100w']['nav_hkd']:,.2f} | "
                    f"5w=HK${res['hk_5w']['nav_hkd']:,.2f} next_plan={res['next_plan_date']}"
                )
            elif sub_task == "us_tick":
                res = run_us_step(root, postclose=False)
                lg = res["ledger"]
                print(
                    f"[auto_catchup] US tick: nav=${lg['nav_usd']:,.2f} ({lg['total_return_pct']:+.2f}%) "
                    f"pos={len(lg.get('open_positions', []))}"
                )
            elif sub_task == "us_postclose":
                res = run_us_step(root, postclose=True)
                lg = res["ledger"]
                print(
                    f"[auto_catchup] US postclose: nav=${lg['nav_usd']:,.2f} "
                    f"pos={len(lg.get('open_positions', []))} next_plan={res['next_plan_date']}"
                )
        if not due_tasks:
            print("[auto_catchup] No market open and all closed markets already settled; snapshot sync only.")
    elif args.task == "all_mtm":
        run_cn_step(root, postclose=False)
        run_hk_step(root, postclose=False)
        run_us_step(root, postclose=False)
        print("All 5 clean pools MTM refreshed.")
    elif args.task == "sync_snapshot_only":
        print("Rebuilding 5-pool dashboard snapshot & markdown only (zero market ticks).")

    snap = rebuild_dashboard_snapshot_json(root, task_name=args.task)
    render_live_dashboard_markdown(root)
    now_iso = datetime.now(BJT_TZ).isoformat()
    print(
        f"Updated dashboard_snapshot.json ({len(json.dumps(snap, ensure_ascii=False)):,} bytes) "
        f"& LIVE_DASHBOARD.md @ {now_iso}"
    )


if __name__ == "__main__":
    main()
