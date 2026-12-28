"""Unit tests for the isolated 5-pool paper_live_env engines (US 100k, CN 100w/5w, HK 100w/5w)."""

from __future__ import annotations

from pathlib import Path

import pytest
from qtrade.config import UnsafeConfiguration
from qtrade.research.ashare_dual_pool_engine import (
    CN_5W_CFG,
    CN_100W_CFG,
    AShareCleanPoolPaperEngine,
    build_decoupled_risk_overlay,
    compute_ashare_dual_pool_plans,
    compute_cloud_slow_bleed_diagnostics,
    refresh_ashare_cloud_waterfall_plan,
)
from qtrade.research.hk_dual_pool_engine import (
    HK_5W_CFG,
    HK_100W_CFG,
    HK_LOT_SIZE,
    HKCleanPoolPaperEngine,
    compute_hk_dual_pool_plans,
)
from qtrade.research.us_quant_engine import compute_hf_struct3_from_intraday_bars
from qtrade.research.us_u100_shortterm_engine import (
    USU100CleanPaperEngine,
    USU100ShortTermConfig,
    compute_us_u100_shortterm_plan,
)


def test_us_100k_clean_pool_init_and_bear_hedge_fill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    eng = USU100CleanPaperEngine(tmp_path / "ledger.json", USU100ShortTermConfig())
    eng.state["inception_date"] = "2026-12-16"
    assert eng.state["opening_cash_usd"] == 100_000.0
    assert eng.state["cash_usd"] == 100_000.0
    assert eng.state["open_positions"] == []
    assert eng.state["live_trading_enabled"] is False

    plan = {
        "strategy_id": "US_U100_ST_Top8_3d_TrendGLD",
        "regime": "BEAR_DEFENSIVE",
        "target_weights": {"MCD": 0.125, "MA": 0.125, "QQQ": -0.25},
    }
    quotes = {
        "MCD": {"last": 300.0, "vwap": 299.0, "open_gap_pct": 0.2, "chg_pct": 0.5},
        "MA": {
            "last": 500.0,
            "vwap": 498.0,
            "open_gap_pct": 2.5,
            "chg_pct": 2.5,
        },  # triggers anti-gap delay!
        "QQQ": {"last": 625.0, "vwap": 626.0, "open_gap_pct": -0.5, "chg_pct": -0.8},
        "SPY": {"last": 688.0, "chg_pct": -0.6},
        "GLD": {"last": 339.0, "chg_pct": 0.4},
    }
    st = eng.step_live(plan=plan, quotes=quotes, session_date_et="2026-12-16", et_hhmm="0931")
    pos_by_tk = {p["ticker"]: p for p in st["open_positions"]}
    assert "MCD" in pos_by_tk and pos_by_tk["MCD"]["shares"] > 0
    assert "QQQ" in pos_by_tk and pos_by_tk["QQQ"]["shares"] < 0
    assert "MA" not in pos_by_tk and "MA" in st["delayed_anti_gap_buys"]

    # After 10:30 cutoff, delayed MA fills cleanly
    st2 = eng.step_live(plan=plan, quotes=quotes, session_date_et="2026-12-16", et_hhmm="1031")
    assert any(p["ticker"] == "MA" for p in st2["open_positions"])
    assert st2["delayed_anti_gap_buys"] == {}
    # Verify persistent trade_log & rebalance_history capture every fill!
    actions = {r["symbol"]: r["action"] for r in st2["trade_log"]}
    assert actions["MCD"] == "BUY_OPEN"
    assert actions["QQQ"] == "SHORT_OPEN"
    assert actions["MA"] == "BUY_VWAP_DELAYED"
    assert len(st2["rebalance_history"]) == 1
    assert st2["rebalance_history"][0]["fills_count"] == 2
    assert st2["rebalance_history"][0]["delayed_count"] == 1


def test_hk_dual_pools_enforce_board_lots_and_min_fee(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    eng100 = HKCleanPoolPaperEngine(tmp_path / "hk100.json", HK_100W_CFG)
    eng5 = HKCleanPoolPaperEngine(tmp_path / "hk5.json", HK_5W_CFG)
    eng100.state["inception_date"] = "2026-12-17"
    eng5.state["inception_date"] = "2026-12-17"
    assert eng100.state["opening_cash_hkd"] == 1_000_000.0
    assert eng5.state["opening_cash_hkd"] == 50_000.0

    plan5 = {
        "strategy_id": HK_5W_CFG.strategy_id,
        "regime": "BEAR_DEFENSIVE",
        "target_weights": {"7500.HK": 0.28, "1398.HK": 0.16, "9618.HK": 0.13},
    }
    quotes = {
        "7500.HK": {
            "last": 2.15,
            "vwap": 2.15,
            "open_gap_pct": 0.5,
            "chg_pct": 2.0,
            "name": "FI二南方恒指-2x",
        },
        "1398.HK": {
            "last": 7.50,
            "vwap": 7.50,
            "open_gap_pct": -0.2,
            "chg_pct": -0.3,
            "name": "工商银行",
        },
        "9618.HK": {
            "last": 103.0,
            "vwap": 103.0,
            "open_gap_pct": -0.5,
            "chg_pct": -1.2,
            "name": "京东集团-SW",
        },
        "2800.HK": {"last": 22.0, "chg_pct": -1.0},
        "3033.HK": {"last": 3.45, "chg_pct": -1.5},
        "2840.HK": {"last": 2640.0, "chg_pct": 0.3},
    }
    st5 = eng5.step_live(
        pool_plan=plan5, quotes=quotes, session_date_hk="2026-12-17", hk_hhmm="0931"
    )
    assert len(st5["open_positions"]) == 3
    for p in st5["open_positions"]:
        lot = HK_LOT_SIZE[p["ticker"]]
        assert p["shares"] % lot == 0 and p["shares"] >= lot
    # Minimum HK$15 fee per order applies on 3 orders -> >= HK$45 total fees
    assert st5["total_fees_hkd"] >= 45.0
    assert st5["cash_hkd"] > 0
    hk_actions = {r["symbol"]: r["action"] for r in st5["trade_log"]}
    assert hk_actions["7500.HK"] == "BUY_HEDGE_OPEN"
    assert hk_actions["1398.HK"] == "BUY_OPEN"
    assert len(st5["rebalance_history"]) == 1


def test_ashare_dual_pools_t1_and_min5_commission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    eng100 = AShareCleanPoolPaperEngine(tmp_path / "cn100.json", CN_100W_CFG)
    eng5 = AShareCleanPoolPaperEngine(tmp_path / "cn5.json", CN_5W_CFG)
    assert eng100.state["opening_cash_cny"] == 1_000_000.0
    assert eng5.state["opening_cash_cny"] == 50_000.0

    plan5 = {
        "strategy_id": CN_5W_CFG.strategy_id,
        "regime": "NORMAL_ROTATION",
        "planned_sells": [],
        "planned_buys": [
            {"symbol": "sh605369", "name": "拱东医疗", "quantity": 600, "ref_close": 16.5},
            {"symbol": "sh600051", "name": "宁波联合", "quantity": 1500, "ref_close": 5.3},
        ],
    }
    quotes = {
        "sh605369": {
            "last": 16.50,
            "vwap": 16.50,
            "open_gap_pct": 0.0,
            "chg_pct": 0.0,
            "name": "拱东医疗",
        },
        "sh600051": {
            "last": 5.30,
            "vwap": 5.30,
            "open_gap_pct": 0.0,
            "chg_pct": 0.0,
            "name": "宁波联合",
        },
    }
    st5 = eng5.step_live(
        pool_plan=plan5, quotes=quotes, session_date_cn="2026-12-17", bjt_hhmm="0931"
    )
    assert len(st5["open_positions"]) == 2
    assert all(p["bought_today"] is True for p in st5["open_positions"])
    # Each order < ¥20k triggers ¥5 minimum commission -> >= ¥10 total fees
    assert st5["total_fees_cny"] >= 10.0
    assert len(st5["trade_log"]) == 2
    assert all(r["action"] == "BUY_OPEN" for r in st5["trade_log"])
    assert len(st5["rebalance_history"]) == 1

    # Same-day sell attempt must be blocked by T+1!
    panic_plan = {
        "strategy_id": CN_5W_CFG.strategy_id,
        "regime": "WATERFALL_PANIC_CASH",
        "planned_sells": [{"symbol": "sh605369", "quantity": 600, "reason": "TEST"}],
        "planned_buys": [],
    }
    st5_same_day = eng5.step_live(
        pool_plan=panic_plan, quotes=quotes, session_date_cn="2026-12-17", bjt_hhmm="1000"
    )
    assert len(st5_same_day["open_positions"]) == 2

    # After EOD settle, bought_today resets to False (sellable T+1)
    st5_eod = eng5.settle_end_of_day("2026-12-17")
    assert all(
        p["bought_today"] is False and p["held_sessions"] == 1 for p in st5_eod["open_positions"]
    )


def test_clean_5pools_block_live_trading_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(UnsafeConfiguration):
        USU100CleanPaperEngine(tmp_path / "us.json")
    with pytest.raises(UnsafeConfiguration):
        HKCleanPoolPaperEngine(tmp_path / "hk.json", HK_5W_CFG)
    with pytest.raises(UnsafeConfiguration):
        AShareCleanPoolPaperEngine(tmp_path / "cn.json", CN_5W_CFG)


def test_clean_5pools_after_hours_and_pre_inception_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    us = USU100CleanPaperEngine(tmp_path / "us.json", USU100ShortTermConfig())
    us.state["inception_date"] = "2026-12-16"
    us_plan = {
        "strategy_id": "US_U100_ST_Top8_3d_TrendGLD_VolCap24",
        "regime": "BEAR_DEFENSIVE",
        "target_weights": {"MCD": 0.15, "QQQ": -0.25},
    }
    us_quotes = {
        "MCD": {"last": 300.0, "vwap": 300.0, "open_gap_pct": 0.0, "chg_pct": 0.0},
        "QQQ": {"last": 625.0, "vwap": 625.0, "open_gap_pct": 0.0, "chg_pct": 0.0},
        "SPY": {"last": 688.0, "chg_pct": 0.0},
        "GLD": {"last": 339.0, "chg_pct": 0.0},
    }
    # After-hours US tick (16:15 ET) must NOT open positions
    st_us_ah = us.step_live(plan=us_plan, quotes=us_quotes, session_date_et="2026-12-16", et_hhmm="1615")
    assert st_us_ah["open_positions"] == []
    assert st_us_ah["cash_usd"] == 100_000.0

    # Regular session open fills cleanly, and EOD settle is strictly idempotent
    st_us_open = us.step_live(plan=us_plan, quotes=us_quotes, session_date_et="2026-12-16", et_hhmm="0932")
    assert len(st_us_open["open_positions"]) == 2
    s1 = us.settle_end_of_day("2026-12-16")
    s2 = us.settle_end_of_day("2026-12-16")
    assert s1["sessions_since_rebalance"] == 1
    assert s2["sessions_since_rebalance"] == 1
    assert len(s2["daily_nav_history"]) == 1

    # Pre-inception HK tick (2026-12-16 when inception=2026-12-17) & after-hours (16:20) must NOT fill
    hk = HKCleanPoolPaperEngine(tmp_path / "hk.json", HK_5W_CFG)
    hk.state["inception_date"] = "2026-12-17"
    hk_plan = {
        "strategy_id": HK_5W_CFG.strategy_id,
        "regime": "BEAR_DEFENSIVE",
        "target_weights": {"7500.HK": 0.28},
    }
    hk_quotes = {
        "7500.HK": {"last": 2.15, "vwap": 2.15, "open_gap_pct": 0.0, "chg_pct": 0.0, "name": "FI"},
        "2800.HK": {"last": 22.0, "chg_pct": 0.0},
        "3033.HK": {"last": 3.45, "chg_pct": 0.0},
        "2840.HK": {"last": 2640.0, "chg_pct": 0.0},
    }
    assert hk.step_live(pool_plan=hk_plan, quotes=hk_quotes, session_date_hk="2026-12-16", hk_hhmm="1000")["open_positions"] == []
    assert hk.step_live(pool_plan=hk_plan, quotes=hk_quotes, session_date_hk="2026-12-17", hk_hhmm="1620")["open_positions"] == []
    assert len(hk.step_live(pool_plan=hk_plan, quotes=hk_quotes, session_date_hk="2026-12-17", hk_hhmm="0932")["open_positions"]) == 1
    hk.settle_end_of_day("2026-12-17")
    hk.settle_end_of_day("2026-12-17")
    assert hk.state["sessions_since_rebalance"] == 1
    assert len(hk.state["daily_nav_history"]) == 1

    # After-hours CN tick (15:15 BJT) must NOT open positions
    cn = AShareCleanPoolPaperEngine(tmp_path / "cn.json", CN_5W_CFG)
    cn_plan = {
        "strategy_id": CN_5W_CFG.strategy_id,
        "regime": "NORMAL_ROTATION",
        "planned_sells": [],
        "planned_buys": [{"symbol": "sh605369", "name": "拱东医疗", "quantity": 600, "ref_close": 16.5}],
    }
    cn_quotes = {"sh605369": {"last": 16.5, "vwap": 16.5, "open_gap_pct": 0.0, "chg_pct": 0.0, "name": "拱东医疗"}}
    assert cn.step_live(pool_plan=cn_plan, quotes=cn_quotes, session_date_cn="2026-12-17", bjt_hhmm="1515")["open_positions"] == []


def test_delayed_cron_cannot_settle_before_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A delayed GitHub Actions postclose cron firing before market close must NOT settle the day."""
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")

    hk = HKCleanPoolPaperEngine(tmp_path / "hk.json", HK_5W_CFG)
    hk.state["inception_date"] = "2026-12-17"
    # Delayed cron fires at 02:57 HKT on 2026-12-17 (before 09:30 open & 16:00 close)
    hk.settle_end_of_day("2026-12-17", hk_hhmm="0257")
    assert hk.state.get("last_settled_date", "") == ""
    assert hk.state["daily_nav_history"] == []
    # Pre-inception date must also never settle
    hk.settle_end_of_day("2026-12-16", hk_hhmm="1618")
    assert hk.state.get("last_settled_date", "") == ""
    # Valid post-close at 16:18 HKT settles cleanly
    hk.settle_end_of_day("2026-12-17", hk_hhmm="1618")
    assert hk.state["last_settled_date"] == "2026-12-17"
    assert len(hk.state["daily_nav_history"]) == 1

    cn = AShareCleanPoolPaperEngine(tmp_path / "cn.json", CN_5W_CFG)
    cn.state["inception_date"] = "2026-12-17"
    cn.settle_end_of_day("2026-12-17", bjt_hhmm="0257")
    assert cn.state["last_settled_date"] == ""
    assert cn.state["daily_nav_history"] == []
    cn.settle_end_of_day("2026-12-17", bjt_hhmm="1508")
    assert cn.state["last_settled_date"] == "2026-12-17"
    assert len(cn.state["daily_nav_history"]) == 1

    us = USU100CleanPaperEngine(tmp_path / "us.json", USU100ShortTermConfig())
    us.state["inception_date"] = "2026-12-16"
    us.settle_end_of_day("2026-12-17", et_hhmm="0115")
    assert us.state.get("last_settled_date", "") == ""
    assert us.state["daily_nav_history"] == []
    us.settle_end_of_day("2026-12-17", et_hhmm="1610")
    assert us.state["last_settled_date"] == "2026-12-17"
    assert len(us.state["daily_nav_history"]) == 1


def test_hk_dual_pool_score_margin_and_beta_matched_hedge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HK 100w SM025 hysteresis + HK 5w 60d Beta-Matched 7500.HK weight."""
    import numpy as np
    import pandas as pd

    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    assert HK_100W_CFG.score_margin == 0.25
    assert HK_5W_CFG.beta_matched_7500 is True

    dates = pd.bdate_range("2026-07-01", periods=140).strftime("%Y-%m-%d").tolist()
    rows: list[dict[str, object]] = []
    # BEAR_DEFENSIVE benchmark: 2800.HK mild steady downtrend (-0.002/day -> below MA20 & MA60, 5d ret > -5.5%)
    for i, d in enumerate(dates):
        hsi_px = 25.0 * (0.998**i)
        rows.append(
            {
                "ticker": "2800.HK",
                "date": d,
                "open": hsi_px,
                "high": hsi_px * 1.005,
                "low": hsi_px * 0.995,
                "close": hsi_px,
                "volume": 1_000_000.0,
            }
        )
        rows.append(
            {
                "ticker": "2840.HK",
                "date": d,
                "open": 2500.0,
                "high": 2505.0,
                "low": 2495.0,
                "close": 2500.0,
                "volume": 10_000.0,
            }
        )
        rows.append(
            {
                "ticker": "7500.HK",
                "date": d,
                "open": 2.2 * (1.002**i),
                "high": 2.2 * (1.002**i),
                "low": 2.2 * (1.002**i),
                "close": 2.2 * (1.002**i),
                "volume": 1_000_000.0,
            }
        )

    # Low-price stocks across diverse sectors (all affordable for HK$50k, 1 lot <= HK$6,000)
    # 12 clustered winners (so rank-11 vs best incoming has tiny z-score spread < 0.25) + 4 laggards
    winners = [
        ("1398.HK", 5.0, 0.0022),
        ("0939.HK", 6.0, 0.0021),
        ("3988.HK", 4.0, 0.0020),
        ("0992.HK", 2.0, 0.0019),
        ("1810.HK", 18.0, 0.00185),
        ("0857.HK", 2.5, 0.00180),
        ("0883.HK", 4.5, 0.00175),
        ("2899.HK", 2.8, 0.00170),
        ("0285.HK", 8.0, 0.00165),
        ("0981.HK", 10.0, 0.00160),
        ("1024.HK", 30.0, 0.00155),
        ("2015.HK", 35.0, 0.00150),
        ("9992.HK", 15.0, 0.00145),
    ]
    laggards = [
        ("0175.HK", 5.0, -0.0030),
        ("9868.HK", 25.0, -0.0035),
        ("2318.HK", 10.0, -0.0040),
        ("6160.HK", 40.0, -0.0045),
    ]
    rng = np.random.default_rng(42)
    for idx_s, (tk, base_px, drift) in enumerate(winners + laggards):
        # Co-move with HSI on last 60 days so 60d Beta > 0.70 and non-trivial
        noise = rng.normal(0.0, 0.002, size=len(dates))
        hsi_wave = np.sin(np.arange(len(dates)) / 4.0) * 0.005 * (1.2 if idx_s % 2 == 0 else 0.7)
        px_arr = base_px * np.cumprod(1.0 + drift + noise + hsi_wave)
        for i, d in enumerate(dates):
            px = float(px_arr[i])
            rows.append(
                {
                    "ticker": tk,
                    "date": d,
                    "open": px,
                    "high": px * 1.005,
                    "low": px * 0.995,
                    "close": px,
                    "volume": 500_000.0,
                }
            )

    pd.DataFrame(rows).to_parquet(tmp_path / "hk36_1d_5y.parquet", index=False)

    # First plan with no held stocks to discover exact rank-11 & rank-12 stocks outside retain_k=10
    p0 = compute_hk_dual_pool_plans(cache_dir=tmp_path, refresh_daily=False)
    assert p0["regime"] == "BEAR_DEFENSIVE"
    p100_0 = p0["pools"]["hk_100w"]
    p5_0 = p0["pools"]["hk_5w"]
    assert p100_0["strategy_id"] == "HK100w_BI50_DB30_MDD120_12_Top5_8d_Drop2_ConvSqrt_BM7552S50_Vol32_TNX5_SB10_GLD2025"
    assert p5_0["strategy_id"] == "HK5w_BI40_DB30_MDD120_12_AffordTop4_8d_Drop2_BM7552S50_Vol32_TNX5_SB10_GLD2025"
    assert p0["tnx_rising_t1"] is False
    assert p0["southbound_10d_outflow"] is False
    assert 0.70 <= p100_0["portfolio_beta_60d"] <= 1.35
    expected_h75_100 = round(min(0.30, 0.22 * p100_0["portfolio_beta_60d"]), 6)
    assert abs(p100_0["target_weights"]["7500.HK"] - expected_h75_100) <= 1e-3
    assert 0.70 <= p5_0["portfolio_beta_60d"] <= 1.35
    expected_h75 = round(min(0.30, 0.22 * p5_0["portfolio_beta_60d"]), 6)
    assert abs(p5_0["target_weights"]["7500.HK"] - expected_h75) <= 1e-3

    # Verify Phase 6 Smart 7552.HK Routing when 3033.HK/2800.HK < MA20 + 7552.HK INVERSE_HEDGE_ETF role!
    extra_rows = []
    for i, d in enumerate(dates):
        # 3033.HK lags 2800.HK sharply in last 20 days -> tech_rel_weak=True -> routes to 7552.HK!
        t_px = 4.0 * (0.998**i) * (0.985 ** max(0, i - 115))
        extra_rows.append(
            {"ticker": "3033.HK", "date": d, "open": t_px, "high": t_px * 1.005, "low": t_px * 0.995, "close": t_px, "volume": 1_000_000.0}
        )
        extra_rows.append(
            {"ticker": "7552.HK", "date": d, "open": 2.7, "high": 2.72, "low": 2.68, "close": 2.7, "volume": 1_000_000.0}
        )
    pd.DataFrame(rows + extra_rows).to_parquet(tmp_path / "hk36_1d_5y.parquet", index=False)
    p_routed = compute_hk_dual_pool_plans(cache_dir=tmp_path, refresh_daily=False)
    assert p_routed["tech_rel_weak"] is True
    assert p_routed["pools"]["hk_100w"]["inverse_hedge_ticker"] == "7552.HK"
    assert "7552.HK" in p_routed["pools"]["hk_100w"]["target_weights"]
    assert "7552.HK" in p_routed["pools"]["hk_5w"]["target_weights"]
    inv_alloc = [a for a in p_routed["pools"]["hk_100w"]["planned_allocations"] if a["ticker"] == "7552.HK"]
    assert inv_alloc and inv_alloc[0]["role"] == "INVERSE_HEDGE_ETF"
    # Restore base parquet for downstream held test
    pd.DataFrame(rows).to_parquet(tmp_path / "hk36_1d_5y.parquet", index=False)

    # Verify Top-5 concentration and ScoreMargin025 protection on hk_100w
    chosen_0 = [r["ticker"] for r in p100_0["planned_allocations"] if r["role"] == "LEADER_STOCK"]
    assert len(chosen_0) == 5
    # Verify non-empty held retention with SM025 runs cleanly and keeps 5 leaders
    held_test = chosen_0[:-1] + ["9992.HK"]
    p1 = compute_hk_dual_pool_plans(
        cache_dir=tmp_path,
        held_100w=held_test,
        held_5w=[r["ticker"] for r in p5_0["planned_allocations"] if r["role"] == "LEADER_STOCK"],
        refresh_daily=False,
    )
    chosen_1 = [r["ticker"] for r in p1["pools"]["hk_100w"]["planned_allocations"] if r["role"] == "LEADER_STOCK"]
    assert len(chosen_1) == 5


def test_us_online_hf_4factors_and_earnshield_and_active_regime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    import pandas as pd
    import qtrade.research.us_u100_shortterm_engine as us_mod

    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")

    # 1) Verify compute_hf_struct3_from_intraday_bars outputs all 4 U100 HF columns + 2 legacy cols
    bar_rows = []
    for tk, drift in [("AAA", 0.001), ("BBB", -0.001)]:
        px = 100.0
        for idx in range(20):
            hh = 9 + (30 + idx * 15) // 60
            mm = (30 + idx * 15) % 60
            o_px = px
            c_px = px * (1.0 + drift * (1 if idx % 3 != 0 else -0.5))
            bar_rows.append(
                {
                    "ticker": tk,
                    "date": "2026-12-18",
                    "hhmm": f"{hh:02d}{mm:02d}",
                    "open": o_px,
                    "high": max(o_px, c_px) * 1.003,
                    "low": min(o_px, c_px) * 0.997,
                    "close": c_px,
                    "volume": 10000.0 + idx * 500.0,
                }
            )
            px = c_px
    hf_out = compute_hf_struct3_from_intraday_bars(pd.DataFrame(bar_rows))
    for col in (
        "hf_upside_rv_ratio",
        "hf_close_vs_vwap",
        "hf_smart_money_spread",
        "hf_intraday_max_dd",
        "hf_open30m_ret",
        "hf_last30m_ret",
        "hf2_open_to_vwap",
        "hf2_pm_minus_am_ret",
    ):
        assert col in hf_out.columns
        assert hf_out[col].notna().all()

    # 2) Verify EarnShield calls fetch_us_upcoming_earnings_tickers with exact signature & shields ticker
    dates = pd.bdate_range("2026-06-01", periods=135).strftime("%Y-%m-%d").tolist()
    tickers = ["QQQ", "SPY", "GLD"] + [f"STK{i:02d}" for i in range(1, 13)]
    rng = np.random.default_rng(7)
    d_rows = []
    for i_tk, tk in enumerate(tickers):
        drift = 0.0015 if tk in ("QQQ", "SPY", "GLD") else (0.0035 - i_tk * 0.0002)
        arr = 100.0 * np.cumprod(1.0 + drift + rng.normal(0.0, 0.004, size=len(dates)))
        for d_s, px in zip(dates, arr, strict=False):
            d_rows.append(
                {
                    "ticker": tk,
                    "date": d_s,
                    "open": float(px),
                    "high": float(px * 1.005),
                    "low": float(px * 0.995),
                    "close": float(px),
                    "volume": 1_000_000.0,
                }
            )
    pd.DataFrame(d_rows).to_parquet(tmp_path / "us106_1d_5y.parquet", index=False)

    captured_kwargs: dict[str, object] = {}

    def _fake_earn(tks, *, trading_date_ny: str, lookahead_days: int = 1):
        captured_kwargs["trading_date_ny"] = trading_date_ny
        captured_kwargs["lookahead_days"] = lookahead_days
        return ({tks[0]}, "nasdaq_earnings_calendar_mock")

    def _fake_hf(tks, *, asof_date: str):
        rows = []
        for idx_t, tk in enumerate(tks):
            for d_s in dates[-5:]:
                rows.append(
                    {
                        "ticker": tk,
                        "date": d_s,
                        "hf_upside_rv_ratio": 0.40 + idx_t * 0.025,
                        "hf_close_vs_vwap": -0.010 + idx_t * 0.002,
                        "hf_smart_money_spread": -0.008 + idx_t * 0.0015,
                        "hf_intraday_max_dd": 0.030 - idx_t * 0.002,
                        "hf_open30m_ret": 0.005 - idx_t * 0.001,
                        "hf_last30m_ret": 0.004 - idx_t * 0.001,
                        "hf2_pm_minus_am_ret": -0.002 + idx_t * 0.001,
                    }
                )
        return pd.DataFrame(rows), "alpaca_5m_mock"

    monkeypatch.setattr(us_mod, "fetch_us_upcoming_earnings_tickers", _fake_earn)
    monkeypatch.setattr(us_mod, "fetch_us_recent_hf_struct3", _fake_hf)

    plan = compute_us_u100_shortterm_plan(
        cache_dir=tmp_path,
        refresh_daily=False,
        fetch_live_hf=True,
        fetch_earnings_shield=True,
    )
    assert plan["earn_shield_source"] == "nasdaq_earnings_calendar_mock"
    assert len(plan["earn_shield_skipped"]) == 1
    assert plan["earn_shield_skipped"][0] not in plan["selected_longs"]
    assert captured_kwargs["lookahead_days"] == 1
    assert "7f)" in plan["hf_source"]

    # 3) Verify active_regime stays frozen on non-rebalance day while next_plan_regime updates
    eng = USU100CleanPaperEngine(tmp_path / "us_ledger.json", USU100ShortTermConfig())
    eng.state["inception_date"] = "2026-12-16"
    quotes = {
        "MCD": {"last": 300.0, "vwap": 300.0, "open_gap_pct": 0.1, "chg_pct": 0.2},
        "QQQ": {"last": 630.0, "vwap": 630.0, "open_gap_pct": 0.0, "chg_pct": 0.0},
        "SPY": {"last": 680.0, "chg_pct": 0.0},
        "GLD": {"last": 330.0, "chg_pct": 0.0},
    }
    st1 = eng.step_live(
        plan={"strategy_id": "US", "regime": "BEAR_DEFENSIVE", "target_weights": {"MCD": 0.25, "QQQ": -0.15}},
        quotes=quotes,
        session_date_et="2026-12-16",
        et_hhmm="0932",
    )
    assert st1["active_regime"] == "BEAR_DEFENSIVE"
    assert st1["next_plan_regime"] == "BEAR_DEFENSIVE"
    eng.settle_end_of_day("2026-12-16", et_hhmm="1610")

    # Day 2 (sess=1 < 3): plan switches to CAUTIOUS, but active_regime must stay BEAR_DEFENSIVE
    st2 = eng.step_live(
        plan={"strategy_id": "US", "regime": "CAUTIOUS", "target_weights": {"MCD": 0.65, "QQQ": -0.12}},
        quotes=quotes,
        session_date_et="2026-12-17",
        et_hhmm="0932",
    )
    assert st2["active_regime"] == "BEAR_DEFENSIVE"
    assert st2["regime"] == "BEAR_DEFENSIVE"
    assert st2["next_plan_regime"] == "CAUTIOUS"


def test_ashare_cloud_waterfall_breadth_monitor_triggers_and_clears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pandas as pd

    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    dates = pd.bdate_range("2026-10-01", periods=25).strftime("%Y-%m-%d").tolist()
    syms = [f"sh600{i:03d}" for i in range(1, 31)]
    rows = []
    for sym in syms:
        for i, d_s in enumerate(dates):
            # Stable 10.0 for 20 days, then sharp 5-day crash (-7%) so breadth=0%, ret5=-7%, ret1=-2%
            px = 10.0 if i < 20 else round(10.0 * (1.0 - 0.014 * (i - 19)), 4)
            rows.append({"date": d_s, "symbol": sym, "close": px})
    cache_p = tmp_path / "cn_breadth_cache.parquet"
    pd.DataFrame(rows).to_parquet(cache_p, index=False)

    base_plan = {
        "signal_date": "2026-12-16",
        "pools": {
            "cn_100w": {"regime": "NORMAL_ROTATION", "planned_buys": [{"symbol": "sh600001"}], "planned_sells": []},
            "cn_5w": {"regime": "NORMAL_ROTATION", "planned_buys": [{"symbol": "sh600002"}], "planned_sells": []},
        },
    }
    st100 = {"open_positions": [{"symbol": "sh600001", "name": "A", "quantity": 1000, "last_px": 9.3}]}
    st5 = {"open_positions": [{"symbol": "sh600002", "name": "B", "quantity": 500, "last_px": 9.3}]}

    # Pass empty live quotes so it evaluates the cached crash cleanly offline
    updated, meta = refresh_ashare_cloud_waterfall_plan(
        plan=base_plan,
        breadth_cache_path=cache_p,
        state_100w=st100,
        state_5w=st5,
        quotes={},
    )
    assert meta["updated"] is True
    assert set(meta["panic_pools"]) == {"cn_100w", "cn_5w"}
    assert updated["pools"]["cn_100w"]["regime"] == "WATERFALL_PANIC_CASH"
    assert updated["pools"]["cn_100w"]["planned_buys"] == []
    assert len(updated["pools"]["cn_100w"]["planned_sells"]) == 1
    assert updated["pools"]["cn_100w"]["planned_sells"][0]["reason"] == "WATERFALL_PANIC_EXIT"
    assert updated["pools"]["cn_5w"]["regime"] == "WATERFALL_PANIC_CASH"

    # Now append a strong rebound day via quotes -> panic clears
    rebound_quotes = {
        sym: {"last": 10.5, "quote_ts": "20261106150000"} for sym in syms
    }
    cleared, meta2 = refresh_ashare_cloud_waterfall_plan(
        plan=updated,
        breadth_cache_path=cache_p,
        state_100w=st100,
        state_5w=st5,
        quotes=rebound_quotes,
    )
    assert meta2["panic_pools"] == []
    assert cleared["pools"]["cn_100w"]["regime"] == "NORMAL_ROTATION"
    assert cleared["pools"]["cn_100w"]["needs_local_rescan_after_panic"] is True


def test_us_phase5b_long_only_bear_cash_gld45_and_no_retrigger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify US Phase 5B: 0% stocks/0% short in BEAR + 45% TrendGLD + no premature cash retrigger."""
    import numpy as np
    import pandas as pd

    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    dates = pd.bdate_range("2026-05-01", periods=140).strftime("%Y-%m-%d").tolist()
    rows = []
    rng = np.random.default_rng(11)
    for tk in ["QQQ", "SPY", "GLD"] + [f"US{i:02d}" for i in range(1, 13)]:
        if tk == "QQQ":
            arr = 500.0 * (0.997 ** np.arange(len(dates)))  # BEAR_DEFENSIVE
        elif tk == "GLD":
            arr = 250.0 * (1.002 ** np.arange(len(dates)))  # strong gold uptrend
        else:
            arr = 100.0 * np.cumprod(1.0 + 0.001 + rng.normal(0.0, 0.004, size=len(dates)))
        for d_s, px in zip(dates, arr, strict=False):
            rows.append(
                {
                    "ticker": tk,
                    "date": d_s,
                    "open": float(px),
                    "high": float(px * 1.004),
                    "low": float(px * 0.996),
                    "close": float(px),
                    "volume": 1_000_000.0,
                }
            )
    pd.DataFrame(rows).to_parquet(tmp_path / "us106_1d_5y.parquet", index=False)

    plan = compute_us_u100_shortterm_plan(
        cache_dir=tmp_path,
        refresh_daily=False,
        fetch_live_hf=False,
        fetch_earnings_shield=False,
    )
    assert plan["strategy_id"] == "US_U100_ST_Top8_3d_InstCore_HFExt3_CC82_SM20_GLD45_BullDip75_DRDB13"
    assert plan["regime"] == "BEAR_DEFENSIVE"
    assert "QQQ" not in plan["target_weights"]
    assert plan["target_weights"] == {"GLD": 0.45}

    # Verify Phase 6 60d pairwise correlation cap (<= 0.82) blocks exact duplicate twin tickers (e.g. GOOG/GOOGL)
    bull_rows = []
    rng2 = np.random.default_rng(29)
    base_wave = rng2.normal(0.003, 0.008, size=len(dates))
    for tk in ["QQQ", "SPY", "GLD"] + [f"US{i:02d}" for i in range(1, 13)]:
        if tk in ("QQQ", "SPY"):
            arr = 500.0 * (1.002 ** np.arange(len(dates)))
        elif tk == "GLD":
            arr = 250.0 * (0.999 ** np.arange(len(dates)))
        elif tk in ("US01", "US02"):
            # Twin 0.999-correlated leaders -> CorrCap 0.82 must allow only ONE of (US01, US02)!
            arr = 100.0 * np.cumprod(1.0 + base_wave + (0.001 if tk == "US01" else 0.0009))
        else:
            arr = 100.0 * np.cumprod(1.0 + 0.001 + rng2.normal(0.0, 0.010, size=len(dates)))
        for d_s, px in zip(dates, arr, strict=False):
            bull_rows.append(
                {"ticker": tk, "date": d_s, "open": float(px), "high": float(px * 1.004), "low": float(px * 0.996), "close": float(px), "volume": 1_000_000.0}
            )
    pd.DataFrame(bull_rows).to_parquet(tmp_path / "us106_1d_5y.parquet", index=False)
    bull_plan = compute_us_u100_shortterm_plan(
        cache_dir=tmp_path, refresh_daily=False, fetch_live_hf=False, fetch_earnings_shield=False
    )
    assert bull_plan["regime"] == "BULL"
    assert not ({"US01", "US02"} <= set(bull_plan["selected_longs"]))
    assert CN_100W_CFG.score_ema_span == 3 and CN_100W_CFG.waterfall_ret5_threshold == -0.035
    assert CN_5W_CFG.score_ema_span == 3 and CN_5W_CFG.topk == 7 and CN_5W_CFG.retain_topk == 10

    # Verify 100%-cash BEAR exit does NOT prematurely re-trigger rebalance next day when sess < 3
    eng = USU100CleanPaperEngine(tmp_path / "us_bear_cash.json", USU100ShortTermConfig())
    eng.state["inception_date"] = "2026-12-16"
    quotes = {
        "MCD": {"last": 300.0, "vwap": 300.0, "open_gap_pct": 0.0, "chg_pct": 0.0},
        "QQQ": {"last": 630.0, "vwap": 630.0, "open_gap_pct": 0.0, "chg_pct": 0.0},
        "SPY": {"last": 680.0, "chg_pct": 0.0},
        "GLD": {"last": 330.0, "chg_pct": 0.0},
    }
    st1 = eng.step_live(
        plan={"strategy_id": "US", "regime": "BEAR_DEFENSIVE", "target_weights": {}},
        quotes=quotes,
        session_date_et="2026-12-16",
        et_hhmm="0935",
    )
    assert st1["open_positions"] == []
    assert st1["last_rebalance_date"] == "2026-12-16"
    eng.settle_end_of_day("2026-12-16", et_hhmm="1610")

    # Day 2 (sess=1 < 3): even if plan flips to BULL with MCD, open_positions MUST stay empty until sess >= 3
    st2 = eng.step_live(
        plan={"strategy_id": "US", "regime": "BULL", "target_weights": {"MCD": 0.98}},
        quotes=quotes,
        session_date_et="2026-12-17",
        et_hhmm="0935",
    )
    assert st2["open_positions"] == []
    assert st2["active_regime"] == "BEAR_DEFENSIVE"
    assert st2["next_plan_regime"] == "BULL"


def test_auto_catchup_resolves_real_wall_clock_and_unsettled_markets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Delayed GitHub Actions cron runners must execute the market actually open/due now."""
    import importlib.util
    import json
    from datetime import datetime
    from zoneinfo import ZoneInfo

    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    script_path = Path(__file__).resolve().parents[1] / "scripts/run_github_cloud_step.py"
    spec = importlib.util.spec_from_file_location("run_github_cloud_step", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    env = tmp_path / "platform/runtime/paper_live_env"
    for sub, d_s in [
        ("cn_100w", "2026-12-22"),
        ("cn_5w", "2026-12-22"),
        ("hk_100w", "2026-12-22"),
        ("hk_5w", "2026-12-22"),
        ("us_100k", "2026-12-21"),
    ]:
        p = env / sub / "ledger.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"last_settled_date": d_s}), encoding="utf-8")

    bjt = ZoneInfo("Asia/Shanghai")
    # 1) 22:45 BJT (= 09:45 ET Tue) when CN/HK already settled -> must run us_tick only!
    t_us_open = datetime(2026, 12, 22, 22, 45, tzinfo=bjt)
    assert mod.plan_auto_catchup_tasks(tmp_path, now_bjt=t_us_open) == ["us_tick"]

    # 2) 10:00 BJT Tue -> CN & HK both open
    t_apac_open = datetime(2026, 12, 22, 10, 0, tzinfo=bjt)
    assert mod.plan_auto_catchup_tasks(tmp_path, now_bjt=t_apac_open) == ["cn_tick", "hk_tick"]

    # 3) 16:30 BJT Tue when CN/HK NOT yet settled for 2026-12-22 -> catch up both postcloses!
    for sub in ("cn_100w", "cn_5w", "hk_100w", "hk_5w"):
        (env / sub / "ledger.json").write_text(json.dumps({"last_settled_date": "2026-12-21"}), encoding="utf-8")
    t_apac_post = datetime(2026, 12, 22, 16, 30, tzinfo=bjt)
    assert mod.plan_auto_catchup_tasks(tmp_path, now_bjt=t_apac_post) == ["cn_postclose", "hk_postclose"]

    # 4) 05:15 BJT Wed (= 16:15 ET Tue) when US not settled for 2026-12-22 -> us_postclose
    t_us_post = datetime(2026, 12, 23, 5, 15, tzinfo=bjt)
    assert mod.plan_auto_catchup_tasks(tmp_path, now_bjt=t_us_post) == ["us_postclose"]
    # Once settled -> idempotent empty list
    (env / "us_100k/ledger.json").write_text(json.dumps({"last_settled_date": "2026-12-22"}), encoding="utf-8")
    assert mod.plan_auto_catchup_tasks(tmp_path, now_bjt=t_us_post) == []

    # 5) Saturday 12:00 BJT = Friday 23:00 ET -> catches up unsettled Friday US close;
    #    Saturday 18:00 BJT = Saturday 05:00 ET -> true weekend in all 3 markets -> empty list
    t_fri_ny_late = datetime(2026, 12, 26, 12, 0, tzinfo=bjt)
    assert mod.plan_auto_catchup_tasks(tmp_path, now_bjt=t_fri_ny_late) == ["us_postclose"]
    t_sat_both = datetime(2026, 12, 26, 18, 0, tzinfo=bjt)
    assert mod.plan_auto_catchup_tasks(tmp_path, now_bjt=t_sat_both) == []


def test_exchange_timestamp_holiday_guard_blocks_stale_holiday_trades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """US/HK/CN holiday guard must block trading & EOD settlement on stale prior-day quotes."""
    import importlib.util
    import json
    from datetime import datetime
    from zoneinfo import ZoneInfo

    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    script_path = Path(__file__).resolve().parents[1] / "scripts/run_github_cloud_step.py"
    spec = importlib.util.spec_from_file_location("run_github_cloud_step_hol", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1) Date extraction across Yahoo US, Tencent HK, and Tencent CN formats
    assert mod.extract_quote_date("2026-12-24 13:00:00") == "2026-12-24"
    assert mod.extract_quote_date("2026/12/24 11:59:59") == "2026-12-24"
    assert mod.extract_quote_date("20261225161409") == "2026-12-25"
    assert mod.extract_quote_date("") == ""
    assert mod.extract_quote_date(None) == ""

    # 2) Benchmark check: Christmas Day 2026-12-25 with stale 2026-12-24 quotes -> CLOSED
    stale_us = {
        "QQQ": {"last": 680.84, "quote_ts": "2026-12-24 13:00:00"},
        "SPY": {"last": 740.23, "quote_ts": "2026-12-24 13:00:00"},
    }
    assert mod.is_market_session_active(stale_us, ("QQQ", "SPY"), "2026-12-25") == (
        False,
        "2026-12-24",
    )
    assert mod.is_market_session_active(stale_us, ("QQQ", "SPY"), "2026-12-24") == (
        True,
        "2026-12-24",
    )
    assert mod.is_market_session_active({}, ("QQQ", "SPY"), "2026-12-25") == (
        False,
        "unavailable",
    )

    # 3) End-to-end run_us_step on Christmas Day must NOT execute due 3/3 rebalance or EOD settle
    us_dir = tmp_path / "platform/runtime/paper_live_env/us_100k"
    us_dir.mkdir(parents=True, exist_ok=True)
    plan_payload = {
        "signal_date": "2026-12-24",
        "strategy_id": "US_U100_ST_Top8_3d_InstCore_HFExt3_CC82_SM20",
        "regime": "CAUTIOUS",
        "target_weights": {"LMT": 0.50},
    }
    (us_dir / "latest_plan.json").write_text(json.dumps(plan_payload), encoding="utf-8")
    eng = USU100CleanPaperEngine(us_dir / "ledger.json", USU100ShortTermConfig())
    eng.state["sessions_since_rebalance"] = 3
    eng.state["last_settled_date"] = "2026-12-24"
    eng.save()

    class _FakeChristmasDT(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return datetime(2026, 12, 25, 16, 10, tzinfo=tz or ZoneInfo("America/New_York"))

    monkeypatch.setattr(mod, "datetime", _FakeChristmasDT)
    monkeypatch.setattr(mod, "fetch_us_live_quotes_with_vwap", lambda _tks: stale_us)
    res_us = mod.run_us_step(tmp_path, postclose=True)
    assert res_us.get("skipped_closed_market") is True
    assert res_us.get("benchmark_quote_date") == "2026-12-24"
    reloaded = json.loads((us_dir / "ledger.json").read_text(encoding="utf-8"))
    assert reloaded["sessions_since_rebalance"] == 3
    assert reloaded["last_settled_date"] == "2026-12-24"
    assert reloaded["trade_log"] == []

    # 4) End-to-end run_hk_step on Christmas Day must NOT increment HK sessions or add fake NAV bar
    hk_dir_100 = tmp_path / "platform/runtime/paper_live_env/hk_100w"
    hk_dir_5 = tmp_path / "platform/runtime/paper_live_env/hk_5w"
    hk_dir_100.mkdir(parents=True, exist_ok=True)
    hk_dir_5.mkdir(parents=True, exist_ok=True)
    hk_plan = {
        "signal_date": "2026-12-24",
        "regime": "CAUTIOUS",
        "pools": {
            "hk_100w": {"strategy_id": HK_100W_CFG.strategy_id, "regime": "CAUTIOUS", "target_weights": {}},
            "hk_5w": {"strategy_id": HK_5W_CFG.strategy_id, "regime": "CAUTIOUS", "target_weights": {}},
        },
    }
    (tmp_path / "platform/runtime/paper_live_env/hk_dual_latest_plan.json").write_text(
        json.dumps(hk_plan), encoding="utf-8"
    )
    e100 = HKCleanPoolPaperEngine(hk_dir_100 / "ledger.json", HK_100W_CFG)
    e5 = HKCleanPoolPaperEngine(hk_dir_5 / "ledger.json", HK_5W_CFG)
    e100.state["sessions_since_rebalance"] = 6
    e100.state["last_settled_date"] = "2026-12-24"
    e100.save()
    e5.state["sessions_since_rebalance"] = 6
    e5.state["last_settled_date"] = "2026-12-24"
    e5.save()

    stale_hk = {
        "2800.HK": {"last": 22.86, "quote_ts": "2026/12/24 11:59:59"},
        "3033.HK": {"last": 3.546, "quote_ts": "2026/12/24 11:59:59"},
    }
    monkeypatch.setattr(mod, "fetch_hk_live_quotes_with_vwap", lambda _tks, prefer_yahoo=False: stale_hk)
    res_hk = mod.run_hk_step(tmp_path, postclose=True)
    assert res_hk.get("skipped_closed_market") is True
    assert json.loads((hk_dir_100 / "ledger.json").read_text())["sessions_since_rebalance"] == 6
    assert json.loads((hk_dir_5 / "ledger.json").read_text())["sessions_since_rebalance"] == 6


def test_phase7_us_f4_gld45_bulldip75_and_downrelu_db60(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify US Phase 7 F4: GLD > MA45 gate, Hybrid Bull-Dip (75%/15%), and DownReLU(down_beta60)."""
    import numpy as np
    import pandas as pd

    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    # 210 sessions: QQQ climbs steadily above MA200 then dips mildly (-3% below MA20, > MA60, > MA200, dd60 > -8%)
    dates = pd.bdate_range("2026-01-02", periods=210).strftime("%Y-%m-%d").tolist()
    n = len(dates)
    qqq_arr = np.empty(n, dtype=float)
    qqq_arr[:195] = 400.0 * (1.0018 ** np.arange(195))
    peak_q = qqq_arr[194]
    # Gentle 15-day dip: ends ~3.2% below peak -> below MA20, still above MA60 & MA200, dd60 ~ -3.2% > -8%
    qqq_arr[195:] = peak_q * np.linspace(0.995, 0.968, 15)

    # GLD: dips slightly below MA20 in last 5 days, while clearly above MA45 -> GLD > MA45 must be True!
    gld_arr = np.empty(n, dtype=float)
    gld_arr[:185] = 220.0 * (1.0012 ** np.arange(185))
    gld_arr[185:203] = gld_arr[184] * np.linspace(1.01, 1.09, 18)
    gld_arr[203:] = gld_arr[202] * np.linspace(0.99, 0.975, 7)

    rng = np.random.default_rng(123)
    rows = []
    for i, d_s in enumerate(dates):
        for tk, px in (("QQQ", qqq_arr[i]), ("SPY", qqq_arr[i] * 1.1), ("GLD", gld_arr[i])):
            rows.append(
                {
                    "ticker": tk,
                    "date": d_s,
                    "open": float(px),
                    "high": float(px * 1.003),
                    "low": float(px * 0.997),
                    "close": float(px),
                    "volume": 1_000_000.0,
                }
            )
    # 12 stocks; make US_CRASH crash 3x harder on QQQ down-days so DownReLU(db60) penalizes its score
    qqq_r = np.diff(qqq_arr, prepend=qqq_arr[0]) / np.maximum(qqq_arr, 1e-6)
    for k in range(1, 13):
        tk = f"US{k:02d}"
        eps = rng.normal(0.0012, 0.004, size=n)
        if k == 12:
            # Extreme downside beta on QQQ down days
            step_r = np.where(qqq_r < 0.0, qqq_r * 3.2, 0.002 + eps * 0.3)
        else:
            step_r = np.where(qqq_r < 0.0, qqq_r * (0.4 + 0.05 * k) + eps * 0.2, 0.0015 + eps)
        px_s = 100.0 * np.cumprod(1.0 + step_r)
        for i, d_s in enumerate(dates):
            px = float(px_s[i])
            rows.append(
                {
                    "ticker": tk,
                    "date": d_s,
                    "open": px,
                    "high": px * 1.004,
                    "low": px * 0.996,
                    "close": px,
                    "volume": 1_000_000.0,
                }
            )
    pd.DataFrame(rows).to_parquet(tmp_path / "us106_1d_5y.parquet", index=False)

    plan_f4 = compute_us_u100_shortterm_plan(
        cache_dir=tmp_path,
        refresh_daily=False,
        fetch_live_hf=False,
        fetch_earnings_shield=False,
    )
    diag = plan_f4["regime_diagnostics"]
    assert plan_f4["regime"] == "CAUTIOUS_BULL_DIP"
    assert diag["bull_dip_active"] is True
    assert diag["gold_uptrend"] is True
    assert diag["gld_ma_gate_window"] == 45
    assert diag["long_weight"] == 0.75
    assert diag["gld_weight"] == 0.15
    assert plan_f4["target_weights"].get("GLD") == 0.15

    # Verify DownReLU(down_beta60) lowers score of extreme-down-beta US12 vs lam=0
    plan_nodr = compute_us_u100_shortterm_plan(
        cache_dir=tmp_path,
        cfg=USU100ShortTermConfig(down_beta_relu_lam=0.0),
        refresh_daily=False,
        fetch_live_hf=False,
        fetch_earnings_shield=False,
    )
    sc_f4 = {r["ticker"]: r["score"] for r in plan_f4["top20_ranked"]}
    sc_nodr = {r["ticker"]: r["score"] for r in plan_nodr["top20_ranked"]}
    assert sc_f4["US12"] < sc_nodr["US12"]


def test_phase7_hk_f8_tnx_sb10_dual_ma_gold_and_mdd120(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HK Phase 7 F8: strictly T-1 ^TNX + SB10 inverse boosts (capped <=0.30) & 20/25% dual-MA gold."""
    import numpy as np
    import pandas as pd

    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    dates = pd.bdate_range("2026-04-01", periods=150).strftime("%Y-%m-%d").tolist()
    rows = []
    for i, d in enumerate(dates):
        hsi_px = 25.0 * (0.9985**i)  # BEAR_DEFENSIVE
        gld_px = 1400.0 * (1.0015**i)  # Ends ~1750 HKD (1 lot=8,750 HKD, affordable at 50k NAV)
        rows.extend(
            [
                {"ticker": "2800.HK", "date": d, "open": hsi_px, "high": hsi_px * 1.003, "low": hsi_px * 0.997, "close": hsi_px, "volume": 1e6},
                {"ticker": "2840.HK", "date": d, "open": gld_px, "high": gld_px * 1.003, "low": gld_px * 0.997, "close": gld_px, "volume": 1e4},
                {"ticker": "7500.HK", "date": d, "open": 2.2, "high": 2.2, "low": 2.2, "close": 2.2, "volume": 1e6},
            ]
        )
    rng = np.random.default_rng(77)
    for tk, px0, dr in [
        ("1398.HK", 5.0, 0.0020),
        ("0939.HK", 6.0, 0.0019),
        ("3988.HK", 4.0, 0.0018),
        ("0992.HK", 2.0, 0.0017),
        ("0857.HK", 2.5, 0.0016),
        ("0883.HK", 4.5, 0.0015),
        ("2899.HK", 2.8, 0.0014),
        ("0285.HK", 8.0, 0.0013),
    ]:
        arr = px0 * np.cumprod(1.0 + dr + rng.normal(0.0, 0.003, size=len(dates)))
        for i, d in enumerate(dates):
            px = float(arr[i])
            rows.append({"ticker": tk, "date": d, "open": px, "high": px * 1.004, "low": px * 0.996, "close": px, "volume": 5e5})
    pd.DataFrame(rows).to_parquet(tmp_path / "hk36_1d_5y.parquet", index=False)

    # 1) Without macro caches -> graceful False fallback, BEAR 2840.HK Gold = min(0.25, 0.985 - eq - inv)!
    p_base = compute_hk_dual_pool_plans(cache_dir=tmp_path, refresh_daily=False)
    assert p_base["regime"] == "BEAR_DEFENSIVE"
    assert p_base["tnx_rising_t1"] is False
    assert p_base["southbound_10d_outflow"] is False
    assert p_base["gld_2840_uptrend"] is True
    base_inv_100 = p_base["pools"]["hk_100w"]["effective_h75_weight"]
    expected_gld_100 = round(min(0.25, max(0.0, 0.985 - 0.55 - base_inv_100)), 6)
    assert abs(p_base["pools"]["hk_100w"]["target_weights"]["2840.HK"] - expected_gld_100) <= 1e-4
    assert p_base["pools"]["hk_100w"]["target_weights"]["2840.HK"] > 0.18
    assert "2840.HK" in p_base["pools"]["hk_5w"]["target_weights"]

    # 2) Write strictly T-1 rising ^TNX (> MA20) & negative 10d Southbound caches -> inverse ETF boosts (capped <= 0.30)!
    tnx_rows = [{"date": d, "symbol": "^TNX", "close": 4.0 + 0.01 * i} for i, d in enumerate(dates)]
    pd.DataFrame(tnx_rows).to_parquet(tmp_path / "hk_macro_crossmarket.parquet", index=False)
    sb_rows = [{"date": d, "southbound_net_buy": -1200.0} for d in dates]
    pd.DataFrame(sb_rows).to_parquet(tmp_path / "hk_southbound_daily.parquet", index=False)

    p_boost = compute_hk_dual_pool_plans(cache_dir=tmp_path, refresh_daily=False)
    assert p_boost["tnx_rising_t1"] is True
    # Verify strictly T-1: asof_date must be strictly < signal_date!
    assert p_boost["tnx_diagnostics"]["tnx_asof_date"] < p_boost["signal_date"]
    assert p_boost["southbound_10d_outflow"] is True
    assert p_boost["pools"]["hk_100w"]["effective_h75_weight"] > base_inv_100
    assert p_boost["pools"]["hk_100w"]["effective_h75_weight"] <= 0.30
    assert p_boost["pools"]["hk_5w"]["effective_h75_weight"] <= 0.30


def test_phase7_ashare_db60bm07_smp275_and_vcdv10(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify A-share Phase 7: CN100w DB60bm07 + CN5w paired score_margin=2.75 & mkt_down_vol10 throttle."""
    import numpy as np
    import pandas as pd
    import qtrade.research.ashare_dual_pool_engine as cn_mod

    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    monkeypatch.setattr(cn_mod, "fetch_ashare_tencent_quotes", lambda _syms: {})

    assert CN_100W_CFG.strategy_id == "CN100w_Top20_8d_Drop2_A36MM_DB60bm07_EMA3_CSB50_65_Bond511090_L2P50"
    assert CN_100W_CFG.down_beta60_bm_weight == 0.07
    assert CN_5W_CFG.strategy_id == "CN5w_Top7_8d_Drop1_A36A48_ST20_EMA3_SMP275_VCdv10_CSB75_70_Bond511090_L2P50"
    assert CN_5W_CFG.paired_score_margin == 2.75
    assert CN_5W_CFG.vol_cap_down10 == 0.35

    dates = pd.bdate_range("2026-07-01", periods=90).strftime("%Y-%m-%d").tolist()
    syms = [f"sh600{i:03d}" for i in range(1, 26)]
    rng = np.random.default_rng(99)

    stock_rows = []
    score_rows = []
    # Benchmark sh510300 + sharp volatile last 10 sessions (alternating -3.8% / +3.5%) so mkt_down_vol10 > 0.35
    # while MA20 breadth stays >= 0.25 (so NOT waterfall panic, purely VolCap down10 throttle!)
    bm_px = 4.0
    for i, d in enumerate(dates):
        bm_r = (-0.038 if (i % 2 == 0) else 0.036) if i >= 80 else float(rng.normal(0.001, 0.01))
        bm_px *= 1.0 + bm_r
        stock_rows.append(
            {
                "date": d,
                "symbol": "sh510300",
                "hfq_close": bm_px,
                "raw_open": bm_px,
                "raw_high": bm_px * 1.01,
                "raw_close": bm_px,
                "volume": 1e7,
                "buy_eligible": True,
                "is_st": False,
                "suspended": False,
            }
        )

    for k, sym in enumerate(syms):
        px = 10.0 + (k % 5)
        for i, d in enumerate(dates):
            if i >= 80:
                r = -0.038 if (i % 2 == 0) else 0.039
            else:
                r = 0.002 + float(rng.normal(0.0, 0.008))
            px *= 1.0 + r
            stock_rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "hfq_close": px,
                    "raw_open": px * 0.998,
                    "raw_high": px * 1.01,
                    "raw_close": px,
                    "volume": 2e6,
                    "buy_eligible": True,
                    "is_st": False,
                    "suspended": False,
                }
            )
            # Linear descending score profile: sh600001 top, sh600015 rank 14 (outside retain_topk=10)
            base_s = 2.0 - 0.12 * k
            score_rows.append(
                {
                    "datetime": pd.Timestamp(d),
                    "symbol": sym,
                    "sc_a36": base_s,
                    "sc_a36_hl500": base_s,
                    "sc_a48_multi_raw": base_s,
                }
            )

    stock_df = pd.DataFrame(stock_rows)
    sc_path = tmp_path / "scores.parquet"
    pd.DataFrame(score_rows).to_parquet(sc_path, index=False)

    # Simulate CN 5w holding 7 stocks (including sh600012 at rank 11, outside retain_topk=10,
    # whose score gap vs best non-held challenger is < 2.75!) at ~95% invested NAV=50,000
    last_pxs = stock_df[stock_df["date"] == dates[-1]].set_index("symbol")["raw_close"].to_dict()
    held_5w_syms = ["sh600001", "sh600002", "sh600003", "sh600004", "sh600005", "sh600006", "sh600012"]
    open_pos_5w = []
    tot_mv = 0.0
    for s in held_5w_syms:
        q = int(6800 // (last_pxs[s] * 100)) * 100
        q = max(100, q)
        tot_mv += q * last_pxs[s]
        open_pos_5w.append(
            {"symbol": s, "name": s, "quantity": q, "last_px": last_pxs[s], "held_sessions": 8}
        )
    st_5w = {"nav_cny": tot_mv / 0.95, "open_positions": open_pos_5w}

    res = compute_ashare_dual_pool_plans(
        stock_df=stock_df,
        scores_parquet_path=sc_path,
        state_5w=st_5w,
    )
    p100 = res["pools"]["cn_100w"]
    p5 = res["pools"]["cn_5w"]
    assert p100["strategy_id"] == CN_100W_CFG.strategy_id
    assert p5["strategy_id"] == CN_5W_CFG.strategy_id

    # Verify CN 5w paired score_margin=2.75 blocked the marginal rank-drop of sh600012!
    diag5 = p5["waterfall_diagnostics"]
    assert diag5["paired_margin_blocks"] >= 1
    assert not any(s["reason"] == "RANK_DROP_ROTATION" for s in p5["planned_sells"])

    # Verify CN 5w mkt_down_vol10 > 35% throttled exposure & issued worst-first VOL_CAP_DOWN10_TRIM sell!
    assert diag5["mkt_down_vol10_ann_pct"] > 35.0
    assert diag5["vol_throttled"] is True
    assert diag5["effective_target_exposure"] < CN_5W_CFG.base_target_exposure
    assert p5["regime"] == "VOL_THROTTLED_ROTATION"
    assert any(s["reason"] == "VOL_CAP_DOWN10_TRIM" for s in p5["planned_sells"])


def test_phase8_ashare_cloud_slow_bleed_bond_parking_and_l2_profit_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Phase 8: decoupled CloudSlowBleed (non-rebalance!), T+0 sh511090 parking/release, & L2 50% lock."""
    import pandas as pd

    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")

    # 1) Build 30-session breadth panel mimicking 2026-12-22..25 slow bleed:
    #    First 24 days gentle uptrend (breadth ~100%), then 6-day gradual drift (-0.7%/day ->
    #    breadth drops from 100% -> 26%, br20_chg5 = -74pp <= -30pp, ew_idx < MA20 & MA5 < MA20,
    #    while NOT tripping WF16/-3.5% panic!).
    dates = pd.bdate_range("2026-11-16", periods=30).strftime("%Y-%m-%d").tolist()
    syms = [f"sh600{i:03d}" for i in range(1, 31)]
    rows = []
    for idx_s, sym in enumerate(syms):
        px = 10.0
        for i, d_s in enumerate(dates):
            if i < 24:
                px *= 1.003
            else:
                # 8 stocks stay resilient (+0.1%), 22 stocks drift down -0.85%/d -> breadth = 8/30 = 26.7% (> 16% & 18%)
                px *= 1.001 if idx_s < 8 else 0.9915
            rows.append({"date": d_s, "symbol": sym, "close": round(px, 4)})
    cache_p = tmp_path / "cn_breadth_cache.parquet"
    pd.DataFrame(rows).to_parquet(cache_p, index=False)

    piv = pd.DataFrame(rows).pivot(index="date", columns="symbol", values="close").sort_index()
    diag = compute_cloud_slow_bleed_diagnostics(piv)
    assert 0.20 < diag["wf_breadth"] < 0.35
    assert diag["br20_chg5"] <= -0.30
    assert diag["vel_stk_active"] is True
    assert diag["ew_bear_active"] is True

    # Setup mid-cycle ledgers (sessions_since_rebalance = 3 < 8! Strictly NON-rebalance day!)
    eng100 = AShareCleanPoolPaperEngine(tmp_path / "cn100.json", CN_100W_CFG)
    eng5 = AShareCleanPoolPaperEngine(tmp_path / "cn5.json", CN_5W_CFG)
    eng100.state.update(
        {
            "last_rebalance_date": "2026-12-20",
            "sessions_since_rebalance": 3,
            "cash_cny": 80_000.0,
            "nav_cny": 1_000_000.0,
            "open_positions": [
                {
                    "symbol": "sh600001",
                    "name": "龙头A",
                    "role": "LEADER_STOCK",
                    "quantity": 6_000,
                    "avg_cost": 10.0,
                    "peak_px": 15.2,  # +52% peak gain, now 13.6 (-10.5% pullback >= 8% in weak mkt -> L2 fires!)
                    "l2_profit_locked": False,
                    "last_px": 13.6,
                    "held_sessions": 3,
                    "bought_today": False,
                    "bought_today_qty": 0,
                },
                *[
                    {
                        "symbol": f"sh6000{k:02d}",
                        "name": f"龙头{k}",
                        "role": "LEADER_STOCK",
                        "quantity": 9_300,
                        "avg_cost": 10.0,
                        "peak_px": 10.3,
                        "l2_profit_locked": False,
                        "last_px": 10.0,
                        "held_sessions": 3,
                        "bought_today": False,
                        "bought_today_qty": 0,
                    }
                    for k in range(2, 11)
                ],
            ],
        }
    )
    eng100.save()
    eng5.state.update(
        {
            "last_rebalance_date": "2026-12-20",
            "sessions_since_rebalance": 3,
            "cash_cny": 3_000.0,
            "nav_cny": 50_000.0,
            "open_positions": [
                {
                    "symbol": "sh600001",
                    "name": "牛股A",
                    "role": "LEADER_STOCK",
                    "quantity": 1_000,
                    "avg_cost": 10.0,
                    "peak_px": 15.5,  # +55% peak, now 13.5 (-12.9% pullback >= 12% -> L2 fires!)
                    "l2_profit_locked": False,
                    "last_px": 13.5,
                    "held_sessions": 3,
                    "bought_today": False,
                    "bought_today_qty": 0,
                },
                {
                    "symbol": "sh600002",
                    "name": "弱股B",
                    "role": "LEADER_STOCK",
                    "quantity": 2_000,
                    "avg_cost": 11.0,
                    "peak_px": 11.0,
                    "l2_profit_locked": False,
                    "last_px": 10.0,
                    "held_sessions": 3,
                    "bought_today": False,
                    "bought_today_qty": 0,
                },
                {
                    "symbol": "sh600003",
                    "name": "中股C",
                    "role": "LEADER_STOCK",
                    "quantity": 1_350,
                    "avg_cost": 10.0,
                    "peak_px": 10.2,
                    "l2_profit_locked": False,
                    "last_px": 10.0,
                    "held_sessions": 3,
                    "bought_today": False,
                    "bought_today_qty": 0,
                },
            ],
        }
    )
    eng5.save()

    base_plan = {
        "signal_date": "2026-12-25",
        "pools": {
            "cn_100w": {"regime": "NORMAL_ROTATION", "planned_buys": [], "planned_sells": []},
            "cn_5w": {"regime": "NORMAL_ROTATION", "planned_buys": [], "planned_sells": []},
        },
    }
    plan_sb, meta = refresh_ashare_cloud_waterfall_plan(
        plan=base_plan,
        breadth_cache_path=cache_p,
        state_100w=eng100.state,
        state_5w=eng5.state,
        quotes={},
    )
    assert meta["panic_pools"] == []
    assert set(meta["slow_bleed_pools"]) == {"cn_100w", "cn_5w"}
    p100 = plan_sb["pools"]["cn_100w"]
    p5 = plan_sb["pools"]["cn_5w"]
    assert p100["regime"] == "SLOW_BLEED_DEFENSE"
    assert p5["regime"] == "SLOW_BLEED_DEFENSE"
    assert p100["target_defensive_etf"]["symbol"] == "sh511090"
    assert p100["target_defensive_etf"]["target_weight"] >= 0.45
    assert p5["target_defensive_etf"]["symbol"] == "sh511090"
    assert p5["target_defensive_etf"]["target_weight"] >= 0.25
    assert any(s["reason"] == "L2_PARABOLIC_PROFIT_LOCK_50" for s in p100["decoupled_risk_sells"])
    assert any(s["reason"] == "CLOUD_SLOW_BLEED_TRIM_PRORATA" for s in p100["decoupled_risk_sells"])
    assert any(s["reason"] == "L2_PARABOLIC_PROFIT_LOCK_50" for s in p5["decoupled_risk_sells"])
    assert any(s["reason"] == "CLOUD_SLOW_BLEED_TRIM_WORST" for s in p5["decoupled_risk_sells"])

    # 2) Execute on NON-rebalance day (sessions_since_rebalance = 3 < 8):
    #    Must execute decoupled sells + buy sh511090 (0% stamp duty!) AND keep sessions_since_rebalance == 3!
    quotes = {
        "sh600001": {"last": 13.6, "vwap": 13.6, "open_gap_pct": 0.0, "chg_pct": -1.0, "name": "龙头A"},
        **{
            f"sh6000{k:02d}": {"last": 10.0, "vwap": 10.0, "open_gap_pct": 0.0, "chg_pct": -1.0, "name": f"龙头{k}"}
            for k in range(2, 11)
        },
        "sh511090": {"last": 124.45, "vwap": 124.45, "open_gap_pct": 0.1, "chg_pct": 0.2, "name": "30年国债ETF"},
    }
    st100_after = eng100.step_live(
        pool_plan=p100, quotes=quotes, session_date_cn="2026-12-28", bjt_hhmm="0935"
    )
    assert st100_after["sessions_since_rebalance"] == 3  # Strictly decoupled from 8d clock!
    assert st100_after["active_regime"] == "SLOW_BLEED_DEFENSE"
    pos100 = {p["symbol"]: p for p in st100_after["open_positions"]}
    assert "sh511090" in pos100
    assert pos100["sh511090"]["bought_today"] is False  # Real SSE T+0!
    assert pos100["sh511090"]["role"] == "DEFENSIVE_BOND_ETF"
    assert pos100["sh600001"]["l2_profit_locked"] is True  # Won't double-fire tomorrow!
    # Verify ETF buy fee had 0% stamp duty (~0.01% comm)
    etf_buy_rec = next(r for r in st100_after["trade_log"] if r["action"] == "BUY_BOND_ETF_PARK")
    assert abs(etf_buy_rec["fee"] - max(5.0, etf_buy_rec["notional"] * 0.0001)) < 0.05

    # Verify cn_5w also fits 1 lot (100 shares ≈ ¥12,445) of sh511090 after L2 + worst-first trim!
    st5_after = eng5.step_live(
        pool_plan=p5, quotes=quotes, session_date_cn="2026-12-28", bjt_hhmm="0935"
    )
    assert st5_after["sessions_since_rebalance"] == 3
    pos5 = {p["symbol"]: p for p in st5_after["open_positions"]}
    assert "sh511090" in pos5 and pos5["sh511090"]["quantity"] >= 100
    assert pos5["sh600001"]["l2_profit_locked"] is True

    # Verify L2 does NOT double-fire once l2_profit_locked=True
    ov_again = build_decoupled_risk_overlay(
        cfg=CN_100W_CFG, state=st100_after, risk_diag=diag
    )
    assert ov_again["l2_triggers_count"] == 0

    # 3) Next day risk clears -> T+0 releases sh511090 FIRST, then executes fast proportional re-entry!
    eng100.settle_end_of_day("2026-12-28", bjt_hhmm="1508")
    assert eng100.state["sessions_since_rebalance"] == 4
    clear_diag = dict(diag, wf_breadth=0.62, br20_chg5=0.18, wf_ret5=0.025, wf_ret1=0.012, vel_stk_active=False, ew_bear_active=False)
    ov_clear = build_decoupled_risk_overlay(
        cfg=CN_100W_CFG, state=eng100.state, risk_diag=clear_diag
    )
    assert ov_clear["regime"] == "NORMAL_ROTATION"
    assert ov_clear["target_defensive_etf"]["target_weight"] == 0.0
    assert len(ov_clear["decoupled_risk_buys"]) >= 2

    clear_plan = {
        "strategy_id": CN_100W_CFG.strategy_id,
        "regime": ov_clear["regime"],
        "target_defensive_etf": ov_clear["target_defensive_etf"],
        "decoupled_risk_sells": ov_clear["decoupled_risk_sells"],
        "decoupled_risk_buys": ov_clear["decoupled_risk_buys"],
        "planned_sells": [],
        "planned_buys": [],
    }
    st100_re = eng100.step_live(
        pool_plan=clear_plan, quotes=quotes, session_date_cn="2026-12-29", bjt_hhmm="0935"
    )
    assert st100_re["sessions_since_rebalance"] == 4  # Still decoupled!
    assert st100_re["active_regime"] == "NORMAL_ROTATION"
    pos100_re = {p["symbol"]: p for p in st100_re["open_positions"]}
    assert "sh511090" not in pos100_re  # Released T+0 first!
    assert any(r["action"] == "SELL_BOND_ETF_RELEASE" for r in st100_re["trade_log"])
    assert any(r["action"] == "BUY_RISK_REENTRY" for r in st100_re["trade_log"])
    # Partial T+1 check: pre-existing shares remain sellable while newly added shares are locked!
    re_pos = pos100_re["sh600002"]
    assert re_pos["bought_today_qty"] > 0
    assert eng100._sellable_qty(re_pos) == re_pos["quantity"] - re_pos["bought_today_qty"]
    assert eng100._sellable_qty(re_pos) > 0







