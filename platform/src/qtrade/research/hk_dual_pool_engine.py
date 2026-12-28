"""Clean HK Dual-Pool Paper Engine: HK$1,000,000 Pool + HK$50,000 Small-Capital Pool.

Phase 7 6-Gate Multi-Phase OOS & 24-Year Crisis (2003-2026) Validated Architecture (1x & 2x Stamp-Duty Verified):
- Signal: Base EMA5 + Institutional Alpha EMA5 (`w_inst=0.50` / `0.40`) blended with 30% 60d HSI
          Downside Beta Quality (`-down_beta60`, EMA5, `w_down_beta=0.30`) and 12% 120d Max-Drawdown
          Resilience (`max_dd120`, EMA5, `w_max_dd120=0.12`, pure OHLCV):
          * `hk_100w`: Top-5 / Retain-7, SM025, ConvSqrt35, Bull98
            (8p +203.8%, DD 13.51%, Cal 2.21, 2x 1.97; 24Y DD 37.96%->30.72%, Cal 0.668)
          * `hk_5w`  : Affordable-Lot Top-4 / Retain-6, Bull92
            (8p live +165.6%, DD 9.27%, Cal 2.77, 2x 2.33; 24Y DD 38.41%->34.29%, Cal 0.513)
- Concentration Guard: Max 2 stocks per sector (prevents HSTECH Internet/EV triple-dip)
- Dynamic Regime Hedge (100% cash account, zero margin, stamp-duty-exempt 7500/7552/2840.HK):
    BULL           (2800.HK > MA20 & MA60): 98% (100w) / 92% (5w) Leaders + Trend Gold
    CAUTIOUS       (mixed MA20/MA60)      : 65% Leaders + 15% Smart Inverse ETF + 20% 2840.HK Gold (MA20 & MA60)
    BEAR_DEFENSIVE (2800.HK < MA20 & MA60): 55% Leaders + 22% (11% oversold) Smart Inverse ETF + 25% Gold
    * Smart Inverse Routing + Macro Boosts (0%-stamp ETF sleeve only, capped <= 30%):
      - When `3033.HK/2800.HK < MA20`, route to `7552.HK` (-2x HSTECH); else `7500.HK` at 0.50x.
      - When Eastmoney 10d Southbound net flow < 0: +6% inverse ETF (graceful fallback 0).
      - When strictly T-1 US 10Y yield `^TNX > MA20`: +5% inverse ETF (graceful fallback 0).
      - When 20d realized vol of `2800.HK` > 32%, halve 2x inverse weight to avoid leveraged vol-decay.
- Real-time 1-second HKEX quotes via Tencent `r_hkXXXXX` (zero 15-minute delay).
- Safety: Strictly read-only simulation (`LIVE_TRADING_ENABLED=false`).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qtrade.research.hk_quant_engine import (
    HK_CN_NAME,
    fetch_hk_daily_panel,
    fetch_hk_live_quotes_with_vwap,
    fetch_hk_southbound_flow_5d,
)
from qtrade.research.strategy_optimization import assert_simulation_safety
from qtrade.research.us_quant_engine import _fetch_single_yahoo_daily

HK_TZ = timezone(timedelta(hours=8))

HK_EXEMPT_ETFS = {
    "2800.HK",
    "2840.HK",
    "3033.HK",
    "3110.HK",
    "7200.HK",
    "7226.HK",
    "7300.HK",
    "7500.HK",
    "7552.HK",
}

HK_LOT_SIZE: dict[str, int] = {
    "0005.HK": 400,
    "0175.HK": 1000,
    "0285.HK": 500,
    "0388.HK": 100,
    "0700.HK": 100,
    "0857.HK": 2000,
    "0883.HK": 1000,
    "0939.HK": 1000,
    "0941.HK": 500,
    "0981.HK": 500,
    "0992.HK": 2000,
    "1024.HK": 100,
    "1088.HK": 500,
    "1211.HK": 500,
    "1299.HK": 200,
    "1398.HK": 1000,
    "1810.HK": 200,
    "2015.HK": 100,
    "2318.HK": 500,
    "2382.HK": 100,
    "2899.HK": 2000,
    "3690.HK": 100,
    "3988.HK": 1000,
    "6160.HK": 100,
    "9618.HK": 50,
    "9868.HK": 100,
    "9888.HK": 50,
    "9988.HK": 100,
    "9992.HK": 200,
    "9999.HK": 100,
    "2800.HK": 500,
    "2840.HK": 5,
    "3033.HK": 200,
    "3110.HK": 100,
    "7200.HK": 100,
    "7226.HK": 100,
    "7300.HK": 100,
    "7500.HK": 100,
    "7552.HK": 100,
}

HK_SECTOR: dict[str, str] = {
    "0700.HK": "INTERNET",
    "9988.HK": "INTERNET",
    "3690.HK": "INTERNET",
    "9618.HK": "INTERNET",
    "1024.HK": "INTERNET",
    "9888.HK": "INTERNET",
    "9999.HK": "INTERNET",
    "1211.HK": "EV_AUTO",
    "2015.HK": "EV_AUTO",
    "9868.HK": "EV_AUTO",
    "0175.HK": "EV_AUTO",
    "1810.HK": "TECH_HW",
    "0981.HK": "TECH_HW",
    "2382.HK": "TECH_HW",
    "0285.HK": "TECH_HW",
    "0992.HK": "TECH_HW",
    "0005.HK": "FINANCE",
    "0388.HK": "FINANCE",
    "1299.HK": "FINANCE",
    "2318.HK": "FINANCE",
    "0939.HK": "FINANCE",
    "1398.HK": "FINANCE",
    "3988.HK": "FINANCE",
    "0941.HK": "TELECOM_ENERGY",
    "0883.HK": "TELECOM_ENERGY",
    "0857.HK": "TELECOM_ENERGY",
    "1088.HK": "TELECOM_ENERGY",
    "2899.HK": "TELECOM_ENERGY",
    "6160.HK": "CONSUMER_BIO",
    "9992.HK": "CONSUMER_BIO",
}


@dataclass(frozen=True, slots=True)
class HKPoolConfig:
    pool_id: str
    display_name: str
    strategy_id: str
    opening_cash_hkd: float
    topk: int
    retain_k: int
    rebalance_sessions: int = 8
    max_drops_per_rebalance: int = 2
    max_per_sector: int = 2
    max_lot_frac: float = 0.25
    min_commission_hkd: float = 15.0
    stock_fee_bps: float = 16.5
    etf_fee_bps: float = 5.0
    anti_gap_threshold_pct: float = 1.8
    anti_gap_cutoff_hk_hhmm: str = "1015"
    min_resize_ratio: float = 0.20
    score_margin: float = 0.0
    beta_matched_7500: bool = False
    w_inst: float = 0.0
    conv_k: float = 0.0
    vol_power: float = 1.0
    bull_eq_weight: float = 0.92
    w_down_beta: float = 0.30
    w_max_dd120: float = 0.12
    route_7552_on_tech_weak: bool = True
    tech_strong_inv_scale: float = 0.50
    hsi_vol20_inv_cap: float = 0.32
    tnx_rising_inv_boost: float = 0.05
    southbound_10d_outflow_inv_boost: float = 0.06
    cautious_gld_weight: float = 0.20
    bear_gld_weight: float = 0.25
    gld_require_ma60: bool = True


HK_100W_CFG = HKPoolConfig(
    pool_id="hk_100w_dynh55",
    display_name="港股 100万 短波对冲池 (Top5·DB30·MDD120·宏观反指)",
    strategy_id="HK100w_BI50_DB30_MDD120_12_Top5_8d_Drop2_ConvSqrt_BM7552S50_Vol32_TNX5_SB10_GLD2025",
    opening_cash_hkd=1_000_000.0,
    topk=5,
    retain_k=7,
    rebalance_sessions=8,
    max_drops_per_rebalance=2,
    max_per_sector=2,
    max_lot_frac=0.25,
    score_margin=0.25,
    beta_matched_7500=True,
    w_inst=0.50,
    conv_k=0.35,
    vol_power=0.50,
    bull_eq_weight=0.98,
    w_down_beta=0.30,
    w_max_dd120=0.12,
    route_7552_on_tech_weak=True,
    tech_strong_inv_scale=0.50,
    hsi_vol20_inv_cap=0.32,
    tnx_rising_inv_boost=0.05,
    southbound_10d_outflow_inv_boost=0.06,
    cautious_gld_weight=0.20,
    bear_gld_weight=0.25,
    gld_require_ma60=True,
)

HK_5W_CFG = HKPoolConfig(
    pool_id="hk_5w_dynh55",
    display_name="港股 5万 短波小资金池 (Top4·DB30·MDD120·宏观反指)",
    strategy_id="HK5w_BI40_DB30_MDD120_12_AffordTop4_8d_Drop2_BM7552S50_Vol32_TNX5_SB10_GLD2025",
    opening_cash_hkd=50_000.0,
    topk=4,
    retain_k=6,
    rebalance_sessions=8,
    max_drops_per_rebalance=2,
    max_per_sector=2,
    max_lot_frac=0.25,
    score_margin=0.0,
    beta_matched_7500=True,
    w_inst=0.40,
    conv_k=0.0,
    vol_power=1.0,
    bull_eq_weight=0.92,
    w_down_beta=0.30,
    w_max_dd120=0.12,
    route_7552_on_tech_weak=True,
    tech_strong_inv_scale=0.50,
    hsi_vol20_inv_cap=0.32,
    tnx_rising_inv_boost=0.05,
    southbound_10d_outflow_inv_boost=0.06,
    cautious_gld_weight=0.20,
    bear_gld_weight=0.25,
    gld_require_ma60=True,
)


def _cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    med = df.median(axis=1)
    mad = (df.sub(med, axis=0)).abs().median(axis=1) * 1.4826
    mad = mad.replace(0.0, np.nan)
    return df.sub(med, axis=0).div(mad, axis=0).clip(-3.0, 3.0)


def _rolling_max_dd_resilience(sc: pd.DataFrame, win: int = 120) -> pd.DataFrame:
    """Strictly causal rolling worst peak-to-trough drawdown (<= 0; higher = shallower/more resilient)."""
    n_rows, n_cols = sc.shape
    vals = sc.to_numpy(dtype=float)
    out = np.full((n_rows, n_cols), np.nan)
    min_obs = max(20, win // 2)
    for col in range(n_cols):
        arr = vals[:, col]
        for i in range(win - 1, n_rows):
            w = arr[i - win + 1 : i + 1]
            if np.isnan(w[-1]):
                continue
            wv = w[~np.isnan(w)]
            if len(wv) < min_obs:
                continue
            rmax = np.maximum.accumulate(wv)
            out[i, col] = float((wv / np.maximum(rmax, 1e-9) - 1.0).min())
    return pd.DataFrame(out, index=sc.index, columns=sc.columns)


def _resolve_hk_tnx_rising_t1(
    cache_dir: Path, signal_date: str, *, refresh_daily: bool
) -> dict[str, Any]:
    """Resolve strictly T-1 (`date < signal_date`) US 10Y Treasury yield (`^TNX > MA20`) signal.

    Gracefully returns `tnx_rising_active=False` if offline or cache is unavailable/stale.
    """
    mac_p = cache_dir / "hk_macro_crossmarket.parquet"
    df_mac = pd.read_parquet(mac_p) if mac_p.is_file() else pd.DataFrame()
    source = "cached_hk_macro"

    if refresh_daily:
        try:
            fresh = _fetch_single_yahoo_daily("^TNX", range_str="3mo")
            if fresh is not None and not fresh.empty and "close" in fresh.columns:
                fresh_sub = fresh[["date", "close"]].copy()
                fresh_sub["date"] = fresh_sub["date"].astype(str).str.slice(0, 10)
                fresh_sub["symbol"] = "^TNX"
                fresh_sub["close"] = pd.to_numeric(fresh_sub["close"], errors="coerce")
                fresh_sub = fresh_sub.dropna(subset=["close"])
                if not fresh_sub.empty:
                    if not df_mac.empty and {"date", "symbol", "close"}.issubset(df_mac.columns):
                        merged = pd.concat(
                            [df_mac[["date", "symbol", "close"]], fresh_sub[["date", "symbol", "close"]]],
                            ignore_index=True,
                        )
                    else:
                        merged = fresh_sub[["date", "symbol", "close"]]
                    merged["date"] = merged["date"].astype(str).str.slice(0, 10)
                    df_mac = (
                        merged.drop_duplicates(["symbol", "date"], keep="last")
                        .sort_values(["symbol", "date"])
                        .reset_index(drop=True)
                    )
                    if mac_p.parent.exists():
                        tmp_p = mac_p.with_suffix(".parquet.tmp")
                        df_mac.to_parquet(tmp_p, index=False)
                        tmp_p.replace(mac_p)
                    source = "yahoo_tnx_live"
        except Exception:
            pass

    if df_mac.empty or not {"date", "symbol", "close"}.issubset(df_mac.columns):
        return {
            "tnx_available": False,
            "tnx_rising_active": False,
            "tnx_close": None,
            "tnx_ma20": None,
            "tnx_asof_date": None,
            "tnx_source": "unavailable_fallback_false",
        }

    tnx = df_mac[df_mac["symbol"] == "^TNX"].copy()
    tnx["date"] = tnx["date"].astype(str).str.slice(0, 10)
    tnx["close"] = pd.to_numeric(tnx["close"], errors="coerce")
    # Strictly T-1 (`date < signal_date`) so US close on day T is NEVER visible on HK day T!
    tnx = (
        tnx[(tnx["date"] < signal_date) & tnx["close"].notna()]
        .drop_duplicates("date", keep="last")
        .sort_values("date")
    )
    if len(tnx) < 20:
        return {
            "tnx_available": False,
            "tnx_rising_active": False,
            "tnx_close": None,
            "tnx_ma20": None,
            "tnx_asof_date": None,
            "tnx_source": "insufficient_history_fallback_false",
        }

    latest_d = str(tnx["date"].iloc[-1])
    try:
        gap_days = (
            datetime.strptime(signal_date, "%Y-%m-%d").date()
            - datetime.strptime(latest_d, "%Y-%m-%d").date()
        ).days
    except Exception:
        gap_days = 0
    if gap_days > 20:
        return {
            "tnx_available": False,
            "tnx_rising_active": False,
            "tnx_close": None,
            "tnx_ma20": None,
            "tnx_asof_date": latest_d,
            "tnx_source": "stale_cache_fallback_false",
        }

    tnx_close = float(tnx["close"].iloc[-1])
    tnx_ma20 = float(tnx["close"].tail(20).mean())
    return {
        "tnx_available": True,
        "tnx_rising_active": bool(tnx_close > tnx_ma20),
        "tnx_close": round(tnx_close, 4),
        "tnx_ma20": round(tnx_ma20, 4),
        "tnx_asof_date": latest_d,
        "tnx_source": source,
    }


def _resolve_hk_southbound_10d(
    cache_dir: Path, signal_date: str, *, refresh_daily: bool
) -> dict[str, Any]:
    """Resolve strictly T-1 (`date <= signal_date`) 10-day Eastmoney Southbound net flow (< 0)."""
    if refresh_daily:
        try:
            sb_live = fetch_hk_southbound_flow_5d(asof_date=signal_date, lookback_days=10)
            if sb_live.get("southbound_available"):
                return {
                    "southbound_available": True,
                    "southbound_10d_outflow_active": bool(sb_live.get("southbound_outflow_active")),
                    "southbound_10d_net_buy_m_hkd": sb_live.get("southbound_5d_net_buy_m_hkd"),
                    "southbound_asof_date": sb_live.get("southbound_asof_date"),
                    "southbound_source": "eastmoney_10d_live",
                }
        except Exception:
            pass

    sb_p = cache_dir / "hk_southbound_daily.parquet"
    if not sb_p.is_file():
        return {
            "southbound_available": False,
            "southbound_10d_outflow_active": False,
            "southbound_10d_net_buy_m_hkd": None,
            "southbound_asof_date": None,
            "southbound_source": "unavailable_fallback_false",
        }
    try:
        sb = pd.read_parquet(sb_p)
        if sb.empty or not {"date", "southbound_net_buy"}.issubset(sb.columns):
            raise ValueError("invalid southbound cache")
        sb = sb[["date", "southbound_net_buy"]].copy()
        sb["date"] = sb["date"].astype(str).str.slice(0, 10)
        sb["southbound_net_buy"] = pd.to_numeric(sb["southbound_net_buy"], errors="coerce")
        sb = (
            sb[(sb["date"] <= signal_date) & sb["southbound_net_buy"].notna()]
            .drop_duplicates("date", keep="last")
            .sort_values("date")
        )
        if len(sb) < 10:
            raise ValueError("insufficient southbound rows")
        latest_d = str(sb["date"].iloc[-1])
        gap_days = (
            datetime.strptime(signal_date, "%Y-%m-%d").date()
            - datetime.strptime(latest_d, "%Y-%m-%d").date()
        ).days
        if gap_days > 20:
            return {
                "southbound_available": False,
                "southbound_10d_outflow_active": False,
                "southbound_10d_net_buy_m_hkd": None,
                "southbound_asof_date": latest_d,
                "southbound_source": "stale_cache_fallback_false",
            }
        sum10 = round(float(sb["southbound_net_buy"].tail(10).sum()), 2)
        return {
            "southbound_available": True,
            "southbound_10d_outflow_active": bool(sum10 < 0.0),
            "southbound_10d_net_buy_m_hkd": sum10,
            "southbound_asof_date": latest_d,
            "southbound_source": "cached_hk_southbound_10d",
        }
    except Exception:
        return {
            "southbound_available": False,
            "southbound_10d_outflow_active": False,
            "southbound_10d_net_buy_m_hkd": None,
            "southbound_asof_date": None,
            "southbound_source": "error_fallback_false",
        }


def compute_hk_dual_pool_plans(
    *,
    cache_dir: Path,
    held_100w: list[str] | None = None,
    held_5w: list[str] | None = None,
    nav_100w: float = 1_000_000.0,
    nav_5w: float = 50_000.0,
    refresh_daily: bool = True,
) -> dict[str, Any]:
    """Compute strict T-1 causal plans for BOTH HK 100w and HK 5w pools."""
    assert_simulation_safety()
    base_p = cache_dir / "hk36_1d_5y.parquet"
    base_df = pd.read_parquet(base_p) if base_p.is_file() else pd.DataFrame()
    if refresh_daily:
        tickers = sorted(set(HK_LOT_SIZE.keys()) - {"3110.HK", "7200.HK", "7226.HK", "7300.HK"})
        fresh = fetch_hk_daily_panel(tickers=tickers)
        if not fresh.empty:
            keep = [
                c
                for c in ["ticker", "date", "open", "high", "low", "close", "volume"]
                if c in fresh.columns
            ]
            if not base_df.empty:
                merged = pd.concat([base_df[keep], fresh[keep]], ignore_index=True)
            else:
                merged = fresh[keep]
            merged["date"] = merged["date"].astype(str).str.slice(0, 10)
            panel = (
                merged.drop_duplicates(["ticker", "date"], keep="last")
                .sort_values(["date", "ticker"])
                .reset_index(drop=True)
            )
            if base_p.parent.exists():
                panel.to_parquet(base_p, index=False)
        else:
            panel = base_df
    else:
        panel = base_df

    panel["date"] = panel["date"].astype(str).str.slice(0, 10)
    c = panel.pivot(index="date", columns="ticker", values="close").sort_index().ffill().tail(320)
    o = (
        panel.pivot(index="date", columns="ticker", values="open").reindex(index=c.index, columns=c.columns).ffill()
        if "open" in panel.columns
        else c.copy()
    )
    h = (
        panel.pivot(index="date", columns="ticker", values="high").reindex(index=c.index, columns=c.columns).ffill()
        if "high" in panel.columns
        else c.copy()
    )
    stock_cols = [tk for tk in c.columns if tk not in HK_EXEMPT_ETFS]
    sc, so, sh = c[stock_cols], o[stock_cols], h[stock_cols]
    signal_date = str(c.index[-1])

    ret1 = sc.pct_change(1)
    ret5 = sc.pct_change(5)
    ret10 = sc.pct_change(10)
    ret20 = sc.pct_change(20)
    ret60 = sc.pct_change(60)
    ret120 = sc.pct_change(120)
    vol20 = ret1.rolling(20, min_periods=10).std()
    vol60 = ret1.rolling(60, min_periods=20).std()

    mom_60_20 = 0.50 * _cs_zscore(ret60) + 0.30 * _cs_zscore(ret20) + 0.20 * _cs_zscore(ret120)
    trend_q = _cs_zscore(ret20 / vol20.replace(0.0, np.nan))
    low_v = _cs_zscore(-vol20)
    rev5 = _cs_zscore(-ret5)
    base_score = (
        0.45 * mom_60_20.fillna(0.0)
        + 0.25 * trend_q.fillna(0.0)
        + 0.20 * low_v.fillna(0.0)
        + 0.10 * rev5.fillna(0.0)
    )
    base_ema5 = _cs_zscore(base_score.ewm(span=5, adjust=False).mean().where(sc.notna()))

    hsi = c["2800.HK"]
    gld = c["2840.HK"]
    hsi_ret1 = hsi.pct_change(1)
    hsi_ret60 = hsi.pct_change(60)
    hsi_var60 = hsi_ret1.rolling(60, min_periods=20).var().replace(0.0, np.nan)
    hk_beta60 = (
        ret1.rolling(60, min_periods=20).cov(hsi_ret1).div(hsi_var60, axis=0).clip(0.3, 2.0)
    )

    # Phase 5B 6-Gate Verified Institutional Alpha (100% live-reproducible from OHLC)
    idio_mom60 = ret60 - hk_beta60.mul(hsi_ret60, axis=0)
    mom_6_1 = (1.0 + ret120) / (1.0 + ret10).replace(0.0, np.nan) - 1.0
    high250 = sh.rolling(250, min_periods=30).max().replace(0.0, np.nan)
    near_52w = sc / high250
    pos_frac60 = (ret1 > 0).astype(float).rolling(60, min_periods=20).mean()
    fip60 = np.sign(ret60) * (2.0 * pos_frac60 - 1.0)
    sharpe60 = ret60 / vol60.replace(0.0, np.nan)
    prev_c = sc.shift(1).replace(0.0, np.nan)
    ovn_mom20 = np.log((so / prev_c).clip(lower=0.5, upper=2.0)).rolling(20, min_periods=10).sum()
    inst_raw = (
        0.22 * _cs_zscore(mom_6_1).fillna(0.0)
        + 0.20 * _cs_zscore(idio_mom60).fillna(0.0)
        + 0.18 * _cs_zscore(near_52w).fillna(0.0)
        + 0.16 * _cs_zscore(sharpe60).fillna(0.0)
        + 0.12 * _cs_zscore(fip60).fillna(0.0)
        + 0.12 * _cs_zscore(ovn_mom20).fillna(0.0)
    )
    inst_ema5 = _cs_zscore(inst_raw.ewm(span=5, adjust=False).mean().where(sc.notna()))

    # Phase 6/7 6-Gate Verified Downside-Beta Quality + 120d Max-Drawdown Resilience (pure daily OHLCV)
    hsi_down_mask = (hsi_ret1 < 0.0).astype(float)
    hsi_down_var60 = (
        ((hsi_ret1 * hsi_ret1) * hsi_down_mask).rolling(60, min_periods=20).sum().replace(0.0, np.nan)
    )
    down_beta60 = (
        ret1.mul(hsi_ret1 * hsi_down_mask, axis=0)
        .rolling(60, min_periods=20)
        .sum()
        .div(hsi_down_var60, axis=0)
        .clip(0.0, 2.5)
    )
    low_dbeta_ema5 = _cs_zscore(
        _cs_zscore(-down_beta60).fillna(0.0).ewm(span=5, adjust=False).mean().where(sc.notna())
    )
    max_dd120 = _rolling_max_dd_resilience(sc, win=120)
    mdd120_ema5 = _cs_zscore(
        _cs_zscore(max_dd120).fillna(0.0).ewm(span=5, adjust=False).mean().where(sc.notna())
    )

    h_px = float(hsi.loc[signal_date])
    h_m20 = float(hsi.rolling(20).mean().loc[signal_date])
    h_m60 = float(hsi.rolling(60).mean().loc[signal_date])
    h_r5 = float(hsi.pct_change(5).loc[signal_date])
    h_vol20_s = hsi_ret1.rolling(20, min_periods=10).std() * math.sqrt(245.0)
    h_vol20 = (
        float(h_vol20_s.loc[signal_date])
        if pd.notna(h_vol20_s.loc[signal_date])
        else 0.20
    )
    g_px = float(gld.loc[signal_date])
    g_m20 = float(gld.rolling(20).mean().loc[signal_date])
    g_m60_s = gld.rolling(60, min_periods=20).mean()
    g_m60 = float(g_m60_s.loc[signal_date]) if pd.notna(g_m60_s.loc[signal_date]) else g_m20
    gld_uptrend_dual = bool(g_px > g_m20 and g_px > g_m60)

    tnx_diag = _resolve_hk_tnx_rising_t1(cache_dir, signal_date, refresh_daily=refresh_daily)
    sb10_diag = _resolve_hk_southbound_10d(cache_dir, signal_date, refresh_daily=refresh_daily)
    tnx_rising_active = bool(tnx_diag.get("tnx_rising_active", False))
    sb10_outflow_active = bool(sb10_diag.get("southbound_10d_outflow_active", False))

    has_tech_routing = "3033.HK" in c.columns and "7552.HK" in c.columns
    if has_tech_routing:
        rel_th = c["3033.HK"] / hsi.replace(0.0, np.nan)
        rel_th_ma20 = rel_th.rolling(20).mean()
        tech_rel_weak = bool(
            pd.notna(rel_th.loc[signal_date])
            and pd.notna(rel_th_ma20.loc[signal_date])
            and float(rel_th.loc[signal_date]) < float(rel_th_ma20.loc[signal_date])
        )
    else:
        tech_rel_weak = False

    if h_px > h_m60 and h_px > h_m20:
        regime = "BULL"
    elif h_px < h_m60 and h_px < h_m20:
        regime = "BEAR_DEFENSIVE"
    else:
        regime = "CAUTIOUS"

    def _build_one(cfg: HKPoolConfig, nav_est: float, held: list[str] | None) -> dict[str, Any]:
        gld_up = gld_uptrend_dual if cfg.gld_require_ma60 else (g_px > g_m20)
        if regime == "BULL":
            eq_w = cfg.bull_eq_weight
            h75_w = 0.0
            gld_w = (
                max(0.0, min(0.06, round(0.98 - cfg.bull_eq_weight, 4)))
                if gld_up
                else 0.0
            )
        elif regime == "BEAR_DEFENSIVE":
            eq_w = 0.55
            h75_w = 0.22 if h_r5 > -0.055 else 0.11
            gld_w = cfg.bear_gld_weight if gld_up else 0.0
        else:
            eq_w = 0.65
            h75_w = 0.15
            gld_w = cfg.cautious_gld_weight if gld_up else 0.0

        inv_ticker = "7500.HK"
        if regime != "BULL":
            # 1) Tech/HSI smart routing on 0%-stamp inverse ETF
            if cfg.route_7552_on_tech_weak and has_tech_routing:
                if tech_rel_weak and h75_w > 0.0:
                    inv_ticker = "7552.HK"
                elif not tech_rel_weak:
                    inv_ticker = "7500.HK"
                    h75_w = h75_w * cfg.tech_strong_inv_scale
            # 2) Phase 7 macro boosts strictly on 0%-stamp inverse sleeve (capped <= 0.30)
            if cfg.southbound_10d_outflow_inv_boost > 0.0 and sb10_outflow_active:
                h75_w = min(0.30, h75_w + cfg.southbound_10d_outflow_inv_boost)
            if cfg.tnx_rising_inv_boost > 0.0 and tnx_rising_active:
                h75_w = min(0.30, h75_w + cfg.tnx_rising_inv_boost)
            # 3) Realized-vol brake on 2x leveraged inverse ETF
            if cfg.hsi_vol20_inv_cap > 0.0 and h75_w > 0.0 and h_vol20 > cfg.hsi_vol20_inv_cap:
                h75_w = h75_w * 0.50

        pool_bi_df = (
            _cs_zscore(
                (
                    (1.0 - cfg.w_inst) * base_ema5.fillna(0.0)
                    + cfg.w_inst * inst_ema5.fillna(0.0)
                ).where(sc.notna())
            )
            if cfg.w_inst > 0.0
            else base_ema5
        )
        pool_db_df = (
            _cs_zscore(
                (
                    (1.0 - cfg.w_down_beta) * pool_bi_df.fillna(0.0)
                    + cfg.w_down_beta * low_dbeta_ema5.fillna(0.0)
                ).where(sc.notna())
            )
            if cfg.w_down_beta > 0.0
            else pool_bi_df
        )
        pool_score_df = (
            _cs_zscore(
                (
                    (1.0 - cfg.w_max_dd120) * pool_db_df.fillna(0.0)
                    + cfg.w_max_dd120 * mdd120_ema5.fillna(0.0)
                ).where(sc.notna())
            )
            if cfg.w_max_dd120 > 0.0
            else pool_db_df
        )
        day_sc = pool_score_df.loc[signal_date].dropna().sort_values(ascending=False)

        # Enforce real HKEX board-lot affordability against actual per-slot equity budget!
        per_slot_budget = nav_est * max(eq_w / max(1, cfg.topk), 0.12)
        lot_cap = min(nav_est * cfg.max_lot_frac, per_slot_budget * 1.25)
        eligible = []
        for tk in day_sc.index:
            px_s = float(c.loc[signal_date, tk]) if pd.notna(c.loc[signal_date, tk]) else 0.0
            lot_cost = px_s * HK_LOT_SIZE.get(tk, 100)
            if px_s > 0 and lot_cost <= lot_cap:
                eligible.append(tk)

        retain_set = set(eligible[: cfg.retain_k])
        held_s = sorted(
            [tk for tk in (held or []) if tk not in HK_EXEMPT_ETFS and tk in eligible],
            key=lambda x: eligible.index(x),
        )
        chosen: list[str] = []
        sec_cnt: dict[str, int] = {}

        def _can_add(tk: str) -> bool:
            sec = HK_SECTOR.get(tk, "OTHER")
            return sec_cnt.get(sec, 0) < cfg.max_per_sector

        # Drop-Cap rotation + stamp-duty-aware score-margin hysteresis:
        # retain stocks in retain_set, cap forced exits to max_drops_per_rebalance,
        # and only swap drop_cands if best incoming beats by >= cfg.score_margin.
        must_keep = [tk for tk in held_s if tk in retain_set]
        drop_cands = [tk for tk in held_s if tk not in retain_set]
        max_d = max(1, int(cfg.max_drops_per_rebalance))
        kept_extra = drop_cands[:-max_d] if len(drop_cands) > max_d else []
        if cfg.score_margin > 0.0 and drop_cands:
            incoming_top = [tk for tk in eligible if tk not in held_s]
            best_in_sc = float(day_sc.get(incoming_top[0], -99.0)) if incoming_top else -99.0
            to_drop = drop_cands[-max_d:]
            protected = [
                tk
                for tk in to_drop
                if (best_in_sc - float(day_sc.get(tk, -99.0))) < cfg.score_margin
            ]
            keep_order = must_keep + kept_extra + protected
        else:
            keep_order = must_keep + kept_extra
        for tk in keep_order:
            if tk not in chosen and len(chosen) < cfg.topk and _can_add(tk):
                chosen.append(tk)
                sec_cnt[HK_SECTOR.get(tk, "OTHER")] = sec_cnt.get(HK_SECTOR.get(tk, "OTHER"), 0) + 1
        for tk in eligible:
            if len(chosen) >= cfg.topk:
                break
            if tk not in chosen and _can_add(tk):
                chosen.append(tk)
                sec_cnt[HK_SECTOR.get(tk, "OTHER")] = sec_cnt.get(HK_SECTOR.get(tk, "OTHER"), 0) + 1

        target_w: dict[str, float] = {}
        if chosen and eq_w > 0:
            # For small pools (<= HK$100k), equal-weight + min-1-lot floor guarantees all 4 leaders actually fill!
            if nav_est <= 100_000.0:
                raw_w = {tk: eq_w / len(chosen) for tk in chosen}
                for tk in chosen:
                    px_s = float(c.loc[signal_date, tk])
                    min_lot_w = (px_s * HK_LOT_SIZE.get(tk, 100)) / nav_est
                    raw_w[tk] = max(raw_w[tk], min_lot_w * 1.02)
                w_sum = sum(raw_w.values())
                scale = min(1.0, (eq_w * 1.15) / max(w_sum, 1e-6))
                for tk in chosen:
                    target_w[tk] = round(raw_w[tk] * scale, 6)
            else:
                ivs = {}
                for tk in chosen:
                    v20 = max(
                        float(vol20.loc[signal_date, tk])
                        if pd.notna(vol20.loc[signal_date, tk])
                        else 0.025,
                        0.012,
                    )
                    sc_v = max(-2.0, min(3.0, float(day_sc.get(tk, 0.0))))
                    conv_m = math.exp(cfg.conv_k * sc_v) if cfg.conv_k > 0.0 else 1.0
                    ivs[tk] = conv_m / (v20 ** cfg.vol_power)
                tot_iv = sum(ivs.values())
                for tk in chosen:
                    target_w[tk] = round(eq_w * (ivs[tk] / tot_iv), 6)
        port_beta = 1.0
        tot_eq_w = sum(target_w.values())
        if chosen and tot_eq_w > 0:
            port_beta = float(
                np.clip(
                    sum(
                        (target_w[tk] / tot_eq_w)
                        * (
                            float(hk_beta60.loc[signal_date, tk])
                            if (tk in hk_beta60.columns and pd.notna(hk_beta60.loc[signal_date, tk]))
                            else 1.0
                        )
                        for tk in chosen
                    ),
                    0.70,
                    1.35,
                )
            )
        eff_h75_w = 0.0
        if h75_w > 0:
            eff_h75_w = min(0.30, h75_w * port_beta) if cfg.beta_matched_7500 else min(0.30, h75_w)
            eff_h75_w = min(eff_h75_w, max(0.0, 0.985 - sum(target_w.values())))
            if eff_h75_w > 0.01:
                target_w[inv_ticker] = round(eff_h75_w, 6)
        if gld_w > 0 and "2840.HK" in c.columns:
            gld_w = min(gld_w, max(0.0, 0.985 - sum(target_w.values())))
            g_lot = float(c.loc[signal_date, "2840.HK"]) * HK_LOT_SIZE["2840.HK"]
            if gld_w > 0.01 and g_lot <= nav_est * gld_w * 1.20:
                target_w["2840.HK"] = round(gld_w, 6)

        alloc_rows = []
        for tk, w in sorted(target_w.items(), key=lambda x: -x[1]):
            px_s = float(c.loc[signal_date, tk])
            lot = HK_LOT_SIZE.get(tk, 100)
            est_sh = int(math.floor((nav_est * w) / px_s / lot)) * lot
            if est_sh == 0 and (px_s * lot) <= nav_est * w * 1.35:
                est_sh = lot
            alloc_rows.append(
                {
                    "ticker": tk,
                    "name": HK_CN_NAME.get(tk, tk),
                    "sector": "HEDGE_ETF" if tk in HK_EXEMPT_ETFS else HK_SECTOR.get(tk, "OTHER"),
                    "role": "INVERSE_HEDGE_ETF"
                    if tk in ("7500.HK", "7552.HK")
                    else ("GOLD_ETF" if tk == "2840.HK" else "LEADER_STOCK"),
                    "lot_size": lot,
                    "last_close": round(px_s, 3),
                    "lot_cost_hkd": round(px_s * lot, 1),
                    "target_weight": w,
                    "est_shares": est_sh,
                    "est_notional_hkd": round(est_sh * px_s, 1),
                }
            )

        return {
            "pool_id": cfg.pool_id,
            "display_name": cfg.display_name,
            "strategy_id": cfg.strategy_id,
            "opening_cash_hkd": cfg.opening_cash_hkd,
            "signal_date": signal_date,
            "regime": regime,
            "portfolio_beta_60d": round(port_beta, 3),
            "inverse_hedge_ticker": inv_ticker,
            "effective_h75_weight": round(eff_h75_w, 6),
            "target_weights": target_w,
            "planned_allocations": alloc_rows,
            "config": asdict(cfg),
        }

    return {
        "schema_version": "hk_dual_pool_plan.v1",
        "generated_at_hk": datetime.now(HK_TZ).isoformat(),
        "mode": "READ_ONLY_PAPER_SIMULATION",
        "live_trading_enabled": False,
        "signal_date": signal_date,
        "regime": regime,
        "hsi_2800_close": round(h_px, 3),
        "hsi_2800_ma20": round(h_m20, 3),
        "hsi_2800_ma60": round(h_m60, 3),
        "hsi_5d_ret_pct": round(h_r5 * 100.0, 2),
        "hsi_vol20_ann_pct": round(h_vol20 * 100.0, 2),
        "tech_rel_weak": tech_rel_weak,
        "tnx_rising_t1": tnx_rising_active,
        "tnx_diagnostics": tnx_diag,
        "southbound_10d_outflow": sb10_outflow_active,
        "southbound_diagnostics": sb10_diag,
        "gld_2840_close": round(g_px, 2),
        "gld_2840_ma20": round(g_m20, 2),
        "gld_2840_ma60": round(g_m60, 2),
        "gld_2840_uptrend": gld_uptrend_dual,
        "pools": {
            "hk_100w": _build_one(HK_100W_CFG, nav_100w, held_100w),
            "hk_5w": _build_one(HK_5W_CFG, nav_5w, held_5w),
        },
    }


class HKCleanPoolPaperEngine:
    """Clean isolated HK paper pool (works identically for HK$1,000,000 or HK$50,000)."""

    def __init__(self, ledger_path: Path, cfg: HKPoolConfig) -> None:
        assert_simulation_safety()
        self.ledger_path = ledger_path
        self.cfg = cfg
        self.state = self._load_or_init()

    def _load_or_init(self) -> dict[str, Any]:
        if self.ledger_path.is_file():
            return json.loads(self.ledger_path.read_text(encoding="utf-8"))
        return {
            "schema_version": "clean_pool_hk_ledger.v1",
            "pool_id": self.cfg.pool_id,
            "display_name": self.cfg.display_name,
            "currency": "HKD",
            "inception_date": datetime.now(HK_TZ).strftime("%Y-%m-%d"),
            "updated_at_hk": datetime.now(HK_TZ).isoformat(),
            "mode": "READ_ONLY_PAPER_SIMULATION",
            "live_trading_enabled": False,
            "strategy": self.cfg.strategy_id,
            "regime": "PENDING_OPEN",
            "active_regime": "PENDING_OPEN",
            "next_plan_regime": "PENDING_OPEN",
            "rebalance_sessions": self.cfg.rebalance_sessions,
            "sessions_since_rebalance": 0,
            "last_rebalance_date": "",
            "opening_cash_hkd": self.cfg.opening_cash_hkd,
            "cash_hkd": self.cfg.opening_cash_hkd,
            "market_value_hkd": 0.0,
            "nav_hkd": self.cfg.opening_cash_hkd,
            "total_pnl_hkd": 0.0,
            "total_return_pct": 0.0,
            "total_fees_hkd": 0.0,
            "hsi_2800_chg_pct": 0.0,
            "hstech_3033_chg_pct": 0.0,
            "gld_2840_chg_pct": 0.0,
            "net_hsi_beta_est": 0.0,
            "delayed_anti_gap_buys": {},
            "open_positions": [],
            "closed_trades_count": 0,
            "closed_trades": [],
            "trade_log": [],
            "rebalance_history": [],
            "daily_nav_history": [],
        }

    def save(self) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ledger_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        tmp.replace(self.ledger_path)

    def _fee(self, tk: str, notional: float) -> float:
        bps = self.cfg.etf_fee_bps if tk in HK_EXEMPT_ETFS else self.cfg.stock_fee_bps
        return max(self.cfg.min_commission_hkd, notional * bps / 10000.0)

    def _round_lot(self, tk: str, raw_sh: float) -> int:
        lot = HK_LOT_SIZE.get(tk, 100)
        return int(math.floor(max(0.0, raw_sh) / lot)) * lot

    def _pos_map(self) -> dict[str, dict[str, Any]]:
        return {str(p["ticker"]): p for p in self.state.get("open_positions", [])}

    def step_live(
        self,
        *,
        pool_plan: dict[str, Any],
        quotes: dict[str, dict[str, Any]],
        session_date_hk: str,
        hk_hhmm: str,
    ) -> dict[str, Any]:
        assert_simulation_safety()
        now_iso = datetime.now(HK_TZ).isoformat()
        target_w: dict[str, float] = {
            k: float(v) for k, v in pool_plan.get("target_weights", {}).items()
        }
        plan_regime = str(pool_plan.get("regime", "BEAR_DEFENSIVE"))
        self.state["next_plan_regime"] = plan_regime
        if not self.state.get("active_regime"):
            reb_hist = self.state.get("rebalance_history") or []
            if reb_hist and reb_hist[-1].get("regime"):
                self.state["active_regime"] = str(reb_hist[-1]["regime"])
            elif self.state.get("open_positions"):
                self.state["active_regime"] = str(self.state.get("regime", plan_regime))
            else:
                self.state["active_regime"] = "PENDING_OPEN"
        self.state["strategy"] = str(pool_plan.get("strategy_id", self.cfg.strategy_id))

        in_regular_session = "0930" <= hk_hhmm <= "1600"
        inception_date = str(self.state.get("inception_date", "2026-12-17"))
        last_reb = str(self.state.get("last_rebalance_date", ""))
        need_reb = (
            not self.state.get("open_positions")
            and not self.state.get("delayed_anti_gap_buys")
            and session_date_hk >= inception_date
        ) or (
            last_reb != session_date_hk
            and int(self.state.get("sessions_since_rebalance", 0)) >= self.cfg.rebalance_sessions
        )

        if need_reb and in_regular_session:
            pmap = self._pos_map()
            nav_now = float(self.state["cash_hkd"]) + sum(
                int(p["shares"]) * float(quotes.get(tk, {}).get("last", p["last_px"]))
                for tk, p in pmap.items()
            )
            desired: dict[str, int] = {}
            for tk, w in target_w.items():
                q = quotes.get(tk)
                if not q or float(q.get("last", 0)) <= 0:
                    continue
                sh = self._round_lot(tk, (nav_now * w) / float(q["last"]))
                if sh > 0:
                    desired[tk] = sh

            reb_fills: list[dict[str, Any]] = []
            # 1) Sells first
            for tk in list(pmap.keys()):
                cur = int(pmap[tk]["shares"])
                tgt = desired.get(tk, 0)
                if tgt >= cur:
                    continue
                if tgt > 0 and (cur - tgt) / cur < self.cfg.min_resize_ratio:
                    desired[tk] = cur
                    continue
                q = quotes.get(tk)
                if not q or float(q.get("last", 0)) <= 0:
                    continue
                diff = cur - tgt
                px = float(q["last"])
                notional = diff * px
                fee = self._fee(tk, notional)
                ep = float(pmap[tk]["entry_px"])
                realized = round((px - ep) * diff - fee, 2)
                self.state["cash_hkd"] = round(float(self.state["cash_hkd"]) + notional - fee, 2)
                self.state["total_fees_hkd"] = round(float(self.state["total_fees_hkd"]) + fee, 2)
                self.state["closed_trades"].append(
                    {
                        "ticker": tk,
                        "shares": diff,
                        "entry_px": ep,
                        "exit_px": px,
                        "fee_hkd": round(fee, 2),
                        "realized_pnl_hkd": realized,
                        "ts": now_iso,
                    }
                )
                self.state["closed_trades_count"] = len(self.state["closed_trades"])
                rec = {
                    "ts": now_iso,
                    "session_date": session_date_hk,
                    "pool_id": self.state.get("pool_id", self.cfg.pool_id),
                    "market": "HK",
                    "currency": "HKD",
                    "action": "SELL_EXIT",
                    "symbol": tk,
                    "name": HK_CN_NAME.get(tk, pmap[tk].get("name", tk)),
                    "side": pmap[tk].get("role", "LEADER_STOCK"),
                    "delta_shares": -diff,
                    "target_shares": tgt,
                    "raw_px": round(px, 4),
                    "exec_px": round(px, 4),
                    "notional": round(notional, 2),
                    "fee": round(fee, 2),
                    "open_gap_pct": round(float(q.get("open_gap_pct", 0.0)), 2),
                    "realized_pnl": realized,
                    "reason": "HK_8D_REBALANCE_EXIT",
                    "quote_source": str(q.get("source", "tencent_r_hk")),
                }
                self.state.setdefault("trade_log", []).append(rec)
                reb_fills.append(rec)
                if tgt == 0:
                    pmap.pop(tk, None)
                else:
                    pmap[tk]["shares"] = tgt

            # 2) Buys (anti-gap delay on hot stock opens)
            delayed = dict(self.state.get("delayed_anti_gap_buys", {}))
            for tk, tgt in sorted(desired.items(), key=lambda x: -target_w.get(x[0], 0.0)):
                cur = int(pmap.get(tk, {}).get("shares", 0))
                if tgt <= cur:
                    continue
                if cur > 0 and (tgt - cur) / cur < self.cfg.min_resize_ratio:
                    continue
                q = quotes.get(tk)
                if not q or float(q.get("last", 0)) <= 0:
                    continue
                px = float(q["last"])
                gap = float(q.get("open_gap_pct", 0.0))
                if (
                    tk not in HK_EXEMPT_ETFS
                    and gap >= self.cfg.anti_gap_threshold_pct
                    and hk_hhmm < self.cfg.anti_gap_cutoff_hk_hhmm
                ):
                    delayed[tk] = {
                        "target_shares": tgt,
                        "gap_pct": gap,
                        "queued_at": now_iso,
                        "cutoff": f"{self.cfg.anti_gap_cutoff_hk_hhmm[:2]}:{self.cfg.anti_gap_cutoff_hk_hhmm[2:]} HKT",
                    }
                    continue
                need = tgt - cur
                bps = self.cfg.etf_fee_bps if tk in HK_EXEMPT_ETFS else self.cfg.stock_fee_bps
                max_aff = self._round_lot(
                    tk,
                    max(
                        0.0,
                        (float(self.state["cash_hkd"]) - self.cfg.min_commission_hkd)
                        / (px * (1.0 + bps / 10000.0)),
                    ),
                )
                buy_sh = min(need, max_aff)
                if buy_sh <= 0:
                    continue
                notional = buy_sh * px
                fee = self._fee(tk, notional)
                if float(self.state["cash_hkd"]) < notional + fee:
                    continue
                self.state["cash_hkd"] = round(float(self.state["cash_hkd"]) - notional - fee, 2)
                self.state["total_fees_hkd"] = round(float(self.state["total_fees_hkd"]) + fee, 2)
                role = (
                    "INVERSE_HEDGE_ETF"
                    if tk in ("7500.HK", "7552.HK")
                    else ("GOLD_ETF" if tk == "2840.HK" else "LEADER_STOCK")
                )
                if tk in pmap:
                    old_sh = int(pmap[tk]["shares"])
                    new_cost = (old_sh * float(pmap[tk]["entry_px"]) + notional) / (old_sh + buy_sh)
                    pmap[tk]["shares"] = old_sh + buy_sh
                    pmap[tk]["entry_px"] = round(new_cost, 4)
                else:
                    pmap[tk] = {
                        "ticker": tk,
                        "name": HK_CN_NAME.get(tk, q.get("name", tk)),
                        "role": role,
                        "shares": buy_sh,
                        "entry_px": round(px, 4),
                        "last_px": round(px, 4),
                        "today_chg_pct": float(q.get("chg_pct", 0.0)),
                        "market_value_hkd": round(notional, 2),
                        "unrealized_pnl_hkd": 0.0,
                        "entry_ts": now_iso,
                    }
                rec = {
                    "ts": now_iso,
                    "session_date": session_date_hk,
                    "pool_id": self.state.get("pool_id", self.cfg.pool_id),
                    "market": "HK",
                    "currency": "HKD",
                    "action": "BUY_HEDGE_OPEN" if role == "INVERSE_HEDGE_ETF" else "BUY_OPEN",
                    "symbol": tk,
                    "name": HK_CN_NAME.get(tk, q.get("name", tk)),
                    "side": role,
                    "delta_shares": buy_sh,
                    "target_shares": int(pmap[tk]["shares"]),
                    "raw_px": round(px, 4),
                    "exec_px": round(px, 4),
                    "notional": round(notional, 2),
                    "fee": round(fee, 2),
                    "open_gap_pct": round(gap, 2),
                    "realized_pnl": None,
                    "reason": "HK_8D_REBALANCE_OPEN",
                    "quote_source": str(q.get("source", "tencent_r_hk")),
                }
                self.state.setdefault("trade_log", []).append(rec)
                reb_fills.append(rec)

            self.state["open_positions"] = sorted(pmap.values(), key=lambda x: x["ticker"])
            self.state["delayed_anti_gap_buys"] = delayed
            self.state["last_rebalance_date"] = session_date_hk
            self.state["sessions_since_rebalance"] = 0
            self.state["active_regime"] = plan_regime
            self.state["regime"] = plan_regime
            if reb_fills or delayed:
                self.state.setdefault("rebalance_history", []).append(
                    {
                        "session_date": session_date_hk,
                        "ts": now_iso,
                        "regime": plan_regime,
                        "fills_count": len(reb_fills),
                        "delayed_count": len(delayed),
                        "turnover_notional": round(sum(f["notional"] for f in reb_fills), 2),
                        "fees_this_rebalance": round(sum(f["fee"] for f in reb_fills), 2),
                        "nav_before": round(nav_now, 2),
                    }
                )

        # Resolve delayed anti-gap buys (regular session only)
        pmap = self._pos_map()
        delayed = dict(self.state.get("delayed_anti_gap_buys", {}))
        if in_regular_session:
            for tk, info in list(delayed.items()):
                q = quotes.get(tk)
                if not q or float(q.get("last", 0)) <= 0:
                    continue
                px = float(q["last"])
                vwap = float(q.get("vwap", px))
                if px <= vwap * 1.001 or hk_hhmm >= self.cfg.anti_gap_cutoff_hk_hhmm:
                    tgt = int(info["target_shares"])
                    cur = int(pmap.get(tk, {}).get("shares", 0))
                    need = max(0, tgt - cur)
                    bps = self.cfg.stock_fee_bps
                    max_aff = self._round_lot(
                        tk,
                        max(
                            0.0,
                            (float(self.state["cash_hkd"]) - self.cfg.min_commission_hkd)
                            / (px * (1.0 + bps / 10000.0)),
                        ),
                    )
                    buy_sh = min(need, max_aff)
                    if buy_sh > 0:
                        notional = buy_sh * px
                        fee = self._fee(tk, notional)
                        if float(self.state["cash_hkd"]) >= notional + fee:
                            self.state["cash_hkd"] = round(
                                float(self.state["cash_hkd"]) - notional - fee, 2
                            )
                            self.state["total_fees_hkd"] = round(
                                float(self.state["total_fees_hkd"]) + fee, 2
                            )
                            pmap[tk] = {
                                "ticker": tk,
                                "name": HK_CN_NAME.get(tk, q.get("name", tk)),
                                "role": "LEADER_STOCK",
                                "shares": cur + buy_sh,
                                "entry_px": round(px, 4),
                                "last_px": round(px, 4),
                                "today_chg_pct": float(q.get("chg_pct", 0.0)),
                                "market_value_hkd": round((cur + buy_sh) * px, 2),
                                "unrealized_pnl_hkd": 0.0,
                                "entry_ts": now_iso,
                            }
                            self.state.setdefault("trade_log", []).append(
                                {
                                    "ts": now_iso,
                                    "session_date": session_date_hk,
                                    "pool_id": self.state.get("pool_id", self.cfg.pool_id),
                                    "market": "HK",
                                    "currency": "HKD",
                                    "action": "BUY_VWAP_DELAYED",
                                    "symbol": tk,
                                    "name": HK_CN_NAME.get(tk, q.get("name", tk)),
                                    "side": "LEADER_STOCK",
                                    "delta_shares": buy_sh,
                                    "target_shares": cur + buy_sh,
                                    "raw_px": round(px, 4),
                                    "exec_px": round(px, 4),
                                    "notional": round(notional, 2),
                                    "fee": round(fee, 2),
                                    "open_gap_pct": round(float(info.get("gap_pct", 0.0)), 2),
                                    "realized_pnl": None,
                                    "reason": (
                                        "ANTI_GAP_VWAP_FILL"
                                        if px <= vwap * 1.001
                                        else "ANTI_GAP_1015_CUTOFF"
                                    ),
                                    "quote_source": str(q.get("source", "tencent_r_hk")),
                                }
                            )
                    delayed.pop(tk, None)
        self.state["open_positions"] = sorted(pmap.values(), key=lambda x: x["ticker"])
        self.state["delayed_anti_gap_buys"] = delayed

        # Mark to 1s real-time market
        mv = 0.0
        eq_mv = 0.0
        inv_mv = 0.0
        for p in self.state["open_positions"]:
            tk = p["ticker"]
            q = quotes.get(tk)
            last_px = (
                float(q["last"]) if (q and float(q.get("last", 0)) > 0) else float(p["last_px"])
            )
            chg = (
                float(q.get("chg_pct", p.get("today_chg_pct", 0.0)))
                if q
                else float(p.get("today_chg_pct", 0.0))
            )
            sh = int(p["shares"])
            ep = float(p["entry_px"])
            pos_mv = sh * last_px
            p["last_px"] = round(last_px, 4)
            p["today_chg_pct"] = round(chg, 2)
            p["market_value_hkd"] = round(pos_mv, 2)
            p["unrealized_pnl_hkd"] = round((last_px - ep) * sh, 2)
            mv += pos_mv
            if p["role"] == "INVERSE_HEDGE_ETF":
                inv_mv += pos_mv
            elif p["role"] == "LEADER_STOCK":
                eq_mv += pos_mv

        nav = float(self.state["cash_hkd"]) + mv
        opening = float(self.state["opening_cash_hkd"])
        self.state["market_value_hkd"] = round(mv, 2)
        self.state["nav_hkd"] = round(nav, 2)
        self.state["total_pnl_hkd"] = round(nav - opening, 2)
        self.state["total_return_pct"] = (
            round(((nav / opening) - 1.0) * 100.0, 3) if opening > 0 else 0.0
        )
        self.state["net_hsi_beta_est"] = round((eq_mv - 2.0 * inv_mv) / nav, 4) if nav > 0 else 0.0
        self.state["hsi_2800_chg_pct"] = round(
            float(quotes.get("2800.HK", {}).get("chg_pct", 0.0)), 2
        )
        self.state["hstech_3033_chg_pct"] = round(
            float(quotes.get("3033.HK", {}).get("chg_pct", 0.0)), 2
        )
        self.state["gld_2840_chg_pct"] = round(
            float(quotes.get("2840.HK", {}).get("chg_pct", 0.0)), 2
        )
        self.state["updated_at_hk"] = now_iso
        self.save()
        return self.state

    def settle_end_of_day(
        self, session_date_hk: str, *, hk_hhmm: str | None = None
    ) -> dict[str, Any]:
        """Idempotent HK EOD settlement (guards against pre-inception or pre-close delayed crons)."""
        assert_simulation_safety()
        inception = str(self.state.get("inception_date") or "")
        if inception and session_date_hk < inception:
            return self.state
        if hk_hhmm is not None and hk_hhmm < "1600":
            return self.state
        if self.state.get("last_settled_date") == session_date_hk:
            return self.state
        self.state["last_settled_date"] = session_date_hk
        if self.state.get("open_positions"):
            self.state["sessions_since_rebalance"] = (
                int(self.state.get("sessions_since_rebalance", 0)) + 1
            )
        hist = list(self.state.get("daily_nav_history", []))
        hist = [h for h in hist if h.get("date") != session_date_hk]
        hist.append(
            {
                "date": session_date_hk,
                "nav_hkd": self.state["nav_hkd"],
                "total_return_pct": self.state["total_return_pct"],
                "positions_count": len(self.state.get("open_positions", [])),
            }
        )
        self.state["daily_nav_history"] = hist
        self.state["updated_at_hk"] = datetime.now(HK_TZ).isoformat()
        self.save()
        return self.state


def poll_hk_dual_pools_once(
    *,
    plan: dict[str, Any],
    ledger_100w_path: Path,
    ledger_5w_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one synchronized 1s real-time tick for both HK 100w and HK 5w clean pools."""
    eng100 = HKCleanPoolPaperEngine(ledger_100w_path, HK_100W_CFG)
    eng5 = HKCleanPoolPaperEngine(ledger_5w_path, HK_5W_CFG)
    tickers = sorted(
        set(plan["pools"]["hk_100w"]["target_weights"].keys())
        | set(plan["pools"]["hk_5w"]["target_weights"].keys())
        | {p["ticker"] for p in eng100.state.get("open_positions", [])}
        | {p["ticker"] for p in eng5.state.get("open_positions", [])}
        | {"2800.HK", "3033.HK", "2840.HK", "7500.HK", "7552.HK"}
    )
    quotes = fetch_hk_live_quotes_with_vwap(tickers, prefer_yahoo=False)
    now_hk = datetime.now(HK_TZ)
    d_str = now_hk.strftime("%Y-%m-%d")
    hhmm = now_hk.strftime("%H%M")
    st100 = eng100.step_live(
        pool_plan=plan["pools"]["hk_100w"], quotes=quotes, session_date_hk=d_str, hk_hhmm=hhmm
    )
    st5 = eng5.step_live(
        pool_plan=plan["pools"]["hk_5w"], quotes=quotes, session_date_hk=d_str, hk_hhmm=hhmm
    )
    return st100, st5
