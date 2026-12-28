"""Clean A-Share Dual-Pool Paper Engine: ¥1,000,000 Pool + ¥50,000 Short-Term Small Pool.

Both pools enforce strict real A-share execution rules (`LIVE_TRADING_ENABLED=false`):
- 100-share integer lots (`手数`), T+1 sellability (`bought_today` cannot be sold same day)
- Real A-share fees: 万2.5 commission with ¥5.00 minimum per order + 0.01‰ transfer + 0.05% sell stamp duty
- Exec_v5d intraday open execution: sells fill immediately at 09:30 open; hot-gapping buys (>+1.2%)
  wait for pullback <= VWAP or 10:15 BJT cutoff; buys >= +8.5% or limit-up are skipped.
- Pool 1 (`cn_100w`, ¥1,000,000): `CN100w_Top20_8d_Drop2_A36MM_DB60bm07_EMA3_CSB50_65_Bond511090_L2P50`
    (Phase 8 Decoupled Multi-Layer Risk Verified across 129,408 8-phase 1x/2x backtests:
     Phase 7 `DB60bm07` ML core + daily decoupled `CloudSlowBleed` [Stage 1: 5d breadth plunge <= -30pp & <45% -> 65%;
     Stage 2: EW index < MA20 & MA5 < MA20 -> 50%, pro-rata trim + fast re-entry; Stage 3: WF16/-3.5% -> 0%]
     + stamp-exempt `sh511090` 30Y China Treasury ETF parking + weak-market L2 parabolic 50% profit-lock [+45%/-8%];
     MaxDD 16.99% -> 11.95% [-5.04pp, 8/8 phases], Calmar 2.65 -> 3.04, 2x 2.83, 40/40 plateau)
- Pool 2 (`cn_5w`, ¥50,000): `CN5w_Top7_8d_Drop1_A36A48_ST20_EMA3_SMP275_VCdv10_CSB75_70_Bond511090_L2P50`
    (Phase 8 Decoupled Multi-Layer Risk Verified:
     Phase 7 `SMP275 + VCdv10_35` core + daily decoupled `CloudSlowBleed` [70% / 75% worst-first trim + fast re-entry]
     + stamp-exempt `sh511090` 30Y Treasury ETF parking + L2 parabolic 50% profit-lock [+50%/-12%, 6/6 strict];
     MaxDD 21.17% -> 15.83% [-5.34pp, 8/8 phases], CAGR 95% retained [+369.0%], Calmar 2.25 -> 2.84 [8/8 @ 1x & 2x])
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qtrade.research.strategy_optimization import (
    assert_simulation_safety,
    blend_cross_architecture_scores,
)

BJT_TZ = timezone(timedelta(hours=8))
CN_DEFENSIVE_BOND_ETFS = frozenset({"sh511090", "sh511260", "sh511010", "sh518880"})
CN_DEFENSIVE_ETF_NAMES: dict[str, str] = {
    "sh511090": "30年国债ETF",
    "sh511260": "十年国债ETF",
    "sh511010": "国债ETF",
    "sh518880": "黄金ETF",
}


@dataclass(frozen=True, slots=True)
class ASharePoolConfig:
    pool_id: str
    display_name: str
    strategy_id: str
    opening_cash_cny: float
    topk: int
    retain_topk: int
    max_drops_per_rebalance: int
    rebalance_sessions: int
    min_hold_sessions: int
    base_target_exposure: float
    max_single_weight: float
    max_per_industry: int
    short_term_micro_weight: float
    waterfall_breadth_threshold: float
    waterfall_ret5_threshold: float
    score_ema_span: int = 3
    down_beta60_bm_weight: float = 0.0
    paired_score_margin: float = 0.0
    vol_cap_down10: float = 0.0
    vol_cap_floor: float = 0.75
    vol_trim_band: float = 0.05
    # Phase 8 Decoupled Multi-Layer Risk Management (100% cloud-native, decoupled from 8d rebalance)
    risk_vel_chg5_threshold: float = -0.30
    risk_vel_breadth_cap: float = 0.45
    risk_vel_exposure_mult: float = 1.0
    risk_ew_bear_ma: int = 20
    risk_ew_bear_exposure_mult: float = 1.0
    risk_trim_style: str = "prorata"  # "prorata" (100w) | "worst" (5w)
    risk_trim_band: float = 0.08
    risk_reentry_band: float = 0.12
    bond_etf_symbol: str = "sh511090"
    bond_etf_min_idle: float = 0.20
    etf_commission_rate: float = 0.0001
    l2_profit_lock_arm: float = 0.0
    l2_profit_lock_trail: float = 0.12
    l2_profit_lock_frac: float = 0.50
    l2_profit_lock_mkt_weak: bool = False
    anti_chase_daily_return: float = 0.085
    anti_gap_threshold_pct: float = 1.2
    anti_gap_cutoff_bjt_hhmm: str = "1015"
    commission_rate: float = 0.00025
    minimum_commission_cny: float = 5.0
    sell_stamp_tax_rate: float = 0.0005
    transfer_fee_rate: float = 0.00001
    lot_size: int = 100


CN_100W_CFG = ASharePoolConfig(
    pool_id="cn_100w_top20_8d",
    display_name="A股 100万 解耦风控主仓池 (Top20·DB60bm·慢熊控仓·30年国债泊车)",
    strategy_id="CN100w_Top20_8d_Drop2_A36MM_DB60bm07_EMA3_CSB50_65_Bond511090_L2P50",
    opening_cash_cny=1_000_000.0,
    topk=20,
    retain_topk=25,
    max_drops_per_rebalance=2,
    rebalance_sessions=8,
    min_hold_sessions=5,
    base_target_exposure=0.92,
    max_single_weight=0.15,
    max_per_industry=3,
    short_term_micro_weight=0.0,
    waterfall_breadth_threshold=0.16,
    waterfall_ret5_threshold=-0.035,
    score_ema_span=3,
    down_beta60_bm_weight=0.07,
    risk_vel_chg5_threshold=-0.30,
    risk_vel_breadth_cap=0.45,
    risk_vel_exposure_mult=0.65,
    risk_ew_bear_ma=20,
    risk_ew_bear_exposure_mult=0.50,
    risk_trim_style="prorata",
    risk_trim_band=0.08,
    risk_reentry_band=0.12,
    bond_etf_symbol="sh511090",
    bond_etf_min_idle=0.20,
    l2_profit_lock_arm=0.45,
    l2_profit_lock_trail=0.08,
    l2_profit_lock_frac=0.50,
    l2_profit_lock_mkt_weak=True,
)

CN_5W_CFG = ASharePoolConfig(
    pool_id="cn_5w_top5_5d_st",
    display_name="A股 5万 解耦风控浓缩池 (Top7·SMP275·慢熊控仓·国债泊车·抛物线止盈)",
    strategy_id="CN5w_Top7_8d_Drop1_A36A48_ST20_EMA3_SMP275_VCdv10_CSB75_70_Bond511090_L2P50",
    opening_cash_cny=50_000.0,
    topk=7,
    retain_topk=10,
    max_drops_per_rebalance=1,
    rebalance_sessions=8,
    min_hold_sessions=3,
    base_target_exposure=0.94,
    max_single_weight=0.32,
    max_per_industry=2,
    short_term_micro_weight=0.20,
    waterfall_breadth_threshold=0.18,
    waterfall_ret5_threshold=-0.035,
    score_ema_span=3,
    paired_score_margin=2.75,
    vol_cap_down10=0.35,
    vol_cap_floor=0.75,
    vol_trim_band=0.05,
    risk_vel_chg5_threshold=-0.30,
    risk_vel_breadth_cap=0.45,
    risk_vel_exposure_mult=0.70,
    risk_ew_bear_ma=20,
    risk_ew_bear_exposure_mult=0.75,
    risk_trim_style="worst",
    risk_trim_band=0.08,
    risk_reentry_band=0.12,
    bond_etf_symbol="sh511090",
    bond_etf_min_idle=0.20,
    l2_profit_lock_arm=0.50,
    l2_profit_lock_trail=0.12,
    l2_profit_lock_frac=0.50,
    l2_profit_lock_mkt_weak=False,
)


def _cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    med = df.median(axis=1)
    mad = (df.sub(med, axis=0)).abs().median(axis=1) * 1.4826
    mad = mad.replace(0.0, np.nan)
    return df.sub(med, axis=0).div(mad, axis=0).clip(-3.0, 3.0)


def compute_cloud_slow_bleed_diagnostics(
    close_pivot: pd.DataFrame,
    *,
    vel_chg5_thr: float = -0.30,
    vel_breadth_cap: float = 0.45,
    ew_bear_ma: int = 20,
) -> dict[str, Any]:
    """Compute strictly T-close CloudSlowBleed diagnostics from a close-price pivot (2,759 or 225 stocks).

    100% price-only and deterministic across trailing history (zero lookahead, zero volume dependency):
      - Stage 1 (`vel_stk_active`): 5-day MA20-breadth plunge <= -30pp with breadth < 45%,
        sticky until breadth > 48% or (ew_r1 > +0.5% and br20_chg5 > -10pp).
      - Stage 2 (`ew_bear_active`): equal-weight market index < MA20 AND MA5 < MA20.
    """
    piv = close_pivot.sort_index()
    ma20 = piv.rolling(20, min_periods=15).mean()
    br20_s = (piv >= ma20).where(piv.notna() & ma20.notna()).mean(axis=1)
    br20_chg5_s = br20_s - br20_s.shift(5)

    r1_mat = piv.pct_change(1, fill_method=None)
    r1_clean = r1_mat.where(r1_mat.abs() <= 0.22)
    r5_mat = piv.pct_change(5, fill_method=None)
    r5_clean = r5_mat.where(r5_mat.abs() <= 0.65)
    ew_r1_s = r1_clean.mean(axis=1)
    ew_r5_s = r5_clean.mean(axis=1)

    neg_ew = ew_r1_s.fillna(0.0).clip(upper=0.0)
    dv10_s = np.sqrt((neg_ew * neg_ew).rolling(10, min_periods=6).mean() * 2.0) * math.sqrt(252.0)

    ew_idx = (1.0 + ew_r1_s.fillna(0.0)).cumprod()
    ew_ma5 = ew_idx.rolling(5, min_periods=3).mean()
    ew_ma_n = ew_idx.rolling(ew_bear_ma, min_periods=max(10, ew_bear_ma - 5)).mean()

    vel_active = False
    for b_v, c5_v, r1_v in zip(br20_s.tolist(), br20_chg5_s.tolist(), ew_r1_s.tolist(), strict=False):
        b_ok = b_v is not None and math.isfinite(float(b_v))
        c5_ok = c5_v is not None and math.isfinite(float(c5_v))
        r1_ok = r1_v is not None and math.isfinite(float(r1_v))
        if not vel_active:
            if b_ok and c5_ok and float(c5_v) <= vel_chg5_thr and float(b_v) < vel_breadth_cap:
                vel_active = True
        elif (b_ok and float(b_v) > 0.48) or (
            r1_ok and c5_ok and float(r1_v) > 0.005 and float(c5_v) > -0.10
        ):
            vel_active = False

    def _last_f(s: pd.Series, default: float = 0.0) -> float:
        if s.empty:
            return default
        v = s.iloc[-1]
        return float(v) if pd.notna(v) and math.isfinite(float(v)) else default

    br20 = _last_f(br20_s, 0.50)
    br20_chg5 = _last_f(br20_chg5_s, 0.0)
    ew_r1 = _last_f(ew_r1_s, 0.0)
    ew_r5 = _last_f(ew_r5_s, 0.0)
    dv10 = _last_f(dv10_s, 0.0)
    ew_last = _last_f(ew_idx, 1.0)
    m5_last = _last_f(ew_ma5, ew_last)
    mn_last = _last_f(ew_ma_n, ew_last)
    ew_bear_active = bool(len(piv) >= ew_bear_ma and ew_last < mn_last and m5_last < mn_last)

    return {
        "wf_breadth": br20,
        "br20_chg5": br20_chg5,
        "wf_ret1": ew_r1,
        "wf_ret5": ew_r5,
        "mkt_down_vol10": dv10,
        "ew_vs_ma20_pct": round((ew_last / mn_last - 1.0) * 100.0, 2) if mn_last > 0 else 0.0,
        "ew_ma5_vs_ma20_pct": round((m5_last / mn_last - 1.0) * 100.0, 2) if mn_last > 0 else 0.0,
        "vel_stk_active": vel_active,
        "ew_bear_active": ew_bear_active,
    }


def build_decoupled_risk_overlay(
    *,
    cfg: ASharePoolConfig,
    state: dict[str, Any] | None,
    risk_diag: dict[str, Any],
    ref_prices: dict[str, float] | None = None,
    score_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute independent daily decoupled risk orders (L2 parabolic profit-lock + L4 CloudSlowBleed + M6 Bond ETF).

    Strictly decoupled from the 8-day ML alpha rotation cadence:
      - `decoupled_risk_sells`: L2 partial-50% profit-lock + L4 pro-rata (`100w`) / worst-first (`5w`) trims
      - `decoupled_risk_buys`: fast proportional top-up of existing holdings when risk clears
      - `target_defensive_etf`: stamp-exempt `sh511090` (30Y China Treasury ETF) parking when idle >= 20%
    """
    br20 = float(risk_diag["wf_breadth"])
    r5 = float(risk_diag["wf_ret5"])
    r1 = float(risk_diag["wf_ret1"])
    dv10 = float(risk_diag.get("mkt_down_vol10", 0.0))
    vel_active = bool(risk_diag.get("vel_stk_active", False))
    ew_bear_active = bool(risk_diag.get("ew_bear_active", False))

    in_panic = (
        math.isfinite(br20)
        and math.isfinite(r5)
        and math.isfinite(r1)
        and br20 < cfg.waterfall_breadth_threshold
        and r5 < cfg.waterfall_ret5_threshold
        and r1 < -0.002
    )

    risk_mult = 1.0
    active_triggers: list[str] = []
    if in_panic:
        risk_mult = 0.0
        active_triggers.append("STAGE3_WATERFALL_PANIC")
    else:
        if vel_active and cfg.risk_vel_exposure_mult < 1.0:
            risk_mult = min(risk_mult, cfg.risk_vel_exposure_mult)
            active_triggers.append("STAGE1_BREADTH_PLUNGE_VEL30")
        if ew_bear_active and cfg.risk_ew_bear_exposure_mult < 1.0:
            risk_mult = min(risk_mult, cfg.risk_ew_bear_exposure_mult)
            active_triggers.append("STAGE2_EW_SLOW_BLEED_BEAR")

    vol_throttled = False
    base_exp = cfg.base_target_exposure
    if (not in_panic) and cfg.vol_cap_down10 > 0.0 and math.isfinite(dv10) and dv10 > cfg.vol_cap_down10:
        v_mult = max(cfg.vol_cap_floor, cfg.vol_cap_down10 / dv10)
        base_exp = round(min(0.95, max(0.0, cfg.base_target_exposure * v_mult)), 4)
        vol_throttled = True

    eff_target_exposure = round(min(0.95, max(0.0, base_exp * risk_mult)), 4)
    slow_bleed_active = (not in_panic) and (risk_mult < 0.999)

    if in_panic:
        regime = "WATERFALL_PANIC_CASH"
    elif slow_bleed_active:
        regime = "SLOW_BLEED_DEFENSE"
    elif vol_throttled:
        regime = "VOL_THROTTLED_ROTATION"
    else:
        regime = "NORMAL_ROTATION"

    # M6 stamp-exempt Treasury ETF parking target
    idle_target = max(0.0, 0.96 - eff_target_exposure)
    if cfg.bond_etf_symbol and idle_target >= cfg.bond_etf_min_idle:
        target_defensive_etf = {
            "symbol": cfg.bond_etf_symbol,
            "name": CN_DEFENSIVE_ETF_NAMES.get(cfg.bond_etf_symbol, cfg.bond_etf_symbol),
            "target_weight": round(idle_target, 4),
            "reason": "M6_TREASURY_ETF_PARKING",
        }
    else:
        target_defensive_etf = {
            "symbol": cfg.bond_etf_symbol,
            "name": CN_DEFENSIVE_ETF_NAMES.get(cfg.bond_etf_symbol, cfg.bond_etf_symbol),
            "target_weight": 0.0,
            "reason": "M6_TREASURY_ETF_RELEASE",
        }

    # Build decoupled daily orders against current equity holdings (strictly excluding defensive ETFs)
    decoupled_sells: list[dict[str, Any]] = []
    decoupled_buys: list[dict[str, Any]] = []
    l2_triggers_count = 0

    open_pos = list((state or {}).get("open_positions", []))
    eq_pos = [p for p in open_pos if str(p.get("symbol", "")) not in CN_DEFENSIVE_BOND_ETFS and int(p.get("quantity", 0)) > 0]
    nav_est = float((state or {}).get("nav_cny", cfg.opening_cash_cny)) if state else cfg.opening_cash_cny
    ref_map = ref_prices or {}
    sc_map = score_map or {}

    def _px_of(p_obj: dict[str, Any]) -> float:
        sym_k = str(p_obj["symbol"])
        rp = ref_map.get(sym_k)
        if rp is not None and math.isfinite(float(rp)) and float(rp) > 0.0:
            return float(rp)
        return float(p_obj.get("last_px", p_obj.get("avg_cost", 0.0)))

    rem_qty: dict[str, int] = {str(p["symbol"]): int(p["quantity"]) for p in eq_pos}
    pos_by_sym: dict[str, dict[str, Any]] = {str(p["symbol"]): p for p in eq_pos}

    # 1) Layer 2: Parabolic 50% Partial Profit-Lock (runs independently of 8d rebalance)
    if (not in_panic) and cfg.l2_profit_lock_arm > 0.0 and eq_pos:
        l2_gate = (br20 < 0.50 or r5 < 0.0) if cfg.l2_profit_lock_mkt_weak else True
        if l2_gate:
            for p in eq_pos:
                sym = str(p["symbol"])
                if p.get("l2_profit_locked", False):
                    continue
                qty = rem_qty.get(sym, 0)
                if qty < cfg.lot_size * 2:
                    continue
                avg_c = float(p.get("avg_cost", 0.0))
                cur_px = _px_of(p)
                peak_px = max(float(p.get("peak_px", 0.0)), avg_c, cur_px)
                if avg_c <= 0.0 or peak_px <= 0.0 or cur_px <= 0.0:
                    continue
                peak_gain = peak_px / avg_c - 1.0
                dd_from_peak = 1.0 - cur_px / peak_px
                if peak_gain >= cfg.l2_profit_lock_arm and dd_from_peak >= cfg.l2_profit_lock_trail:
                    trim_q = max(cfg.lot_size, (int(qty * cfg.l2_profit_lock_frac) // cfg.lot_size) * cfg.lot_size)
                    trim_q = min(qty, trim_q)
                    if trim_q > 0 and trim_q * cur_px >= 500.0:
                        decoupled_sells.append(
                            {
                                "symbol": sym,
                                "name": p.get("name", sym),
                                "quantity": trim_q,
                                "ref_close": round(cur_px, 2),
                                "reason": "L2_PARABOLIC_PROFIT_LOCK_50",
                                "peak_gain_pct": round(peak_gain * 100.0, 2),
                                "pullback_from_peak_pct": round(dd_from_peak * 100.0, 2),
                            }
                        )
                        rem_qty[sym] = qty - trim_q
                        l2_triggers_count += 1

    # 2) Layer 4: Decoupled Daily Slow-Bleed Trim (pro-rata on 100w, worst-first on 5w)
    cur_eq_v = sum(_px_of(pos_by_sym[s]) * q for s, q in rem_qty.items() if q > 0)
    tgt_eq_v = nav_est * eff_target_exposure
    if slow_bleed_active and rem_qty and cur_eq_v > tgt_eq_v + nav_est * cfg.risk_trim_band:
        if cfg.risk_trim_style == "prorata":
            trim_frac = (cur_eq_v - tgt_eq_v) / max(cur_eq_v, 1.0)
            for sym in sorted(rem_qty.keys()):
                sq = rem_qty[sym]
                px_s = _px_of(pos_by_sym[sym])
                if sq <= 0 or px_s <= 0.0:
                    continue
                trim_q = min(sq, (int(sq * trim_frac) // cfg.lot_size) * cfg.lot_size)
                if trim_q > 0 and trim_q * px_s >= 500.0:
                    decoupled_sells.append(
                        {
                            "symbol": sym,
                            "name": pos_by_sym[sym].get("name", sym),
                            "quantity": trim_q,
                            "ref_close": round(px_s, 2),
                            "reason": "CLOUD_SLOW_BLEED_TRIM_PRORATA",
                        }
                    )
                    rem_qty[sym] = sq - trim_q
                    cur_eq_v -= trim_q * px_s
        else:
            def _sort_key_worst(sym_k: str) -> tuple[float, str]:
                if sym_k in sc_map:
                    return (float(sc_map[sym_k]), sym_k)
                p_o = pos_by_sym[sym_k]
                avg_c = max(float(p_o.get("avg_cost", 1.0)), 1e-6)
                return ((_px_of(p_o) / avg_c - 1.0), sym_k)

            for sym in sorted(rem_qty.keys(), key=_sort_key_worst):
                if cur_eq_v <= tgt_eq_v + nav_est * 0.02:
                    break
                sq = rem_qty[sym]
                px_s = _px_of(pos_by_sym[sym])
                if sq <= 0 or px_s <= 0.0:
                    continue
                need_v = cur_eq_v - tgt_eq_v
                raw_t = int(math.floor(need_v / px_s))
                trim_q = min(sq, (raw_t // cfg.lot_size) * cfg.lot_size)
                if trim_q == 0 and need_v >= px_s * cfg.lot_size * 0.6:
                    trim_q = min(sq, cfg.lot_size)
                if trim_q > 0 and trim_q * px_s >= 500.0:
                    decoupled_sells.append(
                        {
                            "symbol": sym,
                            "name": pos_by_sym[sym].get("name", sym),
                            "quantity": trim_q,
                            "ref_close": round(px_s, 2),
                            "reason": "CLOUD_SLOW_BLEED_TRIM_WORST",
                        }
                    )
                    rem_qty[sym] = sq - trim_q
                    cur_eq_v -= trim_q * px_s

    # 3) Layer 4: Decoupled Fast Proportional Re-Entry when risk clears (no 8-day V-bottom lag!)
    elif (not in_panic) and eq_pos and nav_est > 0.0 and (eff_target_exposure - cur_eq_v / nav_est) >= cfg.risk_reentry_band:
        room = max(0.0, tgt_eq_v - cur_eq_v)
        if cur_eq_v > 0.0 and room >= 500.0:
            for sym in sorted(rem_qty.keys()):
                sq = rem_qty[sym]
                px_s = _px_of(pos_by_sym[sym])
                if sq <= 0 or px_s <= 0.0:
                    continue
                cur_pos_v = sq * px_s
                share_w = cur_pos_v / cur_eq_v
                max_add_v = max(0.0, nav_est * cfg.max_single_weight - cur_pos_v)
                alloc_v = min(room * share_w, max_add_v)
                add_q = (int(math.floor(alloc_v / (px_s * 1.005))) // cfg.lot_size) * cfg.lot_size
                if add_q > 0 and add_q * px_s >= 500.0:
                    decoupled_buys.append(
                        {
                            "symbol": sym,
                            "name": pos_by_sym[sym].get("name", sym),
                            "quantity": add_q,
                            "ref_close": round(px_s, 2),
                            "est_notional_cny": round(add_q * px_s, 2),
                            "reason": "CLOUD_RISK_CLEAR_REENTRY",
                        }
                    )

    return {
        "regime": regime,
        "in_panic": in_panic,
        "slow_bleed_active": slow_bleed_active,
        "vol_throttled": vol_throttled,
        "risk_multiplier": round(risk_mult, 4),
        "effective_target_exposure": eff_target_exposure,
        "active_triggers": active_triggers,
        "l2_triggers_count": l2_triggers_count,
        "target_defensive_etf": target_defensive_etf,
        "decoupled_risk_sells": decoupled_sells,
        "decoupled_risk_buys": decoupled_buys,
    }


def compute_causal_ashare_shortterm_micro(stock_df: pd.DataFrame) -> pd.Series:
    """Strictly causal short-term A-share microstructure + reversal alpha (t close -> t+1 open)."""
    eq = stock_df[stock_df["symbol"] != "sh510300"].copy()
    eq["datetime"] = pd.to_datetime(eq["date"])
    # Keep last 90 sessions for fast daily plan computation
    cutoff = eq["datetime"].max() - pd.Timedelta(days=140)
    eq = (
        eq[eq["datetime"] >= cutoff]
        .sort_values(["datetime", "symbol"])
        .drop_duplicates(["datetime", "symbol"])
    )

    c = eq.pivot(index="datetime", columns="symbol", values="hfq_close").astype(float)
    o = eq.pivot(index="datetime", columns="symbol", values="raw_open").astype(float)
    rc = eq.pivot(index="datetime", columns="symbol", values="raw_close").astype(float)
    rh = eq.pivot(index="datetime", columns="symbol", values="raw_high").astype(float)
    v = eq.pivot(index="datetime", columns="symbol", values="volume").astype(float)

    ret1 = c.pct_change(1, fill_method=None)
    ret3 = c.pct_change(3, fill_method=None)
    intra_ret = (rc / o.replace(0.0, np.nan)) - 1.0
    overnight = (o / rc.shift(1).replace(0.0, np.nan)) - 1.0
    body_top = np.maximum(o, rc)
    upper_wick = (rh - body_top) / rc.replace(0.0, np.nan)
    vol10 = ret1.rolling(10, min_periods=6).std(ddof=1)
    vr = v.rolling(3, min_periods=2).mean() / v.rolling(20, min_periods=10).mean().replace(
        0.0, np.nan
    )

    comp = (
        0.25 * _cs_zscore(-ret3).fillna(0.0)
        + 0.20 * _cs_zscore(-intra_ret.rolling(2, min_periods=1).mean()).fillna(0.0)
        + 0.15 * _cs_zscore(overnight.rolling(5, min_periods=3).mean()).fillna(0.0)
        + 0.15 * _cs_zscore(-upper_wick.rolling(3, min_periods=1).mean()).fillna(0.0)
        + 0.15 * _cs_zscore(-vol10).fillna(0.0)
        + 0.10 * _cs_zscore(-np.log1p(vr.clip(0.0, 20.0))).fillna(0.0)
    )
    comp = _cs_zscore(comp.where(c.notna()))
    st = comp.stack(future_stack=True).dropna()
    st.index.names = ["datetime", "symbol"]
    return st


def fetch_ashare_tencent_quotes(symbols: list[str], timeout: int = 6) -> dict[str, dict[str, Any]]:
    """Fetch 1-second real-time A-share quotes with cache-busting."""
    assert_simulation_safety()
    unique = sorted(set(symbols))
    out: dict[str, dict[str, Any]] = {}
    for i in range(0, len(unique), 45):
        batch = unique[i : i + 45]
        url = f"https://qt.gtimg.cn/q={','.join(batch)}&_r={int(time.time() * 1000)}"
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0", "Cache-Control": "no-cache"}
            )
            raw = urllib.request.urlopen(req, timeout=timeout).read().decode("gbk", errors="ignore")
            for line in raw.strip().split(";"):
                if '="' not in line:
                    continue
                lhs, rhs = line.split('="', 1)
                sym = lhs.split("v_")[-1].strip()
                p = rhs.rstrip('";').split("~")
                if len(p) < 36 or not p[3]:
                    continue
                last = float(p[3] or 0.0)
                prev = float(p[4] or last)
                op = float(p[5] or last)
                hi = float(p[33] or last)
                lo = float(p[34] or last)
                chg = float(p[32]) if p[32] else ((last - prev) / prev * 100.0 if prev > 0 else 0.0)
                if last <= 0:
                    continue
                eff_open = op if op > 0 else last
                out[sym] = {
                    "symbol": sym,
                    "name": p[1].strip(),
                    "last": last,
                    "prev_close": prev,
                    "open": eff_open,
                    "vwap": (hi + lo + last) / 3.0,
                    "chg_pct": round(chg, 2),
                    "open_gap_pct": round((eff_open / prev - 1.0) * 100.0, 2) if prev > 0 else 0.0,
                    "quote_ts": p[30].strip(),
                }
        except Exception:
            continue
    return out


def compute_ashare_dual_pool_plans(
    *,
    stock_df: pd.DataFrame,
    scores_parquet_path: Path,
    pit_df: pd.DataFrame | None = None,
    state_100w: dict[str, Any] | None = None,
    state_5w: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute strict T-1 next-open target buy/sell plans for BOTH A-share 100w and 5w clean pools."""
    assert_simulation_safety()
    cdf = pd.read_parquet(scores_parquet_path).set_index(["datetime", "symbol"])
    # Phase 7 6-Gate Multi-Phase OOS Verified (official 8-phase [0..7] + 2x 10bp slippage):
    # - 100w (8d/Drop2): +7% EMA3(MAD_z(-down_beta60 vs sh510300)) lifts 8p +322.4% -> +366.5%,
    #   DD 18.50% -> 16.99% (8/8 phases lower), Calmar 2.24 -> 2.65, Blind 2Y 2.01 -> 2.35, 2x 2.11 -> 2.45.
    # - 5w (8d/Drop1): strictly T-close paired-challenger SM=2.75 + mkt_down_vol10 cap=0.35 (floor=0.75)
    #   lifts 8p +346.0% -> +405.2%, DD 22.51% -> 21.17%, Calmar 1.91 -> 2.25 (8/8), Blind 2Y 2.21 -> 2.63.
    sc_a36_mm_raw = blend_cross_architecture_scores(
        cdf["sc_a36"].dropna(), cdf["sc_a36_hl500"].dropna(), weight_a=0.55, ema_span=1
    )
    sc_a36_mm = blend_cross_architecture_scores(
        cdf["sc_a36"].dropna(),
        cdf["sc_a36_hl500"].dropna(),
        weight_a=0.55,
        ema_span=CN_100W_CFG.score_ema_span,
    )
    sc_st = compute_causal_ashare_shortterm_micro(stock_df)
    if "sc_a48_multi_raw" in cdf.columns and cdf["sc_a48_multi_raw"].notna().any():
        sc_5w_core = blend_cross_architecture_scores(
            sc_a36_mm_raw, cdf["sc_a48_multi_raw"].dropna(), weight_a=0.65, ema_span=1
        )
    else:
        sc_5w_core = sc_a36_mm_raw
    sc_a36_st20 = blend_cross_architecture_scores(
        sc_5w_core, sc_st, weight_a=0.80, ema_span=CN_5W_CFG.score_ema_span
    )

    # Extract CSI300 benchmark (sh510300) before filtering equities so 60d downside beta vs sh510300 is exact.
    all_df = stock_df.copy()
    all_df["datetime"] = pd.to_datetime(all_df["date"])
    # Widen lookback to 160 calendar days (~110 sessions) so 60-session rolling down_beta60 + EMA3 is fully populated.
    cutoff = all_df["datetime"].max() - pd.Timedelta(days=160)
    all_df = all_df[all_df["datetime"] >= cutoff]

    bm_df = (
        all_df[all_df["symbol"] == "sh510300"]
        .sort_values("datetime")
        .drop_duplicates("datetime", keep="last")
    )
    eq = (
        all_df[all_df["symbol"] != "sh510300"]
        .sort_values(["datetime", "symbol"])
        .drop_duplicates(["datetime", "symbol"])
    )

    hfq_p = eq.pivot(index="datetime", columns="symbol", values="hfq_close").astype(float)
    raw_p = eq.pivot(index="datetime", columns="symbol", values="raw_close").astype(float)
    vol_p = eq.pivot(index="datetime", columns="symbol", values="volume").astype(float)

    sig_ts = min(hfq_p.index.max(), sc_a36_mm.index.get_level_values("datetime").max())
    signal_date = sig_ts.strftime("%Y-%m-%d")

    ret1_mat = hfq_p.pct_change(1, fill_method=None)
    ew_r1_s = ret1_mat.mean(axis=1)
    if not bm_df.empty and len(bm_df) >= 25:
        bm_close = bm_df.set_index("datetime")["hfq_close"].astype(float).reindex(hfq_p.index).ffill()
        bm_r1_s = bm_close.pct_change(1, fill_method=None)
    else:
        bm_r1_s = ew_r1_s

    # Phase 7 CN-100w pure daily OHLCV 60d CSI300 downside-beta quality overlay (exact Track B parity)
    if CN_100W_CFG.down_beta60_bm_weight > 0.0:
        bm_down_mask = (bm_r1_s < 0.0).astype(float)
        bm_down_var60 = (
            ((bm_r1_s * bm_r1_s) * bm_down_mask)
            .rolling(60, min_periods=20)
            .sum()
            .replace(0.0, np.nan)
        )
        db60_bm = (
            ret1_mat.mul(bm_r1_s * bm_down_mask, axis=0)
            .rolling(60, min_periods=20)
            .sum()
            .div(bm_down_var60, axis=0)
            .clip(0.0, 2.5)
        )
        neg_db60_bm_e3 = (
            _cs_zscore(-db60_bm)
            .ewm(span=CN_100W_CFG.score_ema_span, adjust=False)
            .mean()
            .where(hfq_p.notna())
        )
        db_ser = neg_db60_bm_e3.stack(future_stack=True).dropna()
        db_ser.index.names = ["datetime", "symbol"]
        w_db = CN_100W_CFG.down_beta60_bm_weight
        sc_100w = (1.0 - w_db) * sc_a36_mm + w_db * db_ser.reindex(sc_a36_mm.index).fillna(0.0)
    else:
        sc_100w = sc_a36_mm

    # Strict eligibility firewall from stock_df (buy_eligible=True, is_st=False, suspended=False)
    sig_rows = eq[eq["datetime"] == sig_ts].set_index("symbol")
    buy_elig_set: set[str] = set()
    for sym_k, r in sig_rows.iterrows():
        is_elig = bool(r.get("buy_eligible", True)) if "buy_eligible" in sig_rows.columns else True
        is_st = bool(r.get("is_st", False)) if "is_st" in sig_rows.columns else False
        is_susp = bool(r.get("suspended", False)) if "suspended" in sig_rows.columns else False
        if is_elig and (not is_st) and (not is_susp):
            buy_elig_set.add(str(sym_k))

    risk_diag = compute_cloud_slow_bleed_diagnostics(
        hfq_p.loc[:sig_ts],
        vel_chg5_thr=CN_100W_CFG.risk_vel_chg5_threshold,
        vel_breadth_cap=CN_100W_CFG.risk_vel_breadth_cap,
        ew_bear_ma=CN_100W_CFG.risk_ew_bear_ma,
    )
    wf_breadth = float(risk_diag["wf_breadth"])
    wf_ret5 = float(risk_diag["wf_ret5"])
    wf_ret1 = float(risk_diag["wf_ret1"])
    mkt_down_vol10 = float(risk_diag["mkt_down_vol10"])
    ret1_row = ret1_mat.loc[sig_ts]
    vol20_row = ret1_mat.rolling(20, min_periods=10).std(ddof=1).loc[sig_ts]
    close_row = raw_p.loc[sig_ts]
    vol_row = vol_p.loc[sig_ts]

    # Latest PIT Shenwan L1 industry map keyed by 6-digit stock code
    ind_map: dict[str, str] = {}
    if pit_df is not None and not pit_df.empty:
        ind_col = next(
            (c for c in ("sw_l1_name", "industry", "l1_name") if c in pit_df.columns), None
        )
        code_col = (
            "code6"
            if "code6" in pit_df.columns
            else ("symbol" if "symbol" in pit_df.columns else None)
        )
        if ind_col and code_col:
            p_sub = (
                pit_df[pit_df["date"].astype(str) <= signal_date]
                if "date" in pit_df.columns
                else pit_df
            )
            latest_pit = (
                p_sub.sort_values("date").drop_duplicates(code_col, keep="last")
                if "date" in p_sub.columns
                else p_sub.drop_duplicates(code_col, keep="last")
            )
            for k_code, v_ind in zip(
                latest_pit[code_col].astype(str), latest_pit[ind_col].astype(str), strict=False
            ):
                c6 = k_code[-6:].zfill(6)
                ind_map[c6] = v_ind

    def _get_ind(sym: str) -> str:
        return ind_map.get(sym[-6:], "UNASSIGNED")

    def _plan_one(
        cfg: ASharePoolConfig, sc_stream: pd.Series, st: dict[str, Any] | None
    ) -> dict[str, Any]:
        nav_est = float(st.get("nav_cny", cfg.opening_cash_cny)) if st else cfg.opening_cash_cny
        held_list = [
            h
            for h in (st.get("open_positions", []) if st else [])
            if str(h.get("symbol", "")) not in CN_DEFENSIVE_BOND_ETFS and int(h.get("quantity", 0)) > 0
        ]
        held_map = {str(h["symbol"]): h for h in held_list}

        day_sc = sc_stream.xs(sig_ts, level="datetime").dropna().sort_values(ascending=False)
        ref_px_map = {
            str(s): float(v)
            for s, v in close_row.items()
            if pd.notna(v) and math.isfinite(float(v)) and float(v) > 0.0
        }
        score_dict = {str(s): float(v) for s, v in day_sc.items() if math.isfinite(float(v))}
        overlay = build_decoupled_risk_overlay(
            cfg=cfg,
            state=st,
            risk_diag=risk_diag,
            ref_prices=ref_px_map,
            score_map=score_dict,
        )
        in_panic = bool(overlay["in_panic"])
        slow_bleed_active = bool(overlay["slow_bleed_active"])
        vol_throttled = bool(overlay["vol_throttled"])
        eff_target_exposure = float(overlay["effective_target_exposure"])
        regime = str(overlay["regime"])

        ranked_all = [
            str(s)
            for s in day_sc.index
            if str(s) in buy_elig_set
            and pd.notna(close_row.get(s))
            and float(close_row.get(s, 0)) > 1.0
            and float(vol_row.get(s, 0)) > 0
        ]
        # Second-layer live ST / *ST / 退市 firewall via Tencent names on top 80 candidates
        top_probe_quotes = fetch_ashare_tencent_quotes(ranked_all[:80])
        ranked = [
            s
            for s in ranked_all
            if not any(
                bad in str(top_probe_quotes.get(s, {}).get("name", "")).upper()
                for bad in ("ST", "退")
            )
        ]
        rank_pos = {s: i for i, s in enumerate(ranked)}

        slot_budget = (nav_est * eff_target_exposure) / cfg.topk
        planned_sells: list[dict[str, Any]] = []
        planned_buys: list[dict[str, Any]] = []
        paired_margin_blocks = 0

        if in_panic:
            for sym, h in held_map.items():
                planned_sells.append(
                    {
                        "symbol": sym,
                        "name": h.get("name", sym),
                        "quantity": int(h["quantity"]),
                        "ref_close": round(float(close_row.get(sym, h.get("last_px", 0))), 2),
                        "reason": "WATERFALL_PANIC_EXIT",
                    }
                )
        else:
            # Build strictly T-close eligible incoming challenger score list for paired-challenger hysteresis
            challenger_scores: list[float] = []
            if cfg.paired_score_margin > 0.0 and held_map:
                ind_held_cnt: dict[str, int] = {}
                for h_sym in held_map:
                    h_ind = _get_ind(h_sym)
                    if h_ind != "UNASSIGNED":
                        ind_held_cnt[h_ind] = ind_held_cnt.get(h_ind, 0) + 1
                for c_sym in ranked:
                    if c_sym in held_map:
                        continue
                    r1_c = float(ret1_row.get(c_sym, 0.0)) if pd.notna(ret1_row.get(c_sym)) else 0.0
                    if r1_c >= cfg.anti_chase_daily_return:
                        continue
                    c_ind = _get_ind(c_sym)
                    if c_ind != "UNASSIGNED" and ind_held_cnt.get(c_ind, 0) >= cfg.max_per_industry:
                        continue
                    challenger_scores.append(float(day_sc.loc[c_sym]))
                    if len(challenger_scores) >= max(cfg.max_drops_per_rebalance + 2, 5):
                        break

            # Determine exits (drop worst held beyond retain_topk up to max_drops_per_rebalance,
            # guarded by strictly T-close paired-challenger score_margin when configured)
            rem_qty_map: dict[str, int] = {sym: int(h["quantity"]) for sym, h in held_map.items()}
            if held_map:
                drop_cands = [
                    sym
                    for sym, h in held_map.items()
                    if int(h.get("held_sessions", 0)) >= cfg.min_hold_sessions
                    and rank_pos.get(sym, 99999) >= cfg.retain_topk
                ]
                drop_cands.sort(key=lambda s: (float(day_sc.get(s, -999.0)), s))
                drops_done = 0
                for sym in drop_cands:
                    if drops_done >= cfg.max_drops_per_rebalance:
                        break
                    if cfg.paired_score_margin > 0.0 and drops_done < len(challenger_scores):
                        curr_sc = float(day_sc.get(sym, -3.0))
                        ch_sc = challenger_scores[drops_done]
                        if (ch_sc - curr_sc) < cfg.paired_score_margin:
                            paired_margin_blocks += 1
                            continue
                    h = held_map[sym]
                    planned_sells.append(
                        {
                            "symbol": sym,
                            "name": h.get("name", sym),
                            "quantity": int(h["quantity"]),
                            "ref_close": round(float(close_row.get(sym, h.get("last_px", 0))), 2),
                            "reason": "RANK_DROP_ROTATION",
                        }
                    )
                    rem_qty_map.pop(sym, None)
                    drops_done += 1

            # Apply Layer 2 parabolic 50% profit-lock on kept holdings on rebalance days too
            for l2_item in overlay["decoupled_risk_sells"]:
                if l2_item.get("reason") != "L2_PARABOLIC_PROFIT_LOCK_50":
                    continue
                l2_sym = str(l2_item["symbol"])
                if l2_sym not in rem_qty_map:
                    continue
                l2_q = min(int(l2_item["quantity"]), rem_qty_map[l2_sym])
                if l2_q > 0:
                    planned_sells.append(dict(l2_item, quantity=l2_q))
                    if l2_q >= rem_qty_map[l2_sym]:
                        rem_qty_map.pop(l2_sym, None)
                    else:
                        rem_qty_map[l2_sym] -= l2_q

            # Active exposure trim on rebalance day when VolCap OR CloudSlowBleed throttles exposure
            def _ref_close_for(sym_k: str) -> float:
                rc_v = close_row.get(sym_k)
                if pd.notna(rc_v) and float(rc_v) > 0.0:
                    return float(rc_v)
                h_obj = held_map.get(sym_k, {})
                return float(h_obj.get("last_px", h_obj.get("avg_cost", 0.0)))

            cur_eq_v = sum(_ref_close_for(s) * q for s, q in rem_qty_map.items() if q > 0)
            tgt_eq_v = nav_est * eff_target_exposure
            trim_band_eff = cfg.risk_trim_band if slow_bleed_active else cfg.vol_trim_band
            if (vol_throttled or slow_bleed_active) and rem_qty_map and cur_eq_v > tgt_eq_v + nav_est * trim_band_eff:
                if slow_bleed_active and cfg.risk_trim_style == "prorata":
                    trim_frac = (cur_eq_v - tgt_eq_v) / max(cur_eq_v, 1.0)
                    for sym in sorted(rem_qty_map.keys()):
                        sq = rem_qty_map.get(sym, 0)
                        px_ref = _ref_close_for(sym)
                        if sq <= 0 or px_ref <= 0.0:
                            continue
                        trim_q = min(sq, (int(sq * trim_frac) // cfg.lot_size) * cfg.lot_size)
                        if trim_q > 0 and px_ref * trim_q >= 500.0:
                            h = held_map[sym]
                            planned_sells.append(
                                {
                                    "symbol": sym,
                                    "name": h.get("name", sym),
                                    "quantity": trim_q,
                                    "ref_close": round(px_ref, 2),
                                    "reason": "CLOUD_SLOW_BLEED_TRIM_PRORATA",
                                }
                            )
                            cur_eq_v -= px_ref * trim_q
                            if trim_q >= sq:
                                rem_qty_map.pop(sym, None)
                            else:
                                rem_qty_map[sym] = sq - trim_q
                else:
                    trim_reason = "VOL_CAP_DOWN10_TRIM" if vol_throttled else "CLOUD_SLOW_BLEED_TRIM_WORST"
                    for sym in sorted(rem_qty_map.keys(), key=lambda s: (float(day_sc.get(s, -999.0)), s)):
                        if cur_eq_v <= tgt_eq_v + nav_est * 0.02:
                            break
                        sq = rem_qty_map.get(sym, 0)
                        px_ref = _ref_close_for(sym)
                        if sq <= 0 or px_ref <= 0.0:
                            continue
                        need_val = cur_eq_v - tgt_eq_v
                        raw_trim = int(math.floor(need_val / px_ref))
                        trim_q = min(sq, (raw_trim // cfg.lot_size) * cfg.lot_size)
                        if trim_q == 0 and need_val >= px_ref * cfg.lot_size * 0.6:
                            trim_q = min(sq, cfg.lot_size)
                        if trim_q > 0 and px_ref * trim_q >= 500.0:
                            h = held_map[sym]
                            planned_sells.append(
                                {
                                    "symbol": sym,
                                    "name": h.get("name", sym),
                                    "quantity": trim_q,
                                    "ref_close": round(px_ref, 2),
                                    "reason": trim_reason,
                                }
                            )
                            cur_eq_v -= px_ref * trim_q
                            if trim_q >= sq:
                                rem_qty_map.pop(sym, None)
                            else:
                                rem_qty_map[sym] = sq - trim_q

            kept_syms = set(rem_qty_map.keys())
            open_slots = max(0, cfg.topk - len(kept_syms))

            ind_counts: dict[str, int] = {}
            for s in kept_syms:
                ind = _get_ind(s)
                if ind != "UNASSIGNED":
                    ind_counts[ind] = ind_counts.get(ind, 0) + 1

            # Pick new buys respecting max_per_industry, anti_chase, and 100-share lot affordability!
            new_cands: list[tuple[str, float, float, float]] = []
            max_lot_budget = slot_budget * 1.25
            for sym in ranked:
                if len(new_cands) >= open_slots:
                    break
                if sym in kept_syms:
                    continue
                r1 = float(ret1_row.get(sym, 0.0)) if pd.notna(ret1_row.get(sym)) else 0.0
                if r1 >= cfg.anti_chase_daily_return:
                    continue
                px = float(close_row.get(sym, 0.0))
                if px <= 1.0 or (px * cfg.lot_size + cfg.minimum_commission_cny) > max_lot_budget:
                    continue
                ind = _get_ind(sym)
                if ind != "UNASSIGNED" and ind_counts.get(ind, 0) >= cfg.max_per_industry:
                    continue
                sig = float(vol20_row.get(sym, 0.025)) if pd.notna(vol20_row.get(sym)) else 0.025
                sig = max(0.008, sig)
                new_cands.append((sym, float(day_sc.loc[sym]), sig, px))
                if ind != "UNASSIGNED":
                    ind_counts[ind] = ind_counts.get(ind, 0) + 1

            # Size buys via inv-vol conviction within available target budget (strictly bounded by risk budget!)
            if new_cands:
                strict_eq_room = max(0.0, tgt_eq_v - cur_eq_v)
                total_buy_budget = (
                    min(slot_budget * len(new_cands), strict_eq_room)
                    if (vol_throttled or slow_bleed_active)
                    else slot_budget * len(new_cands)
                )
                ivs = [1.0 / c_item[2] for c_item in new_cands]
                iv_sum = sum(ivs)
                for (sym, sc_v, _sig, px), iv in zip(new_cands, ivs, strict=False):
                    if total_buy_budget <= 0.0:
                        break
                    w_budget = min(
                        nav_est * cfg.max_single_weight, total_buy_budget * (iv / iv_sum)
                    )
                    qty = int(math.floor(w_budget / (px * 1.005) / cfg.lot_size)) * cfg.lot_size
                    if qty == 0 and (px * cfg.lot_size) <= w_budget * 1.25:
                        qty = cfg.lot_size
                    if qty > 0:
                        planned_buys.append(
                            {
                                "symbol": sym,
                                "name": top_probe_quotes.get(sym, {}).get("name", sym),
                                "industry": _get_ind(sym),
                                "score": round(sc_v, 4),
                                "ref_close": round(px, 2),
                                "quantity": qty,
                                "est_notional_cny": round(qty * px, 2),
                                "target_weight": round((qty * px) / nav_est, 4),
                            }
                        )

            # If risk cleared on a rebalance day after a prior slow-bleed trim, top up kept holdings proportionally
            if (not slow_bleed_active) and (not vol_throttled) and rem_qty_map and nav_est > 0.0:
                proj_eq_v = cur_eq_v + sum(float(b.get("est_notional_cny", 0.0)) for b in planned_buys)
                if (eff_target_exposure - proj_eq_v / nav_est) >= cfg.risk_reentry_band and cur_eq_v > 0.0:
                    reentry_room = max(0.0, tgt_eq_v - proj_eq_v)
                    for sym in sorted(rem_qty_map.keys()):
                        sq = rem_qty_map[sym]
                        px_r = _ref_close_for(sym)
                        if sq <= 0 or px_r <= 0.0:
                            continue
                        cur_pos_v = sq * px_r
                        share_w = cur_pos_v / cur_eq_v
                        max_add_v = max(0.0, nav_est * cfg.max_single_weight - cur_pos_v)
                        alloc_v = min(reentry_room * share_w, max_add_v)
                        add_q = (int(math.floor(alloc_v / (px_r * 1.005))) // cfg.lot_size) * cfg.lot_size
                        if add_q > 0 and add_q * px_r >= 500.0:
                            h_obj = held_map[sym]
                            planned_buys.append(
                                {
                                    "symbol": sym,
                                    "name": h_obj.get("name", sym),
                                    "industry": _get_ind(sym),
                                    "score": round(float(day_sc.get(sym, 0.0)), 4),
                                    "ref_close": round(px_r, 2),
                                    "quantity": add_q,
                                    "est_notional_cny": round(add_q * px_r, 2),
                                    "target_weight": round(((sq + add_q) * px_r) / nav_est, 4),
                                    "reason": "CLOUD_RISK_CLEAR_REENTRY",
                                }
                            )

        # Enrich Chinese names via Tencent batch
        all_plan_syms = [x["symbol"] for x in planned_sells] + [x["symbol"] for x in planned_buys]
        if all_plan_syms:
            q_names = fetch_ashare_tencent_quotes(all_plan_syms)
            for item in planned_sells + planned_buys:
                if item["symbol"] in q_names and q_names[item["symbol"]].get("name"):
                    item["name"] = q_names[item["symbol"]]["name"]

        return {
            "pool_id": cfg.pool_id,
            "display_name": cfg.display_name,
            "strategy_id": cfg.strategy_id,
            "opening_cash_cny": cfg.opening_cash_cny,
            "signal_date": signal_date,
            "regime": regime,
            "waterfall_diagnostics": {
                "universe_breadth_ma20_pct": round(wf_breadth * 100.0, 2),
                "breadth_chg5_pp": round(float(risk_diag["br20_chg5"]) * 100.0, 2),
                "universe_ret5_pct": round(wf_ret5 * 100.0, 2),
                "universe_ret1_pct": round(wf_ret1 * 100.0, 2),
                "ew_vs_ma20_pct": risk_diag["ew_vs_ma20_pct"],
                "ew_ma5_vs_ma20_pct": risk_diag["ew_ma5_vs_ma20_pct"],
                "vel_stk_active": bool(risk_diag["vel_stk_active"]),
                "ew_bear_active": bool(risk_diag["ew_bear_active"]),
                "trigger_breadth_pct": round(cfg.waterfall_breadth_threshold * 100.0, 1),
                "trigger_ret5_pct": round(cfg.waterfall_ret5_threshold * 100.0, 1),
                "mkt_down_vol10_ann_pct": round(mkt_down_vol10 * 100.0, 2),
                "vol_cap_down10_ann_pct": round(cfg.vol_cap_down10 * 100.0, 1),
                "vol_throttled": vol_throttled,
                "slow_bleed_active": slow_bleed_active,
                "risk_multiplier": overlay["risk_multiplier"],
                "active_risk_triggers": overlay["active_triggers"],
                "effective_target_exposure": eff_target_exposure,
                "paired_margin_blocks": paired_margin_blocks,
                "l2_profit_lock_triggers": overlay["l2_triggers_count"],
            },
            "target_defensive_etf": overlay["target_defensive_etf"],
            "decoupled_risk_sells": overlay["decoupled_risk_sells"],
            "decoupled_risk_buys": overlay["decoupled_risk_buys"],
            "planned_sells": planned_sells,
            "planned_buys": planned_buys,
            "config": asdict(cfg),
        }

    return {
        "schema_version": "ashare_dual_pool_plan.v1",
        "generated_at_shanghai": datetime.now(BJT_TZ).isoformat(),
        "mode": "READ_ONLY_PAPER_SIMULATION",
        "live_trading_enabled": False,
        "signal_date": signal_date,
        "pools": {
            "cn_100w": _plan_one(CN_100W_CFG, sc_100w, state_100w),
            "cn_5w": _plan_one(CN_5W_CFG, sc_a36_st20, state_5w),
        },
    }


def refresh_ashare_cloud_waterfall_plan(
    *,
    plan: dict[str, Any],
    breadth_cache_path: Path,
    state_100w: dict[str, Any] | None = None,
    state_5w: dict[str, Any] | None = None,
    quotes: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Lightweight cloud A-share breadth & waterfall panic monitor (zero 104MB parquet dependency).

    Incrementally appends daily closes for a stratified ~225-stock A-share basket via Tencent
    batch quotes (~1.5s, 5 HTTP calls), computes MA20 breadth / 5d / 1d mean returns, updates
    `waterfall_diagnostics`, and switches pool plans into `WATERFALL_PANIC_CASH` (100% sell-all
    next open) if extreme crash thresholds trigger while running standalone on GitHub Actions.
    """
    assert_simulation_safety()
    if not breadth_cache_path.is_file():
        return plan, {"updated": False, "reason": "missing_breadth_cache"}

    cache_df = pd.read_parquet(breadth_cache_path)
    if cache_df.empty or not {"date", "symbol", "close"}.issubset(cache_df.columns):
        return plan, {"updated": False, "reason": "invalid_breadth_cache"}

    cache_df = cache_df[["date", "symbol", "close"]].copy()
    cache_df["date"] = cache_df["date"].astype(str).str.slice(0, 10)
    cache_df["symbol"] = cache_df["symbol"].astype(str)
    cache_df["close"] = pd.to_numeric(cache_df["close"], errors="coerce")
    cache_df = cache_df.dropna(subset=["close"])

    basket = sorted(cache_df["symbol"].unique().tolist())
    live_q = quotes if quotes is not None else fetch_ashare_tencent_quotes(basket)

    new_rows: list[dict[str, Any]] = []
    for sym, q in live_q.items():
        if sym not in basket:
            continue
        last_px = float(q.get("last", 0.0))
        qts = str(q.get("quote_ts", "")).strip()
        if last_px <= 0.0 or len(qts) < 8 or not qts[:8].isdigit():
            continue
        dt_str = f"{qts[0:4]}-{qts[4:6]}-{qts[6:8]}"
        new_rows.append({"date": dt_str, "symbol": sym, "close": last_px})

    if new_rows:
        merged = pd.concat([cache_df, pd.DataFrame(new_rows)], ignore_index=True)
        merged = (
            merged.drop_duplicates(["date", "symbol"], keep="last")
            .sort_values(["date", "symbol"])
            .reset_index(drop=True)
        )
        # Keep trailing 60 trading dates so file stays ~45KB in git
        uniq_dates = sorted(merged["date"].unique().tolist())
        if len(uniq_dates) > 60:
            merged = merged[merged["date"].isin(uniq_dates[-60:])].reset_index(drop=True)
        tmp_p = breadth_cache_path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp_p, index=False)
        tmp_p.replace(breadth_cache_path)
    else:
        merged = cache_df

    piv = merged.pivot(index="date", columns="symbol", values="close").sort_index()
    if len(piv) < 20:
        return plan, {"updated": False, "reason": "insufficient_history"}

    latest_date = str(piv.index[-1])
    risk_diag = compute_cloud_slow_bleed_diagnostics(
        piv,
        vel_chg5_thr=CN_100W_CFG.risk_vel_chg5_threshold,
        vel_breadth_cap=CN_100W_CFG.risk_vel_breadth_cap,
        ew_bear_ma=CN_100W_CFG.risk_ew_bear_ma,
    )
    wf_breadth = float(risk_diag["wf_breadth"])
    wf_ret1 = float(risk_diag["wf_ret1"])
    wf_ret5 = float(risk_diag["wf_ret5"])

    updated_plan = json.loads(json.dumps(plan))
    pools = updated_plan.setdefault("pools", {})
    panic_pools: list[str] = []
    slow_bleed_pools: list[str] = []

    for pool_key, cfg, st in (
        ("cn_100w", CN_100W_CFG, state_100w),
        ("cn_5w", CN_5W_CFG, state_5w),
    ):
        p_obj = pools.get(pool_key)
        if not isinstance(p_obj, dict):
            continue
        prev_regime = str(p_obj.get("regime", "NORMAL_ROTATION"))
        overlay = build_decoupled_risk_overlay(
            cfg=cfg,
            state=st,
            risk_diag=risk_diag,
        )
        in_panic = bool(overlay["in_panic"])
        slow_bleed_active = bool(overlay["slow_bleed_active"])

        p_obj["strategy_id"] = cfg.strategy_id
        p_obj["waterfall_diagnostics"] = {
            "asof_date": latest_date,
            "source": "cloud_tencent_breadth_monitor",
            "sample_size": int(piv.loc[latest_date].notna().sum()),
            "universe_breadth_ma20_pct": round(wf_breadth * 100.0, 2),
            "breadth_chg5_pp": round(float(risk_diag["br20_chg5"]) * 100.0, 2),
            "universe_ret5_pct": round(wf_ret5 * 100.0, 2),
            "universe_ret1_pct": round(wf_ret1 * 100.0, 2),
            "ew_vs_ma20_pct": risk_diag["ew_vs_ma20_pct"],
            "ew_ma5_vs_ma20_pct": risk_diag["ew_ma5_vs_ma20_pct"],
            "vel_stk_active": bool(risk_diag["vel_stk_active"]),
            "ew_bear_active": bool(risk_diag["ew_bear_active"]),
            "mkt_down_vol10_ann_pct": round(float(risk_diag["mkt_down_vol10"]) * 100.0, 2),
            "trigger_breadth_pct": round(cfg.waterfall_breadth_threshold * 100.0, 1),
            "trigger_ret5_pct": round(cfg.waterfall_ret5_threshold * 100.0, 1),
            "slow_bleed_active": slow_bleed_active,
            "risk_multiplier": overlay["risk_multiplier"],
            "active_risk_triggers": overlay["active_triggers"],
            "effective_target_exposure": overlay["effective_target_exposure"],
            "l2_profit_lock_triggers": overlay["l2_triggers_count"],
        }
        p_obj["target_defensive_etf"] = overlay["target_defensive_etf"]
        p_obj["decoupled_risk_sells"] = overlay["decoupled_risk_sells"]
        p_obj["decoupled_risk_buys"] = overlay["decoupled_risk_buys"]

        if in_panic:
            panic_pools.append(pool_key)
            p_obj["regime"] = "WATERFALL_PANIC_CASH"
            p_obj["planned_buys"] = []
            held_list = list((st or {}).get("open_positions", []))
            p_obj["planned_sells"] = [
                {
                    "symbol": str(h["symbol"]),
                    "name": h.get("name", str(h["symbol"])),
                    "quantity": int(h["quantity"]),
                    "ref_close": round(float(h.get("last_px", h.get("avg_cost", 0.0))), 2),
                    "reason": "WATERFALL_PANIC_EXIT",
                }
                for h in held_list
                if str(h.get("symbol", "")) not in CN_DEFENSIVE_BOND_ETFS and int(h.get("quantity", 0)) > 0
            ]
        else:
            if slow_bleed_active:
                slow_bleed_pools.append(pool_key)
            if prev_regime == "WATERFALL_PANIC_CASH":
                p_obj["regime"] = "SLOW_BLEED_DEFENSE" if slow_bleed_active else "NORMAL_ROTATION"
                p_obj["planned_sells"] = []
                p_obj["needs_local_rescan_after_panic"] = True
            else:
                p_obj["regime"] = str(overlay["regime"])

    updated_plan["waterfall_monitor_date"] = latest_date
    updated_plan["waterfall_monitor_source"] = "cloud_tencent_breadth_monitor"
    return updated_plan, {
        "updated": True,
        "asof_date": latest_date,
        "sample_size": int(piv.loc[latest_date].notna().sum()),
        "wf_breadth_pct": round(wf_breadth * 100.0, 2),
        "br20_chg5_pp": round(float(risk_diag["br20_chg5"]) * 100.0, 2),
        "wf_ret5_pct": round(wf_ret5 * 100.0, 2),
        "wf_ret1_pct": round(wf_ret1 * 100.0, 2),
        "vel_stk_active": bool(risk_diag["vel_stk_active"]),
        "ew_bear_active": bool(risk_diag["ew_bear_active"]),
        "panic_pools": panic_pools,
        "slow_bleed_pools": slow_bleed_pools,
    }


class AShareCleanPoolPaperEngine:
    """Clean isolated A-share paper pool with T+1, ¥5 min commission, and Exec_v5d open execution."""

    def __init__(self, ledger_path: Path, cfg: ASharePoolConfig) -> None:
        assert_simulation_safety()
        self.ledger_path = ledger_path
        self.cfg = cfg
        self.state = self._load_or_init()

    def _load_or_init(self) -> dict[str, Any]:
        if self.ledger_path.is_file():
            return json.loads(self.ledger_path.read_text(encoding="utf-8"))
        return {
            "schema_version": "clean_pool_cn_ledger.v1",
            "pool_id": self.cfg.pool_id,
            "display_name": self.cfg.display_name,
            "currency": "CNY",
            "inception_date": "2026-12-17",
            "updated_at_shanghai": datetime.now(BJT_TZ).isoformat(),
            "mode": "READ_ONLY_PAPER_SIMULATION",
            "live_trading_enabled": False,
            "strategy": self.cfg.strategy_id,
            "regime": "PENDING_OPEN_2026-12-17",
            "active_regime": "PENDING_OPEN_2026-12-17",
            "next_plan_regime": "PENDING_OPEN_2026-12-17",
            "rebalance_sessions": self.cfg.rebalance_sessions,
            "sessions_since_rebalance": 0,
            "last_rebalance_date": "",
            "last_settled_date": "",
            "opening_cash_cny": self.cfg.opening_cash_cny,
            "prev_nav_cny": self.cfg.opening_cash_cny,
            "cash_cny": self.cfg.opening_cash_cny,
            "market_value_cny": 0.0,
            "nav_cny": self.cfg.opening_cash_cny,
            "total_pnl_cny": 0.0,
            "total_return_pct": 0.0,
            "today_pnl_cny": 0.0,
            "today_return_pct": 0.0,
            "total_fees_cny": 0.0,
            "delayed_anti_gap_buys": {},
            "open_positions": [],
            "today_exec_events": [],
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

    def _buy_fee(self, notional: float) -> float:
        return (
            max(self.cfg.minimum_commission_cny, notional * self.cfg.commission_rate)
            + notional * self.cfg.transfer_fee_rate
        )

    def _sell_fee(self, notional: float) -> float:
        return max(
            self.cfg.minimum_commission_cny, notional * self.cfg.commission_rate
        ) + notional * (self.cfg.sell_stamp_tax_rate + self.cfg.transfer_fee_rate)

    def _etf_fee(self, notional: float) -> float:
        """Stamp-duty-exempt A-share bond/gold ETF fee (0% stamp duty, 0.01% comm min ¥5)."""
        return max(self.cfg.minimum_commission_cny, notional * self.cfg.etf_commission_rate)

    @staticmethod
    def _sellable_qty(pos: dict[str, Any]) -> int:
        qty = int(pos.get("quantity", 0))
        if str(pos.get("symbol", "")) in CN_DEFENSIVE_BOND_ETFS:
            return max(0, qty)  # SSE bond/gold ETFs are real T+0
        if "bought_today_qty" in pos:
            locked = int(pos.get("bought_today_qty", 0))
        else:
            locked = qty if pos.get("bought_today") else 0
        return max(0, qty - locked)

    def step_live(
        self,
        *,
        pool_plan: dict[str, Any],
        quotes: dict[str, dict[str, Any]],
        session_date_cn: str,
        bjt_hhmm: str,
    ) -> dict[str, Any]:
        """Execute Exec_v5d open fills + decoupled daily risk trims/re-entries + T+0 bond ETF parking."""
        assert_simulation_safety()
        now_iso = datetime.now(BJT_TZ).isoformat()
        plan_regime = str(pool_plan.get("regime", "NORMAL_ROTATION"))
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

        pmap = {str(p["symbol"]): p for p in self.state.get("open_positions", [])}
        eq_pmap = {s: p for s, p in pmap.items() if s not in CN_DEFENSIVE_BOND_ETFS}
        last_reb = str(self.state.get("last_rebalance_date", ""))
        need_reb = (
            not eq_pmap
            and not self.state.get("delayed_anti_gap_buys")
            and bool(pool_plan.get("planned_buys"))
            and session_date_cn >= str(self.state.get("inception_date", "2026-12-17"))
            and plan_regime != "WATERFALL_PANIC_CASH"
        ) or (
            last_reb != session_date_cn
            and (
                (plan_regime == "WATERFALL_PANIC_CASH" and bool(eq_pmap))
                or int(self.state.get("sessions_since_rebalance", 0)) >= self.cfg.rebalance_sessions
            )
        )

        in_regular_session = "0930" <= bjt_hhmm <= "1500"
        target_etf = pool_plan.get("target_defensive_etf") or {}
        etf_sym = str(target_etf.get("symbol", "") or "")
        etf_tgt_w = float(target_etf.get("target_weight", 0.0) or 0.0)

        def _cur_nav_live() -> float:
            return float(self.state["cash_cny"]) + sum(
                int(p["quantity"]) * float(quotes.get(s, {}).get("last", p["last_px"]))
                for s, p in pmap.items()
            )

        # 0) Real T+0 Defensive Bond ETF Release FIRST (frees cash immediately before stock buys!)
        if in_regular_session and any(s in CN_DEFENSIVE_BOND_ETFS for s in pmap):
            nav_live = _cur_nav_live()
            for b_sym in [s for s in list(pmap.keys()) if s in CN_DEFENSIVE_BOND_ETFS]:
                cur_q = int(pmap[b_sym]["quantity"])
                q_b = quotes.get(b_sym)
                if cur_q <= 0 or not q_b or float(q_b.get("last", 0)) <= 0:
                    continue
                px_b = float(q_b["last"])
                desired_w = etf_tgt_w if b_sym == etf_sym else 0.0
                tgt_q = (
                    int(math.floor((nav_live * desired_w) / px_b / self.cfg.lot_size))
                    * self.cfg.lot_size
                    if desired_w > 0.0
                    else 0
                )
                if tgt_q < cur_q and (tgt_q == 0 or (cur_q - tgt_q) / cur_q >= 0.15):
                    sell_q = cur_q - tgt_q
                    notional = sell_q * px_b
                    fee = self._etf_fee(notional)
                    ep = float(pmap[b_sym]["avg_cost"])
                    realized = round((px_b - ep) * sell_q - fee, 2)
                    self.state["cash_cny"] = round(float(self.state["cash_cny"]) + notional - fee, 2)
                    self.state["total_fees_cny"] = round(float(self.state["total_fees_cny"]) + fee, 2)
                    self.state["closed_trades"].append(
                        {
                            "symbol": b_sym,
                            "name": pmap[b_sym].get("name", b_sym),
                            "quantity": sell_q,
                            "entry_px": ep,
                            "exit_px": px_b,
                            "fee_cny": round(fee, 2),
                            "realized_pnl_cny": realized,
                            "reason": "M6_TREASURY_ETF_RELEASE",
                            "ts": now_iso,
                        }
                    )
                    self.state["closed_trades_count"] = len(self.state["closed_trades"])
                    self.state.setdefault("trade_log", []).append(
                        {
                            "ts": now_iso,
                            "session_date": session_date_cn,
                            "pool_id": self.state.get("pool_id", self.cfg.pool_id),
                            "market": "CN",
                            "currency": "CNY",
                            "action": "SELL_BOND_ETF_RELEASE",
                            "symbol": b_sym,
                            "name": pmap[b_sym].get("name", b_sym),
                            "side": "DEFENSIVE_BOND_ETF",
                            "delta_shares": -sell_q,
                            "target_shares": tgt_q,
                            "raw_px": round(px_b, 4),
                            "exec_px": round(px_b, 4),
                            "notional": round(notional, 2),
                            "fee": round(fee, 2),
                            "open_gap_pct": round(float(q_b.get("open_gap_pct", 0.0)), 2),
                            "realized_pnl": realized,
                            "reason": "M6_TREASURY_ETF_RELEASE",
                            "quote_source": "tencent_cn",
                        }
                    )
                    if tgt_q == 0:
                        pmap.pop(b_sym, None)
                    else:
                        pmap[b_sym]["quantity"] = tgt_q

        if need_reb and in_regular_session:
            self.state["today_exec_events"] = []
            nav_before = _cur_nav_live()
            reb_fills: list[dict[str, Any]] = []
            # 1) Exec_v5d sells: immediate at 09:30 open (only T+1 sellable positions!)
            for s_item in pool_plan.get("planned_sells", []):
                sym = str(s_item["symbol"])
                if sym not in pmap:
                    continue
                sellable = self._sellable_qty(pmap[sym])
                if sellable <= 0:
                    continue
                q = quotes.get(sym)
                if not q or float(q.get("last", 0)) <= 0:
                    continue
                qty = min(int(s_item["quantity"]), sellable)
                if qty <= 0:
                    continue
                px = float(q["last"])
                notional = qty * px
                fee = self._sell_fee(notional)
                ep = float(pmap[sym]["avg_cost"])
                realized = round((px - ep) * qty - fee, 2)
                self.state["cash_cny"] = round(float(self.state["cash_cny"]) + notional - fee, 2)
                self.state["total_fees_cny"] = round(float(self.state["total_fees_cny"]) + fee, 2)
                self.state["closed_trades"].append(
                    {
                        "symbol": sym,
                        "name": pmap[sym].get("name", sym),
                        "quantity": qty,
                        "entry_px": ep,
                        "exit_px": px,
                        "fee_cny": round(fee, 2),
                        "realized_pnl_cny": realized,
                        "reason": s_item.get("reason", "ROTATION_SELL"),
                        "ts": now_iso,
                    }
                )
                self.state["closed_trades_count"] = len(self.state["closed_trades"])
                self.state["today_exec_events"].append(
                    {
                        "action": "SELL_IMMEDIATE_OPEN",
                        "symbol": sym,
                        "name": pmap[sym].get("name", sym),
                        "quantity": qty,
                        "exec_px": px,
                        "open_gap_pct": float(q.get("open_gap_pct", 0.0)),
                        "ts": now_iso,
                    }
                )
                rec = {
                    "ts": now_iso,
                    "session_date": session_date_cn,
                    "pool_id": self.state.get("pool_id", self.cfg.pool_id),
                    "market": "CN",
                    "currency": "CNY",
                    "action": "SELL_EXIT",
                    "symbol": sym,
                    "name": pmap[sym].get("name", sym),
                    "side": "LONG",
                    "delta_shares": -qty,
                    "target_shares": max(0, int(pmap[sym]["quantity"]) - qty),
                    "raw_px": round(px, 4),
                    "exec_px": round(px, 4),
                    "notional": round(notional, 2),
                    "fee": round(fee, 2),
                    "open_gap_pct": round(float(q.get("open_gap_pct", 0.0)), 2),
                    "realized_pnl": realized,
                    "reason": str(s_item.get("reason", "ROTATION_SELL")),
                    "quote_source": "tencent_cn",
                }
                self.state.setdefault("trade_log", []).append(rec)
                reb_fills.append(rec)
                if qty >= int(pmap[sym]["quantity"]):
                    pmap.pop(sym, None)
                else:
                    pmap[sym]["quantity"] -= qty
                    if "PROFIT_LOCK" in str(s_item.get("reason", "")):
                        pmap[sym]["l2_profit_locked"] = True

            # 2) Exec_v5d buys: immediate if gap < +1.2%, else queue for VWAP pullback / 10:15 cutoff
            delayed = dict(self.state.get("delayed_anti_gap_buys", {}))
            for b_item in pool_plan.get("planned_buys", []):
                sym = str(b_item["symbol"])
                is_reentry_topup = str(b_item.get("reason", "")) == "CLOUD_RISK_CLEAR_REENTRY"
                if sym in pmap and not is_reentry_topup:
                    continue
                q = quotes.get(sym)
                if not q or float(q.get("last", 0)) <= 0:
                    continue
                px = float(q["last"])
                gap = float(q.get("open_gap_pct", 0.0))
                if gap >= 8.5:
                    continue  # Anti-chase limit-up guard
                if (
                    not is_reentry_topup
                    and gap >= self.cfg.anti_gap_threshold_pct
                    and bjt_hhmm < self.cfg.anti_gap_cutoff_bjt_hhmm
                ):
                    delayed[sym] = {
                        "symbol": sym,
                        "name": q.get("name", b_item.get("name", sym)),
                        "quantity": int(b_item["quantity"]),
                        "target_shares": int(b_item["quantity"]),
                        "gap_pct": gap,
                        "queued_at": now_iso,
                        "cutoff": f"{self.cfg.anti_gap_cutoff_bjt_hhmm[:2]}:{self.cfg.anti_gap_cutoff_bjt_hhmm[2:]} BJT",
                    }
                    continue
                qty = int(b_item["quantity"])
                max_aff = (
                    int(
                        math.floor(
                            max(
                                0.0, float(self.state["cash_cny"]) - self.cfg.minimum_commission_cny
                            )
                            / (px * 1.0005)
                            / self.cfg.lot_size
                        )
                    )
                    * self.cfg.lot_size
                )
                qty = min(qty, max_aff)
                if qty <= 0:
                    continue
                notional = qty * px
                fee = self._buy_fee(notional)
                if float(self.state["cash_cny"]) < notional + fee:
                    continue
                self.state["cash_cny"] = round(float(self.state["cash_cny"]) - notional - fee, 2)
                self.state["total_fees_cny"] = round(float(self.state["total_fees_cny"]) + fee, 2)
                if sym in pmap and is_reentry_topup:
                    old_q = int(pmap[sym]["quantity"])
                    old_ep = float(pmap[sym]["avg_cost"])
                    new_q = old_q + qty
                    pmap[sym]["avg_cost"] = round((old_ep * old_q + px * qty) / new_q, 4)
                    pmap[sym]["quantity"] = new_q
                    pmap[sym]["bought_today"] = True
                    pmap[sym]["bought_today_qty"] = int(pmap[sym].get("bought_today_qty", 0)) + qty
                else:
                    pmap[sym] = {
                        "symbol": sym,
                        "name": q.get("name", b_item.get("name", sym)),
                        "role": "LEADER_STOCK",
                        "quantity": qty,
                        "avg_cost": round(px, 4),
                        "peak_px": round(px, 4),
                        "l2_profit_locked": False,
                        "prev_close": round(px, 4),
                        "last_px": round(px, 4),
                        "chg_pct": float(q.get("chg_pct", 0.0)),
                        "market_value_cny": round(notional, 2),
                        "unrealized_pnl_cny": 0.0,
                        "held_sessions": 0,
                        "bought_today": True,
                        "bought_today_qty": qty,
                        "entry_ts": now_iso,
                    }
                self.state["today_exec_events"].append(
                    {
                        "action": "BUY_RISK_REENTRY" if is_reentry_topup else "BUY_IMMEDIATE_OPEN",
                        "symbol": sym,
                        "name": q.get("name", b_item.get("name", sym)),
                        "quantity": qty,
                        "exec_px": px,
                        "open_gap_pct": gap,
                        "ts": now_iso,
                    }
                )
                rec = {
                    "ts": now_iso,
                    "session_date": session_date_cn,
                    "pool_id": self.state.get("pool_id", self.cfg.pool_id),
                    "market": "CN",
                    "currency": "CNY",
                    "action": "BUY_RISK_REENTRY" if is_reentry_topup else "BUY_OPEN",
                    "symbol": sym,
                    "name": q.get("name", b_item.get("name", sym)),
                    "side": "LONG",
                    "delta_shares": qty,
                    "target_shares": int(pmap[sym]["quantity"]),
                    "raw_px": round(px, 4),
                    "exec_px": round(px, 4),
                    "notional": round(notional, 2),
                    "fee": round(fee, 2),
                    "open_gap_pct": round(gap, 2),
                    "realized_pnl": None,
                    "reason": "CLOUD_RISK_CLEAR_REENTRY" if is_reentry_topup else "EXEC_V5D_OPEN_FILL",
                    "quote_source": "tencent_cn",
                }
                self.state.setdefault("trade_log", []).append(rec)
                reb_fills.append(rec)

            self.state["open_positions"] = sorted(pmap.values(), key=lambda x: x["symbol"])
            self.state["delayed_anti_gap_buys"] = delayed
            self.state["last_rebalance_date"] = session_date_cn
            self.state["last_risk_action_date"] = session_date_cn
            self.state["sessions_since_rebalance"] = 0
            self.state["active_regime"] = plan_regime
            self.state["regime"] = plan_regime
            if reb_fills or delayed:
                self.state.setdefault("rebalance_history", []).append(
                    {
                        "session_date": session_date_cn,
                        "ts": now_iso,
                        "regime": plan_regime,
                        "fills_count": len(reb_fills),
                        "delayed_count": len(delayed),
                        "turnover_notional": round(sum(f["notional"] for f in reb_fills), 2),
                        "fees_this_rebalance": round(sum(f["fee"] for f in reb_fills), 2),
                        "nav_before": round(nav_before, 2),
                    }
                )

        # 2B) Independent Decoupled Daily Risk Execution (NON-rebalance days! Never resets sessions_since_rebalance!)
        elif (
            in_regular_session
            and str(self.state.get("last_risk_action_date", "")) != session_date_cn
            and (
                bool(pool_plan.get("decoupled_risk_sells"))
                or bool(pool_plan.get("decoupled_risk_buys"))
            )
        ):
            risk_fills: list[dict[str, Any]] = []
            for s_item in pool_plan.get("decoupled_risk_sells", []):
                sym = str(s_item["symbol"])
                if sym not in pmap:
                    continue
                sellable = self._sellable_qty(pmap[sym])
                if sellable <= 0:
                    continue
                q = quotes.get(sym)
                if not q or float(q.get("last", 0)) <= 0:
                    continue
                qty = min(int(s_item["quantity"]), sellable)
                if qty <= 0:
                    continue
                px = float(q["last"])
                notional = qty * px
                fee = self._sell_fee(notional)
                ep = float(pmap[sym]["avg_cost"])
                realized = round((px - ep) * qty - fee, 2)
                reason_s = str(s_item.get("reason", "CLOUD_SLOW_BLEED_TRIM"))
                action_s = (
                    "SELL_PROFIT_LOCK"
                    if "PROFIT_LOCK" in reason_s
                    else "SELL_RISK_TRIM"
                )
                self.state["cash_cny"] = round(float(self.state["cash_cny"]) + notional - fee, 2)
                self.state["total_fees_cny"] = round(float(self.state["total_fees_cny"]) + fee, 2)
                self.state["closed_trades"].append(
                    {
                        "symbol": sym,
                        "name": pmap[sym].get("name", sym),
                        "quantity": qty,
                        "entry_px": ep,
                        "exit_px": px,
                        "fee_cny": round(fee, 2),
                        "realized_pnl_cny": realized,
                        "reason": reason_s,
                        "ts": now_iso,
                    }
                )
                self.state["closed_trades_count"] = len(self.state["closed_trades"])
                rec = {
                    "ts": now_iso,
                    "session_date": session_date_cn,
                    "pool_id": self.state.get("pool_id", self.cfg.pool_id),
                    "market": "CN",
                    "currency": "CNY",
                    "action": action_s,
                    "symbol": sym,
                    "name": pmap[sym].get("name", sym),
                    "side": "LONG",
                    "delta_shares": -qty,
                    "target_shares": max(0, int(pmap[sym]["quantity"]) - qty),
                    "raw_px": round(px, 4),
                    "exec_px": round(px, 4),
                    "notional": round(notional, 2),
                    "fee": round(fee, 2),
                    "open_gap_pct": round(float(q.get("open_gap_pct", 0.0)), 2),
                    "realized_pnl": realized,
                    "reason": reason_s,
                    "quote_source": "tencent_cn",
                }
                self.state.setdefault("trade_log", []).append(rec)
                risk_fills.append(rec)
                if qty >= int(pmap[sym]["quantity"]):
                    pmap.pop(sym, None)
                else:
                    pmap[sym]["quantity"] -= qty
                    if "PROFIT_LOCK" in reason_s:
                        pmap[sym]["l2_profit_locked"] = True

            for b_item in pool_plan.get("decoupled_risk_buys", []):
                sym = str(b_item["symbol"])
                q = quotes.get(sym)
                if not q or float(q.get("last", 0)) <= 0:
                    continue
                px = float(q["last"])
                gap = float(q.get("open_gap_pct", 0.0))
                if gap >= 8.5:
                    continue
                qty = int(b_item["quantity"])
                max_aff = (
                    int(
                        math.floor(
                            max(
                                0.0, float(self.state["cash_cny"]) - self.cfg.minimum_commission_cny
                            )
                            / (px * 1.0005)
                            / self.cfg.lot_size
                        )
                    )
                    * self.cfg.lot_size
                )
                qty = min(qty, max_aff)
                if qty <= 0:
                    continue
                notional = qty * px
                fee = self._buy_fee(notional)
                if float(self.state["cash_cny"]) < notional + fee:
                    continue
                self.state["cash_cny"] = round(float(self.state["cash_cny"]) - notional - fee, 2)
                self.state["total_fees_cny"] = round(float(self.state["total_fees_cny"]) + fee, 2)
                if sym in pmap:
                    old_q = int(pmap[sym]["quantity"])
                    old_ep = float(pmap[sym]["avg_cost"])
                    new_q = old_q + qty
                    pmap[sym]["avg_cost"] = round((old_ep * old_q + px * qty) / new_q, 4)
                    pmap[sym]["quantity"] = new_q
                    pmap[sym]["bought_today"] = True
                    pmap[sym]["bought_today_qty"] = int(pmap[sym].get("bought_today_qty", 0)) + qty
                else:
                    pmap[sym] = {
                        "symbol": sym,
                        "name": q.get("name", b_item.get("name", sym)),
                        "role": "LEADER_STOCK",
                        "quantity": qty,
                        "avg_cost": round(px, 4),
                        "peak_px": round(px, 4),
                        "l2_profit_locked": False,
                        "prev_close": round(px, 4),
                        "last_px": round(px, 4),
                        "chg_pct": float(q.get("chg_pct", 0.0)),
                        "market_value_cny": round(notional, 2),
                        "unrealized_pnl_cny": 0.0,
                        "held_sessions": 0,
                        "bought_today": True,
                        "bought_today_qty": qty,
                        "entry_ts": now_iso,
                    }
                rec = {
                    "ts": now_iso,
                    "session_date": session_date_cn,
                    "pool_id": self.state.get("pool_id", self.cfg.pool_id),
                    "market": "CN",
                    "currency": "CNY",
                    "action": "BUY_RISK_REENTRY",
                    "symbol": sym,
                    "name": q.get("name", b_item.get("name", sym)),
                    "side": "LONG",
                    "delta_shares": qty,
                    "target_shares": int(pmap[sym]["quantity"]),
                    "raw_px": round(px, 4),
                    "exec_px": round(px, 4),
                    "notional": round(notional, 2),
                    "fee": round(fee, 2),
                    "open_gap_pct": round(gap, 2),
                    "realized_pnl": None,
                    "reason": str(b_item.get("reason", "CLOUD_RISK_CLEAR_REENTRY")),
                    "quote_source": "tencent_cn",
                }
                self.state.setdefault("trade_log", []).append(rec)
                risk_fills.append(rec)

            if risk_fills:
                self.state["last_risk_action_date"] = session_date_cn
                self.state["active_regime"] = plan_regime
                self.state["regime"] = plan_regime
                self.state["open_positions"] = sorted(pmap.values(), key=lambda x: x["symbol"])

        # Resolve delayed Exec_v5d buys (regular session only)
        pmap = {str(p["symbol"]): p for p in self.state.get("open_positions", [])}
        delayed = dict(self.state.get("delayed_anti_gap_buys", {}))
        if in_regular_session:
            for sym, info in list(delayed.items()):
                q = quotes.get(sym)
                if not q or float(q.get("last", 0)) <= 0:
                    continue
                px = float(q["last"])
                vwap = float(q.get("vwap", px))
                if px <= vwap * 1.001 or bjt_hhmm >= self.cfg.anti_gap_cutoff_bjt_hhmm:
                    qty = int(info["quantity"])
                    max_aff = (
                        int(
                            math.floor(
                                max(
                                    0.0,
                                    float(self.state["cash_cny"]) - self.cfg.minimum_commission_cny,
                                )
                                / (px * 1.0005)
                                / self.cfg.lot_size
                            )
                        )
                        * self.cfg.lot_size
                    )
                    qty = min(qty, max_aff)
                    if qty > 0:
                        notional = qty * px
                        fee = self._buy_fee(notional)
                        if float(self.state["cash_cny"]) >= notional + fee:
                            self.state["cash_cny"] = round(
                                float(self.state["cash_cny"]) - notional - fee, 2
                            )
                            self.state["total_fees_cny"] = round(
                                float(self.state["total_fees_cny"]) + fee, 2
                            )
                            pmap[sym] = {
                                "symbol": sym,
                                "name": q.get("name", info.get("name", sym)),
                                "role": "LEADER_STOCK",
                                "quantity": qty,
                                "avg_cost": round(px, 4),
                                "peak_px": round(px, 4),
                                "l2_profit_locked": False,
                                "prev_close": round(px, 4),
                                "last_px": round(px, 4),
                                "chg_pct": float(q.get("chg_pct", 0.0)),
                                "market_value_cny": round(notional, 2),
                                "unrealized_pnl_cny": 0.0,
                                "held_sessions": 0,
                                "bought_today": True,
                                "bought_today_qty": qty,
                                "entry_ts": now_iso,
                            }
                            self.state["today_exec_events"].append(
                                {
                                    "action": "BUY_VWAP_DELAYED_FILL",
                                    "symbol": sym,
                                    "name": q.get("name", info.get("name", sym)),
                                    "quantity": qty,
                                    "exec_px": px,
                                    "open_gap_pct": float(info.get("gap_pct", 0.0)),
                                    "ts": now_iso,
                                }
                            )
                            self.state.setdefault("trade_log", []).append(
                                {
                                    "ts": now_iso,
                                    "session_date": session_date_cn,
                                    "pool_id": self.state.get("pool_id", self.cfg.pool_id),
                                    "market": "CN",
                                    "currency": "CNY",
                                    "action": "BUY_VWAP_DELAYED",
                                    "symbol": sym,
                                    "name": q.get("name", info.get("name", sym)),
                                    "side": "LONG",
                                    "delta_shares": qty,
                                    "target_shares": qty,
                                    "raw_px": round(px, 4),
                                    "exec_px": round(px, 4),
                                    "notional": round(notional, 2),
                                    "fee": round(fee, 2),
                                    "open_gap_pct": round(float(info.get("gap_pct", 0.0)), 2),
                                    "realized_pnl": None,
                                    "reason": (
                                        "EXEC_V5D_VWAP_PULLBACK"
                                        if px <= vwap * 1.001
                                        else "EXEC_V5D_1015_CUTOFF"
                                    ),
                                    "quote_source": "tencent_cn",
                                }
                            )
                    delayed.pop(sym, None)

        # 3) M6 Stamp-Exempt Defensive Bond ETF Parking Buy/Top-Up (idle cash during risk-off!)
        if in_regular_session and etf_sym and etf_tgt_w > 0.0 and not delayed:
            q_b = quotes.get(etf_sym)
            if q_b and float(q_b.get("last", 0)) > 0:
                px_b = float(q_b["last"])
                nav_live = _cur_nav_live()
                cur_q = int(pmap.get(etf_sym, {}).get("quantity", 0))
                tgt_q = (
                    int(math.floor((nav_live * etf_tgt_w) / px_b / self.cfg.lot_size))
                    * self.cfg.lot_size
                )
                need_q = tgt_q - cur_q
                if need_q >= self.cfg.lot_size and (cur_q == 0 or need_q / max(1, cur_q) >= 0.15):
                    max_aff = (
                        int(
                            math.floor(
                                max(0.0, float(self.state["cash_cny"]) - self.cfg.minimum_commission_cny)
                                / (px_b * (1.0 + self.cfg.etf_commission_rate))
                                / self.cfg.lot_size
                            )
                        )
                        * self.cfg.lot_size
                    )
                    buy_q = min(need_q, max_aff)
                    if buy_q >= self.cfg.lot_size:
                        notional = buy_q * px_b
                        fee = self._etf_fee(notional)
                        if float(self.state["cash_cny"]) >= notional + fee:
                            self.state["cash_cny"] = round(
                                float(self.state["cash_cny"]) - notional - fee, 2
                            )
                            self.state["total_fees_cny"] = round(
                                float(self.state["total_fees_cny"]) + fee, 2
                            )
                            etf_name = q_b.get(
                                "name",
                                target_etf.get(
                                    "name", CN_DEFENSIVE_ETF_NAMES.get(etf_sym, etf_sym)
                                ),
                            )
                            if etf_sym in pmap:
                                old_q = int(pmap[etf_sym]["quantity"])
                                old_ep = float(pmap[etf_sym]["avg_cost"])
                                new_q = old_q + buy_q
                                pmap[etf_sym]["avg_cost"] = round(
                                    (old_ep * old_q + px_b * buy_q) / new_q, 4
                                )
                                pmap[etf_sym]["quantity"] = new_q
                            else:
                                pmap[etf_sym] = {
                                    "symbol": etf_sym,
                                    "name": etf_name,
                                    "role": "DEFENSIVE_BOND_ETF",
                                    "quantity": buy_q,
                                    "avg_cost": round(px_b, 4),
                                    "peak_px": round(px_b, 4),
                                    "l2_profit_locked": False,
                                    "prev_close": round(px_b, 4),
                                    "last_px": round(px_b, 4),
                                    "chg_pct": float(q_b.get("chg_pct", 0.0)),
                                    "market_value_cny": round(notional, 2),
                                    "unrealized_pnl_cny": 0.0,
                                    "held_sessions": 0,
                                    "bought_today": False,  # SSE bond ETF is real T+0
                                    "bought_today_qty": 0,
                                    "entry_ts": now_iso,
                                }
                            self.state.setdefault("trade_log", []).append(
                                {
                                    "ts": now_iso,
                                    "session_date": session_date_cn,
                                    "pool_id": self.state.get("pool_id", self.cfg.pool_id),
                                    "market": "CN",
                                    "currency": "CNY",
                                    "action": "BUY_BOND_ETF_PARK",
                                    "symbol": etf_sym,
                                    "name": etf_name,
                                    "side": "DEFENSIVE_BOND_ETF",
                                    "delta_shares": buy_q,
                                    "target_shares": int(pmap[etf_sym]["quantity"]),
                                    "raw_px": round(px_b, 4),
                                    "exec_px": round(px_b, 4),
                                    "notional": round(notional, 2),
                                    "fee": round(fee, 2),
                                    "open_gap_pct": round(float(q_b.get("open_gap_pct", 0.0)), 2),
                                    "realized_pnl": None,
                                    "reason": "M6_TREASURY_ETF_PARKING",
                                    "quote_source": "tencent_cn",
                                }
                            )

        self.state["open_positions"] = sorted(pmap.values(), key=lambda x: x["symbol"])
        self.state["delayed_anti_gap_buys"] = delayed

        # Mark to live market & maintain split-aware high-water peak_px for L2 profit-lock
        mv = 0.0
        for p in self.state["open_positions"]:
            sym = p["symbol"]
            q = quotes.get(sym)
            last_px = (
                float(q["last"]) if (q and float(q.get("last", 0)) > 0) else float(p["last_px"])
            )
            chg = float(q.get("chg_pct", 0.0)) if q else float(p.get("chg_pct", 0.0))
            qty = int(p["quantity"])
            ep = float(p["avg_cost"])
            pos_mv = qty * last_px
            p["last_px"] = round(last_px, 4)
            p["peak_px"] = round(max(float(p.get("peak_px", 0.0)), ep, last_px), 4)
            p["chg_pct"] = round(chg, 2)
            p["market_value_cny"] = round(pos_mv, 2)
            p["unrealized_pnl_cny"] = round((last_px - ep) * qty, 2)
            mv += pos_mv

        nav = float(self.state["cash_cny"]) + mv
        opening = float(self.state["opening_cash_cny"])
        prev_nav = float(self.state.get("prev_nav_cny", opening))
        self.state["market_value_cny"] = round(mv, 2)
        self.state["nav_cny"] = round(nav, 2)
        self.state["total_pnl_cny"] = round(nav - opening, 2)
        self.state["total_return_pct"] = (
            round(((nav / opening) - 1.0) * 100.0, 3) if opening > 0 else 0.0
        )
        self.state["today_pnl_cny"] = round(nav - prev_nav, 2)
        self.state["today_return_pct"] = (
            round(((nav / prev_nav) - 1.0) * 100.0, 3) if prev_nav > 0 else 0.0
        )
        self.state["updated_at_shanghai"] = now_iso
        self.save()
        return self.state

    def settle_end_of_day(
        self, session_date_cn: str, *, bjt_hhmm: str | None = None
    ) -> dict[str, Any]:
        """Roll T+1 sellability flags and increment holding/rebalance counters after 15:00 close."""
        assert_simulation_safety()
        inception = str(self.state.get("inception_date") or "")
        if inception and session_date_cn < inception:
            return self.state
        if bjt_hhmm is not None and bjt_hhmm < "1500":
            return self.state
        if self.state.get("last_settled_date") == session_date_cn:
            return self.state
        for p in self.state.get("open_positions", []):
            p["bought_today"] = False
            p["bought_today_qty"] = 0
            p["prev_close"] = p["last_px"]
            p["peak_px"] = round(
                max(float(p.get("peak_px", 0.0)), float(p.get("avg_cost", 0.0)), float(p["last_px"])),
                4,
            )
            p["held_sessions"] = int(p.get("held_sessions", 0)) + 1
        self.state["prev_nav_cny"] = self.state["nav_cny"]
        self.state["last_settled_date"] = session_date_cn
        if any(
            str(p.get("symbol", "")) not in CN_DEFENSIVE_BOND_ETFS
            for p in self.state.get("open_positions", [])
        ):
            self.state["sessions_since_rebalance"] = (
                int(self.state.get("sessions_since_rebalance", 0)) + 1
            )
        hist = list(self.state.get("daily_nav_history", []))
        hist = [h for h in hist if h.get("date") != session_date_cn]
        hist.append(
            {
                "date": session_date_cn,
                "nav_cny": self.state["nav_cny"],
                "total_return_pct": self.state["total_return_pct"],
                "positions_count": len(self.state.get("open_positions", [])),
            }
        )
        self.state["daily_nav_history"] = hist
        self.save()
        return self.state
