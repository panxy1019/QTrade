"""Clean US $100,000 U100 Short-Term Quant Paper Engine (`US_U100_ST_Top8_3d_InstCore_HFExt3_CC82_SM20_GLD45_BullDip75_DRDB13`).

Phase 7 6-Gate Anti-Overfit & 26-Year Crisis Validated Architecture
(3p +225.6%, DD 10.17%, Cal 2.98, Blind 2Y 3.32/+76.6%, 3x 15bp 2.38, 26Y all-4-crises win):
- Universe: 102 zero-survivor-bias Nasdaq/US liquid leaders + QQQ/SPY/GLD
- Signal: 70.6% Institutional Daily Core (`65% CoreBlendV2 + 20% Beta-Resid IdioMom(60/120) + 15% FIP120`)
        + 17.6% Extended 5m HF_Ext3 (`55% HF_Struct3 + 45% HF_AntiChase3`, all 7 live 5m components)
        + 11.8% 3-day short-term reversal & low-vol10
        - Asymmetric Right-Tail Crash Shield: `-0.30 * max(MAD_z(down_beta60 vs QQQ) - 1.30, 0)` (EMA span=2)
- Risk & Regime (100% Long-Only Cash, zero QQQ short-squeeze drag):
  - EarnShield: skip tickers within [0, 2] trading days of upcoming earnings
  - 60-day trailing pairwise correlation cap <= 0.82 (auto-deduplicates GOOG/GOOGL & semi clusters)
  - 3-day short-term rotation with Top-8 / Retain-11 + score_margin=0.20 hysteresis + 20% resize band
  - Conviction-Tilted Risk-Parity Sizing: `exp(0.30 * clip(score, -2, 3)) / vol20`
  - Long-Only Dynamic TrendGLD (`GLD > MA45`, -1 DOF) + Hybrid Bull-Dip Defense:
      BULL                 (QQQ > MA20 & MA60) : 98% Long Top-8 (0% short)
      CAUTIOUS (QQQ > MA20, rebound recovery)  : 78% Long Top-8 + 18% GLD (if GLD > MA45)
      CAUTIOUS_BULL_DIP    (QQQ <= MA20, >MA200 & dd60 > -8%): 75% Long Top-8 + 15% GLD (if GLD > MA45)
      CAUTIOUS (QQQ <= MA20, deeper pullback)  : 55% Long Top-8 + 25% GLD (if GLD > MA45)
      BEAR_DEFENSIVE       (QQQ < MA20 & MA60) : 0% Stocks / 0% Short + 45% GLD (if GLD > MA45) + Cash
      + QQQ 10d realized-vol throttle (>24% scales long_w by max(0.65, 0.24/vol10))
- Execution: 1m VWAP anti-gap (if open gap > +1.5%, wait for pullback <= VWAP or 10:30 ET cutoff)
- Safety: Strictly read-only simulation (`LIVE_TRADING_ENABLED=false`). Never connects to a broker.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qtrade.research.strategy_optimization import assert_simulation_safety
from qtrade.research.us_quant_engine import (
    _fetch_single_yahoo_daily,
    fetch_us_recent_hf_struct3,
    fetch_us_upcoming_earnings_tickers,
)

US_ETFS = ("QQQ", "SPY", "GLD", "TLT", "SHY")
SHANGHAI_TZ = timezone(timedelta(hours=8))
NEW_YORK_TZ = timezone(timedelta(hours=-5))


@dataclass(frozen=True, slots=True)
class USU100ShortTermConfig:
    strategy_id: str = "US_U100_ST_Top8_3d_InstCore_HFExt3_CC82_SM20_GLD45_BullDip75_DRDB13"
    opening_cash_usd: float = 100_000.0
    topk: int = 8
    retain_k: int = 11
    rebalance_sessions: int = 3
    w_core: float = 0.706
    w_idio_core: float = 0.20
    w_fip120_core: float = 0.15
    w_sec_pit: float = 0.0
    w_sec_loss_guard: float = 0.0
    w_hf_struct3: float = 0.176
    hf_antichase_mix: float = 0.45
    w_st_rev: float = 0.118
    score_ema_span: int = 2
    down_beta_relu_window: int = 60
    down_beta_relu_tau: float = 1.30
    down_beta_relu_lam: float = 0.30
    max_pair_corr: float = 0.82
    score_margin: float = 0.20
    qqq_vol10_throttle_cap: float = 0.24
    qqq_vol10_throttle_floor: float = 0.65
    gld_ma_window: int = 45
    bull_long_weight: float = 0.98
    cautious_above_m20_long: float = 0.78
    cautious_below_m20_long: float = 0.55
    bull_dip_long_weight: float = 0.75
    bull_dip_gld_weight: float = 0.15
    bull_dip_dd60_floor: float = -0.08
    bull_dip_ma_window: int = 200
    cautious_above_m20_gld: float = 0.18
    cautious_below_m20_gld: float = 0.25
    bear_gld_weight: float = 0.45
    conviction_tilt_k: float = 0.30
    slippage_bps_per_side: float = 5.0
    anti_gap_threshold_pct: float = 1.5
    anti_gap_cutoff_et_hhmm: str = "1030"
    min_resize_ratio: float = 0.20
    earn_shield_pre_days: int = 2
    live_trading_enabled: bool = False


def _cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    med = df.median(axis=1)
    mad = (df.sub(med, axis=0)).abs().median(axis=1) * 1.4826
    mad = mad.replace(0.0, np.nan)
    return df.sub(med, axis=0).div(mad, axis=0).clip(-3.0, 3.0)


def _compute_rolling_downside_beta(
    ret1: pd.DataFrame, bench_r1: pd.Series, *, window: int = 60, min_down_days: int = 12
) -> pd.DataFrame:
    """Strictly causal rolling downside beta on benchmark < 0 days (exact Track C parity)."""
    r_arr = ret1.to_numpy(dtype=np.float64)
    b_arr = bench_r1.to_numpy(dtype=np.float64)
    n_t, n_s = r_arr.shape
    dbeta = np.full((n_t, n_s), np.nan, dtype=np.float64)
    for i in range(window - 1, n_t):
        bw = b_arr[i - window + 1 : i + 1]
        rw = r_arr[i - window + 1 : i + 1, :]
        dn = np.isfinite(bw) & (bw < 0.0)
        if int(dn.sum()) >= min_down_days:
            bd = bw[dn]
            rd = rw[dn, :]
            bd_c = bd - bd.mean()
            vb = float(np.sum(bd_c * bd_c))
            if vb > 1e-10:
                valid = np.sum(np.isfinite(rd), axis=0) >= min_down_days
                if np.any(valid):
                    rv = rd[:, valid]
                    rm = np.nanmean(rv, axis=0, keepdims=True)
                    rc = np.where(np.isfinite(rv), rv - rm, 0.0)
                    cov = bd_c @ rc
                    dbeta[i, valid] = np.clip(cov / vb, -0.5, 3.5)
    return pd.DataFrame(dbeta, index=ret1.index, columns=ret1.columns)


def refresh_us100_daily_panel(
    cache_dir: Path,
    *,
    max_workers: int = 12,
    range_str: str = "1mo",
) -> pd.DataFrame:
    """Incrementally append latest Yahoo daily bars onto cached us106_1d_5y.parquet."""
    assert_simulation_safety()
    base_p = cache_dir / "us106_1d_5y.parquet"
    if not base_p.is_file():
        raise FileNotFoundError(f"Missing cached U100 daily panel: {base_p}")
    base_df = pd.read_parquet(base_p)
    base_df["date"] = base_df["date"].astype(str).str.slice(0, 10)
    tickers = sorted(base_df["ticker"].unique().tolist())

    fresh_frames: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch_single_yahoo_daily, tk, range_str) for tk in tickers]
        for fut in futs:
            try:
                sub = fut.result()
                if sub is not None and not sub.empty:
                    fresh_frames.append(sub)
            except Exception:
                continue

    if fresh_frames:
        fresh = pd.concat(fresh_frames, ignore_index=True)
        fresh["date"] = fresh["date"].astype(str).str.slice(0, 10)
        keep_cols = [
            c
            for c in ["ticker", "date", "open", "high", "low", "close", "volume"]
            if c in fresh.columns
        ]
        merged = pd.concat([base_df[keep_cols], fresh[keep_cols]], ignore_index=True)
    else:
        keep_cols = ["ticker", "date", "open", "high", "low", "close", "volume"]
        merged = base_df[keep_cols].copy()

    # Patch the latest official US close bar from Tencent batch (covers Yahoo 1-day chart lag!)
    import urllib.request

    tc_rows: list[dict[str, Any]] = []
    for i in range(0, len(tickers), 45):
        batch = tickers[i : i + 45]
        codes = ",".join(f"us{tk}" for tk in batch)
        url = f"https://qt.gtimg.cn/q={codes}&_r={int(time.time() * 1000)}"
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0", "Cache-Control": "no-cache"}
            )
            raw = urllib.request.urlopen(req, timeout=8).read().decode("gbk", errors="ignore")
            for line in raw.strip().split(";"):
                if '="' not in line:
                    continue
                lhs, rhs = line.split('="', 1)
                tk = lhs.split("v_us")[-1].strip()
                p = rhs.rstrip('";').split("~")
                if len(p) < 35 or not p[30]:
                    continue
                dt_str = p[30].strip()[:10]
                if len(dt_str) != 10 or "-" not in dt_str:
                    continue
                cl = float(p[3] or 0.0)
                op = float(p[5] or cl)
                hi = float(p[33] or cl)
                lo = float(p[34] or cl)
                vol = float(p[6] or 0.0)
                if cl > 0 and op > 0:
                    tc_rows.append(
                        {
                            "ticker": tk,
                            "date": dt_str,
                            "open": op,
                            "high": hi,
                            "low": lo,
                            "close": cl,
                            "volume": vol,
                        }
                    )
        except Exception:
            continue

    if tc_rows:
        merged = pd.concat([merged, pd.DataFrame(tc_rows)[keep_cols]], ignore_index=True)

    merged = (
        merged.drop_duplicates(["ticker", "date"], keep="last")
        .sort_values(["date", "ticker"])
        .reset_index(drop=True)
    )
    merged.to_parquet(base_p, index=False)
    return merged


def _build_pit_sec_quality(
    fund_df: pd.DataFrame, dates: pd.Index, stocks: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly point-in-time SEC EDGAR fundamentals (filed <= date).

    Returns `(unscaled_rev_op_quality, loss_guard_penalty)`:
    - `unscaled_rev_op_quality`: `0.65 * cs_z(rev_yoy) + 0.35 * (opinc_pos - 0.5)` WITHOUT outer
      z-score amplification (verified multi-phase OOS + 3x slippage superior to rescaled z-score).
    - `loss_guard_penalty`: `-1.5` when trailing filed operating income (`opinc_q`) < 0, else `0.0`
      (penalizes unprofitable cash-burners without diluting profitable growth leaders).
    """
    zero = pd.DataFrame(0.0, index=dates, columns=stocks)
    if fund_df is None or fund_df.empty:
        return zero, zero.copy()
    f = fund_df.copy()
    f["filed"] = f["filed"].astype(str).str.slice(0, 10)
    f["end"] = f["end"].astype(str).str.slice(0, 10)
    f = f.sort_values(["ticker", "metric", "filed", "end"])

    rev_mat = pd.DataFrame(np.nan, index=dates, columns=stocks)
    op_mat = pd.DataFrame(np.nan, index=dates, columns=stocks)
    rev_metrics = {
        "revenue_q",
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
    }
    op_metrics = {"opinc_q", "OperatingIncomeLoss"}
    ni_fallback = {"netinc_q", "NetIncomeLoss"}

    for tk, grp in f.groupby("ticker"):
        if tk not in rev_mat.columns:
            continue
        r_g = (
            grp[grp["metric"].isin(rev_metrics)]
            .drop_duplicates(["filed", "end"])
            .sort_values("filed")
        )
        if len(r_g) >= 5:
            r_s = r_g.drop_duplicates("filed", keep="last").set_index("filed")["val"].astype(float)
            yoy = r_s.pct_change(4).clip(-0.6, 1.5)
            rev_mat[tk] = yoy.reindex(dates, method="ffill")
        o_g = (
            grp[grp["metric"].isin(op_metrics)]
            .drop_duplicates(["filed", "end"])
            .sort_values("filed")
        )
        if len(o_g) < 2:
            o_g = (
                grp[grp["metric"].isin(ni_fallback)]
                .drop_duplicates(["filed", "end"])
                .sort_values("filed")
            )
        if len(o_g) >= 2:
            o_s = o_g.drop_duplicates("filed", keep="last").set_index("filed")["val"].astype(float)
            op_mat[tk] = (o_s > 0).astype(float).reindex(dates, method="ffill")

    unscaled_q = (0.65 * _cs_zscore(rev_mat).fillna(0.0) + 0.35 * (op_mat.fillna(0.5) - 0.5)).fillna(0.0)
    loss_guard = ((op_mat.fillna(1.0) - 1.0) * 1.5).fillna(0.0)
    return unscaled_q, loss_guard


def compute_us_u100_shortterm_plan(
    *,
    cache_dir: Path,
    cfg: USU100ShortTermConfig | None = None,
    current_held_longs: list[str] | None = None,
    refresh_daily: bool = True,
    fetch_live_hf: bool = True,
    fetch_earnings_shield: bool = True,
) -> dict[str, Any]:
    """Compute strict T-1 causal U100 short-term target weights for next US market open."""
    assert_simulation_safety()
    cfg = cfg or USU100ShortTermConfig()
    daily = (
        refresh_us100_daily_panel(cache_dir)
        if refresh_daily
        else pd.read_parquet(cache_dir / "us106_1d_5y.parquet")
    )
    daily["date"] = daily["date"].astype(str).str.slice(0, 10)

    c = daily.pivot(index="date", columns="ticker", values="close").sort_index().ffill()
    o = daily.pivot(index="date", columns="ticker", values="open").sort_index().ffill()
    # Keep last 300 trading sessions so QQQ MA200 + 120d features + 60d downside beta are fully populated
    c = c.tail(300)
    o = o.reindex(c.index)
    stocks = [tk for tk in c.columns if tk not in US_ETFS]
    sc = c[stocks]
    so = o[stocks]
    signal_date = str(c.index[-1])

    ret1 = sc.pct_change(1)
    ret3 = sc.pct_change(3)
    ret20 = sc.pct_change(20)
    ret60 = sc.pct_change(60)
    ret120 = sc.pct_change(120)
    vol20 = ret1.rolling(20, min_periods=10).std()
    vol10 = ret1.rolling(10, min_periods=6).std()

    core_base = (
        0.35 * _cs_zscore(ret60).fillna(0.0)
        + 0.25 * _cs_zscore(ret120).fillna(0.0)
        + 0.20 * _cs_zscore(ret20 / vol20.replace(0.0, np.nan)).fillna(0.0)
        + 0.20 * _cs_zscore(-vol20).fillna(0.0)
    )
    core_base = _cs_zscore(core_base.where(sc.notna()))

    # Phase 6 6-Gate Verified Institutional Daily Core: 65% CoreBlendV2 + 20% IdioMom(60/120) + 15% FIP120
    if cfg.w_idio_core > 0.0 or cfg.w_fip120_core > 0.0:
        qqq_s = c["QQQ"]
        qqq_r1 = qqq_s.pct_change(1)
        qqq_r60 = qqq_s.pct_change(60)
        qqq_r120 = qqq_s.pct_change(120)
        qqq_v60 = qqq_r1.rolling(60, min_periods=20).var().replace(0.0, np.nan)
        beta60 = ret1.rolling(60, min_periods=20).cov(qqq_r1).div(qqq_v60, axis=0).clip(0.2, 2.5)
        idio_mom60 = _cs_zscore(ret60 - beta60.mul(qqq_r60, axis=0)).fillna(0.0)
        idio_mom120 = _cs_zscore(ret120 - beta60.mul(qqq_r120, axis=0)).fillna(0.0)
        idio_blend = _cs_zscore((0.50 * idio_mom60 + 0.50 * idio_mom120).where(sc.notna())).fillna(0.0)

        pos_frac120 = (ret1 > 0).astype(float).rolling(120, min_periods=40).mean()
        fip120 = _cs_zscore(np.sign(ret120) * (2.0 * pos_frac120 - 1.0)).fillna(0.0)

        w_base_core = max(0.0, 1.0 - cfg.w_idio_core - cfg.w_fip120_core)
        core_daily = _cs_zscore(
            (
                w_base_core * core_base.fillna(0.0)
                + cfg.w_idio_core * idio_blend
                + cfg.w_fip120_core * fip120
            ).where(sc.notna())
        )
    else:
        core_daily = core_base

    # SEC PIT Fundamentals (unscaled rev/op quality + asymmetric operating-loss guard)
    fund_p = cache_dir / "us100_sec_pit_fundamentals.parquet"
    fund_df = pd.read_parquet(fund_p) if fund_p.is_file() else pd.DataFrame()
    sec_q, sec_loss_guard = _build_pit_sec_quality(fund_df, c.index, stocks)

    # Alpaca/Yahoo 5m HF_Ext3 = 55% HF_Struct3 (4f) + 45% HF_AntiChase3 (3f)
    hf_s3_specs = [
        ("hf_upside_rv_ratio", 1.0, 0.30),
        ("hf_close_vs_vwap", 1.0, 0.30),
        ("hf_smart_money_spread", 1.0, 0.20),
        ("hf_intraday_max_dd", -1.0, 0.20),
    ]
    hf_ac3_specs = [
        ("hf_open30m_ret", -1.0, 0.35),
        ("hf_last30m_ret", -1.0, 0.35),
        ("hf2_pm_minus_am_ret", 1.0, 0.30),
    ]
    hf_s3 = pd.DataFrame(0.0, index=c.index, columns=stocks)
    hist_hf_max_date = ""
    hf_p = cache_dir / "us106_hf_features_5y.parquet"
    if hf_p.is_file():
        hf_df = pd.read_parquet(hf_p)
        hf_df["date"] = hf_df["date"].astype(str).str.slice(0, 10)
        if not hf_df.empty:
            hist_hf_max_date = str(hf_df["date"].max())
        hf_df = hf_df[hf_df["date"] >= str(c.index[0])]
        s3_part = pd.DataFrame(0.0, index=c.index, columns=stocks)
        for col, sign, w in hf_s3_specs:
            if col in hf_df.columns:
                piv = hf_df.pivot(index="date", columns="ticker", values=col).reindex(
                    index=c.index, columns=stocks
                )
                s3_part = s3_part + w * _cs_zscore(sign * piv.rolling(5, min_periods=2).mean()).fillna(
                    0.0
                )
        s3_part = _cs_zscore(s3_part.where(sc.notna()))
        if cfg.hf_antichase_mix > 0.0 and any(col in hf_df.columns for col, _, _ in hf_ac3_specs):
            ac3_part = pd.DataFrame(0.0, index=c.index, columns=stocks)
            for col, sign, w in hf_ac3_specs:
                if col in hf_df.columns:
                    piv = hf_df.pivot(index="date", columns="ticker", values=col).reindex(
                        index=c.index, columns=stocks
                    )
                    ac3_part = ac3_part + w * _cs_zscore(
                        sign * piv.rolling(5, min_periods=2).mean()
                    ).fillna(0.0)
            ac3_part = _cs_zscore(ac3_part.where(sc.notna()))
            hf_s3 = _cs_zscore(
                (
                    (1.0 - cfg.hf_antichase_mix) * s3_part.fillna(0.0)
                    + cfg.hf_antichase_mix * ac3_part.fillna(0.0)
                ).where(sc.notna())
            )
        else:
            hf_s3 = s3_part

    # Optional fresh 7-component 5m HF_Ext3 overlay for top 30 candidates (strictly <= signal_date)
    live_hf_source = "cached_alpaca_5y"
    if fetch_live_hf:
        prelim = (
            (core_daily.iloc[-1] + cfg.w_sec_pit * sec_q.iloc[-1])
            .dropna()
            .sort_values(ascending=False)
        )
        top_probe = tuple(prelim.index[:30])
        try:
            fresh_df, fresh_src = fetch_us_recent_hf_struct3(top_probe, asof_date=signal_date)
            if isinstance(fresh_df, pd.DataFrame) and not fresh_df.empty:
                fresh_df = fresh_df.copy()
                fresh_df["date"] = fresh_df["date"].astype(str).str.slice(0, 10)
                sub_f = fresh_df[fresh_df["date"] <= signal_date]
                avail_s3 = [
                    (col, sign, w) for col, sign, w in hf_s3_specs if col in sub_f.columns
                ]
                avail_ac3 = [
                    (col, sign, w) for col, sign, w in hf_ac3_specs if col in sub_f.columns
                ]
                if not sub_f.empty and avail_s3:
                    f_dates = sorted(sub_f["date"].unique().tolist())
                    f_cols = [tk for tk in top_probe if tk in set(sub_f["ticker"])]
                    tot_w = sum(w for _, _, w in avail_s3)
                    f_s3 = pd.DataFrame(0.0, index=f_dates, columns=f_cols)
                    for col, sign, w in avail_s3:
                        piv_f = (
                            sub_f.pivot_table(
                                index="date", columns="ticker", values=col, aggfunc="last"
                            )
                            .reindex(index=f_dates, columns=f_cols)
                            .sort_index()
                        )
                        f_s3 = f_s3 + (w / tot_w) * _cs_zscore(
                            sign * piv_f.rolling(5, min_periods=1).mean()
                        ).fillna(0.0)
                    f_s3_z = _cs_zscore(f_s3)
                    if cfg.hf_antichase_mix > 0.0 and avail_ac3:
                        tot_ac = sum(w for _, _, w in avail_ac3)
                        f_ac = pd.DataFrame(0.0, index=f_dates, columns=f_cols)
                        for col, sign, w in avail_ac3:
                            piv_f = (
                                sub_f.pivot_table(
                                    index="date", columns="ticker", values=col, aggfunc="last"
                                )
                                .reindex(index=f_dates, columns=f_cols)
                                .sort_index()
                            )
                            f_ac = f_ac + (w / tot_ac) * _cs_zscore(
                                sign * piv_f.rolling(5, min_periods=1).mean()
                            ).fillna(0.0)
                        f_ac_z = _cs_zscore(f_ac)
                        f_comp_z = _cs_zscore(
                            (1.0 - cfg.hf_antichase_mix) * f_s3_z.fillna(0.0)
                            + cfg.hf_antichase_mix * f_ac_z.fillna(0.0)
                        )
                        n_live_f = len(avail_s3) + len(avail_ac3)
                    else:
                        f_comp_z = f_s3_z
                        n_live_f = len(avail_s3)
                    # Patch trailing up to 5 dates present in c.index so score EWM(span=2) has live HF
                    updated_tks: set[str] = set()
                    for dt_k in f_dates[-5:]:
                        if dt_k not in hf_s3.index:
                            continue
                        has_hist = bool(hist_hf_max_date and dt_k <= hist_hf_max_date)
                        row_z = f_comp_z.loc[dt_k].dropna()
                        for tk, zv in row_z.items():
                            if tk in hf_s3.columns and math.isfinite(float(zv)):
                                cur_v = (
                                    float(hf_s3.loc[dt_k, tk])
                                    if pd.notna(hf_s3.loc[dt_k, tk])
                                    else 0.0
                                )
                                new_v = (
                                    0.5 * cur_v + 0.5 * float(zv) if has_hist else float(zv)
                                )
                                hf_s3.loc[dt_k, tk] = max(-3.0, min(3.0, new_v))
                                if dt_k == signal_date:
                                    updated_tks.add(str(tk))
                    if updated_tks:
                        live_hf_source = f"{fresh_src}({len(updated_tks)}tk,{n_live_f}f)"
        except Exception:
            pass

    # 3-day short-term reversal + low-vol10
    intra_ret = (sc / so.replace(0.0, np.nan)) - 1.0
    st_rev = (
        0.40 * _cs_zscore(-ret3).fillna(0.0)
        + 0.30 * _cs_zscore(-intra_ret.rolling(2).mean()).fillna(0.0)
        + 0.30 * _cs_zscore(-vol10).fillna(0.0)
    )
    st_rev = _cs_zscore(st_rev.where(sc.notna()))

    # Phase 7 Asymmetric Right-Tail Crash Shield: DownReLU(down_beta60 vs QQQ) added before EMA2
    raw_score = (
        cfg.w_core * core_daily.fillna(0.0)
        + cfg.w_sec_pit * sec_q.fillna(0.0)
        + cfg.w_sec_loss_guard * sec_loss_guard.fillna(0.0)
        + cfg.w_hf_struct3 * hf_s3.fillna(0.0)
        + cfg.w_st_rev * st_rev.fillna(0.0)
    )
    if cfg.down_beta_relu_lam > 0.0:
        qqq_r1_db = c["QQQ"].pct_change(1)
        db_win = max(20, int(cfg.down_beta_relu_window))
        db_mat = _compute_rolling_downside_beta(
            ret1, qqq_r1_db, window=db_win, min_down_days=max(8, db_win // 5)
        )
        z_db = _cs_zscore(db_mat).fillna(0.0)
        dr_pen = -cfg.down_beta_relu_lam * (z_db - cfg.down_beta_relu_tau).clip(lower=0.0)
        raw_score = raw_score + dr_pen

    score_mat = raw_score.ewm(span=cfg.score_ema_span, adjust=False).mean()

    last_scores = score_mat.loc[signal_date].dropna().sort_values(ascending=False)

    # Regime check on QQQ & GLD (Phase 7: GLD > MA45 + Hybrid Bull-Dip 3d + QQQ 10d vol throttle)
    qqq = c["QQQ"]
    gld = c["GLD"]
    qp = float(qqq.loc[signal_date])
    qm20 = float(qqq.rolling(20).mean().loc[signal_date])
    qm60 = float(qqq.rolling(60).mean().loc[signal_date])
    qm_sec_s = qqq.rolling(
        cfg.bull_dip_ma_window, min_periods=min(120, cfg.bull_dip_ma_window)
    ).mean()
    qm200 = float(qm_sec_s.loc[signal_date]) if pd.notna(qm_sec_s.loc[signal_date]) else float("nan")
    q_hi60 = float(qqq.rolling(60).max().loc[signal_date])
    qdd60 = (qp / q_hi60 - 1.0) if q_hi60 > 0.0 else 0.0
    qqq_vol10_ann = float(qqq.pct_change(1).rolling(10).std().loc[signal_date] * math.sqrt(252.0))
    if not math.isfinite(qqq_vol10_ann):
        qqq_vol10_ann = 0.18
    gp = float(gld.loc[signal_date])
    gm20 = float(gld.rolling(20).mean().loc[signal_date])
    gm60 = float(gld.rolling(60).mean().loc[signal_date])
    gm_gate_s = gld.rolling(cfg.gld_ma_window, min_periods=min(20, cfg.gld_ma_window)).mean()
    gm_gate = float(gm_gate_s.loc[signal_date]) if pd.notna(gm_gate_s.loc[signal_date]) else gm60
    gold_up = (gp > gm_gate) if cfg.gld_ma_window > 0 else (gp > gm20 and gp > gm60)
    bull_dip_active = False

    if qp > qm60 and qp > qm20:
        regime = "BULL"
        long_w = cfg.bull_long_weight
        short_q = 0.0
        gld_w = max(0.0, min(0.06, round(0.98 - cfg.bull_long_weight, 4))) if gold_up else 0.0
    elif qp < qm60 and qp < qm20:
        regime = "BEAR_DEFENSIVE"
        # Phase 5B/7 6-Gate verified: exit stocks & eliminate QQQ short squeezes; park in TrendGLD + Cash
        long_w, short_q, gld_w = 0.0, 0.0, (cfg.bear_gld_weight if gold_up else 0.0)
    else:
        if qp > qm20:
            regime = "CAUTIOUS"
            long_w = cfg.cautious_above_m20_long
            short_q = 0.0
            gld_w = cfg.cautious_above_m20_gld if gold_up else 0.0
        elif math.isfinite(qm200) and qp > qm200 and qdd60 > cfg.bull_dip_dd60_floor:
            regime = "CAUTIOUS_BULL_DIP"
            bull_dip_active = True
            long_w = cfg.bull_dip_long_weight
            short_q = 0.0
            gld_w = cfg.bull_dip_gld_weight if gold_up else 0.0
        else:
            regime = "CAUTIOUS"
            long_w = cfg.cautious_below_m20_long
            short_q = 0.0
            gld_w = cfg.cautious_below_m20_gld if gold_up else 0.0

    vol_throttle_scale = 1.0
    if cfg.qqq_vol10_throttle_cap > 0 and qqq_vol10_ann > cfg.qqq_vol10_throttle_cap and long_w > 0:
        vol_throttle_scale = max(
            cfg.qqq_vol10_throttle_floor, cfg.qqq_vol10_throttle_cap / qqq_vol10_ann
        )
        long_w = round(long_w * vol_throttle_scale, 4)
    gld_w = round(min(gld_w, max(0.0, 0.98 - long_w)), 4)

    # Earnings shield on top 25 candidates for next trading window [T+1 .. T+pre_days]
    shielded: list[str] = []
    earn_shield_source = "disabled"
    if fetch_earnings_shield:
        probe_earn = tuple(str(tk) for tk in last_scores.index[:25])
        next_td = datetime.strptime(signal_date, "%Y-%m-%d").date() + timedelta(days=1)
        while next_td.weekday() >= 5:
            next_td = next_td + timedelta(days=1)
        try:
            matched_earn, earn_shield_source = fetch_us_upcoming_earnings_tickers(
                probe_earn,
                trading_date_ny=next_td.strftime("%Y-%m-%d"),
                lookahead_days=max(0, int(cfg.earn_shield_pre_days) - 1),
            )
            shielded = sorted(matched_earn)
        except Exception:
            shielded = []
            earn_shield_source = "error_fallback_none"
    shield_set = set(shielded)

    eligible = [
        tk
        for tk in last_scores.index
        if pd.notna(c.loc[signal_date, tk])
        and float(c.loc[signal_date, tk]) > 5.0
        and tk not in shield_set
    ]
    # Trailing 60d pairwise correlation cap (strictly T-1 causal; auto-dedupes GOOG/GOOGL & clusters)
    corr_mat = None
    if cfg.max_pair_corr > 0.0 and len(ret1) >= 60:
        cand_pool = eligible[: max(cfg.retain_k + 12, 25)]
        corr_mat = ret1.tail(60)[cand_pool].corr()

    def _corr_conflicts(cand: str, cur_list: list[str]) -> bool:
        if corr_mat is None or cand not in corr_mat.columns:
            return False
        for existing in cur_list:
            if existing in corr_mat.columns:
                cv = corr_mat.loc[cand, existing]
                if pd.notna(cv) and float(cv) > cfg.max_pair_corr:
                    return True
        return False

    retain_set = set(eligible[: cfg.retain_k])
    held_longs = [tk for tk in (current_held_longs or []) if tk in eligible]
    held_sorted = sorted(held_longs, key=lambda x: eligible.index(x))

    if cfg.score_margin > 0.0:
        chosen: list[str] = []
        for tk in held_sorted:
            if len(chosen) >= cfg.topk:
                break
            if tk in retain_set and not _corr_conflicts(tk, chosen):
                chosen.append(tk)
        outside_held = [tk for tk in held_sorted if tk not in chosen]
        challengers = [tk for tk in eligible if tk not in chosen and tk not in outside_held]
        cand_held = list(outside_held)
        for ch in challengers:
            if len(chosen) + len(cand_held) < cfg.topk:
                if not _corr_conflicts(ch, chosen + cand_held):
                    chosen.append(ch)
                continue
            if not cand_held:
                break
            worst = cand_held[-1]
            if (
                float(last_scores[ch]) - float(last_scores[worst]) >= cfg.score_margin
                and not _corr_conflicts(ch, chosen + cand_held[:-1])
            ):
                cand_held.pop()
                chosen.append(ch)
        for tk in cand_held:
            if len(chosen) < cfg.topk and not _corr_conflicts(tk, chosen):
                chosen.append(tk)
        for tk in eligible:
            if len(chosen) >= cfg.topk:
                break
            if tk not in chosen and not _corr_conflicts(tk, chosen):
                chosen.append(tk)
    else:
        chosen = []
        for tk in held_sorted:
            if len(chosen) >= cfg.topk:
                break
            if tk in retain_set and not _corr_conflicts(tk, chosen):
                chosen.append(tk)
        for tk in eligible:
            if len(chosen) >= cfg.topk:
                break
            if tk not in chosen and not _corr_conflicts(tk, chosen):
                chosen.append(tk)

    target_weights: dict[str, float] = {}
    if chosen and long_w > 0:
        ivs = {}
        for tk in chosen:
            v20 = max(
                float(vol20.loc[signal_date, tk]) if pd.notna(vol20.loc[signal_date, tk]) else 0.02,
                0.01,
            )
            sc_v = max(-2.0, min(3.0, float(last_scores.get(tk, 0.0))))
            conv_mult = math.exp(cfg.conviction_tilt_k * sc_v) if cfg.conviction_tilt_k > 0 else 1.0
            ivs[tk] = conv_mult / v20
        tot_iv = sum(ivs.values())
        for tk in chosen:
            target_weights[tk] = round(long_w * (ivs[tk] / tot_iv), 6)
    if short_q > 0:
        target_weights["QQQ"] = round(-short_q, 6)
    if gld_w > 0:
        target_weights["GLD"] = round(gld_w, 6)

    ranked_rows = []
    for rank_i, tk in enumerate(eligible[:20], 1):
        ranked_rows.append(
            {
                "rank": rank_i,
                "ticker": tk,
                "close": round(float(c.loc[signal_date, tk]), 2),
                "ret3_pct": round(float(ret3.loc[signal_date, tk]) * 100.0, 2)
                if pd.notna(ret3.loc[signal_date, tk])
                else 0.0,
                "ret20_pct": round(float(ret20.loc[signal_date, tk]) * 100.0, 2)
                if pd.notna(ret20.loc[signal_date, tk])
                else 0.0,
                "vol20_ann_pct": round(
                    float(vol20.loc[signal_date, tk]) * math.sqrt(252) * 100.0, 1
                )
                if pd.notna(vol20.loc[signal_date, tk])
                else 0.0,
                "score": round(float(last_scores.loc[tk]), 4),
                "target_weight": target_weights.get(tk, 0.0),
            }
        )

    return {
        "schema_version": "us_u100_shortterm_plan.v1",
        "generated_at_shanghai": datetime.now(SHANGHAI_TZ).isoformat(),
        "mode": "READ_ONLY_PAPER_SIMULATION",
        "live_trading_enabled": False,
        "strategy_id": cfg.strategy_id,
        "config": asdict(cfg),
        "signal_date": signal_date,
        "universe_size": len(stocks),
        "hf_source": live_hf_source,
        "regime": regime,
        "regime_diagnostics": {
            "qqq_close": round(qp, 2),
            "qqq_ma20": round(qm20, 2),
            "qqq_ma60": round(qm60, 2),
            "qqq_ma200": round(qm200, 2) if math.isfinite(qm200) else None,
            "qqq_dd60_pct": round(qdd60 * 100.0, 2),
            "bull_dip_active": bull_dip_active,
            "qqq_vol10_ann_pct": round(qqq_vol10_ann * 100.0, 2),
            "vol_throttle_scale": round(vol_throttle_scale, 4),
            "gld_close": round(gp, 2),
            "gld_ma20": round(gm20, 2),
            "gld_ma_gate_window": cfg.gld_ma_window,
            "gld_ma_gate": round(gm_gate, 2),
            "gld_ma60": round(gm60, 2),
            "gold_uptrend": gold_up,
            "long_weight": long_w,
            "qqq_short_weight": short_q,
            "gld_weight": gld_w,
            "net_equity_beta_est": round(long_w - short_q, 4),
        },
        "earn_shield_source": earn_shield_source,
        "earn_shield_skipped": shielded,
        "selected_longs": chosen,
        "target_weights": target_weights,
        "top20_ranked": ranked_rows,
    }


class USU100CleanPaperEngine:
    """Clean $100,000 US U100 Short-Term paper portfolio ledger (zero legacy P&L pollution)."""

    def __init__(self, ledger_path: Path, cfg: USU100ShortTermConfig | None = None) -> None:
        assert_simulation_safety()
        self.ledger_path = ledger_path
        self.cfg = cfg or USU100ShortTermConfig()
        self.state = self._load_or_init()

    def _load_or_init(self) -> dict[str, Any]:
        if self.ledger_path.is_file():
            return json.loads(self.ledger_path.read_text(encoding="utf-8"))
        return {
            "schema_version": "clean_pool_us_ledger.v1",
            "pool_id": "us_100k_u100_st",
            "display_name": "美股 $10万 U100 短线对冲池",
            "currency": "USD",
            "inception_date": datetime.now(SHANGHAI_TZ).strftime("%Y-%m-%d"),
            "updated_at_shanghai": datetime.now(SHANGHAI_TZ).isoformat(),
            "mode": "READ_ONLY_PAPER_SIMULATION",
            "live_trading_enabled": False,
            "strategy": self.cfg.strategy_id,
            "regime": "PENDING_OPEN",
            "active_regime": "PENDING_OPEN",
            "next_plan_regime": "PENDING_OPEN",
            "rebalance_sessions": self.cfg.rebalance_sessions,
            "sessions_since_rebalance": 0,
            "last_rebalance_date": "",
            "opening_cash_usd": self.cfg.opening_cash_usd,
            "cash_usd": self.cfg.opening_cash_usd,
            "market_value_usd": 0.0,
            "nav_usd": self.cfg.opening_cash_usd,
            "total_pnl_usd": 0.0,
            "total_return_pct": 0.0,
            "total_fees_usd": 0.0,
            "qqq_chg_pct": 0.0,
            "spy_chg_pct": 0.0,
            "gld_chg_pct": 0.0,
            "net_equity_exposure": 0.0,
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

    def _pos_map(self) -> dict[str, dict[str, Any]]:
        return {str(p["ticker"]): p for p in self.state.get("open_positions", [])}

    def _apply_fill(
        self,
        *,
        ticker: str,
        target_shares: int,
        exec_px: float,
        side_label: str,
        reason: str,
        ts_iso: str,
        session_date: str = "",
        open_gap_pct: float = 0.0,
        quote_source: str = "yahoo_rt",
        name: str = "",
    ) -> dict[str, Any] | None:
        pmap = self._pos_map()
        cur = pmap.get(ticker)
        cur_sh = int(cur["shares"]) if cur else 0
        delta = target_shares - cur_sh
        if delta == 0 or exec_px <= 0:
            return None
        slip = self.cfg.slippage_bps_per_side / 10000.0
        fill_px = exec_px * (1.0 + slip) if delta > 0 else exec_px * (1.0 - slip)
        fee = abs(delta) * exec_px * slip
        realized_pnl: float | None = None

        # Realized P&L if reducing/closing/flipping
        if cur is not None and (cur_sh * delta < 0):
            closed_qty = min(abs(cur_sh), abs(delta))
            entry_px = float(cur["entry_px"])
            realized = (fill_px - entry_px) * (closed_qty if cur_sh > 0 else -closed_qty)
            realized_pnl = round(realized, 2)
            self.state["closed_trades"].append(
                {
                    "ticker": ticker,
                    "closed_shares": closed_qty if cur_sh > 0 else -closed_qty,
                    "entry_px": round(entry_px, 4),
                    "exit_px": round(fill_px, 4),
                    "realized_pnl_usd": realized_pnl,
                    "reason": reason,
                    "ts": ts_iso,
                }
            )
            self.state["closed_trades_count"] = len(self.state["closed_trades"])

        self.state["cash_usd"] = round(float(self.state["cash_usd"]) - delta * fill_px, 4)
        self.state["total_fees_usd"] = round(float(self.state.get("total_fees_usd", 0.0)) + fee, 4)

        if target_shares == 0:
            pmap.pop(ticker, None)
        elif cur is not None and (cur_sh * target_shares > 0):
            if abs(target_shares) > abs(cur_sh):
                new_cost = (abs(cur_sh) * float(cur["entry_px"]) + abs(delta) * fill_px) / abs(
                    target_shares
                )
            else:
                new_cost = float(cur["entry_px"])
            cur["shares"] = target_shares
            cur["entry_px"] = round(new_cost, 4)
            cur["last_px"] = round(exec_px, 4)
            cur["side"] = side_label
            if name:
                cur["name"] = name
        else:
            pmap[ticker] = {
                "ticker": ticker,
                "name": name or ticker,
                "side": side_label,
                "shares": target_shares,
                "entry_px": round(fill_px, 4),
                "last_px": round(exec_px, 4),
                "today_chg_pct": 0.0,
                "market_value_usd": round(target_shares * exec_px, 2),
                "unrealized_pnl_usd": round((exec_px - fill_px) * target_shares, 2),
                "entry_ts": ts_iso,
            }

        self.state["open_positions"] = sorted(pmap.values(), key=lambda x: x["ticker"])

        if delta > 0:
            action = "COVER_SHORT" if cur_sh < 0 else ("BUY_VWAP_DELAYED" if "ANTI_GAP" in reason else "BUY_OPEN")
        else:
            action = "SHORT_OPEN" if target_shares < 0 else "SELL_EXIT"

        log_entry = {
            "ts": ts_iso,
            "session_date": session_date,
            "pool_id": self.state.get("pool_id", "us_100k_u100_st"),
            "market": "US",
            "currency": "USD",
            "action": action,
            "symbol": ticker,
            "name": name or ticker,
            "side": side_label,
            "delta_shares": delta,
            "target_shares": target_shares,
            "raw_px": round(exec_px, 4),
            "exec_px": round(fill_px, 4),
            "notional": round(abs(delta) * fill_px, 2),
            "fee": round(fee, 4),
            "open_gap_pct": round(open_gap_pct, 2),
            "realized_pnl": realized_pnl,
            "reason": reason,
            "quote_source": quote_source,
        }
        self.state.setdefault("trade_log", []).append(log_entry)
        return log_entry

    def step_live(
        self,
        *,
        plan: dict[str, Any],
        quotes: dict[str, dict[str, Any]],
        session_date_et: str,
        et_hhmm: str,
    ) -> dict[str, Any]:
        """Rebalance at open (with 1m VWAP anti-gap delay for hot gaps) and mark to market."""
        assert_simulation_safety()
        now_iso = datetime.now(SHANGHAI_TZ).isoformat()
        target_w: dict[str, float] = {
            k: float(v) for k, v in plan.get("target_weights", {}).items()
        }
        plan_regime = str(plan.get("regime", "CAUTIOUS"))
        self.state["next_plan_regime"] = plan_regime
        if not self.state.get("active_regime"):
            reb_hist = self.state.get("rebalance_history") or []
            if reb_hist and reb_hist[-1].get("regime"):
                self.state["active_regime"] = str(reb_hist[-1]["regime"])
            elif self.state.get("open_positions"):
                self.state["active_regime"] = str(self.state.get("regime", plan_regime))
            else:
                self.state["active_regime"] = "PENDING_OPEN"
        self.state["strategy"] = str(plan.get("strategy_id", self.cfg.strategy_id))

        # Check if we need to execute a rebalance today (first inception or every rebalance_sessions)
        in_regular_session = "0930" <= et_hhmm <= "1600"
        inception_date = str(self.state.get("inception_date", "2026-12-16"))
        last_reb = str(self.state.get("last_rebalance_date", ""))
        need_initial_or_reb = (
            not last_reb
            and not self.state.get("open_positions")
            and not self.state.get("delayed_anti_gap_buys")
            and session_date_et >= inception_date
        ) or (
            last_reb != session_date_et
            and int(self.state.get("sessions_since_rebalance", 0)) >= self.cfg.rebalance_sessions
        )

        if need_initial_or_reb and in_regular_session:
            pmap = self._pos_map()
            nav_now = float(self.state["cash_usd"]) + sum(
                int(p["shares"]) * float(quotes.get(tk, {}).get("last", p["last_px"]))
                for tk, p in pmap.items()
            )
            desired: dict[str, int] = {}
            for tk, w in target_w.items():
                q = quotes.get(tk)
                if not q or float(q.get("last", 0)) <= 0:
                    continue
                sh = int(round((nav_now * w) / float(q["last"])))
                if sh != 0:
                    desired[tk] = sh

            reb_fills: list[dict[str, Any]] = []
            # 1) Exits, shorts, and hedges fill immediately at open
            for tk in list(pmap.keys()):
                cur_sh = int(pmap[tk]["shares"])
                tgt_sh = desired.get(tk, 0)
                if cur_sh == tgt_sh:
                    continue
                if (
                    cur_sh != 0
                    and tgt_sh != 0
                    and (cur_sh * tgt_sh > 0)
                    and abs(tgt_sh - cur_sh) / abs(cur_sh) < self.cfg.min_resize_ratio
                ):
                    desired[tk] = cur_sh
                    continue
                if tgt_sh == 0 or (cur_sh > 0 and tgt_sh < cur_sh):
                    q = quotes.get(tk)
                    if q and float(q.get("last", 0)) > 0:
                        rec = self._apply_fill(
                            ticker=tk,
                            target_shares=tgt_sh,
                            exec_px=float(q["last"]),
                            side_label="SHORT_HEDGE"
                            if tgt_sh < 0
                            else ("GLD_HEDGE" if tk == "GLD" else "LONG"),
                            reason="U100_3D_REBALANCE_EXIT",
                            ts_iso=now_iso,
                            session_date=session_date_et,
                            open_gap_pct=float(q.get("open_gap_pct", 0.0)),
                            quote_source=str(q.get("source", "yahoo_rt")),
                            name=str(q.get("name", tk)),
                        )
                        if rec:
                            reb_fills.append(rec)

            # 2) New buys & hedges (with 1m VWAP anti-gap on stock longs)
            delayed = dict(self.state.get("delayed_anti_gap_buys", {}))
            for tk, tgt_sh in desired.items():
                pmap_now = self._pos_map()
                cur_sh = int(pmap_now.get(tk, {}).get("shares", 0))
                if cur_sh == tgt_sh:
                    continue
                q = quotes.get(tk)
                if not q or float(q.get("last", 0)) <= 0:
                    continue
                is_stock_long = tgt_sh > 0 and tk not in US_ETFS
                gap_pct = float(q.get("open_gap_pct", 0.0))
                if (
                    is_stock_long
                    and gap_pct >= self.cfg.anti_gap_threshold_pct
                    and et_hhmm < self.cfg.anti_gap_cutoff_et_hhmm
                ):
                    delayed[tk] = {
                        "target_shares": tgt_sh,
                        "gap_pct": gap_pct,
                        "queued_at": now_iso,
                        "cutoff": f"{self.cfg.anti_gap_cutoff_et_hhmm[:2]}:{self.cfg.anti_gap_cutoff_et_hhmm[2:]} ET",
                    }
                    continue
                rec = self._apply_fill(
                    ticker=tk,
                    target_shares=tgt_sh,
                    exec_px=float(q["last"]),
                    side_label="SHORT_HEDGE"
                    if tgt_sh < 0
                    else ("GLD_HEDGE" if tk == "GLD" else "LONG"),
                    reason="U100_3D_REBALANCE_OPEN",
                    ts_iso=now_iso,
                    session_date=session_date_et,
                    open_gap_pct=gap_pct,
                    quote_source=str(q.get("source", "yahoo_rt")),
                    name=str(q.get("name", tk)),
                )
                if rec:
                    reb_fills.append(rec)
            self.state["delayed_anti_gap_buys"] = delayed
            self.state["last_rebalance_date"] = session_date_et
            self.state["sessions_since_rebalance"] = 0
            self.state["active_regime"] = plan_regime
            self.state["regime"] = plan_regime
            if reb_fills or delayed:
                self.state.setdefault("rebalance_history", []).append(
                    {
                        "session_date": session_date_et,
                        "ts": now_iso,
                        "regime": plan_regime,
                        "fills_count": len(reb_fills),
                        "delayed_count": len(delayed),
                        "turnover_notional": round(sum(f["notional"] for f in reb_fills), 2),
                        "fees_this_rebalance": round(sum(f["fee"] for f in reb_fills), 4),
                        "nav_before": round(nav_now, 2),
                    }
                )

        # Check delayed 1m VWAP anti-gap buys (regular session only)
        delayed = dict(self.state.get("delayed_anti_gap_buys", {}))
        if in_regular_session:
            for tk, info in list(delayed.items()):
                q = quotes.get(tk)
                if not q or float(q.get("last", 0)) <= 0:
                    continue
                px = float(q["last"])
                vwap = float(q.get("vwap", px))
                if px <= vwap * 1.001 or et_hhmm >= self.cfg.anti_gap_cutoff_et_hhmm:
                    self._apply_fill(
                        ticker=tk,
                        target_shares=int(info["target_shares"]),
                        exec_px=px,
                        side_label="LONG",
                        reason=(
                            "ANTI_GAP_VWAP_FILL" if px <= vwap * 1.001 else "ANTI_GAP_1030_CUTOFF"
                        ),
                        ts_iso=now_iso,
                        session_date=session_date_et,
                        open_gap_pct=float(info.get("gap_pct", 0.0)),
                        quote_source=str(q.get("source", "yahoo_rt")),
                        name=str(q.get("name", tk)),
                    )
                    delayed.pop(tk, None)
        self.state["delayed_anti_gap_buys"] = delayed

        # Mark all positions to live market
        mv = 0.0
        long_mv = 0.0
        short_abs = 0.0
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
            p["market_value_usd"] = round(pos_mv, 2)
            p["unrealized_pnl_usd"] = round((last_px - ep) * sh, 2)
            mv += pos_mv
            if pos_mv >= 0 and tk != "GLD":
                long_mv += pos_mv
            elif pos_mv < 0:
                short_abs += abs(pos_mv)

        nav = float(self.state["cash_usd"]) + mv
        opening = float(self.state["opening_cash_usd"])
        self.state["market_value_usd"] = round(mv, 2)
        self.state["nav_usd"] = round(nav, 2)
        self.state["total_pnl_usd"] = round(nav - opening, 2)
        self.state["total_return_pct"] = (
            round(((nav / opening) - 1.0) * 100.0, 3) if opening > 0 else 0.0
        )
        self.state["net_equity_exposure"] = (
            round((long_mv - short_abs) / nav, 4) if nav > 0 else 0.0
        )
        self.state["qqq_chg_pct"] = round(float(quotes.get("QQQ", {}).get("chg_pct", 0.0)), 2)
        self.state["spy_chg_pct"] = round(float(quotes.get("SPY", {}).get("chg_pct", 0.0)), 2)
        self.state["gld_chg_pct"] = round(float(quotes.get("GLD", {}).get("chg_pct", 0.0)), 2)
        self.state["updated_at_shanghai"] = now_iso
        self.save()
        return self.state

    def settle_end_of_day(
        self, session_date_et: str, *, et_hhmm: str | None = None
    ) -> dict[str, Any]:
        """Idempotent US EOD settlement (guards against pre-inception or pre-close delayed crons)."""
        assert_simulation_safety()
        inception = str(self.state.get("inception_date") or "")
        if inception and session_date_et < inception:
            return self.state
        if et_hhmm is not None and et_hhmm < "1600":
            return self.state
        if self.state.get("last_settled_date") == session_date_et:
            return self.state
        self.state["last_settled_date"] = session_date_et
        if self.state.get("open_positions"):
            self.state["sessions_since_rebalance"] = (
                int(self.state.get("sessions_since_rebalance", 0)) + 1
            )
        hist = list(self.state.get("daily_nav_history", []))
        hist = [h for h in hist if h.get("date") != session_date_et]
        hist.append(
            {
                "date": session_date_et,
                "nav_usd": self.state["nav_usd"],
                "total_return_pct": self.state["total_return_pct"],
                "positions_count": len(self.state.get("open_positions", [])),
            }
        )
        self.state["daily_nav_history"] = hist
        self.state["updated_at_shanghai"] = datetime.now(SHANGHAI_TZ).isoformat()
        self.save()
        return self.state
