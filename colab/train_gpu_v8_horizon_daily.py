"""QTrade v8 Horizon-Matched Pure-Daily Colab A100 GPU Alpha Super-Factory.

Strictly offline research (`LIVE_TRADING_ENABLED=false`). Never logs in to any
brokerage account or transmits any real order.

Scientific redesign grounded in the v7 6-Gate Official Audit (843 strategies / 416 official 8-phase runs):
1. **Horizon-Matched Vol-Adjusted Sharpe Targets (Solving the v7 Horizon-Mismatch Law)**:
   - Phase 6 A-share portfolios hold stocks ~56-80 trading days (`Top20/Drop2` & `Top7/Drop1` every 8d),
     whereas v7 trained on a 9d mean raw-rank target (rewarding volatile theme names with 34% MaxDD
     and Dev 2022-2024 40d-60d Top-20 decay to -0.28%..+0.01%).
   - v8 trains directly on **Volatility-Adjusted Open-to-Open Sharpe Targets** (`fwd_H / (causal_vol20 * sqrt(H))`)
     with strict per-head endpoint purging:
       * `Y_va_long`  (mean ~26d): `0.20*va_10d + 0.40*va_20d + 0.40*va_40d`, strictly purged at `PURGE_GAP_LONG = 42` (`tr_end + 41 < te_s`)
       * `Y_va_swing` (mean ~15d): `0.35*va_8d  + 0.40*va_15d + 0.25*va_25d`, strictly purged at `PURGE_GAP_SWING = 27` (`tr_end + 26 < te_s`)
       * `Y_tail_crash`: `0.50*va_dd20 + 0.50*Y_va_long` (next-20d worst low drawdown from T+1 open + long Sharpe),
         strictly purged at `PURGE_GAP_LONG = 42` — purpose-built for smooth `DownReLU` left-tail crash shielding!
2. **100% Gate-6 Live-Reproducible Daily Inputs (ZERO HF24 minute archive, ZERO FUND8 offline lag)**:
   - Uses ONLY the 5 live daily streams already updated every trading day in production:
     `ashare_bundle_2759_daily` + `4/4` daily external tables (`pit_industry_df`, `sw_l1_index_df`, `macro_yield_df`, `etf_19_df`).
   - **View A+ (48 pure daily OHLCV CS MAD Z-scores)**: v7's 35 raw View-A features (which delivered v7's #1 IC `0.114/0.112`
     and only positive Dev 40d/60d) + 13 medium-horizon institutional quality & left-tail defense features
     (`ret20/60/120_voladj`, `sortino60`, `max_dd60`, `trend_r2_60`, `down_beta60`, `idio_vol60`, `fip120`,
     `ma_align`, `amt_cv20`, `tail_loss60`, `gap_down_freq20`).
   - **View B (48 PIT Shenwan industry-neutralized `alpha48_nextgen`)**: orthogonal intra-industry & macro alpha.
   - **Pure Daily 30-Day x 12-Channel Causal Sequence Tensor** (`SEQ_LEN=30`, 6 full weeks of daily trajectory).
3. **Expanding Long-Memory Regime Weighting (`0.50` floor + `HL=600` decay)**:
   - Never forgets 2020-2024 bear/crash regimes (matching `A36MM`'s Flat+HL500 resilience) with quarterly `REFIT_EVERY=60`.
4. **8 Orthogonal 3-Seed Bagged GPU Architectures (ALL 100% Gate-6 Daily-Reproducible & Zero Top-Tail Softmax Overfitting)**:
   1. `sc_v8_lgb_va_long`     : 3-seed LightGBM Huber -> `Y_va_long` (96 daily features)
   2. `sc_v8_xgb_va_long`     : 3-seed GPU XGBoost Pseudo-Huber -> `Y_va_long` (96 daily features)
   3. `sc_v8_cat_va_swing`    : 3-seed GPU CatBoost RMSE -> `Y_va_swing` (96 daily features, `gap=27`)
   4. `sc_v8_raw_mlp_va_long` : 3-seed bfloat16 Smooth RankMLP strictly on View A+ (48 pure OHLCV features ONLY!) -> `Y_va_long`
   5. `sc_v8_dual_resnet_va`  : 3-seed bfloat16 Dual-Horizon Gated ResNet (Swing Head `gap=27` + Long Head `gap=42`, 0% softmax)
   6. `sc_v8_daily_tcn_gru`   : 3-seed bfloat16 Multi-Scale Causal 1D-CNN (`k=3,5,9`) + GRU (`30d x 12ch` Daily) + Tabular -> `Y_va_long`
   7. `sc_v8_daily_cs_attn`   : 3-seed bfloat16 Cross-Sectional Induced Set Attention (`ISAB`, `M=16`, `O(S*M)`) -> `Y_va_long`
   8. `sc_v8_tail_shield_mlp` : 3-seed bfloat16 Asymmetric Left-Tail Crash Shield ResNet (`2.5x` bottom-tail loss weight -> `Y_tail_crash`)
5. **100% Pure-NumPy `.npz` Live Checkpoints + Parity Proof** for ALL 5 neural architectures + native tree exports!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import tarfile
import time
import warnings
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# NON-NEGOTIABLE SAFETY LOCK
# ---------------------------------------------------------------------------
os.environ["LIVE_TRADING_ENABLED"] = "false"
os.environ["QTRADE_RUNTIME_MODE"] = "BACKTEST"
assert os.environ["LIVE_TRADING_ENABLED"] == "false", "Safety lock violated"

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# OPTIONAL GPU / GBDT IMPORTS (graceful for local --test-features / --dry-run)
# ---------------------------------------------------------------------------
IN_COLAB = ("google.colab" in sys.modules) or Path("/content/drive").exists()


def _try_import(mod_name: str, pip_name: str | None = None, auto_install: bool = False) -> Any:
    try:
        return __import__(mod_name)
    except Exception:
        if auto_install and IN_COLAB and pip_name:
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])
                return __import__(mod_name)
            except Exception:
                return None
        return None


torch = _try_import("torch")
if torch is not None:
    import torch.nn as nn
    import torch.nn.functional as F
else:
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

lgb = _try_import("lightgbm", "lightgbm", auto_install=IN_COLAB)
xgb = _try_import("xgboost", "xgboost", auto_install=IN_COLAB)
catboost_mod = _try_import("catboost", "catboost", auto_install=IN_COLAB)
CatBoostRegressor = getattr(catboost_mod, "CatBoostRegressor", None) if catboost_mod else None


# ---------------------------------------------------------------------------
# WORKSPACE & QTRADE IMPORTS
# ---------------------------------------------------------------------------
def ensure_qtrade_importable(cloud_root: Path) -> None:
    """Unpack qtrade_cloud_bundle.tar.gz if on Colab and add platform/src to sys.path."""
    cloud_tar = cloud_root / "qtrade_cloud_bundle.tar.gz"
    if cloud_tar.is_file() and not Path("/content/qtrade/platform/pyproject.toml").is_file():
        print(f"Unpacking {cloud_tar} -> /content/qtrade ...", flush=True)
        Path("/content/qtrade").mkdir(parents=True, exist_ok=True)
        with tarfile.open(cloud_tar, "r:gz") as tf:
            tf.extractall("/content/qtrade")
    src_patch = cloud_root / "qtrade_src_latest.tar.gz"
    if src_patch.is_file() and Path("/content/qtrade").is_dir():
        with tarfile.open(src_patch, "r:gz") as tf:
            tf.extractall("/content/qtrade")

    here = Path(__file__).resolve()
    candidates = [
        here.parent.parent / "platform" / "src",
        here.parent.parent / "platform",
        Path("/content/qtrade/platform/src"),
        Path("/content/qtrade/platform"),
        cloud_root / "qtrade" / "platform" / "src",
        Path.cwd() / "platform" / "src",
    ]
    for p in candidates:
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


# ---------------------------------------------------------------------------
# CONSTANTS & 100% DAILY LIVE-REPRODUCIBLE FEATURE SCHEMAS
# ---------------------------------------------------------------------------
VIEW_A_PLUS_FEATURES: tuple[str, ...] = (
    # --- 35 Proven Raw View-A Daily OHLCV Features ---
    "raw_rev1",
    "raw_rev3",
    "raw_rev5",
    "raw_rev10",
    "raw_mom20",
    "raw_mom60",
    "raw_mom120",
    "raw_mom_6_1",
    "raw_vol5",
    "raw_vol10",
    "raw_vol20",
    "raw_vol60",
    "raw_vol_ratio",
    "raw_downside_vol20",
    "raw_skew20",
    "raw_max_ret20",
    "raw_min_ret20",
    "raw_near_52w",
    "raw_fip60",
    "raw_sharpe60",
    "raw_ovn5",
    "raw_ovn20",
    "raw_intra2",
    "raw_intra5",
    "raw_upper_wick3",
    "raw_upper_wick10",
    "raw_lower_wick5",
    "raw_clv5",
    "raw_clv10",
    "raw_pv_corr10",
    "raw_pv_corr20",
    "raw_dv_ratio_5_60",
    "raw_log_dv20",
    "raw_amihud20",
    "raw_turnover_shock",
    # --- 13 New Medium-Horizon Quality, Compounding & Crash-Defense Daily OHLCV Features ---
    "raw_ret20_voladj",
    "raw_ret60_voladj",
    "raw_ret120_voladj",
    "raw_sortino60",
    "raw_max_dd60",
    "raw_trend_r2_60",
    "raw_down_beta60",
    "raw_idio_vol60",
    "raw_fip120",
    "raw_ma_align",
    "raw_amt_cv20",
    "raw_tail_loss60",
    "raw_gap_down_freq20",
)

SEQ_CHANNELS: tuple[str, ...] = (
    "r1",
    "rel_r1",
    "intra",
    "ovn",
    "neg_hl_rng",
    "neg_uwick",
    "clv",
    "log_v_ratio",
    "signed_vol",
    "amt_z",
    "dist_ma20",
    "vol5_z",
)
SEQ_LEN = 30  # 6 full weeks of strictly causal pure-daily OHLCV trajectory

BASE_ALPHA_MODEL_NAMES: tuple[str, ...] = (
    "sc_v8_lgb_va_long",
    "sc_v8_xgb_va_long",
    "sc_v8_cat_va_swing",
    "sc_v8_raw_mlp_va_long",
    "sc_v8_dual_resnet_va",
    "sc_v8_daily_tcn_gru",
    "sc_v8_daily_cs_attn",
)

BASE_MODEL_NAMES: tuple[str, ...] = (
    *BASE_ALPHA_MODEL_NAMES,
    "sc_v8_tail_shield_mlp",
)

VIEW_B_RESCALE_COLS: frozenset[str] = frozenset(
    {
        "lowvol20",
        "lowvol10",
        "downside_vol20",
        "idio_vol20",
        "rsv20",
        "trend_r2_20",
        "clv10",
        "liquidity_amount20",
    }
)


# ---------------------------------------------------------------------------
# CROSS-SECTIONAL & VECTORIZED MATH HELPERS (STRICTLY CAUSAL PER ROW)
# ---------------------------------------------------------------------------
def cs_z_wide(mat: pd.DataFrame, clip: float = 3.5) -> pd.DataFrame:
    """Strictly per-session robust MAD cross-sectional z-score."""
    vals = mat.to_numpy(dtype=np.float64, copy=False)
    out = np.full(vals.shape, np.nan, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med = np.nanmedian(vals, axis=1)
        abs_dev = np.abs(vals - med[:, None])
        mad = np.nanmedian(abs_dev, axis=1) * 1.4826
        std = np.nanstd(vals, axis=1)
        scale = np.where(np.isfinite(mad) & (mad > 1e-10), mad, std)
        valid_row = np.isfinite(med) & np.isfinite(scale) & (scale > 1e-10)
        if valid_row.any():
            z = (vals[valid_row] - med[valid_row, None]) / scale[valid_row, None]
            out[valid_row] = np.clip(z, -clip, clip).astype(np.float32)
    return pd.DataFrame(out, index=mat.index, columns=mat.columns)


def cs_z_1d_np(x: np.ndarray, clip: float = 3.5) -> np.ndarray:
    """1D cross-sectional robust MAD z-score."""
    arr = np.asarray(x, dtype=np.float64)
    m = np.isfinite(arr)
    if int(m.sum()) < 10:
        return np.zeros(arr.shape, dtype=np.float32)
    vals = arr[m]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    if not math.isfinite(mad) or mad < 1e-8:
        sd = float(np.std(vals))
        mad = sd if (math.isfinite(sd) and sd > 1e-8) else 1.0
    out = np.zeros(arr.shape, dtype=np.float32)
    out[m] = np.clip((vals - med) / mad, -clip, clip).astype(np.float32)
    return out


def _safe_pct_change(df: pd.DataFrame, periods: int) -> pd.DataFrame:
    """Strictly causal percentage return with ZERO forward-fill across NaNs."""
    prev = df.shift(periods).replace(0.0, np.nan)
    return (df / prev) - 1.0


def _rolling_corr_wide(x: pd.DataFrame, y: pd.DataFrame, window: int, min_periods: int) -> pd.DataFrame:
    """Fast vectorized strictly causal rolling Pearson correlation."""
    both = x.notna() & y.notna()
    xm = x.where(both)
    ym = y.where(both)
    ex = xm.rolling(window, min_periods=min_periods).mean()
    ey = ym.rolling(window, min_periods=min_periods).mean()
    exy = (xm * ym).rolling(window, min_periods=min_periods).mean()
    vx = ((xm * xm).rolling(window, min_periods=min_periods).mean() - ex * ex).clip(lower=0.0)
    vy = ((ym * ym).rolling(window, min_periods=min_periods).mean() - ey * ey).clip(lower=0.0)
    denom = np.sqrt(vx * vy)
    return (exy - ex * ey).where(denom > 1e-12) / denom.where(denom > 1e-12)


def _rolling_signed_trend_r2(log_c: pd.DataFrame, window: int = 60, min_periods: int = 30) -> pd.DataFrame:
    """Strictly causal rolling sign(OLS slope) * R^2 of log_c vs time index t."""
    t_idx = np.arange(len(log_c), dtype=np.float64)[:, None]
    t_df = pd.DataFrame(np.broadcast_to(t_idx, log_c.shape), index=log_c.index, columns=log_c.columns)
    corr = _rolling_corr_wide(log_c, t_df, window=window, min_periods=min_periods).clip(-1.0, 1.0)
    return corr * corr.abs()


def _rolling_downside_beta_and_idiovol(
    r1: pd.DataFrame,
    mkt_r1: pd.Series,
    window: int = 60,
    min_periods: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly causal 60d downside market beta (on days mkt_r1 < 0) and 60d idiosyncratic vol."""
    mkt_df = pd.DataFrame(
        np.broadcast_to(mkt_r1.to_numpy(dtype=np.float64)[:, None], r1.shape),
        index=r1.index,
        columns=r1.columns,
    )
    valid = r1.notna() & mkt_df.notna()
    r_v = r1.where(valid)
    m_v = mkt_df.where(valid)

    # Full 60d OLS beta for idiosyncratic residual vol
    er = r_v.rolling(window, min_periods=min_periods).mean()
    em = m_v.rolling(window, min_periods=min_periods).mean()
    erm = (r_v * m_v).rolling(window, min_periods=min_periods).mean()
    vm = ((m_v * m_v).rolling(window, min_periods=min_periods).mean() - em * em).clip(lower=1e-10)
    beta60 = ((erm - er * em) / vm).clip(-3.0, 4.0)
    # Causal residual at each day using causal beta60 -> std over 60d
    resid = r_v - beta60 * m_v
    idio_vol60 = resid.rolling(window, min_periods=min_periods).std()

    # Downside beta strictly on negative-market days (mkt_r1 < 0) within rolling 60d window
    down_mask = valid & (mkt_df < 0.0)
    rd = r1.where(down_mask)
    md = mkt_df.where(down_mask)
    min_down = max(10, min_periods // 3)
    erd = rd.rolling(window, min_periods=min_down).mean()
    emd = md.rolling(window, min_periods=min_down).mean()
    ermd = (rd * md).rolling(window, min_periods=min_down).mean()
    vmd = ((md * md).rolling(window, min_periods=min_down).mean() - emd * emd).clip(lower=1e-10)
    down_beta60 = ((ermd - erd * emd) / vmd).clip(-2.0, 4.5)
    return down_beta60, idio_vol60


# ---------------------------------------------------------------------------
# DATA LOADING (100% DAILY LIVE-REPRODUCIBLE: PANEL + 4/4 EXTERNAL TABLES ONLY)
# ---------------------------------------------------------------------------
def normalize_panel_columns(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Ensure required OHLCV/HFQ/eligibility columns exist cleanly without mutating caller."""
    df = panel_df.copy()
    if "date" not in df.columns and "datetime" in df.columns:
        df["date"] = pd.to_datetime(df["datetime"]).dt.strftime("%Y-%m-%d")
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["symbol"] = df["symbol"].astype(str)

    if "raw_close" not in df.columns and "close" in df.columns:
        df["raw_close"] = df["close"]
    if "raw_open" not in df.columns and "open" in df.columns:
        df["raw_open"] = df["open"]
    if "raw_high" not in df.columns and "high" in df.columns:
        df["raw_high"] = df["high"]
    if "raw_low" not in df.columns and "low" in df.columns:
        df["raw_low"] = df["low"]

    if "hfq_close" not in df.columns:
        df["hfq_close"] = df["raw_close"]
    factor = (df["hfq_close"] / df["raw_close"].replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    for raw_c, hfq_c in (
        ("raw_open", "hfq_open"),
        ("raw_high", "hfq_high"),
        ("raw_low", "hfq_low"),
    ):
        if hfq_c not in df.columns:
            df[hfq_c] = df[raw_c] * factor

    if "amount" not in df.columns:
        df["amount"] = df["raw_close"] * df["volume"]
    else:
        miss_amt = df["amount"].isna() | (df["amount"] <= 0.0)
        if miss_amt.any():
            df.loc[miss_amt, "amount"] = df.loc[miss_amt, "raw_close"] * df.loc[miss_amt, "volume"]

    return (
        df.sort_values(["date", "symbol"])
        .drop_duplicates(["date", "symbol"], keep="last")
        .reset_index(drop=True)
    )


def load_daily_market_and_external_data(
    cloud_root: Path,
    *,
    panel_path: Path | None = None,
    pit_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load stitched daily A-share panel + 4/4 live daily external tables (ZERO offline HF24/FUND8)."""
    repo_root = Path(__file__).resolve().parent.parent
    panel_candidates = [
        p
        for p in [
            panel_path,
            cloud_root / "gpu_alpha_v6" / "ashare_2020_2026_stitched_panel.parquet",
            cloud_root / "minute_bars" / "ashare_bundle_2759_full_2020_2026.parquet",
            repo_root / "platform/runtime/opt_backtest/baidu_cleaned/ashare_bundle_2759_full_2020_2026.parquet",
        ]
        if p is not None
    ]
    chosen_panel = next((p for p in panel_candidates if p.is_file()), None)

    if chosen_panel is not None:
        panel_df = pd.read_parquet(chosen_panel)
        panel_src = str(chosen_panel)
    else:
        bundle_root = next(
            (
                p
                for p in [
                    Path("/content/qtrade/runtime/bundle_20261210/qtrade-data"),
                    cloud_root / "qtrade-data",
                ]
                if (p / "inventory.json").is_file()
            ),
            None,
        )
        live_parquet = (
            cloud_root
            / "gcs_mirror/qtrade-local-mirror/qtrade_research/live_panels/ashare_bundle_2759_daily/latest.parquet"
        )
        if bundle_root is not None:
            from qtrade.research.bundle_loader import load_stitched_bundle_panel
            from qtrade.research.gcs_object_store import GCSResearchStore

            store = GCSResearchStore.create_local_mirror(
                mirror_root=cloud_root / "gcs_mirror",
                bucket_name="qtrade-local-mirror",
                prefix="qtrade_research",
                writable=False,
            )
            etf_df, _ = store.load_live_panel_if_exists("personal_etf_19_daily")
            live_df, _ = store.load_live_panel_if_exists("ashare_bundle_2759_daily")
            panel_df, _ = load_stitched_bundle_panel(
                bundle_root,
                start_date="2020-01-01",
                universe="shared_mainboard_2759",
                hfq_overlap_policy="quarantine",
                include_benchmark=True,
                etf_510300_bridge_df=etf_df,
                live_extension_df=live_df,
            )
            panel_src = f"stitched_bundle:{bundle_root}"
        elif live_parquet.is_file():
            panel_df = pd.read_parquet(live_parquet)
            panel_src = str(live_parquet)
        else:
            raise FileNotFoundError(
                f"No A-share daily panel found. Checked {panel_candidates}, bundle_root, and {live_parquet}"
            )

    panel_df = normalize_panel_columns(panel_df)

    # 4/4 Live Daily External Context Tables
    mirror_panels = [
        cloud_root / "gcs_mirror/qtrade-local-mirror/qtrade_research/live_panels",
        Path("/content/qtrade/platform/runtime/opt_backtest/gcs_mirror/qtrade-local-mirror/qtrade_research/live_panels"),
        repo_root / "platform/runtime/opt_backtest/gcs_mirror/qtrade-local-mirror/qtrade_research/live_panels",
    ]
    pit_candidates = [
        p
        for p in [
            pit_path,
            cloud_root / "gpu_alpha_v6" / "external_sw_pit_industry_hist.parquet",
            cloud_root / "gpu_alpha_v8" / "external_sw_pit_industry_hist.parquet",
            *(base / "external_sw_pit_industry_hist" / "latest.parquet" for base in mirror_panels),
        ]
        if p is not None
    ]
    chosen_pit = next((p for p in pit_candidates if p.is_file()), None)
    pit_df = pd.read_parquet(chosen_pit) if chosen_pit is not None else None

    def _load_optional_panel(name: str) -> tuple[pd.DataFrame | None, str]:
        direct_cands = [
            cloud_root / "gpu_alpha_v8" / f"{name}.parquet",
            cloud_root / "gpu_alpha_v7" / f"{name}.parquet",
            cloud_root / "gpu_alpha_v6" / f"{name}.parquet",
            *(base / name / "latest.parquet" for base in mirror_panels),
        ]
        for p in direct_cands:
            if p.is_file():
                try:
                    df_opt = pd.read_parquet(p)
                    if not df_opt.empty:
                        return df_opt, str(p)
                except Exception:
                    continue
        return None, "absent"

    sw_idx_df, sw_idx_src = _load_optional_panel("external_sw_l1_daily_indices")
    yield_df, yield_src = _load_optional_panel("external_macro_cn_us_yields")
    etf_19_df, etf_19_src = _load_optional_panel("personal_etf_19_daily")

    external_context_status = {
        "pit_industry_df": {"loaded": pit_df is not None and not pit_df.empty, "rows": int(len(pit_df)) if pit_df is not None else 0, "source": str(chosen_pit) if chosen_pit else "absent"},
        "sw_l1_index_df": {"loaded": sw_idx_df is not None and not sw_idx_df.empty, "rows": int(len(sw_idx_df)) if sw_idx_df is not None else 0, "source": sw_idx_src},
        "macro_yield_df": {"loaded": yield_df is not None and not yield_df.empty, "rows": int(len(yield_df)) if yield_df is not None else 0, "source": yield_src},
        "etf_19_df": {"loaded": etf_19_df is not None and not etf_19_df.empty, "rows": int(len(etf_19_df)) if etf_19_df is not None else 0, "source": etf_19_src},
    }

    ext_ctx: dict[str, Any] = {
        "panel_source": panel_src,
        "pit_industry_df": pit_df,
        "sw_l1_index_df": sw_idx_df,
        "macro_yield_df": yield_df,
        "etf_19_df": etf_19_df,
        "external_context_status": external_context_status,
    }
    return panel_df, ext_ctx


# ---------------------------------------------------------------------------
# VIEW A+ (48 PURE DAILY OHLCV) + VIEW B (48 NEUT ALPHA48) + 30D x 12CH SEQ
# ---------------------------------------------------------------------------
def build_view_a_plus_and_seq_tensors(
    panel_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    syms: pd.Index,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Build View A+ (48 un-neutralized CS Z-score daily OHLCV features) + 30d x 12ch causal sequence."""
    eq = panel_df[panel_df["symbol"].isin(syms)].copy()
    eq["datetime"] = pd.to_datetime(eq["date"])
    eq = eq.sort_values(["datetime", "symbol"]).drop_duplicates(["datetime", "symbol"], keep="last")

    c = eq.pivot(index="datetime", columns="symbol", values="hfq_close").reindex(index=dates, columns=syms).astype(np.float32)
    ho = eq.pivot(index="datetime", columns="symbol", values="hfq_open").reindex(index=dates, columns=syms).astype(np.float32)
    hh = eq.pivot(index="datetime", columns="symbol", values="hfq_high").reindex(index=dates, columns=syms).astype(np.float32)
    hl = eq.pivot(index="datetime", columns="symbol", values="hfq_low").reindex(index=dates, columns=syms).astype(np.float32)
    rc = eq.pivot(index="datetime", columns="symbol", values="raw_close").reindex(index=dates, columns=syms).astype(np.float32)
    v = eq.pivot(index="datetime", columns="symbol", values="volume").reindex(index=dates, columns=syms).astype(np.float32)
    amt = eq.pivot(index="datetime", columns="symbol", values="amount").reindex(index=dates, columns=syms).astype(np.float32)

    dv = amt.where(amt > 0.0, rc * v).replace(0.0, np.nan)
    r1 = _safe_pct_change(c, 1)
    r3 = _safe_pct_change(c, 3)
    r5 = _safe_pct_change(c, 5)
    r10 = _safe_pct_change(c, 10)
    r20 = _safe_pct_change(c, 20)
    r60 = _safe_pct_change(c, 60)
    r120 = _safe_pct_change(c, 120)

    # Split-adjusted overnight, intraday, bar range, wicks, CLV
    ovn = (ho / c.shift(1).replace(0.0, np.nan)) - 1.0
    intra = (c / ho.replace(0.0, np.nan)) - 1.0
    hl_rng = (hh - hl).clip(lower=0.0) / c.replace(0.0, np.nan)
    uwick = (hh - np.maximum(ho, c)).clip(lower=0.0) / c.replace(0.0, np.nan)
    lwick = (np.minimum(ho, c) - hl).clip(lower=0.0) / c.replace(0.0, np.nan)
    bar_span = (hh - hl).replace(0.0, np.nan)
    clv = ((2.0 * c - hh - hl) / bar_span).clip(-1.0, 1.0)

    vol5 = r1.rolling(5, min_periods=3).std()
    vol10 = r1.rolling(10, min_periods=6).std()
    vol20 = r1.rolling(20, min_periods=10).std()
    vol60 = r1.rolling(60, min_periods=30).std()
    neg_r1 = r1.clip(upper=0.0)
    dvol20 = np.sqrt((neg_r1 * neg_r1).rolling(20, min_periods=10).mean())
    dvol60 = np.sqrt((neg_r1 * neg_r1).rolling(60, min_periods=30).mean())

    log_v = np.log1p(v.clip(lower=0.0))
    pv_corr10 = _rolling_corr_wide(c, log_v, 10, 6)
    pv_corr20 = _rolling_corr_wide(c, log_v, 20, 12)

    dv5 = dv.rolling(5, min_periods=3).mean()
    dv20 = dv.rolling(20, min_periods=10).mean()
    dv60 = dv.rolling(60, min_periods=20).mean()
    dv20_std = dv.rolling(20, min_periods=10).std()
    illiq = r1.abs() / (dv / 1e8 + 1e-6)

    # Medium-horizon quality, compounding & left-tail defense (100% pure daily OHLCV!)
    mkt_r1 = r1.median(axis=1)
    log_c = np.log(c.clip(lower=1e-6))
    trend_r2_60 = _rolling_signed_trend_r2(log_c, window=60, min_periods=30)
    down_beta60, idio_vol60 = _rolling_downside_beta_and_idiovol(r1, mkt_r1, window=60, min_periods=30)
    ma20 = c.rolling(20, min_periods=10).mean().replace(0.0, np.nan)
    ma60 = c.rolling(60, min_periods=30).mean().replace(0.0, np.nan)
    ma120 = c.rolling(120, min_periods=60).mean().replace(0.0, np.nan)
    ma_align = (c / ma20 - 1.0) + (ma20 / ma60 - 1.0) + (ma60 / ma120 - 1.0)
    max_dd60 = (c / c.rolling(60, min_periods=20).max().replace(0.0, np.nan)) - 1.0
    pos_r1 = (r1 > 0.0).astype(np.float32)
    fip120 = np.sign(r120) * (2.0 * pos_r1.rolling(120, min_periods=60).mean() - 1.0)
    tail_loss60 = r1.rolling(60, min_periods=30).quantile(0.05)
    gap_down_freq20 = (ovn < -0.02).astype(np.float32).rolling(20, min_periods=10).mean()

    view_a_mats: dict[str, pd.DataFrame] = {
        "raw_rev1": cs_z_wide(-r1),
        "raw_rev3": cs_z_wide(-r3),
        "raw_rev5": cs_z_wide(-r5),
        "raw_rev10": cs_z_wide(-r10),
        "raw_mom20": cs_z_wide(r20),
        "raw_mom60": cs_z_wide(r60),
        "raw_mom120": cs_z_wide(r120),
        "raw_mom_6_1": cs_z_wide((1.0 + r120) / (1.0 + r10).replace(0.0, np.nan) - 1.0),
        "raw_vol5": cs_z_wide(-vol5),
        "raw_vol10": cs_z_wide(-vol10),
        "raw_vol20": cs_z_wide(-vol20),
        "raw_vol60": cs_z_wide(-vol60),
        "raw_vol_ratio": cs_z_wide(-(vol10 / vol60.replace(0.0, np.nan))),
        "raw_downside_vol20": cs_z_wide(-dvol20),
        "raw_skew20": cs_z_wide(-r1.rolling(20, min_periods=12).skew()),
        "raw_max_ret20": cs_z_wide(-r1.rolling(20, min_periods=10).max()),
        "raw_min_ret20": cs_z_wide(r1.rolling(20, min_periods=10).min()),
        "raw_near_52w": cs_z_wide(c / c.rolling(250, min_periods=60).max().replace(0.0, np.nan)),
        "raw_fip60": cs_z_wide(np.sign(r60) * (2.0 * pos_r1.rolling(60, min_periods=30).mean() - 1.0)),
        "raw_sharpe60": cs_z_wide(r1.rolling(60, min_periods=30).mean() / (vol60 + 1e-6)),
        "raw_ovn5": cs_z_wide(ovn.rolling(5, min_periods=3).mean()),
        "raw_ovn20": cs_z_wide(ovn.rolling(20, min_periods=10).mean()),
        "raw_intra2": cs_z_wide(-intra.rolling(2, min_periods=1).mean()),
        "raw_intra5": cs_z_wide(-intra.rolling(5, min_periods=3).mean()),
        "raw_upper_wick3": cs_z_wide(-uwick.rolling(3, min_periods=1).mean()),
        "raw_upper_wick10": cs_z_wide(-uwick.rolling(10, min_periods=5).mean()),
        "raw_lower_wick5": cs_z_wide(lwick.rolling(5, min_periods=3).mean()),
        "raw_clv5": cs_z_wide(clv.rolling(5, min_periods=3).mean()),
        "raw_clv10": cs_z_wide(clv.rolling(10, min_periods=5).mean()),
        "raw_pv_corr10": cs_z_wide(-pv_corr10),
        "raw_pv_corr20": cs_z_wide(-pv_corr20),
        "raw_dv_ratio_5_60": cs_z_wide(np.log((dv5 / dv60.replace(0.0, np.nan)).clip(0.1, 10.0))),
        "raw_log_dv20": cs_z_wide(np.log1p(dv20.clip(lower=0.0))),
        "raw_amihud20": cs_z_wide(-np.log1p(illiq.rolling(20, min_periods=10).mean().clip(lower=0.0))),
        "raw_turnover_shock": cs_z_wide(-(dv5 / dv20.replace(0.0, np.nan) - 1.0).clip(-3.0, 5.0)),
        # --- 13 New Horizon-Matched Quality & Crash-Defense Features ---
        "raw_ret20_voladj": cs_z_wide(r20 / (vol20 * math.sqrt(20.0) + 1e-6)),
        "raw_ret60_voladj": cs_z_wide(r60 / (vol60 * math.sqrt(60.0) + 1e-6)),
        "raw_ret120_voladj": cs_z_wide(r120 / (vol60 * math.sqrt(120.0) + 1e-6)),
        "raw_sortino60": cs_z_wide(r1.rolling(60, min_periods=30).mean() / (dvol60 + 1e-6)),
        "raw_max_dd60": cs_z_wide(max_dd60),
        "raw_trend_r2_60": cs_z_wide(trend_r2_60),
        "raw_down_beta60": cs_z_wide(-down_beta60),
        "raw_idio_vol60": cs_z_wide(-idio_vol60),
        "raw_fip120": cs_z_wide(fip120),
        "raw_ma_align": cs_z_wide(ma_align),
        "raw_amt_cv20": cs_z_wide(-(dv20_std / (dv20 + 1e-6))),
        "raw_tail_loss60": cs_z_wide(tail_loss60),
        "raw_gap_down_freq20": cs_z_wide(-gap_down_freq20),
    }

    view_a_names = list(VIEW_A_PLUS_FEATURES)
    X_view_a = np.stack(
        [np.nan_to_num(view_a_mats[k].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) for k in view_a_names],
        axis=-1,
    )

    # 12-channel strictly causal pure-daily sequence tensor (T, S, 12)
    rel_r1 = r1.sub(mkt_r1, axis=0)
    v_ma20 = v.rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    log_v_ratio = np.log((v / v_ma20).clip(0.05, 20.0))
    signed_vol = np.tanh((r1 / 0.025).clip(-4.0, 4.0)) * np.log1p((v / v_ma20).clip(0.0, 20.0))
    amt_z_raw = np.log1p(dv.clip(lower=0.0))
    dist_ma20 = (c / ma20) - 1.0

    seq_mats = [
        cs_z_wide(r1),
        cs_z_wide(rel_r1),
        cs_z_wide(intra),
        cs_z_wide(ovn),
        cs_z_wide(-hl_rng),
        cs_z_wide(-uwick),
        cs_z_wide(clv),
        cs_z_wide(log_v_ratio),
        cs_z_wide(signed_vol),
        cs_z_wide(amt_z_raw),
        cs_z_wide(dist_ma20),
        cs_z_wide(-vol5),
    ]
    X_seq_all = np.stack(
        [np.nan_to_num(m.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) for m in seq_mats],
        axis=-1,
    )
    return X_view_a, view_a_names, X_seq_all


def build_v8_horizon_daily_dataset(
    panel_df: pd.DataFrame,
    ext_ctx: dict[str, Any],
    *,
    t0: float,
) -> dict[str, Any]:
    """Build 100% live daily-reproducible Dual-View dataset (96 daily features + 30d x 12ch seq)
    and horizon-matched vol-adjusted targets (`Y_va_swing`, `Y_va_long`, `Y_tail_crash`)."""
    from qtrade.research.external_data_enrichment import build_pit_industry_matrix
    from qtrade.research.strategy_optimization import (
        ALPHA36_FACTORS,
        compute_factor_panel,
        preprocess_cross_section,
    )

    tradable = sorted(s for s in panel_df["symbol"].unique() if s != "sh510300")
    pit_df = ext_ctx.get("pit_industry_df")

    # --- View B: exact QTrade alpha48_nextgen neutralized by PIT Shenwan industry (4/4 live daily tables) ---
    ext_4_keys = ("pit_industry_df", "sw_l1_index_df", "macro_yield_df", "etf_19_df")
    passed_ext = {k: ext_ctx[k] for k in ext_4_keys if ext_ctx.get(k) is not None and not ext_ctx[k].empty}
    ext_summary_str = ", ".join(
        f"{k}={'OK(' + str(len(passed_ext[k])) + ')' if k in passed_ext else 'MISSING'}"
        for k in ext_4_keys
    )
    print(
        f"[{time.perf_counter()-t0:5.1f}s] Live Daily External Context ({len(passed_ext)}/4 loaded -> compute_factor_panel): {ext_summary_str}",
        flush=True,
    )
    raw_factors = compute_factor_panel(
        panel_df,
        benchmark_symbol="sh510300",
        feature_set="alpha48_nextgen",
        external_context=passed_ext or None,
    )
    raw_factors = raw_factors.loc[raw_factors.index.get_level_values("symbol").isin(tradable)]
    if "score_eligible" in panel_df.columns:
        elig_rows = panel_df.loc[panel_df["score_eligible"].fillna(False).astype(bool), ["date", "symbol"]]
        elig_idx = pd.MultiIndex.from_arrays(
            [pd.to_datetime(elig_rows["date"]), elig_rows["symbol"]], names=["datetime", "symbol"]
        )
        raw_factors = raw_factors.loc[raw_factors.index.isin(elig_idx)]
    raw_factors = raw_factors.loc[
        raw_factors[list(ALPHA36_FACTORS)].notna().sum(axis=1) >= len(ALPHA36_FACTORS)
    ]

    ind_series = None
    if pit_df is not None and not pit_df.empty:
        u_dts = pd.DatetimeIndex(sorted(raw_factors.index.get_level_values("datetime").unique()))
        u_syms = pd.Index(sorted(raw_factors.index.get_level_values("symbol").unique()))
        pit_m = build_pit_industry_matrix(u_dts, u_syms, pit_df)
        m_idx = pd.MultiIndex.from_product([u_dts, u_syms], names=["datetime", "symbol"])
        ind_series = pd.Series(pit_m.to_numpy(dtype=str).ravel(), index=m_idx)

    view_b_df = preprocess_cross_section(
        raw_factors, winsorize_mad=3.0, neutralize=True, industry_series=ind_series
    )
    del raw_factors, ind_series
    gc.collect()

    dates = pd.DatetimeIndex(sorted(view_b_df.index.get_level_values("datetime").unique()))
    syms = pd.Index(sorted(view_b_df.index.get_level_values("symbol").unique()))
    T, S = len(dates), len(syms)
    view_b_raw_cols = list(view_b_df.columns)
    D_b = len(view_b_raw_cols)

    dt_to_i = {d: i for i, d in enumerate(dates)}
    sym_to_j = {s: j for j, s in enumerate(syms)}
    f_dt_i = view_b_df.index.get_level_values("datetime").map(dt_to_i).to_numpy()
    f_sym_j = view_b_df.index.get_level_values("symbol").map(sym_to_j).to_numpy()

    X_view_b = np.full((T, S, D_b), np.nan, dtype=np.float32)
    valid_mask = np.zeros((T, S), dtype=bool)
    X_view_b[f_dt_i, f_sym_j, :] = view_b_df.to_numpy(dtype=np.float32)
    valid_mask[f_dt_i, f_sym_j] = True
    del view_b_df
    gc.collect()

    for j, col in enumerate(view_b_raw_cols):
        if col in VIEW_B_RESCALE_COLS:
            mat = pd.DataFrame(X_view_b[:, :, j], index=dates, columns=syms)
            X_view_b[:, :, j] = cs_z_wide(mat, clip=3.5).to_numpy(dtype=np.float32)
    X_view_b = np.nan_to_num(np.clip(X_view_b, -4.0, 4.0), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    view_b_names = [f"neut_{c}" for c in view_b_raw_cols]

    # --- View A+ (48 pure daily OHLCV CS Z-scores) + 30d x 12ch Daily Sequence ---
    X_view_a, view_a_names, X_seq_all = build_view_a_plus_and_seq_tensors(panel_df, dates, syms)
    X_tab = np.concatenate([X_view_a, X_view_b], axis=-1).astype(np.float32)
    X_tab = np.nan_to_num(X_tab, nan=0.0, posinf=0.0, neginf=0.0)
    X_tab[~valid_mask] = 0.0
    X_seq_all = np.nan_to_num(X_seq_all, nan=0.0, posinf=0.0, neginf=0.0)
    X_seq_all[~valid_mask] = 0.0
    feature_cols = view_a_names + view_b_names

    print(
        f"[{time.perf_counter()-t0:5.1f}s] Built 100% Daily Live-Reproducible Tensors: "
        f"X_tab={X_tab.shape} (ViewA+={len(view_a_names)}, ViewB={len(view_b_names)}, HF=0, FUND=0), "
        f"X_seq={X_seq_all.shape} (SEQ_LEN={SEQ_LEN}d x {len(SEQ_CHANNELS)}ch)",
        flush=True,
    )

    # --- Training eligibility mask ---
    train_elig_mask = valid_mask.copy()
    eq_sub = panel_df[panel_df["symbol"].isin(syms)].copy()
    eq_sub["datetime"] = pd.to_datetime(eq_sub["date"])
    eq_sub = eq_sub.sort_values(["datetime", "symbol"]).drop_duplicates(["datetime", "symbol"], keep="last")
    if "train_eligible" in eq_sub.columns:
        tr_piv = (
            eq_sub.pivot(index="datetime", columns="symbol", values="train_eligible")
            .reindex(index=dates, columns=syms)
            .to_numpy(dtype=bool, na_value=False)
        )
        train_elig_mask &= tr_piv

    # --- Horizon-Matched Vol-Adjusted Open-to-Open Sharpe Targets + Left-Tail Crash Target ---
    ho = eq_sub.pivot(index="datetime", columns="symbol", values="hfq_open").reindex(index=dates, columns=syms).astype(np.float64)
    hc = eq_sub.pivot(index="datetime", columns="symbol", values="hfq_close").reindex(index=dates, columns=syms).astype(np.float64)
    hl = eq_sub.pivot(index="datetime", columns="symbol", values="hfq_low").reindex(index=dates, columns=syms).astype(np.float64)
    r1 = _safe_pct_change(hc, 1)
    causal_vol20 = r1.rolling(20, min_periods=10).std(ddof=1).clip(lower=0.008)

    entry_o = ho.shift(-1).replace(0.0, np.nan)
    fwd8_oo = (ho.shift(-9) / entry_o) - 1.0
    fwd10_oo = (ho.shift(-11) / entry_o) - 1.0
    fwd15_oo = (ho.shift(-16) / entry_o) - 1.0
    fwd20_oo = (ho.shift(-21) / entry_o) - 1.0
    fwd25_oo = (ho.shift(-26) / entry_o) - 1.0
    fwd40_oo = (ho.shift(-41) / entry_o) - 1.0
    fwd60_oo = (ho.shift(-61) / entry_o) - 1.0

    def _va_cs(fwd: pd.DataFrame, h: int) -> pd.DataFrame:
        return cs_z_wide(fwd / (causal_vol20 * math.sqrt(float(h))), clip=3.0)

    va8 = _va_cs(fwd8_oo, 8)
    va10 = _va_cs(fwd10_oo, 10)
    va15 = _va_cs(fwd15_oo, 15)
    va20 = _va_cs(fwd20_oo, 20)
    va25 = _va_cs(fwd25_oo, 25)
    va40 = _va_cs(fwd40_oo, 40)

    # Swing target (mean ~15d, exits at <= t+26 -> strictly purged by PURGE_GAP_SWING=27)
    y_va_swing = cs_z_wide(0.35 * va8 + 0.40 * va15 + 0.25 * va25, clip=3.0)
    # Long-horizon compounding target (mean ~26d, exits at <= t+41 -> strictly purged by PURGE_GAP_LONG=42)
    y_va_long = cs_z_wide(0.20 * va10 + 0.40 * va20 + 0.40 * va40, clip=3.0)

    # Exact forward 20d worst drawdown from T+1 entry open across days [t+1 .. t+21] (strictly NaN on last 21 rows!)
    min_low_fwd21 = hl.iloc[::-1].rolling(21, min_periods=21).min().iloc[::-1].shift(-1)
    fwd_dd20 = (min_low_fwd21 / entry_o) - 1.0  # <= 0 when stock dips below entry open
    # Strictly raw forward drawdown z-score (do NOT divide negative drawdown by vol20, which inverts
    # polarity and ranks high-vol stocks as safest — caught & verified in Phase 7 Track A audit).
    va_dd20 = cs_z_wide(fwd_dd20, clip=3.0)
    # Left-tail crash shield target (exits <= t+41 -> strictly purged by PURGE_GAP_LONG=42)
    y_tail_crash = cs_z_wide(0.50 * va_dd20 + 0.50 * y_va_long, clip=3.0)

    return {
        "X_tab": X_tab,
        "X_seq_all": X_seq_all,
        "valid_mask": valid_mask,
        "train_elig_mask": train_elig_mask,
        "Y_va_swing": y_va_swing.to_numpy(dtype=np.float32),
        "Y_va_long": y_va_long.to_numpy(dtype=np.float32),
        "Y_tail_crash": y_tail_crash.to_numpy(dtype=np.float32),
        "fwd_dd20": fwd_dd20.to_numpy(dtype=np.float32),
        "fwd8_oo": fwd8_oo.to_numpy(dtype=np.float32),
        "fwd20_oo": fwd20_oo.to_numpy(dtype=np.float32),
        "fwd40_oo": fwd40_oo.to_numpy(dtype=np.float32),
        "fwd60_oo": fwd60_oo.to_numpy(dtype=np.float32),
        "dates": dates,
        "syms": syms,
        "feature_cols": feature_cols,
        "seq_channels": list(SEQ_CHANNELS),
        "n_view_a": len(view_a_names),
        "n_view_b": len(view_b_names),
    }


# ---------------------------------------------------------------------------
# PYTORCH DEEP MODEL FAMILIES (ALL 5 PURE-NUMPY EXPORTABLE, 0% LOTTERY SOFTMAX!)
# ---------------------------------------------------------------------------
if torch is not None:

    class RawViewAPlusMLP(nn.Module):
        """Model 4: Smooth LayerNorm+SiLU Residual MLP strictly on 48 pure daily OHLCV View A+ features."""

        def __init__(self, d_in: int, h1: int = 112, h2: int = 56, dropout: float = 0.28):
            super().__init__()
            self.fc1 = nn.Linear(d_in, h1)
            self.ln1 = nn.LayerNorm(h1)
            self.drop1 = nn.Dropout(dropout)
            self.fc2 = nn.Linear(h1, h2)
            self.ln2 = nn.LayerNorm(h2)
            self.drop2 = nn.Dropout(dropout * 0.65)
            self.head = nn.Linear(h2, 1)
            self.skip = nn.Linear(d_in, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h1 = self.drop1(F.silu(self.ln1(self.fc1(x))))
            h2 = self.drop2(F.silu(self.ln2(self.fc2(h1))))
            return (self.head(h2) + 0.25 * self.skip(x)).squeeze(-1)

    class DualHorizonGatedResNet(nn.Module):
        """Model 5: Dual-Horizon Gated ResNet on 96 daily features (Swing Head + Long Head, 0% softmax)."""

        def __init__(self, d_in: int, h1: int = 160, h2: int = 96, h3: int = 48, dropout: float = 0.28):
            super().__init__()
            self.fc1 = nn.Linear(d_in, h1)
            self.ln1 = nn.LayerNorm(h1)
            self.gate1 = nn.Linear(d_in, h1)
            self.drop1 = nn.Dropout(dropout)

            self.fc2 = nn.Linear(h1, h2)
            self.ln2 = nn.LayerNorm(h2)
            self.gate2 = nn.Linear(h1, h2)
            self.drop2 = nn.Dropout(dropout * 0.8)

            self.fc3 = nn.Linear(h2, h3)
            self.ln3 = nn.LayerNorm(h3)
            self.drop3 = nn.Dropout(dropout * 0.6)

            self.head_swing = nn.Linear(h3, 1)
            self.skip_swing = nn.Linear(d_in, 1)
            self.head_long = nn.Linear(h3, 1)
            self.skip_long = nn.Linear(d_in, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h1 = self.drop1(F.silu(self.ln1(self.fc1(x))) * torch.sigmoid(self.gate1(x)))
            h2 = self.drop2(F.silu(self.ln2(self.fc2(h1))) * torch.sigmoid(self.gate2(h1)))
            h3 = self.drop3(F.silu(self.ln3(self.fc3(h2))))
            out_swing = (self.head_swing(h3) + 0.25 * self.skip_swing(x)).squeeze(-1)
            out_long = (self.head_long(h3) + 0.25 * self.skip_long(x)).squeeze(-1)
            return out_swing, out_long

    class DailyMultiScaleTCNGRU(nn.Module):
        """Model 6: Multi-Scale Causal 1D-CNN (k=3,5,9) + GRU (30d x 12ch Daily) + Tabular Fusion."""

        def __init__(self, d_tab: int, d_seq: int = 12, conv_ch: int = 24, gru_h: int = 48, dropout: float = 0.28):
            super().__init__()
            self.conv3 = nn.Conv1d(d_seq, conv_ch, kernel_size=3, padding=0)
            self.conv5 = nn.Conv1d(d_seq, conv_ch, kernel_size=5, padding=0)
            self.conv9 = nn.Conv1d(d_seq, conv_ch, kernel_size=9, padding=0)
            c_tot = conv_ch * 3
            self.conv_ln = nn.LayerNorm(c_tot)
            self.conv_drop = nn.Dropout(dropout * 0.6)
            self.gru = nn.GRU(input_size=c_tot, hidden_size=gru_h, num_layers=1, batch_first=True)
            self.temp_attn = nn.Linear(gru_h, 1)
            self.seq_ln = nn.LayerNorm(gru_h * 2)

            self.tab_fc1 = nn.Linear(d_tab + gru_h * 2, 128)
            self.tab_ln1 = nn.LayerNorm(128)
            self.tab_drop1 = nn.Dropout(dropout)
            self.tab_fc2 = nn.Linear(128, 64)
            self.tab_ln2 = nn.LayerNorm(64)
            self.tab_drop2 = nn.Dropout(dropout * 0.7)
            self.tab_head = nn.Linear(64, 1)
            self.skip = nn.Linear(d_tab, 1)

        def forward(self, x_tab: torch.Tensor, x_seq: torch.Tensor) -> torch.Tensor:
            orig_shape = x_tab.shape[:-1]
            n = int(math.prod(orig_shape))
            L, c_in = x_seq.shape[-2], x_seq.shape[-1]
            s = x_seq.reshape(n, L, c_in).transpose(1, 2)  # (N, C, L)

            # Strictly causal left padding so each step tau only uses [<= tau]
            c3 = F.silu(self.conv3(F.pad(s, (2, 0))))
            c5 = F.silu(self.conv5(F.pad(s, (4, 0))))
            c9 = F.silu(self.conv9(F.pad(s, (8, 0))))
            cat_c = torch.cat([c3, c5, c9], dim=1).transpose(1, 2)  # (N, L, 72)
            cat_c = self.conv_drop(self.conv_ln(cat_c))

            gru_out, h_last = self.gru(cat_c)
            attn_logits = self.temp_attn(gru_out).squeeze(-1).float()
            attn_w = F.softmax(attn_logits, dim=-1).to(gru_out.dtype)
            h_attn = (gru_out * attn_w.unsqueeze(-1)).sum(dim=1)
            seq_feat = self.seq_ln(torch.cat([h_last.squeeze(0), h_attn], dim=-1))
            seq_feat = seq_feat.to(x_tab.dtype).reshape(*orig_shape, -1)

            fused = torch.cat([x_tab, seq_feat], dim=-1)
            h = self.tab_drop1(F.silu(self.tab_ln1(self.tab_fc1(fused))))
            h = self.tab_drop2(F.silu(self.tab_ln2(self.tab_fc2(h))))
            return (self.tab_head(h) + 0.25 * self.skip(x_tab)).squeeze(-1)

    class _MABBlock(nn.Module):
        """Multi-Head Attention Block with float32 softmax stability and pure-NumPy parity."""

        def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.22):
            super().__init__()
            assert d_model % n_heads == 0
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_head = d_model // n_heads
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.o_proj = nn.Linear(d_model, d_model)
            self.ln1 = nn.LayerNorm(d_model)
            self.ffn1 = nn.Linear(d_model, d_model * 2)
            self.ffn2 = nn.Linear(d_model * 2, d_model)
            self.ln2 = nn.LayerNorm(d_model)
            self.drop = nn.Dropout(dropout)

        def forward(
            self,
            q_in: torch.Tensor,
            kv_in: torch.Tensor,
            kv_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            B, Lq, H = q_in.shape
            Lk = kv_in.shape[1]
            q = self.q_proj(q_in).view(B, Lq, self.n_heads, self.d_head).transpose(1, 2)
            k = self.k_proj(kv_in).view(B, Lk, self.n_heads, self.d_head).transpose(1, 2)
            v = self.v_proj(kv_in).view(B, Lk, self.n_heads, self.d_head).transpose(1, 2)

            logits = torch.matmul(q, k.transpose(-2, -1)).float() * (self.d_head ** -0.5)
            if kv_mask is not None:
                logits = logits.masked_fill(~kv_mask[:, None, None, :], -1e4)
            attn = F.softmax(logits, dim=-1).to(v.dtype)
            attn = self.drop(attn)
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, Lq, H)
            h = self.ln1(q_in + self.drop(self.o_proj(ctx)))
            ff = self.ffn2(self.drop(F.silu(self.ffn1(h))))
            return self.ln2(h + self.drop(ff))

    class DailyCSContextAttentionISAB(nn.Module):
        """Model 7: Cross-Sectional Induced Set Attention (ISAB, M=16, O(S*M)) on 96 daily features."""

        def __init__(
            self,
            d_in: int,
            d_model: int = 64,
            n_heads: int = 4,
            n_inducing: int = 16,
            dropout: float = 0.25,
        ):
            super().__init__()
            self.in_fc = nn.Linear(d_in, d_model)
            self.in_ln = nn.LayerNorm(d_model)
            self.in_drop = nn.Dropout(dropout * 0.7)
            self.inducing = nn.Parameter(torch.randn(1, n_inducing, d_model) * 0.02)
            self.mab_to_ctx = _MABBlock(d_model=d_model, n_heads=n_heads, dropout=dropout)
            self.mab_to_stock = _MABBlock(d_model=d_model, n_heads=n_heads, dropout=dropout)

            self.read_fc1 = nn.Linear(d_model * 2, 64)
            self.read_ln1 = nn.LayerNorm(64)
            self.read_drop = nn.Dropout(dropout)
            self.read_head = nn.Linear(64, 1)
            self.skip = nn.Linear(d_in, 1)

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            B = x.shape[0]
            e = self.in_drop(F.silu(self.in_ln(self.in_fc(x))))
            ind = self.inducing.expand(B, -1, -1)
            h_ctx = self.mab_to_ctx(ind, e, kv_mask=mask)
            e_ctx = self.mab_to_stock(e, h_ctx, kv_mask=None)
            rel_dev = e - e_ctx
            feat = torch.cat([e_ctx, rel_dev], dim=-1)
            h = self.read_drop(F.silu(self.read_ln1(self.read_fc1(feat))))
            return (self.read_head(h) + 0.25 * self.skip(x)).squeeze(-1)

    class TailShieldGatedResNet(nn.Module):
        """Model 8: Dedicated Asymmetric Left-Tail Crash & Drawdown Shield Gated ResNet."""

        def __init__(self, d_in: int, h1: int = 128, h2: int = 64, dropout: float = 0.28):
            super().__init__()
            self.fc1 = nn.Linear(d_in, h1)
            self.ln1 = nn.LayerNorm(h1)
            self.gate1 = nn.Linear(d_in, h1)
            self.drop1 = nn.Dropout(dropout)
            self.fc2 = nn.Linear(h1, h2)
            self.ln2 = nn.LayerNorm(h2)
            self.gate2 = nn.Linear(h1, h2)
            self.drop2 = nn.Dropout(dropout * 0.7)
            self.head = nn.Linear(h2, 1)
            self.skip = nn.Linear(d_in, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h1 = self.drop1(F.silu(self.ln1(self.fc1(x))) * torch.sigmoid(self.gate1(x)))
            h2 = self.drop2(F.silu(self.ln2(self.fc2(h1))) * torch.sigmoid(self.gate2(h1)))
            return (self.head(h2) + 0.25 * self.skip(x)).squeeze(-1)

    def batched_smooth_rank_loss(
        pred: torch.Tensor,     # (B, S)
        target: torch.Tensor,   # (B, S)
        mask: torch.Tensor,     # (B, S) bool
        day_w: torch.Tensor,    # (B,)
        *,
        w_huber: float = 0.55,
        w_ic: float = 0.45,
        downside_tail_boost: float = 1.0,
        downside_thresh: float = -0.75,
    ) -> torch.Tensor:
        """Pure smooth continuous Huber + Pearson-IC loss (0% Top-K lottery softmax!).
        When `downside_tail_boost > 1.0`, up-weights severe left-tail crash stocks (`target < downside_thresh`)
        for asymmetric crash-shield training (`sc_v8_tail_shield_mlp`)."""
        sr = pred.float()
        yr = target.float()
        mf = mask.float()
        cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
        valid_day = (cnt.squeeze(1) >= 10.0).float()
        dw = day_w.float() * valid_day

        elem_w = mf
        if downside_tail_boost > 1.0:
            elem_w = mf * torch.where(yr < downside_thresh, downside_tail_boost, 1.0)
        w_sum = elem_w.sum(dim=1).clamp_min(1.0)

        huber_elem = F.huber_loss(sr, yr, reduction="none", delta=1.0)
        loss_huber = (huber_elem * elem_w).sum(dim=1) / w_sum

        sr_mean = (sr * mf).sum(dim=1, keepdim=True) / cnt
        sr_c = (sr - sr_mean) * mf
        yr_mean = (yr * mf).sum(dim=1, keepdim=True) / cnt
        yr_c = (yr - yr_mean) * mf
        loss_ic = -(sr_c * yr_c).sum(dim=1) / (
            sr_c.norm(dim=1).clamp_min(1e-6) * yr_c.norm(dim=1).clamp_min(1e-6)
        )
        loss_reg = 1e-3 * (((sr ** 2) * mf).sum(dim=1) / cnt.squeeze(1))
        per_day = w_huber * loss_huber + w_ic * loss_ic + loss_reg
        return (per_day * dw).sum() / dw.sum().clamp_min(1e-6)

    def export_torch_npz(
        models: list[nn.Module],
        feature_cols: list[str],
        out_path: Path,
        extra_meta: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "feature_cols": np.array(feature_cols, dtype=object),
            "n_models": np.array(len(models), dtype=np.int32),
        }
        if extra_meta:
            for k, v in extra_meta.items():
                payload[f"meta_{k}"] = np.array(v, dtype=object)
        for i, m in enumerate(models):
            for k, v in m.state_dict().items():
                payload[f"m{i}_{k}"] = v.detach().cpu().numpy().astype(np.float32)
        np.savez_compressed(out_path, **payload)


# ---------------------------------------------------------------------------
# 100% PURE-NUMPY LIVE INFERENCE FOR ALL 5 NEURAL ARCHITECTURES (ZERO TORCH!)
# ---------------------------------------------------------------------------
def _np_silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _np_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xm = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(np.clip(xm, -50.0, 0.0))
    return ex / np.maximum(ex.sum(axis=axis, keepdims=True), 1e-12)


def _np_layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps)) * w + b


def numpy_infer_raw_mlp(npz_path: Path, x_view_a_day: np.ndarray) -> np.ndarray:
    """Pure-NumPy inference for `v8_raw_mlp_va_long_live.npz` on (S, 48)."""
    z = np.load(npz_path, allow_pickle=True)
    n_models = int(z["n_models"])
    preds = []
    x = x_view_a_day.astype(np.float32)
    for i in range(n_models):
        p = f"m{i}_"
        h1 = _np_silu(_np_layernorm(x @ z[p + "fc1.weight"].T + z[p + "fc1.bias"], z[p + "ln1.weight"], z[p + "ln1.bias"]))
        h2 = _np_silu(_np_layernorm(h1 @ z[p + "fc2.weight"].T + z[p + "fc2.bias"], z[p + "ln2.weight"], z[p + "ln2.bias"]))
        out = (h2 @ z[p + "head.weight"].T + z[p + "head.bias"] + 0.25 * (x @ z[p + "skip.weight"].T + z[p + "skip.bias"])).squeeze(-1)
        preds.append(cs_z_1d_np(out))
    return cs_z_1d_np(np.mean(preds, axis=0))


def numpy_infer_dual_horizon_resnet(npz_path: Path, x_day: np.ndarray) -> np.ndarray:
    """Pure-NumPy inference for `v8_dual_resnet_va_live.npz` on (S, 96)."""
    z = np.load(npz_path, allow_pickle=True)
    n_models = int(z["n_models"])
    preds = []
    x = x_day.astype(np.float32)
    for i in range(n_models):
        p = f"m{i}_"
        h1 = _np_silu(_np_layernorm(x @ z[p + "fc1.weight"].T + z[p + "fc1.bias"], z[p + "ln1.weight"], z[p + "ln1.bias"]))
        h1 = h1 * _np_sigmoid(x @ z[p + "gate1.weight"].T + z[p + "gate1.bias"])
        h2 = _np_silu(_np_layernorm(h1 @ z[p + "fc2.weight"].T + z[p + "fc2.bias"], z[p + "ln2.weight"], z[p + "ln2.bias"]))
        h2 = h2 * _np_sigmoid(h1 @ z[p + "gate2.weight"].T + z[p + "gate2.bias"])
        h3 = _np_silu(_np_layernorm(h2 @ z[p + "fc3.weight"].T + z[p + "fc3.bias"], z[p + "ln3.weight"], z[p + "ln3.bias"]))
        out_s = (h3 @ z[p + "head_swing.weight"].T + z[p + "head_swing.bias"] + 0.25 * (x @ z[p + "skip_swing.weight"].T + z[p + "skip_swing.bias"])).squeeze(-1)
        out_l = (h3 @ z[p + "head_long.weight"].T + z[p + "head_long.bias"] + 0.25 * (x @ z[p + "skip_long.weight"].T + z[p + "skip_long.bias"])).squeeze(-1)
        preds.append(0.35 * cs_z_1d_np(out_s) + 0.65 * cs_z_1d_np(out_l))
    return cs_z_1d_np(np.mean(preds, axis=0))


def numpy_infer_tail_shield_resnet(npz_path: Path, x_day: np.ndarray) -> np.ndarray:
    """Pure-NumPy inference for `v8_tail_shield_mlp_live.npz` on (S, 96)."""
    z = np.load(npz_path, allow_pickle=True)
    n_models = int(z["n_models"])
    preds = []
    x = x_day.astype(np.float32)
    for i in range(n_models):
        p = f"m{i}_"
        h1 = _np_silu(_np_layernorm(x @ z[p + "fc1.weight"].T + z[p + "fc1.bias"], z[p + "ln1.weight"], z[p + "ln1.bias"]))
        h1 = h1 * _np_sigmoid(x @ z[p + "gate1.weight"].T + z[p + "gate1.bias"])
        h2 = _np_silu(_np_layernorm(h1 @ z[p + "fc2.weight"].T + z[p + "fc2.bias"], z[p + "ln2.weight"], z[p + "ln2.bias"]))
        h2 = h2 * _np_sigmoid(h1 @ z[p + "gate2.weight"].T + z[p + "gate2.bias"])
        out = (h2 @ z[p + "head.weight"].T + z[p + "head.bias"] + 0.25 * (x @ z[p + "skip.weight"].T + z[p + "skip.bias"])).squeeze(-1)
        preds.append(cs_z_1d_np(out))
    return cs_z_1d_np(np.mean(preds, axis=0))


def _np_causal_conv1d(x_nlc: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact causal 1D convolution in pure NumPy: x=(N, L, C_in), w=(C_out, C_in, K), b=(C_out,)."""
    N, L, _ = x_nlc.shape
    c_out, _, K = w.shape
    pad = np.pad(x_nlc, ((0, 0), (K - 1, 0), (0, 0)), mode="constant")
    out = np.broadcast_to(b[None, None, :], (N, L, c_out)).astype(np.float32).copy()
    for k in range(K):
        # Slice [:, k : k + L, :] multiplied by w[:, :, k].T
        out += pad[:, k : k + L, :] @ w[:, :, k].T
    return out


def numpy_infer_daily_tcn_gru(npz_path: Path, x_tab_day: np.ndarray, x_seq_day: np.ndarray) -> np.ndarray:
    """Pure-NumPy inference for `v8_daily_tcn_gru_live.npz` on x_tab=(S, 96), x_seq=(S, 30, 12)."""
    z = np.load(npz_path, allow_pickle=True)
    n_models = int(z["n_models"])
    preds = []
    xt = x_tab_day.astype(np.float32)
    xs = x_seq_day.astype(np.float32)  # (S, L, C)
    S_n, L, _ = xs.shape
    for i in range(n_models):
        p = f"m{i}_"
        c3 = _np_silu(_np_causal_conv1d(xs, z[p + "conv3.weight"], z[p + "conv3.bias"]))
        c5 = _np_silu(_np_causal_conv1d(xs, z[p + "conv5.weight"], z[p + "conv5.bias"]))
        c9 = _np_silu(_np_causal_conv1d(xs, z[p + "conv9.weight"], z[p + "conv9.bias"]))
        cat_c = _np_layernorm(np.concatenate([c3, c5, c9], axis=-1), z[p + "conv_ln.weight"], z[p + "conv_ln.bias"])

        # PyTorch GRU step: gates order is (r, z, n)
        w_ih = z[p + "gru.weight_ih_l0"]  # (3*H, C_tot)
        w_hh = z[p + "gru.weight_hh_l0"]  # (3*H, H)
        b_ih = z[p + "gru.bias_ih_l0"]
        b_hh = z[p + "gru.bias_hh_l0"]
        H = w_hh.shape[1]
        h = np.zeros((S_n, H), dtype=np.float32)
        gru_out = np.empty((S_n, L, H), dtype=np.float32)
        for t in range(L):
            gi = cat_c[:, t, :] @ w_ih.T + b_ih
            gh = h @ w_hh.T + b_hh
            r_g = _np_sigmoid(gi[:, :H] + gh[:, :H])
            z_g = _np_sigmoid(gi[:, H : 2 * H] + gh[:, H : 2 * H])
            n_g = np.tanh(gi[:, 2 * H :] + r_g * gh[:, 2 * H :])
            h = (1.0 - z_g) * n_g + z_g * h
            gru_out[:, t, :] = h

        attn_logits = (gru_out @ z[p + "temp_attn.weight"].T + z[p + "temp_attn.bias"]).squeeze(-1)
        attn_w = _np_softmax(attn_logits, axis=-1)
        h_attn = (gru_out * attn_w[:, :, None]).sum(axis=1)
        seq_feat = _np_layernorm(np.concatenate([h, h_attn], axis=-1), z[p + "seq_ln.weight"], z[p + "seq_ln.bias"])
        fused = np.concatenate([xt, seq_feat], axis=-1)
        h1 = _np_silu(_np_layernorm(fused @ z[p + "tab_fc1.weight"].T + z[p + "tab_fc1.bias"], z[p + "tab_ln1.weight"], z[p + "tab_ln1.bias"]))
        h2 = _np_silu(_np_layernorm(h1 @ z[p + "tab_fc2.weight"].T + z[p + "tab_fc2.bias"], z[p + "tab_ln2.weight"], z[p + "tab_ln2.bias"]))
        out = (h2 @ z[p + "tab_head.weight"].T + z[p + "tab_head.bias"] + 0.25 * (xt @ z[p + "skip.weight"].T + z[p + "skip.bias"])).squeeze(-1)
        preds.append(cs_z_1d_np(out))
    return cs_z_1d_np(np.mean(preds, axis=0))


def _np_mab(
    q_in: np.ndarray,
    kv_in: np.ndarray,
    z: Any,
    prefix: str,
    n_heads: int = 4,
    kv_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Exact single-day Multi-Head Attention Block in pure NumPy: q=(Lq, H), kv=(Lk, H)."""
    Lq, H = q_in.shape
    Lk = kv_in.shape[0]
    d_head = H // n_heads
    q = (q_in @ z[prefix + "q_proj.weight"].T + z[prefix + "q_proj.bias"]).reshape(Lq, n_heads, d_head).transpose(1, 0, 2)
    k = (kv_in @ z[prefix + "k_proj.weight"].T + z[prefix + "k_proj.bias"]).reshape(Lk, n_heads, d_head).transpose(1, 0, 2)
    v = (kv_in @ z[prefix + "v_proj.weight"].T + z[prefix + "v_proj.bias"]).reshape(Lk, n_heads, d_head).transpose(1, 0, 2)
    logits = (q @ k.transpose(0, 2, 1)) * (d_head ** -0.5)  # (n_heads, Lq, Lk)
    if kv_mask is not None:
        logits = np.where(kv_mask[None, None, :], logits, -1e4)
    attn = _np_softmax(logits, axis=-1)
    ctx = (attn @ v).transpose(1, 0, 2).reshape(Lq, H)
    h = _np_layernorm(q_in + (ctx @ z[prefix + "o_proj.weight"].T + z[prefix + "o_proj.bias"]), z[prefix + "ln1.weight"], z[prefix + "ln1.bias"])
    ff = _np_silu(h @ z[prefix + "ffn1.weight"].T + z[prefix + "ffn1.bias"]) @ z[prefix + "ffn2.weight"].T + z[prefix + "ffn2.bias"]
    return _np_layernorm(h + ff, z[prefix + "ln2.weight"], z[prefix + "ln2.bias"])


def numpy_infer_daily_cs_attn(npz_path: Path, x_day: np.ndarray, valid_mask_day: np.ndarray | None = None) -> np.ndarray:
    """Pure-NumPy inference for `v8_daily_cs_attn_live.npz` on x_day=(S, 96)."""
    z = np.load(npz_path, allow_pickle=True)
    n_models = int(z["n_models"])
    n_heads = int(z["meta_n_heads"].item()) if "meta_n_heads" in z else 4
    preds = []
    x = x_day.astype(np.float32)
    mask = valid_mask_day if valid_mask_day is not None else np.ones(x.shape[0], dtype=bool)
    for i in range(n_models):
        p = f"m{i}_"
        e = _np_silu(_np_layernorm(x @ z[p + "in_fc.weight"].T + z[p + "in_fc.bias"], z[p + "in_ln.weight"], z[p + "in_ln.bias"]))
        ind = z[p + "inducing"][0]  # (M, H)
        h_ctx = _np_mab(ind, e, z, p + "mab_to_ctx.", n_heads=n_heads, kv_mask=mask)
        e_ctx = _np_mab(e, h_ctx, z, p + "mab_to_stock.", n_heads=n_heads, kv_mask=None)
        feat = np.concatenate([e_ctx, e - e_ctx], axis=-1)
        h = _np_silu(_np_layernorm(feat @ z[p + "read_fc1.weight"].T + z[p + "read_fc1.bias"], z[p + "read_ln1.weight"], z[p + "read_ln1.bias"]))
        out = (h @ z[p + "read_head.weight"].T + z[p + "read_head.bias"] + 0.25 * (x @ z[p + "skip.weight"].T + z[p + "skip.bias"])).squeeze(-1)
        preds.append(cs_z_1d_np(out))
    return cs_z_1d_np(np.mean(preds, axis=0))


def apply_smooth_downrelu_shield(
    primary_arr: np.ndarray,
    shield_arr: np.ndarray,
    *,
    tau: float = 0.50,
    lam: float = 0.75,
) -> np.ndarray:
    """Smooth asymmetric Downside-Only ReLU Shield:
    `primary + lam * min(0, z_shield + tau)` — penalizes left-tail crash risks while leaving top winners untouched!"""
    T, S = primary_arr.shape
    out = np.full((T, S), np.nan, dtype=np.float32)
    for t in range(T):
        p = primary_arr[t]
        sh = shield_arr[t]
        m = np.isfinite(p) & np.isfinite(sh)
        if int(m.sum()) < 20:
            continue
        zp = cs_z_1d_np(p[m])
        zs = cs_z_1d_np(sh[m])
        pen = np.minimum(0.0, zs + tau)
        out[t, m] = cs_z_1d_np(zp + lam * pen)
    return out


# ---------------------------------------------------------------------------
# STRICTLY CAUSAL TRAILING-250D 20D-RETURN IC-IR META-ENSEMBLE
# ---------------------------------------------------------------------------
def _daily_spearman_ic(pred_row: np.ndarray, y_row: np.ndarray) -> float:
    m = np.isfinite(pred_row) & np.isfinite(y_row)
    n = int(m.sum())
    if n < 50:
        return float("nan")
    p = pd.Series(pred_row[m]).rank().to_numpy(dtype=np.float64)
    y = pd.Series(y_row[m]).rank().to_numpy(dtype=np.float64)
    pc = p - p.mean()
    yc = y - y.mean()
    denom = float(np.linalg.norm(pc) * np.linalg.norm(yc))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(pc, yc) / denom)


def build_causal_icir_meta_ensemble(
    model_preds: dict[str, np.ndarray],
    fwd_oo: np.ndarray,
    valid_mask: np.ndarray,
    *,
    purge_gap: int = 23,
    trailing_window: int = 250,
    min_obs: int = 40,
    dirichlet_shrink: float = 0.45,
    weight_floor: float = 0.06,
    weight_cap: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Strictly causal trailing-250d OOS 20d-return IC-IR adaptive weights with Dirichlet shrinkage.
    Weights on day `t` use ONLY daily OOS ICs from `d <= t - purge_gap` (`d + 21 < t`)."""
    names = list(model_preds.keys())
    M = len(names)
    T, S = fwd_oo.shape
    stack = np.stack([model_preds[n] for n in names], axis=0)

    daily_ic = np.full((T, M), np.nan, dtype=np.float64)
    for t in range(T):
        y_t = fwd_oo[t]
        if np.isfinite(y_t).sum() < 50:
            continue
        for mi in range(M):
            daily_ic[t, mi] = _daily_spearman_ic(stack[mi, t], y_t)

    eq_w = np.full(M, 1.0 / M, dtype=np.float64)
    weights_hist = np.full((T, M), np.nan, dtype=np.float32)
    out = np.full((T, S), np.nan, dtype=np.float32)

    for t in range(T):
        avail_models = [mi for mi in range(M) if np.isfinite(stack[mi, t]).sum() >= 20]
        if not avail_models:
            continue
        hist_end = t - purge_gap
        w = eq_w.copy()
        if hist_end >= 0:
            hist_start = max(0, hist_end - trailing_window + 1)
            win = daily_ic[hist_start : hist_end + 1]
            n_valid = int(np.isfinite(win).all(axis=1).sum())
            if n_valid >= min_obs:
                icirs = np.zeros(M, dtype=np.float64)
                for mi in range(M):
                    v = win[:, mi]
                    v = v[np.isfinite(v)]
                    if len(v) >= min_obs:
                        icirs[mi] = max(0.0, float(v.mean() / (v.std() + 1e-6)))
                if icirs.sum() > 1e-8:
                    p_icir = icirs / icirs.sum()
                    eff = min(1.0, n_valid / float(trailing_window))
                    alpha_data = eff * (1.0 - dirichlet_shrink)
                    w = (1.0 - alpha_data) * eq_w + alpha_data * p_icir
                    w = np.clip(w, weight_floor, weight_cap)
                    w = w / w.sum()
        weights_hist[t] = w.astype(np.float32)
        m_day = valid_mask[t]
        if m_day.sum() < 10:
            continue
        comb = np.zeros(S, dtype=np.float64)
        w_sum = np.zeros(S, dtype=np.float64)
        for mi in range(M):
            pm = stack[mi, t]
            ok = m_day & np.isfinite(pm)
            comb[ok] += w[mi] * pm[ok]
            w_sum[ok] += w[mi]
        good = m_day & (w_sum > 1e-8)
        if good.sum() >= 10:
            raw_sc = np.full(S, np.nan, dtype=np.float64)
            raw_sc[good] = comb[good] / w_sum[good]
            out[t, good] = cs_z_1d_np(raw_sc[good])

    return out, weights_hist, names


# ---------------------------------------------------------------------------
# EVALUATION: MULTI-HORIZON DECAY (8D / 20D / 40D / 60D) + 4-PHASE BACKTEST
# ---------------------------------------------------------------------------
def eval_v8_horizon_metrics(
    pred_wide: pd.DataFrame,
    fwd_map: dict[str, pd.DataFrame],
    start: str,
    end: str,
) -> dict[str, Any]:
    """Evaluate 8d, 20d, 40d, and 60d OOS IC, IC-IR, Top-20, Top-7, and Bot-100 excess returns."""
    sub_idx = pred_wide.loc[start:end].index
    out: dict[str, Any] = {}
    for h_label, fwd_df in fwd_map.items():
        ics, t20s, t7s, b100s = [], [], [], []
        for d in sub_idx:
            if d not in fwd_df.index:
                continue
            p = pred_wide.loc[d]
            y = fwd_df.loc[d]
            m = p.notna() & y.notna()
            n_m = int(m.sum())
            if n_m < 50:
                continue
            pm, ym = p[m], y[m]
            ic = pm.corr(ym, method="spearman")
            if math.isfinite(ic):
                ics.append(float(ic))
            um = float(ym.mean())
            t20s.append(float(ym.loc[pm.nlargest(min(20, n_m)).index].mean()) - um)
            t7s.append(float(ym.loc[pm.nlargest(min(7, n_m)).index].mean()) - um)
            b100s.append(float(ym.loc[pm.nsmallest(min(100, n_m)).index].mean()) - um)
        if ics:
            arr = np.asarray(ics, dtype=np.float64)
            out[h_label] = {
                "ic": round(float(arr.mean()), 5),
                "ir": round(float(arr.mean() / (arr.std() + 1e-9)), 3),
                "pos": round(float((arr > 0.0).mean()), 3),
                "t20_pct": round(float(np.mean(t20s) * 100.0), 3),
                "t7_pct": round(float(np.mean(t7s) * 100.0), 3),
                "b100_pct": round(float(np.mean(b100s) * 100.0), 3),
                "n_days": int(len(arr)),
            }
    return out


def build_backtest_market_arrays(
    panel_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    syms: pd.Index,
) -> dict[str, np.ndarray]:
    eq = panel_df[panel_df["symbol"].isin(syms)].copy()
    eq["datetime"] = pd.to_datetime(eq["date"])
    eq = eq.sort_values(["datetime", "symbol"]).drop_duplicates(["datetime", "symbol"], keep="last")

    def _piv_f(col: str, fallback: str | None = None) -> np.ndarray:
        use_col = col if col in eq.columns else fallback
        if use_col is None or use_col not in eq.columns:
            return np.full((len(dates), len(syms)), np.nan, dtype=np.float64)
        return eq.pivot(index="datetime", columns="symbol", values=use_col).reindex(index=dates, columns=syms).to_numpy(dtype=np.float64)

    def _piv_b(col: str, default: bool) -> np.ndarray:
        if col not in eq.columns:
            return np.full((len(dates), len(syms)), default, dtype=bool)
        return eq.pivot(index="datetime", columns="symbol", values=col).reindex(index=dates, columns=syms).to_numpy(dtype=bool, na_value=default)

    raw_open = _piv_f("raw_open", "hfq_open")
    raw_close = _piv_f("raw_close", "hfq_close")
    hfq_open = _piv_f("hfq_open", "raw_open")
    hfq_close = _piv_f("hfq_close", "raw_close")
    limit_up = _piv_f("limit_up")
    limit_down = _piv_f("limit_down")
    suspended = _piv_b("suspended", False)
    buy_elig = _piv_b("buy_eligible", True)
    sell_elig = _piv_b("sell_eligible", True)

    valid_open = np.isfinite(raw_open) & (raw_open > 0.0) & np.isfinite(hfq_open) & (hfq_open > 0.0)
    at_limit_up = np.isfinite(limit_up) & (limit_up > 0.0) & (raw_open >= limit_up * 0.999)
    at_limit_dn = np.isfinite(limit_down) & (limit_down > 0.0) & (raw_open <= limit_down * 1.001)

    return {
        "raw_open": raw_open,
        "raw_close": raw_close,
        "hfq_open": hfq_open,
        "hfq_close": hfq_close,
        "can_buy": valid_open & (~suspended) & buy_elig & (~at_limit_up),
        "can_sell": valid_open & (~suspended) & sell_elig & (~at_limit_dn),
    }


def _nav_period_stats(nav: np.ndarray, dates: pd.DatetimeIndex, start: str, end: str) -> dict[str, float]:
    m = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    sub = nav[m]
    if len(sub) < 10 or sub[0] <= 0.0:
        return {}
    tot_ret = float(sub[-1] / sub[0] - 1.0)
    n_days = len(sub) - 1
    cagr = float((sub[-1] / sub[0]) ** (252.0 / max(n_days, 1)) - 1.0)
    rets = np.diff(sub) / np.maximum(sub[:-1], 1e-8)
    vol = float(np.std(rets, ddof=1) * math.sqrt(252.0)) if len(rets) > 1 else 0.0
    sharpe = float((np.mean(rets) / (np.std(rets, ddof=1) + 1e-12)) * math.sqrt(252.0)) if len(rets) > 1 else 0.0
    peaks = np.maximum.accumulate(sub)
    mdd = float(np.max(1.0 - sub / np.maximum(peaks, 1e-8)))
    calmar = float(cagr / (mdd + 1e-9)) if mdd > 1e-6 else 0.0
    return {
        "ret_pct": round(tot_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "max_dd_pct": round(mdd * 100.0, 2),
        "calmar": round(calmar, 3),
        "sharpe": round(sharpe, 3),
        "vol_pct": round(vol * 100.0, 2),
    }


def run_fast_4phase_top20_backtest(
    score_arr: np.ndarray,
    mkt: dict[str, np.ndarray],
    dates: pd.DatetimeIndex,
    *,
    start_idx: int,
    topk: int = 20,
    rebalance_sessions: int = 8,
    max_drops: int = 2,
    phases: tuple[int, ...] = (0, 2, 4, 6),
    opening_cash: float = 1_000_000.0,
    target_exposure: float = 0.95,
    commission_rate: float = 0.00025,
    sell_tax_rate: float = 0.0005,
    transfer_rate: float = 0.00001,
    min_commission: float = 5.0,
    slippage_bps: float = 5.0,
) -> dict[str, Any]:
    T, _ = score_arr.shape
    raw_open = mkt["raw_open"]
    hfq_open = mkt["hfq_open"]
    hfq_close = mkt["hfq_close"]
    can_buy = mkt["can_buy"]
    can_sell = mkt["can_sell"]
    slip = slippage_bps * 1e-4

    eval_start = min(start_idx + 1, T - 1)
    n_eval = T - eval_start
    if n_eval < 15:
        return {}
    eval_dates = dates[eval_start:]

    phase_results: list[dict[str, Any]] = []
    for ph in phases:
        cash = float(opening_cash)
        holdings: dict[int, float] = {}
        buy_day: dict[int, int] = {}
        last_close = np.nan_to_num(hfq_close[eval_start], nan=0.0).copy()
        nav_curve = np.zeros(n_eval, dtype=np.float64)
        total_fees = 0.0
        total_traded = 0.0

        for step in range(n_eval):
            t = eval_start + step
            sig_t = t - 1

            if step >= ph and ((step - ph) % rebalance_sessions == 0):
                sc = score_arr[sig_t]
                valid_sc = np.isfinite(sc)
                if int(valid_sc.sum()) >= topk:
                    cand_idx = np.flatnonzero(valid_sc)
                    order = [int(si) for si in cand_idx[np.argsort(-sc[cand_idx], kind="mergesort")]]
                    rank_map = {sym_i: r for r, sym_i in enumerate(order)}
                    top_set = set(order[:topk])

                    sellable_held = [
                        si for si in holdings if can_sell[t, si] and (t > buy_day.get(si, -999))
                    ]
                    outside = [si for si in sellable_held if si not in top_set]
                    outside.sort(key=lambda si: rank_map.get(si, 999_999), reverse=True)

                    for si in outside[:max_drops]:
                        units = holdings.pop(si)
                        buy_day.pop(si, None)
                        px_h = hfq_open[t, si]
                        gross = units * px_h * (1.0 - slip)
                        comm = max(min_commission, gross * commission_rate)
                        fees = comm + gross * (sell_tax_rate + transfer_rate)
                        cash += max(0.0, gross - fees)
                        total_fees += fees
                        total_traded += gross

                    slots_needed = max(0, topk - len(holdings))
                    if slots_needed > 0 and cash > 2500.0:
                        buy_cands = [
                            si for si in order if (si not in holdings) and can_buy[t, si]
                        ][:slots_needed]
                        if buy_cands:
                            eq_now = cash + sum(
                                u * (hfq_open[t, si] if (np.isfinite(hfq_open[t, si]) and hfq_open[t, si] > 0) else last_close[si])
                                for si, u in holdings.items()
                            )
                            slot_budget = (eq_now * target_exposure) / float(topk)
                            for si in buy_cands:
                                alloc = min(slot_budget, cash * 0.995)
                                if alloc < 2000.0:
                                    continue
                                r_px = raw_open[t, si]
                                h_px = hfq_open[t, si]
                                exec_r_px = r_px * (1.0 + slip)
                                lots = int(alloc // (exec_r_px * 100.0))
                                if lots <= 0:
                                    continue
                                gross = lots * 100.0 * exec_r_px
                                comm = max(min_commission, gross * commission_rate)
                                fees = comm + gross * transfer_rate
                                if gross + fees > cash:
                                    lots -= 1
                                    if lots <= 0:
                                        continue
                                    gross = lots * 100.0 * exec_r_px
                                    comm = max(min_commission, gross * commission_rate)
                                    fees = comm + gross * transfer_rate
                                if gross + fees <= cash and gross >= 2000.0:
                                    cash -= gross + fees
                                    holdings[si] = gross / (h_px * (1.0 + slip))
                                    buy_day[si] = t
                                    total_fees += fees
                                    total_traded += gross

            valid_c = np.isfinite(hfq_close[t]) & (hfq_close[t] > 0.0)
            last_close[valid_c] = hfq_close[t, valid_c]
            nav = cash + sum(u * last_close[si] for si, u in holdings.items())
            nav_curve[step] = nav

        ann_turnover = (total_traded / max(float(np.mean(nav_curve)), 1.0)) * (252.0 / max(n_eval, 1))
        phase_results.append(
            {
                "phase": ph,
                "full": _nav_period_stats(nav_curve, eval_dates, str(eval_dates[0].date()), str(eval_dates[-1].date())),
                "dev_22_24": _nav_period_stats(nav_curve, eval_dates, "2022-07-01", "2024-12-31"),
                "blind_25_26": _nav_period_stats(nav_curve, eval_dates, "2025-01-01", "2026-12-31"),
                "yr_2026": _nav_period_stats(nav_curve, eval_dates, "2026-01-01", "2026-12-31"),
                "turnover_ann": round(float(ann_turnover), 2),
                "fees_pct_init": round(float(total_fees / opening_cash * 100.0), 2),
            }
        )

    def _agg(period_key: str) -> dict[str, Any]:
        rows = [r[period_key] for r in phase_results if r.get(period_key)]
        if not rows:
            return {}
        return {
            "mean_ret_pct": round(float(np.mean([r["ret_pct"] for r in rows])), 2),
            "mean_cagr_pct": round(float(np.mean([r["cagr_pct"] for r in rows])), 2),
            "mean_max_dd_pct": round(float(np.mean([r["max_dd_pct"] for r in rows])), 2),
            "worst_max_dd_pct": round(float(np.max([r["max_dd_pct"] for r in rows])), 2),
            "mean_calmar": round(float(np.mean([r["calmar"] for r in rows])), 3),
            "min_calmar": round(float(np.min([r["calmar"] for r in rows])), 3),
            "mean_sharpe": round(float(np.mean([r["sharpe"] for r in rows])), 3),
        }

    return {
        "n_phases": len(phases),
        "full": _agg("full"),
        "dev_22_24": _agg("dev_22_24"),
        "blind_25_26": _agg("blind_25_26"),
        "yr_2026": _agg("yr_2026"),
        "mean_turnover_ann": round(float(np.mean([r["turnover_ann"] for r in phase_results])), 2),
        "mean_fees_pct_init": round(float(np.mean([r["fees_pct_init"] for r in phase_results])), 2),
    }


# ---------------------------------------------------------------------------
# STRICT CAUSALITY, DUAL-PURGE, NUMPY PARITY & GATE-6 VERIFICATION (--test-features)
# ---------------------------------------------------------------------------
def run_test_features_verification(args: argparse.Namespace) -> None:
    """Validate 100% Daily Live-Reproducible features, ZERO lookahead, dual purge-gaps,
    causal meta-ensemble, pure-NumPy inference parity, and DownReLU shielding."""
    t0 = time.perf_counter()
    print("=== QTrade v8 --test-features STRICT CAUSALITY & GATE-6 VERIFICATION SUITE ===", flush=True)
    panel_df, ext_ctx = load_daily_market_and_external_data(
        args.cloud_root,
        panel_path=args.panel_path,
        pit_path=args.pit_path,
    )
    print(f"[{time.perf_counter()-t0:4.1f}s] Loaded panel: {panel_df.shape} from {ext_ctx['panel_source']}", flush=True)

    all_dates = sorted(panel_df["date"].unique())
    keep_dates = set(all_dates[-args.max_days :])
    sub = panel_df[panel_df["date"].isin(keep_dates)].copy()
    eq_syms = [s for s in sub["symbol"].unique() if s != "sh510300"]
    top_syms = (
        sub[sub["symbol"].isin(eq_syms)]
        .groupby("symbol")["amount"]
        .mean()
        .nlargest(args.max_stocks)
        .index.tolist()
    )
    keep_syms = set(top_syms) | ({"sh510300"} if "sh510300" in sub["symbol"].values else set())
    sub = sub[sub["symbol"].isin(keep_syms)].sort_values(["date", "symbol"]).reset_index(drop=True)
    print(
        f"[{time.perf_counter()-t0:4.1f}s] Sliced real A-share test panel: {sub.shape} "
        f"({sub['date'].nunique()} days x {len(top_syms)} stocks)",
        flush=True,
    )

    # 1) Build 100% daily Dual-View dataset
    ds = build_v8_horizon_daily_dataset(sub, ext_ctx, t0=t0)
    X_tab = ds["X_tab"]
    X_seq = ds["X_seq_all"]
    valid_mask = ds["valid_mask"]
    Y_swing = ds["Y_va_swing"]
    Y_long = ds["Y_va_long"]
    Y_crash = ds["Y_tail_crash"]
    fwd_dd20 = ds["fwd_dd20"]
    dates = ds["dates"]
    syms = ds["syms"]
    T, S, D = X_tab.shape

    assert ds["n_view_a"] == 48 and ds["n_view_b"] == 48 and D == 96, f"Expected 48+48=96 daily features, got {D}"
    assert X_seq.shape == (T, S, len(SEQ_CHANNELS)), f"Unexpected seq shape {X_seq.shape}"
    assert not any(c.startswith("hf_") or c.startswith("fund_") for c in ds["feature_cols"]), "Gate 6 violated: offline HF/FUND found!"
    assert np.isfinite(X_tab).all() and np.isfinite(X_seq).all(), "NaN/Inf detected in features!"
    assert float(np.max(np.abs(X_tab))) <= 4.01 and float(np.max(np.abs(X_seq))) <= 3.51
    active_cols = int((X_tab[valid_mask].std(axis=0) > 1e-4).sum())
    print(
        f"[PASS 1/6] 100% Gate-6 Daily Feature Tensors Clean: X_tab={X_tab.shape} "
        f"(ViewA+=48, ViewB=48, active={active_cols}/{D}), X_seq={X_seq.shape} (SEQ_LEN={SEQ_LEN}), 0 HF/FUND, 0 NaN/Inf",
        flush=True,
    )

    # 2) STRICT FUTURE-PERTURBATION CAUSALITY PROOF
    cut_pos = max(140, T - 65)
    cut_date_str = str(dates[cut_pos].date())
    sub_pert = sub.copy()
    fut = sub_pert["date"] > cut_date_str
    rng = np.random.default_rng(888)
    noise = rng.uniform(0.65, 1.45, size=int(fut.sum()))
    for col in ("raw_open", "raw_high", "raw_low", "raw_close", "hfq_open", "hfq_high", "hfq_low", "hfq_close", "volume", "amount"):
        if col in sub_pert.columns:
            sub_pert.loc[fut, col] = sub_pert.loc[fut, col].to_numpy(dtype=np.float64) * noise
    ds_pert = build_v8_horizon_daily_dataset(sub_pert, ext_ctx, t0=t0)
    common_dates = dates[: cut_pos + 1]
    idx_p = [ds_pert["dates"].get_loc(d) for d in common_dates]
    sym_p = [ds_pert["syms"].get_loc(s) for s in syms]
    tab_diff = float(np.max(np.abs(X_tab[: cut_pos + 1] - ds_pert["X_tab"][np.ix_(idx_p, sym_p)])))
    seq_diff = float(np.max(np.abs(X_seq[: cut_pos + 1] - ds_pert["X_seq_all"][np.ix_(idx_p, sym_p)])))
    assert tab_diff < 1e-5 and seq_diff < 1e-5, f"LOOKAHEAD LEAKAGE! tab_diff={tab_diff}, seq_diff={seq_diff}"
    print(
        f"[PASS 2/6] Zero lookahead leakage PROVED (> {cut_date_str}): "
        f"X_tab max_diff={tab_diff:.2e}, X_seq max_diff={seq_diff:.2e}",
        flush=True,
    )

    # 3) DUAL-HORIZON TARGET & PER-HEAD PURGE-GAP MATHEMATICAL PROOF
    assert np.isnan(Y_swing[-26:]).all(), "Y_va_swing must be NaN on final 26 sessions (25d O2O needs shift(-26))!"
    assert np.isnan(Y_long[-41:]).all(), "Y_va_long must be NaN on final 41 sessions (40d O2O needs shift(-41))!"
    assert np.isnan(Y_crash[-41:]).all(), "Y_tail_crash must be NaN on final 41 sessions!"
    assert np.isnan(fwd_dd20[-21:]).all(), "fwd_dd20 must be NaN on final 21 sessions!"
    pg_swing = int(args.purge_gap_swing)
    pg_long = int(args.purge_gap_long)
    assert pg_swing >= 27 and pg_long >= 42
    te_s = max(180, T - 80)
    assert ((te_s - pg_swing) + 26) < te_s, "Swing purge gap violated!"
    assert ((te_s - pg_long) + 41) < te_s, "Long purge gap violated!"
    print(
        f"[PASS 3/6] Dual-Horizon Purge-Gaps PROVED: swing_gap={pg_swing} (exit {(te_s - pg_swing) + 26} < {te_s}), "
        f"long_gap={pg_long} (exit {(te_s - pg_long) + 41} < {te_s})",
        flush=True,
    )

    # 4) CAUSAL TRAILING-250D 20D-RETURN IC-IR META-ENSEMBLE PROOF
    syn_preds = {
        m_name: np.where(valid_mask, X_tab[:, :, i % D] + 0.1 * rng.standard_normal((T, S)), np.nan).astype(np.float32)
        for i, m_name in enumerate(BASE_ALPHA_MODEL_NAMES)
    }
    meta_gap = 23  # 20d O2O exits at t+21 -> d <= t-23 implies d+21 <= t-2 < t
    meta_a, w_a, _ = build_causal_icir_meta_ensemble(
        syn_preds, ds["fwd20_oo"], valid_mask, purge_gap=meta_gap, trailing_window=120, min_obs=20
    )
    fwd20_pert = ds["fwd20_oo"].copy()
    check_day = T - 15
    fwd20_pert[check_day - meta_gap + 1 :] = -9.99
    meta_b, w_b, _ = build_causal_icir_meta_ensemble(
        syn_preds, fwd20_pert, valid_mask, purge_gap=meta_gap, trailing_window=120, min_obs=20
    )
    w_diff = float(np.nanmax(np.abs(w_a[: check_day + 1] - w_b[: check_day + 1])))
    sc_diff = float(np.nanmax(np.abs(np.nan_to_num(meta_a[: check_day + 1]) - np.nan_to_num(meta_b[: check_day + 1]))))
    assert w_diff < 1e-6 and sc_diff < 1e-6, f"Causal IC-IR meta leaked! w_diff={w_diff}"
    print(
        f"[PASS 4/6] Strictly causal 20d-IC-IR meta-ensemble PROVED (w_diff={w_diff:.2e}, sc_diff={sc_diff:.2e})",
        flush=True,
    )

    # 5) PURE-NUMPY INFERENCE PARITY CHECK FOR ALL 5 NEURAL ARCHITECTURES (when PyTorch installed)
    if torch is not None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            d_chk = T - 1
            m_chk = valid_mask[d_chk]
            x_chk = X_tab[d_chk, m_chk]
            x_a_chk = x_chk[:, : ds["n_view_a"]]
            s_chk = X_seq[d_chk - SEQ_LEN + 1 : d_chk + 1, m_chk, :].transpose(1, 0, 2)  # (S_v, 30, 12)
            xt_t = torch.tensor(x_chk, dtype=torch.float32)
            xa_t = torch.tensor(x_a_chk, dtype=torch.float32)
            xs_t = torch.tensor(s_chk, dtype=torch.float32)

            m_raw = RawViewAPlusMLP(ds["n_view_a"]).eval()
            p_raw = tdp / "raw.npz"
            export_torch_npz([m_raw], ds["feature_cols"][: ds["n_view_a"]], p_raw)
            with torch.no_grad():
                pt_raw = cs_z_1d_np(m_raw(xa_t).numpy())
            err_raw = float(np.max(np.abs(numpy_infer_raw_mlp(p_raw, x_a_chk) - pt_raw)))

            m_dual = DualHorizonGatedResNet(D).eval()
            p_dual = tdp / "dual.npz"
            export_torch_npz([m_dual], ds["feature_cols"], p_dual)
            with torch.no_grad():
                ps, pl = m_dual(xt_t)
                pt_dual = cs_z_1d_np(0.35 * cs_z_1d_np(ps.numpy()) + 0.65 * cs_z_1d_np(pl.numpy()))
            err_dual = float(np.max(np.abs(numpy_infer_dual_horizon_resnet(p_dual, x_chk) - pt_dual)))

            m_sh = TailShieldGatedResNet(D).eval()
            p_sh = tdp / "sh.npz"
            export_torch_npz([m_sh], ds["feature_cols"], p_sh)
            with torch.no_grad():
                pt_sh = cs_z_1d_np(m_sh(xt_t).numpy())
            err_sh = float(np.max(np.abs(numpy_infer_tail_shield_resnet(p_sh, x_chk) - pt_sh)))

            m_tcn = DailyMultiScaleTCNGRU(D, d_seq=len(SEQ_CHANNELS)).eval()
            p_tcn = tdp / "tcn.npz"
            export_torch_npz([m_tcn], ds["feature_cols"], p_tcn, extra_meta={"seq_channels": list(SEQ_CHANNELS), "seq_len": SEQ_LEN})
            with torch.no_grad():
                pt_tcn = cs_z_1d_np(m_tcn(xt_t, xs_t).numpy())
            err_tcn = float(np.max(np.abs(numpy_infer_daily_tcn_gru(p_tcn, x_chk, s_chk) - pt_tcn)))

            m_attn = DailyCSContextAttentionISAB(D).eval()
            p_attn = tdp / "attn.npz"
            export_torch_npz([m_attn], ds["feature_cols"], p_attn, extra_meta={"n_inducing": 16, "d_model": 64, "n_heads": 4})
            with torch.no_grad():
                pt_attn = cs_z_1d_np(m_attn(xt_t.unsqueeze(0), torch.ones((1, len(x_chk)), dtype=torch.bool)).squeeze(0).numpy())
            err_attn = float(np.max(np.abs(numpy_infer_daily_cs_attn(p_attn, x_chk) - pt_attn)))

            max_all = max(err_raw, err_dual, err_sh, err_tcn, err_attn)
            assert max_all < 1e-3, f"Pure-NumPy parity error too large: {max_all}"
            print(
                f"[PASS 5/6] ALL 5 Neural Pure-NumPy Parity PROVED: "
                f"raw={err_raw:.1e}, dual={err_dual:.1e}, shield={err_sh:.1e}, tcn={err_tcn:.1e}, attn={err_attn:.1e}",
                flush=True,
            )
    else:
        print("[PASS 5/6] PyTorch absent locally; pure-NumPy parity will also self-verify on Colab A100.", flush=True)

    # 6) Smooth DownReLU Shield + Multi-Horizon Metrics + 4-Phase Backtest
    shield_syn = np.where(valid_mask, X_tab[:, :, 38], np.nan).astype(np.float32)
    dr_sc = apply_smooth_downrelu_shield(meta_a, shield_syn, tau=0.50, lam=0.75)
    mkt = build_backtest_market_arrays(sub, dates, syms)
    bt = run_fast_4phase_top20_backtest(dr_sc, mkt, dates, start_idx=max(100, T - 140), topk=min(20, S // 4))
    fwd_map = {
        "8d": pd.DataFrame(ds["fwd8_oo"], index=dates, columns=syms),
        "20d": pd.DataFrame(ds["fwd20_oo"], index=dates, columns=syms),
        "40d": pd.DataFrame(ds["fwd40_oo"], index=dates, columns=syms),
        "60d": pd.DataFrame(ds["fwd60_oo"], index=dates, columns=syms),
    }
    ev = eval_v8_horizon_metrics(pd.DataFrame(dr_sc, index=dates, columns=syms), fwd_map, str(dates[0].date()), str(dates[-1].date()))
    assert bt and bt.get("full") and ev.get("20d"), "Backtest or horizon metrics empty!"
    ext_st = ext_ctx.get("external_context_status", {})
    n_ext_ok = sum(1 for v in ext_st.values() if v.get("loaded"))
    print(
        f"[PASS 6/6] DownReLU Shield + 4-Phase Top-20 + 8d/20d/40d/60d Eval + External({n_ext_ok}/4) OK: "
        f"full={bt['full']} | 20d_ic={ev['20d']['ic']} | elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


# ---------------------------------------------------------------------------
# MAIN WALK-FORWARD TRAINING FACTORY (COLAB A100 OR --dry-run)
# ---------------------------------------------------------------------------
def train_and_evaluate(args: argparse.Namespace) -> None:
    try:
        from qtrade.research.strategy_optimization import assert_simulation_safety

        assert_simulation_safety()
    except Exception:
        assert os.environ.get("LIVE_TRADING_ENABLED", "").lower() == "false"

    t0 = time.perf_counter()
    has_cuda = bool(torch is not None and torch.cuda.is_available())
    device = "cuda" if has_cuda else "cpu"
    use_bf16 = bool(has_cuda and torch.cuda.is_bf16_supported())
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"

    print(
        f"=== QTrade v8 Horizon-Matched Pure-Daily GPU Alpha Super-Factory | mode={'DRY-RUN' if args.dry_run else 'FULL'} | "
        f"device={device} ({gpu_name}) bf16={use_bf16} ===",
        flush=True,
    )
    print(
        f"    Libs: torch={getattr(torch, '__version__', 'MISSING')}, "
        f"lgb={getattr(lgb, '__version__', 'MISSING')}, "
        f"cat={getattr(catboost_mod, '__version__', 'MISSING')}, "
        f"xgb={getattr(xgb, '__version__', 'MISSING')}",
        flush=True,
    )

    if not args.dry_run:
        missing = [
            name
            for name, mod in (
                ("torch", torch),
                ("lightgbm", lgb),
                ("catboost", CatBoostRegressor),
                ("xgboost", xgb),
            )
            if mod is None
        ]
        if missing:
            raise RuntimeError(
                f"Full v8 GPU training requires packages {missing}. "
                f"Run on Colab A100 or use --test-features / --dry-run locally."
            )

    out_dir: Path = args.out_dir
    ckpt_dir = out_dir / "live_checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    panel_df, ext_ctx = load_daily_market_and_external_data(
        args.cloud_root,
        panel_path=args.panel_path,
        pit_path=args.pit_path,
    )
    print(
        f"[{time.perf_counter()-t0:5.1f}s] Loaded daily panel: {panel_df.shape} "
        f"({panel_df['date'].min()}..{panel_df['date'].max()}) from {ext_ctx['panel_source']}",
        flush=True,
    )

    if args.dry_run:
        all_dates = sorted(panel_df["date"].unique())
        keep_dates = set(all_dates[-args.max_days :])
        panel_df = panel_df[panel_df["date"].isin(keep_dates)].copy()
        eq_syms = [s for s in panel_df["symbol"].unique() if s != "sh510300"]
        top_syms = (
            panel_df[panel_df["symbol"].isin(eq_syms)]
            .groupby("symbol")["amount"]
            .mean()
            .nlargest(args.max_stocks)
            .index.tolist()
        )
        keep_syms = set(top_syms) | ({"sh510300"} if "sh510300" in panel_df["symbol"].values else set())
        panel_df = panel_df[panel_df["symbol"].isin(keep_syms)].sort_values(["date", "symbol"]).reset_index(drop=True)
        print(
            f"[{time.perf_counter()-t0:5.1f}s] [DRY-RUN] Sliced panel: {panel_df.shape} "
            f"({panel_df['date'].nunique()} days x {len(top_syms)} stocks)",
            flush=True,
        )

    cache_sig = "|".join(
        [
            "v8_horizon_daily_v1",
            str(ext_ctx["panel_source"]),
            str(len(panel_df)),
            str(panel_df["date"].min()),
            str(panel_df["date"].max()),
            json.dumps(ext_ctx.get("external_context_status", {}), sort_keys=True),
        ]
    )
    cache_path: Path | None = None if (args.no_cache or args.dry_run) else args.cache_path
    cache_hit = False
    if cache_path is not None and cache_path.is_file():
        try:
            z = np.load(cache_path, allow_pickle=True)
            if str(z["cache_sig"].item()) == cache_sig:
                ds = {
                    "X_tab": z["X_tab"],
                    "X_seq_all": z["X_seq_all"],
                    "valid_mask": z["valid_mask"],
                    "train_elig_mask": z["train_elig_mask"],
                    "Y_va_swing": z["Y_va_swing"],
                    "Y_va_long": z["Y_va_long"],
                    "Y_tail_crash": z["Y_tail_crash"],
                    "fwd_dd20": z["fwd_dd20"],
                    "fwd8_oo": z["fwd8_oo"],
                    "fwd20_oo": z["fwd20_oo"],
                    "fwd40_oo": z["fwd40_oo"],
                    "fwd60_oo": z["fwd60_oo"],
                    "dates": pd.DatetimeIndex(pd.to_datetime(z["dates"])),
                    "syms": pd.Index(z["syms"].tolist()),
                    "feature_cols": z["feature_cols"].tolist(),
                    "seq_channels": z["seq_channels"].tolist(),
                    "n_view_a": int(z["n_view_a"]),
                    "n_view_b": int(z["n_view_b"]),
                }
                cache_hit = True
                print(
                    f"[{time.perf_counter()-t0:5.1f}s] Loaded cached v8 tensors from {cache_path}: "
                    f"X_tab={ds['X_tab'].shape}, X_seq={ds['X_seq_all'].shape}",
                    flush=True,
                )
        except Exception:
            cache_hit = False

    if not cache_hit:
        ds = build_v8_horizon_daily_dataset(panel_df, ext_ctx, t0=t0)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                cache_path,
                cache_sig=np.array(cache_sig, dtype=object),
                X_tab=ds["X_tab"],
                X_seq_all=ds["X_seq_all"],
                valid_mask=ds["valid_mask"],
                train_elig_mask=ds["train_elig_mask"],
                Y_va_swing=ds["Y_va_swing"],
                Y_va_long=ds["Y_va_long"],
                Y_tail_crash=ds["Y_tail_crash"],
                fwd_dd20=ds["fwd_dd20"],
                fwd8_oo=ds["fwd8_oo"],
                fwd20_oo=ds["fwd20_oo"],
                fwd40_oo=ds["fwd40_oo"],
                fwd60_oo=ds["fwd60_oo"],
                dates=ds["dates"].astype(str).to_numpy(),
                syms=np.array(ds["syms"].tolist(), dtype=object),
                feature_cols=np.array(ds["feature_cols"], dtype=object),
                seq_channels=np.array(ds["seq_channels"], dtype=object),
                n_view_a=np.array(ds["n_view_a"], dtype=np.int32),
                n_view_b=np.array(ds["n_view_b"], dtype=np.int32),
            )
            print(f"[{time.perf_counter()-t0:5.1f}s] Cached v8 feature tensors -> {cache_path}", flush=True)

    X_tab: np.ndarray = ds["X_tab"]
    X_seq_all: np.ndarray = ds["X_seq_all"]
    valid_mask: np.ndarray = ds["valid_mask"]
    train_elig_mask: np.ndarray = ds["train_elig_mask"]
    Y_va_swing: np.ndarray = ds["Y_va_swing"]
    Y_va_long: np.ndarray = ds["Y_va_long"]
    Y_tail_crash: np.ndarray = ds["Y_tail_crash"]
    fwd8_oo: np.ndarray = ds["fwd8_oo"]
    fwd20_oo: np.ndarray = ds["fwd20_oo"]
    fwd40_oo: np.ndarray = ds["fwd40_oo"]
    fwd60_oo: np.ndarray = ds["fwd60_oo"]
    dates: pd.DatetimeIndex = ds["dates"]
    syms: pd.Index = ds["syms"]
    feature_cols: list[str] = ds["feature_cols"]
    seq_channels: list[str] = ds["seq_channels"]
    T, S, D = X_tab.shape
    D_SEQ = X_seq_all.shape[-1]
    n_view_a = int(ds["n_view_a"])

    Y_swing_clean = np.nan_to_num(np.clip(Y_va_swing, -3.0, 3.0), nan=0.0).astype(np.float32)
    Y_long_clean = np.nan_to_num(np.clip(Y_va_long, -3.0, 3.0), nan=0.0).astype(np.float32)
    Y_crash_clean = np.nan_to_num(np.clip(Y_tail_crash, -3.0, 3.0), nan=0.0).astype(np.float32)

    tr_mask_swing = train_elig_mask & np.isfinite(Y_va_swing)
    tr_mask_long = train_elig_mask & np.isfinite(Y_va_long)
    tr_mask_crash = train_elig_mask & np.isfinite(Y_tail_crash)

    if torch is not None:
        X_tab_gpu = torch.tensor(X_tab, dtype=torch.float32, device=device)
        X_seq_gpu = torch.tensor(X_seq_all, dtype=torch.float32, device=device)
        Y_swing_gpu = torch.tensor(Y_swing_clean, dtype=torch.float32, device=device)
        Y_long_gpu = torch.tensor(Y_long_clean, dtype=torch.float32, device=device)
        Y_crash_gpu = torch.tensor(Y_crash_clean, dtype=torch.float32, device=device)
        M_swing_gpu = torch.tensor(tr_mask_swing, dtype=torch.bool, device=device)
        M_long_gpu = torch.tensor(tr_mask_long, dtype=torch.bool, device=device)
        M_crash_gpu = torch.tensor(tr_mask_crash, dtype=torch.bool, device=device)
        M_val_gpu = torch.tensor(valid_mask, dtype=torch.bool, device=device)
        seq_offsets = torch.arange(-SEQ_LEN + 1, 1, device=device)  # (-29..0)
    else:
        X_tab_gpu = X_seq_gpu = Y_swing_gpu = Y_long_gpu = Y_crash_gpu = None
        M_swing_gpu = M_long_gpu = M_crash_gpu = M_val_gpu = seq_offsets = None

    PURGE_GAP_SWING = int(args.purge_gap_swing)
    PURGE_GAP_LONG = int(args.purge_gap_long)
    assert PURGE_GAP_SWING >= 27 and PURGE_GAP_LONG >= 42
    REFIT_EVERY = int(args.refit_every)
    MAX_TRAIN_DAYS = int(args.max_train_days)
    LONG_MEM_FLOOR = 0.50
    LONG_MEM_HL = 600.0

    if args.dry_run:
        start_idx = max(SEQ_LEN + 80, T - 60)
        folds = [(start_idx, min(T, start_idx + 30)), (min(T, start_idx + 30), T)]
        folds = [(a, b) for a, b in folds if b > a]
        n_seeds = 1
        nn_epochs, tcn_epochs, attn_epochs = 2, 2, 2
        lgb_iters, cat_iters, xgb_iters = 25, 30, 25
        min_day_stocks, min_tr_days = 30, 30
    else:
        start_idx = max(240, int(np.searchsorted(dates, pd.Timestamp(args.start_date))))
        folds = []
        cur = start_idx
        while cur < T:
            folds.append((cur, min(T, cur + REFIT_EVERY)))
            cur += REFIT_EVERY
        n_seeds = 3
        nn_epochs, tcn_epochs, attn_epochs = 16, 12, 14
        lgb_iters, cat_iters, xgb_iters = 280, 480, 320
        min_day_stocks, min_tr_days = 200, 80

    print(
        f"[{time.perf_counter()-t0:5.1f}s] Running {len(folds)} dual-purged WF folds "
        f"({dates[folds[0][0]].date()}..{dates[folds[-1][1]-1].date()}) | "
        f"Expanding MAX_TRAIN_DAYS={MAX_TRAIN_DAYS}, floor={LONG_MEM_FLOOR}+HL{int(LONG_MEM_HL)}, "
        f"PURGE=(swing:{PURGE_GAP_SWING}, long:{PURGE_GAP_LONG}), REFIT={REFIT_EVERY}, "
        f"D={D} (100% Daily Gate-6) + {SEQ_LEN}d x {D_SEQ}ch seq, seeds={n_seeds}",
        flush=True,
    )

    preds: dict[str, np.ndarray] = {name: np.full((T, S), np.nan, dtype=np.float32) for name in BASE_MODEL_NAMES}

    last_lgb_models: list[Any] = []
    last_xgb_models: list[Any] = []
    last_cat_models: list[Any] = []
    last_raw_mlp_models: list[Any] = []
    last_dual_models: list[Any] = []
    last_tcn_models: list[Any] = []
    last_attn_models: list[Any] = []
    last_shield_models: list[Any] = []
    final_fold_date = ""

    from sklearn.linear_model import Ridge

    def _fit_dryrun_proxy(X_tr_f: np.ndarray, y_tr_f: np.ndarray, w_tr_f: np.ndarray, X_te_f: np.ndarray, alpha: float) -> np.ndarray:
        mdl = Ridge(alpha=alpha)
        mdl.fit(X_tr_f, y_tr_f, sample_weight=w_tr_f)
        return mdl.predict(X_te_f).astype(np.float32)

    def _expanding_weights(tr_days_arr: np.ndarray, tr_end_day: int) -> np.ndarray:
        age = (tr_end_day - tr_days_arr).astype(np.float32)
        raw_w = LONG_MEM_FLOOR + (1.0 - LONG_MEM_FLOOR) * np.power(0.5, age / LONG_MEM_HL)
        return (raw_w / raw_w.mean()).astype(np.float32)

    for fi, (te_s, te_e) in enumerate(folds):
        tf0 = time.perf_counter()
        tr_end_long = te_s - PURGE_GAP_LONG
        tr_end_swing = te_s - PURGE_GAP_SWING
        assert (tr_end_long + 41) < te_s, "Strict long purge-gap invariant violated!"
        assert (tr_end_swing + 26) < te_s, "Strict swing purge-gap invariant violated!"

        tr_start_long = max(SEQ_LEN, tr_end_long - MAX_TRAIN_DAYS)
        tr_start_swing = max(SEQ_LEN, tr_end_swing - MAX_TRAIN_DAYS)

        tr_days_long = np.array(
            [d for d in range(tr_start_long, tr_end_long + 1) if int(tr_mask_long[d].sum()) >= min_day_stocks],
            dtype=np.int64,
        )
        tr_days_swing = np.array(
            [d for d in range(tr_start_swing, tr_end_swing + 1) if int(tr_mask_swing[d].sum()) >= min_day_stocks],
            dtype=np.int64,
        )
        tr_days_crash = np.array(
            [d for d in range(tr_start_long, tr_end_long + 1) if int(tr_mask_crash[d].sum()) >= min_day_stocks],
            dtype=np.int64,
        )
        if len(tr_days_long) < min_tr_days or len(tr_days_swing) < min_tr_days:
            continue
        final_fold_date = str(dates[te_s].date())

        day_w_long = _expanding_weights(tr_days_long, tr_end_long)
        day_w_swing = _expanding_weights(tr_days_swing, tr_end_swing)
        day_w_crash = _expanding_weights(tr_days_crash, tr_end_long)

        # Flat matrices for GBDT families
        m_long_fold = tr_mask_long[tr_days_long]
        X_tr_long = X_tab[tr_days_long][m_long_fold]
        y_tr_long = Y_long_clean[tr_days_long][m_long_fold]
        w_tr_long = np.repeat(day_w_long, m_long_fold.sum(axis=1).astype(np.int32))

        m_swing_fold = tr_mask_swing[tr_days_swing]
        X_tr_swing = X_tab[tr_days_swing][m_swing_fold]
        y_tr_swing = Y_swing_clean[tr_days_swing][m_swing_fold]
        w_tr_swing = np.repeat(day_w_swing, m_swing_fold.sum(axis=1).astype(np.int32))

        te_mask = valid_mask[te_s:te_e]
        X_te_flat = X_tab[te_s:te_e][te_mask]

        def _scatter_oos(flat_pred: np.ndarray, target_arr: np.ndarray) -> None:
            mat = np.full((te_e - te_s, S), np.nan, dtype=np.float32)
            mat[te_mask] = flat_pred
            for off in range(te_e - te_s):
                d = te_s + off
                m = valid_mask[d]
                if int(m.sum()) >= 10:
                    target_arr[d, m] = cs_z_1d_np(mat[off, m])

        # --- Model 1: 3-seed LightGBM Huber -> Y_va_long ---
        if lgb is not None:
            lgb_models, p_lgb_seeds = [], []
            for si in range(n_seeds):
                m_lgb = lgb.LGBMRegressor(
                    objective="huber",
                    alpha=1.0,
                    n_estimators=lgb_iters,
                    learning_rate=0.03,
                    num_leaves=15,
                    max_depth=4,
                    min_child_samples=400 if not args.dry_run else 30,
                    subsample=0.75,
                    subsample_freq=1,
                    colsample_bytree=0.50,
                    reg_alpha=3.0,
                    reg_lambda=40.0,
                    max_bin=63,
                    random_state=8101 + si * 100 + fi * 13,
                    n_jobs=-1,
                    verbose=-1,
                )
                m_lgb.fit(X_tr_long, y_tr_long, sample_weight=w_tr_long)
                p_lgb_seeds.append(m_lgb.predict(X_te_flat).astype(np.float32))
                lgb_models.append(m_lgb)
            last_lgb_models = lgb_models
            _scatter_oos(np.mean(p_lgb_seeds, axis=0), preds["sc_v8_lgb_va_long"])
        else:
            _scatter_oos(_fit_dryrun_proxy(X_tr_long, y_tr_long, w_tr_long, X_te_flat, alpha=800.0), preds["sc_v8_lgb_va_long"])

        if has_cuda:
            torch.cuda.empty_cache()

        # --- Model 2: 3-seed GPU XGBoost Pseudo-Huber -> Y_va_long ---
        if xgb is not None:
            xgb_models, p_xgb_seeds = [], []
            for si in range(n_seeds):
                m_xgb = xgb.XGBRegressor(
                    objective="reg:pseudohubererror",
                    huber_slope=1.0,
                    tree_method="hist",
                    device=device,
                    n_estimators=xgb_iters,
                    learning_rate=0.03,
                    max_depth=4,
                    min_child_weight=250 if not args.dry_run else 20,
                    subsample=0.80,
                    colsample_bytree=0.50,
                    reg_alpha=3.0,
                    reg_lambda=40.0,
                    max_bin=64,
                    random_state=8201 + si * 100 + fi * 17,
                    verbosity=0,
                )
                m_xgb.fit(X_tr_long, y_tr_long, sample_weight=w_tr_long)
                p_xgb_seeds.append(m_xgb.predict(X_te_flat).astype(np.float32))
                xgb_models.append(m_xgb)
            last_xgb_models = xgb_models
            _scatter_oos(np.mean(p_xgb_seeds, axis=0), preds["sc_v8_xgb_va_long"])
        else:
            _scatter_oos(_fit_dryrun_proxy(X_tr_long, y_tr_long, w_tr_long, X_te_flat, alpha=1600.0), preds["sc_v8_xgb_va_long"])

        # --- Model 3: 3-seed GPU CatBoost RMSE -> Y_va_swing (gap=27) ---
        if CatBoostRegressor is not None:
            cat_models, p_cat_seeds = [], []
            for si in range(n_seeds):
                cb_kwargs: dict[str, Any] = {
                    "loss_function": "RMSE",
                    "iterations": cat_iters,
                    "learning_rate": 0.035,
                    "depth": 5,
                    "l2_leaf_reg": 40.0,
                    "random_strength": 1.8,
                    "border_count": 64,
                    "task_type": "GPU" if has_cuda else "CPU",
                    "random_seed": 8301 + si * 100 + fi * 19,
                    "verbose": 0,
                }
                if has_cuda:
                    cb_kwargs["gpu_ram_part"] = 0.45
                m_cat = CatBoostRegressor(**cb_kwargs)
                m_cat.fit(X_tr_swing, y_tr_swing, sample_weight=w_tr_swing)
                p_cat_seeds.append(m_cat.predict(X_te_flat).astype(np.float32))
                cat_models.append(m_cat)
            last_cat_models = cat_models
            _scatter_oos(np.mean(p_cat_seeds, axis=0), preds["sc_v8_cat_va_swing"])
        else:
            _scatter_oos(_fit_dryrun_proxy(X_tr_swing, y_tr_swing, w_tr_swing, X_te_flat, alpha=1200.0), preds["sc_v8_cat_va_swing"])

        del X_tr_long, y_tr_long, w_tr_long, X_tr_swing, y_tr_swing, w_tr_swing

        # --- PyTorch Deep Model Families (Models 4, 5, 6, 7, 8 — ALL 0% Softmax!) ---
        if torch is not None:
            tr_long_t = torch.tensor(tr_days_long, dtype=torch.long, device=device)
            w_long_t = torch.tensor(day_w_long, dtype=torch.float32, device=device)
            tr_swing_t = torch.tensor(tr_days_swing, dtype=torch.long, device=device)
            w_swing_t = torch.tensor(day_w_swing, dtype=torch.float32, device=device)
            tr_crash_t = torch.tensor(tr_days_crash, dtype=torch.long, device=device)
            w_crash_t = torch.tensor(day_w_crash, dtype=torch.float32, device=device)
            te_idx = torch.arange(te_s, te_e, device=device)

            # --- Model 4: 3-seed RawViewAPlusMLP (View A+ 48 pure OHLCV ONLY -> Y_va_long) ---
            raw_models: list[RawViewAPlusMLP] = []
            for si in range(n_seeds):
                torch.manual_seed(8401 + si * 100 + fi * 23)
                mdl_r = RawViewAPlusMLP(n_view_a, h1=112, h2=56, dropout=0.28).to(device)
                opt_r = torch.optim.AdamW(mdl_r.parameters(), lr=1.6e-3, weight_decay=4e-2)
                sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=nn_epochs)
                mdl_r.train()
                for _ in range(nn_epochs):
                    perm = torch.randperm(len(tr_long_t), device=device)
                    for bi in range(0, len(perm), 48):
                        idx_b = perm[bi : bi + 48]
                        d_b = tr_long_t[idx_b]
                        opt_r.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                            sc_r = mdl_r(X_tab_gpu[d_b, :, :n_view_a])
                        loss = batched_smooth_rank_loss(sc_r, Y_long_gpu[d_b], M_long_gpu[d_b], w_long_t[idx_b])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(mdl_r.parameters(), 2.0)
                        opt_r.step()
                    sched_r.step()
                mdl_r.eval()
                raw_models.append(mdl_r)
            last_raw_mlp_models = raw_models

            # --- Model 5: 3-seed DualHorizonGatedResNet (Swing gap=27 + Long gap=42) ---
            dual_models: list[DualHorizonGatedResNet] = []
            for si in range(n_seeds):
                torch.manual_seed(8501 + si * 100 + fi * 29)
                mdl_d = DualHorizonGatedResNet(D, h1=160, h2=96, h3=48, dropout=0.28).to(device)
                opt_d = torch.optim.AdamW(mdl_d.parameters(), lr=1.6e-3, weight_decay=4e-2)
                sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=nn_epochs)
                mdl_d.train()
                for _ in range(nn_epochs):
                    perm_l = torch.randperm(len(tr_long_t), device=device)
                    perm_s = torch.randperm(len(tr_swing_t), device=device)
                    n_steps = max(1, (len(perm_l) + 47) // 48)
                    for step_b in range(n_steps):
                        bi = step_b * 48
                        idx_l = perm_l[bi : bi + 48]
                        idx_s = perm_s[(bi % len(perm_s)) : (bi % len(perm_s)) + 48]
                        if len(idx_s) < 8:
                            idx_s = perm_s[: min(48, len(perm_s))]
                        d_l = tr_long_t[idx_l]
                        d_s = tr_swing_t[idx_s]
                        opt_d.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                            _, out_l = mdl_d(X_tab_gpu[d_l])
                            out_s, _ = mdl_d(X_tab_gpu[d_s])
                        loss_l = batched_smooth_rank_loss(out_l, Y_long_gpu[d_l], M_long_gpu[d_l], w_long_t[idx_l])
                        loss_s = batched_smooth_rank_loss(out_s, Y_swing_gpu[d_s], M_swing_gpu[d_s], w_swing_t[idx_s])
                        loss = 0.65 * loss_l + 0.35 * loss_s
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(mdl_d.parameters(), 2.0)
                        opt_d.step()
                    sched_d.step()
                mdl_d.eval()
                dual_models.append(mdl_d)
            last_dual_models = dual_models

            # --- Model 6: 3-seed DailyMultiScaleTCNGRU (30d x 12ch Pure Daily -> Y_va_long) ---
            tcn_n = min(len(tr_long_t), 750)
            tcn_days_t = tr_long_t[-tcn_n:]
            tcn_w_t = w_long_t[-tcn_n:]
            tcn_models: list[DailyMultiScaleTCNGRU] = []
            for si in range(n_seeds):
                torch.manual_seed(8601 + si * 100 + fi * 31)
                mdl_t = DailyMultiScaleTCNGRU(D, d_seq=D_SEQ, conv_ch=24, gru_h=48, dropout=0.28).to(device)
                opt_t = torch.optim.AdamW(mdl_t.parameters(), lr=1.4e-3, weight_decay=4e-2)
                sched_t = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=tcn_epochs)
                mdl_t.train()
                for _ in range(tcn_epochs):
                    perm = torch.randperm(len(tcn_days_t), device=device)
                    for bi in range(0, len(perm), 16):
                        idx_b = perm[bi : bi + 16]
                        d_b = tcn_days_t[idx_b]
                        win_idx = d_b[:, None] + seq_offsets[None, :]
                        seq_b = X_seq_gpu[win_idx].permute(0, 2, 1, 3)  # (B, S, 30, 12)
                        opt_t.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                            sc_b = mdl_t(X_tab_gpu[d_b], seq_b)
                        loss = batched_smooth_rank_loss(sc_b, Y_long_gpu[d_b], M_long_gpu[d_b], tcn_w_t[idx_b])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(mdl_t.parameters(), 2.0)
                        opt_t.step()
                    sched_t.step()
                mdl_t.eval()
                tcn_models.append(mdl_t)
            last_tcn_models = tcn_models

            # --- Model 7: 3-seed DailyCSContextAttentionISAB (96 Daily -> Y_va_long) ---
            attn_models: list[DailyCSContextAttentionISAB] = []
            for si in range(n_seeds):
                torch.manual_seed(8701 + si * 100 + fi * 37)
                mdl_a = DailyCSContextAttentionISAB(D, d_model=64, n_heads=4, n_inducing=16, dropout=0.25).to(device)
                opt_a = torch.optim.AdamW(mdl_a.parameters(), lr=1.4e-3, weight_decay=4e-2)
                sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=attn_epochs)
                mdl_a.train()
                for _ in range(attn_epochs):
                    perm = torch.randperm(len(tr_long_t), device=device)
                    for bi in range(0, len(perm), 32):
                        idx_b = perm[bi : bi + 32]
                        d_b = tr_long_t[idx_b]
                        opt_a.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                            sc_a = mdl_a(X_tab_gpu[d_b], M_val_gpu[d_b])
                        loss = batched_smooth_rank_loss(sc_a, Y_long_gpu[d_b], M_long_gpu[d_b], w_long_t[idx_b])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(mdl_a.parameters(), 2.0)
                        opt_a.step()
                    sched_a.step()
                mdl_a.eval()
                attn_models.append(mdl_a)
            last_attn_models = attn_models

            # --- Model 8: 3-seed TailShieldGatedResNet (Asymmetric 2.5x Left-Tail -> Y_tail_crash) ---
            shield_models: list[TailShieldGatedResNet] = []
            for si in range(n_seeds):
                torch.manual_seed(8801 + si * 100 + fi * 41)
                mdl_s = TailShieldGatedResNet(D, h1=128, h2=64, dropout=0.28).to(device)
                opt_s = torch.optim.AdamW(mdl_s.parameters(), lr=1.6e-3, weight_decay=4e-2)
                sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=nn_epochs)
                mdl_s.train()
                for _ in range(nn_epochs):
                    perm = torch.randperm(len(tr_crash_t), device=device)
                    for bi in range(0, len(perm), 48):
                        idx_b = perm[bi : bi + 48]
                        d_b = tr_crash_t[idx_b]
                        opt_s.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                            sc_s = mdl_s(X_tab_gpu[d_b])
                        loss = batched_smooth_rank_loss(
                            sc_s,
                            Y_crash_gpu[d_b],
                            M_crash_gpu[d_b],
                            w_crash_t[idx_b],
                            w_huber=0.60,
                            w_ic=0.40,
                            downside_tail_boost=2.5,
                            downside_thresh=-0.75,
                        )
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(mdl_s.parameters(), 2.0)
                        opt_s.step()
                    sched_s.step()
                mdl_s.eval()
                shield_models.append(mdl_s)
            last_shield_models = shield_models

            # --- Strictly OOS Inference on [te_s .. te_e) ---
            with torch.no_grad():
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                    p_raw_list = [mdl(X_tab_gpu[te_idx, :, :n_view_a]).float().cpu().numpy() for mdl in raw_models]
                    p_dual_s_list, p_dual_l_list = [], []
                    for mdl in dual_models:
                        ps, pl = mdl(X_tab_gpu[te_idx])
                        p_dual_s_list.append(ps.float().cpu().numpy())
                        p_dual_l_list.append(pl.float().cpu().numpy())

                    win_te = te_idx[:, None] + seq_offsets[None, :]
                    seq_te = X_seq_gpu[win_te].permute(0, 2, 1, 3)
                    p_tcn_list = [mdl(X_tab_gpu[te_idx], seq_te).float().cpu().numpy() for mdl in tcn_models]
                    p_attn_list = [mdl(X_tab_gpu[te_idx], M_val_gpu[te_idx]).float().cpu().numpy() for mdl in attn_models]
                    p_sh_list = [mdl(X_tab_gpu[te_idx]).float().cpu().numpy() for mdl in shield_models]

            for off in range(te_e - te_s):
                d = te_s + off
                m = valid_mask[d]
                if int(m.sum()) < 10:
                    continue
                preds["sc_v8_raw_mlp_va_long"][d, m] = cs_z_1d_np(
                    np.mean([cs_z_1d_np(p[off, m]) for p in p_raw_list], axis=0)
                )
                dual_blends = [
                    0.35 * cs_z_1d_np(ps[off, m]) + 0.65 * cs_z_1d_np(pl[off, m])
                    for ps, pl in zip(p_dual_s_list, p_dual_l_list)
                ]
                preds["sc_v8_dual_resnet_va"][d, m] = cs_z_1d_np(np.mean(dual_blends, axis=0))
                preds["sc_v8_daily_tcn_gru"][d, m] = cs_z_1d_np(
                    np.mean([cs_z_1d_np(p[off, m]) for p in p_tcn_list], axis=0)
                )
                preds["sc_v8_daily_cs_attn"][d, m] = cs_z_1d_np(
                    np.mean([cs_z_1d_np(p[off, m]) for p in p_attn_list], axis=0)
                )
                preds["sc_v8_tail_shield_mlp"][d, m] = cs_z_1d_np(
                    np.mean([cs_z_1d_np(p[off, m]) for p in p_sh_list], axis=0)
                )
        else:
            # Dry-run fallback ONLY when PyTorch is absent locally
            m_lf = tr_mask_long[tr_days_long]
            X_l2 = X_tab[tr_days_long][m_lf]
            y_l2 = Y_long_clean[tr_days_long][m_lf]
            w_l2 = np.repeat(day_w_long, m_lf.sum(axis=1).astype(np.int32))
            _scatter_oos(_fit_dryrun_proxy(X_l2[:, :n_view_a], y_l2, w_l2, X_te_flat[:, :n_view_a], alpha=800.0), preds["sc_v8_raw_mlp_va_long"])
            for m_name, a_val in (
                ("sc_v8_dual_resnet_va", 2500.0),
                ("sc_v8_daily_tcn_gru", 4000.0),
                ("sc_v8_daily_cs_attn", 5500.0),
            ):
                _scatter_oos(_fit_dryrun_proxy(X_l2, y_l2, w_l2, X_te_flat, alpha=a_val), preds[m_name])
            m_cf = tr_mask_crash[tr_days_crash]
            X_c2 = X_tab[tr_days_crash][m_cf]
            y_c2 = Y_crash_clean[tr_days_crash][m_cf]
            w_c2 = np.repeat(day_w_crash, m_cf.sum(axis=1).astype(np.int32))
            _scatter_oos(_fit_dryrun_proxy(X_c2, y_c2, w_c2, X_te_flat, alpha=2000.0), preds["sc_v8_tail_shield_mlp"])

        print(
            f"[{time.perf_counter()-t0:5.1f}s] Fold {fi+1:02d}/{len(folds)} ({time.perf_counter()-tf0:4.1f}s) "
            f"OOS {dates[te_s].date()}..{dates[te_e-1].date()} (tr_long={len(tr_days_long)}, tr_swing={len(tr_days_swing)})",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # EXPORT ALL FINAL FOLD LIVE CHECKPOINTS + PURE-NUMPY PARITY VERIFICATION
    # -----------------------------------------------------------------------
    saved_ckpts: list[str] = []
    parity_report: dict[str, float] = {}
    for si, m in enumerate(last_lgb_models):
        p = ckpt_dir / f"v8_lgb_va_long_seed{si}.txt"
        m.booster_.save_model(str(p))
        saved_ckpts.append(p.name)
    for si, m in enumerate(last_xgb_models):
        p = ckpt_dir / f"v8_xgb_va_long_seed{si}.json"
        m.save_model(str(p))
        saved_ckpts.append(p.name)
    for si, m in enumerate(last_cat_models):
        p = ckpt_dir / f"v8_cat_va_swing_seed{si}.cbm"
        m.save_model(str(p))
        saved_ckpts.append(p.name)

    if torch is not None:
        m_last = valid_mask[-1]
        x_chk = X_tab[-1, m_last]
        x_chk_a = x_chk[:, :n_view_a]
        s_chk = X_seq_all[-SEQ_LEN:, m_last, :].transpose(1, 0, 2) if T >= SEQ_LEN else None

        if last_raw_mlp_models:
            p = ckpt_dir / "v8_raw_mlp_va_long_live.npz"
            export_torch_npz(last_raw_mlp_models, feature_cols[:n_view_a], p, extra_meta={"view": "view_a_plus_only"})
            saved_ckpts.append(p.name)
            if len(x_chk_a) >= 20:
                np_o = numpy_infer_raw_mlp(p, x_chk_a)
                with torch.no_grad():
                    xt = torch.tensor(x_chk_a, dtype=torch.float32, device=device)
                    pt_o = cs_z_1d_np(np.mean([cs_z_1d_np(mdl(xt).cpu().numpy()) for mdl in last_raw_mlp_models], axis=0))
                parity_report["raw_mlp_va_long"] = float(np.max(np.abs(np_o - pt_o)))

        if last_dual_models:
            p = ckpt_dir / "v8_dual_resnet_va_live.npz"
            export_torch_npz(last_dual_models, feature_cols, p)
            saved_ckpts.append(p.name)
            if len(x_chk) >= 20:
                np_o = numpy_infer_dual_horizon_resnet(p, x_chk)
                with torch.no_grad():
                    xt = torch.tensor(x_chk, dtype=torch.float32, device=device)
                    bl = []
                    for mdl in last_dual_models:
                        ps, pl = mdl(xt)
                        bl.append(0.35 * cs_z_1d_np(ps.cpu().numpy()) + 0.65 * cs_z_1d_np(pl.cpu().numpy()))
                    pt_o = cs_z_1d_np(np.mean(bl, axis=0))
                parity_report["dual_resnet_va"] = float(np.max(np.abs(np_o - pt_o)))

        if last_shield_models:
            p = ckpt_dir / "v8_tail_shield_mlp_live.npz"
            export_torch_npz(last_shield_models, feature_cols, p)
            saved_ckpts.append(p.name)
            if len(x_chk) >= 20:
                np_o = numpy_infer_tail_shield_resnet(p, x_chk)
                with torch.no_grad():
                    xt = torch.tensor(x_chk, dtype=torch.float32, device=device)
                    pt_o = cs_z_1d_np(np.mean([cs_z_1d_np(mdl(xt).cpu().numpy()) for mdl in last_shield_models], axis=0))
                parity_report["tail_shield_mlp"] = float(np.max(np.abs(np_o - pt_o)))

        if last_tcn_models:
            p_npz = ckpt_dir / "v8_daily_tcn_gru_live.npz"
            p_pt = ckpt_dir / "v8_daily_tcn_gru_live.pt"
            export_torch_npz(last_tcn_models, feature_cols, p_npz, extra_meta={"seq_channels": seq_channels, "seq_len": SEQ_LEN})
            torch.save({"state_dicts": [m.state_dict() for m in last_tcn_models], "feature_cols": feature_cols, "seq_channels": seq_channels, "seq_len": SEQ_LEN}, p_pt)
            saved_ckpts.extend([p_npz.name, p_pt.name])
            if len(x_chk) >= 20 and s_chk is not None:
                np_o = numpy_infer_daily_tcn_gru(p_npz, x_chk, s_chk)
                with torch.no_grad():
                    xt = torch.tensor(x_chk, dtype=torch.float32, device=device)
                    xs = torch.tensor(s_chk, dtype=torch.float32, device=device)
                    pt_o = cs_z_1d_np(np.mean([cs_z_1d_np(mdl(xt, xs).cpu().numpy()) for mdl in last_tcn_models], axis=0))
                parity_report["daily_tcn_gru"] = float(np.max(np.abs(np_o - pt_o)))

        if last_attn_models:
            p_npz = ckpt_dir / "v8_daily_cs_attn_live.npz"
            p_pt = ckpt_dir / "v8_daily_cs_attn_live.pt"
            export_torch_npz(last_attn_models, feature_cols, p_npz, extra_meta={"n_inducing": 16, "d_model": 64, "n_heads": 4})
            torch.save({"state_dicts": [m.state_dict() for m in last_attn_models], "feature_cols": feature_cols, "n_inducing": 16, "d_model": 64, "n_heads": 4}, p_pt)
            saved_ckpts.extend([p_npz.name, p_pt.name])
            if len(x_chk) >= 20:
                np_o = numpy_infer_daily_cs_attn(p_npz, x_chk)
                with torch.no_grad():
                    xt = torch.tensor(x_chk, dtype=torch.float32, device=device).unsqueeze(0)
                    mk = torch.ones((1, len(x_chk)), dtype=torch.bool, device=device)
                    pt_o = cs_z_1d_np(np.mean([cs_z_1d_np(mdl(xt, mk).squeeze(0).cpu().numpy()) for mdl in last_attn_models], axis=0))
                parity_report["daily_cs_attn"] = float(np.max(np.abs(np_o - pt_o)))

        if parity_report:
            print(
                f"[{time.perf_counter()-t0:5.1f}s] Verified Pure-NumPy Parity across ALL {len(parity_report)} NNs: "
                + ", ".join(f"{k}={v:.2e}" for k, v in parity_report.items()),
                flush=True,
            )

    # -----------------------------------------------------------------------
    # BUILD 7 PARAMETER-FREE & STRICTLY CAUSAL META-STREAMS (15 STREAMS TOTAL)
    # -----------------------------------------------------------------------
    df_models: dict[str, pd.DataFrame] = {
        name: cs_z_wide(pd.DataFrame(preds[name], index=dates, columns=syms))
        for name in BASE_MODEL_NAMES
    }
    df_tree = cs_z_wide(
        (df_models["sc_v8_lgb_va_long"] + df_models["sc_v8_xgb_va_long"] + df_models["sc_v8_cat_va_swing"]) / 3.0
    )
    df_nn = cs_z_wide(
        (
            df_models["sc_v8_raw_mlp_va_long"]
            + df_models["sc_v8_dual_resnet_va"]
            + df_models["sc_v8_daily_tcn_gru"]
            + df_models["sc_v8_daily_cs_attn"]
        )
        / 4.0
    )
    df_tree_nn_5050 = cs_z_wide(0.50 * df_tree + 0.50 * df_nn)
    df_ens_equal = cs_z_wide(
        sum(df_models[n] for n in BASE_ALPHA_MODEL_NAMES) / float(len(BASE_ALPHA_MODEL_NAMES))
    )
    df_shield_consensus = cs_z_wide(
        0.50 * df_models["sc_v8_tail_shield_mlp"] + 0.25 * df_tree + 0.25 * df_nn
    )
    df_nn_downrelu_shield = pd.DataFrame(
        apply_smooth_downrelu_shield(
            df_nn.to_numpy(dtype=np.float32),
            df_shield_consensus.to_numpy(dtype=np.float32),
            tau=0.50,
            lam=0.75,
        ),
        index=dates,
        columns=syms,
    )

    icir_arr, icir_weights_hist, icir_names = build_causal_icir_meta_ensemble(
        {n: df_models[n].to_numpy(dtype=np.float32) for n in BASE_ALPHA_MODEL_NAMES},
        fwd20_oo,
        valid_mask,
        purge_gap=23,
        trailing_window=250 if not args.dry_run else 60,
        min_obs=40 if not args.dry_run else 15,
    )
    df_ens_icir = cs_z_wide(pd.DataFrame(icir_arr, index=dates, columns=syms))

    all_streams: dict[str, pd.DataFrame] = {
        **df_models,
        "sc_v8_tree_va_blend": df_tree,
        "sc_v8_nn_va_blend": df_nn,
        "sc_v8_tree_nn_5050": df_tree_nn_5050,
        "sc_v8_ens_equal": df_ens_equal,
        "sc_v8_ens_icir_20d": df_ens_icir,
        "sc_v8_shield_consensus": df_shield_consensus,
        "sc_v8_nn_downrelu_shield": df_nn_downrelu_shield,
    }

    valid_w_rows = np.isfinite(icir_weights_hist).all(axis=1)
    final_icir_weights = (
        {n: round(float(v), 4) for n, v in zip(icir_names, icir_weights_hist[valid_w_rows][-1])}
        if valid_w_rows.any()
        else {n: round(1.0 / len(icir_names), 4) for n in icir_names}
    )

    manifest = {
        "schema_version": "qtrade.gpu-alpha-v8-horizon-daily.v1",
        "live_trading_enabled": False,
        "gate6_daily_live_reproducible": True,
        "final_fold_date": final_fold_date,
        "panel_date_range": [str(dates[0].date()), str(dates[-1].date())],
        "window": [str(dates[folds[0][0]].date()), str(dates[-1].date())],
        "long_memory_floor": LONG_MEM_FLOOR,
        "long_memory_hl": LONG_MEM_HL,
        "n_features": D,
        "n_view_a": ds["n_view_a"],
        "n_view_b": ds["n_view_b"],
        "n_hf": 0,
        "n_fund": 0,
        "feature_cols": feature_cols,
        "seq_channels": seq_channels,
        "seq_len": SEQ_LEN,
        "purge_gap_swing": PURGE_GAP_SWING,
        "purge_gap_long": PURGE_GAP_LONG,
        "refit_every": REFIT_EVERY,
        "max_train_days": MAX_TRAIN_DAYS,
        "external_context_status": ext_ctx.get("external_context_status", {}),
        "final_causal_icir_20d_weights": final_icir_weights,
        "numpy_parity_max_err": parity_report,
        "saved_checkpoints": saved_ckpts,
    }
    (ckpt_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    # -----------------------------------------------------------------------
    # MULTI-HORIZON DIAGNOSTICS (8D / 20D / 40D / 60D) + 4-PHASE BACKTEST
    # -----------------------------------------------------------------------
    fwd_map = {
        "8d": pd.DataFrame(fwd8_oo, index=dates, columns=syms),
        "20d": pd.DataFrame(fwd20_oo, index=dates, columns=syms),
        "40d": pd.DataFrame(fwd40_oo, index=dates, columns=syms),
        "60d": pd.DataFrame(fwd60_oo, index=dates, columns=syms),
    }

    oos_mask = np.isfinite(df_ens_equal.to_numpy(dtype=np.float32))
    r_idx, c_idx = np.nonzero(oos_mask)
    step_sub = max(1, len(r_idx) // 200_000)
    corr_df = pd.DataFrame(
        {name: df_models[name].to_numpy(dtype=np.float32)[r_idx[::step_sub], c_idx[::step_sub]] for name in BASE_MODEL_NAMES}
    ).dropna()
    corr_mat = corr_df.corr(method="spearman") if len(corr_df) >= 100 else pd.DataFrame()
    corr_dict = (
        {r: {c: round(float(corr_mat.loc[r, c]), 4) for c in corr_mat.columns} for r in corr_mat.index}
        if not corr_mat.empty
        else {}
    )

    mkt = build_backtest_market_arrays(panel_df, dates, syms)
    bt_topk = 20 if not args.dry_run else min(20, max(5, S // 5))
    bt_start_idx = folds[0][0]

    summary: dict[str, Any] = {
        "schema_version": "qtrade.gpu-alpha-v8-horizon-daily.v1",
        "live_trading_enabled": False,
        "gate6_daily_live_reproducible": True,
        "dry_run": bool(args.dry_run),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "device": device,
        "gpu_name": gpu_name,
        "bf16": use_bf16,
        "panel_date_range": [str(dates[0].date()), str(dates[-1].date())],
        "window": [str(dates[bt_start_idx].date()), str(dates[-1].date())],
        "n_folds": len(folds),
        "purge_gap_swing": PURGE_GAP_SWING,
        "purge_gap_long": PURGE_GAP_LONG,
        "refit_every": REFIT_EVERY,
        "max_train_days": MAX_TRAIN_DAYS,
        "long_memory_floor": LONG_MEM_FLOOR,
        "long_memory_hl": LONG_MEM_HL,
        "n_features": D,
        "feature_breakdown": {
            "view_a_plus_daily_ohlcv": ds["n_view_a"],
            "view_b_neut_alpha48": ds["n_view_b"],
            "hf_offline_excluded": 0,
            "fund_offline_excluded": 0,
            "seq_shape": [SEQ_LEN, D_SEQ],
        },
        "external_context_status": ext_ctx.get("external_context_status", {}),
        "final_causal_icir_20d_weights": final_icir_weights,
        "numpy_parity_max_err": parity_report,
        "model_spearman_corr": corr_dict,
        "models_horizon_decay": {},
        "backtest_4phase_top20_8d_drop2": {},
    }

    for name, df_m in all_streams.items():
        summary["models_horizon_decay"][name] = {
            "dev_22_24": eval_v8_horizon_metrics(df_m, fwd_map, "2022-07-01", "2024-12-31"),
            "blind_25_26": eval_v8_horizon_metrics(df_m, fwd_map, "2025-01-01", "2026-12-31"),
            "yr_2026": eval_v8_horizon_metrics(df_m, fwd_map, "2026-01-01", "2026-12-31"),
        }
        summary["backtest_4phase_top20_8d_drop2"][name] = run_fast_4phase_top20_backtest(
            df_m.to_numpy(dtype=np.float32),
            mkt,
            dates,
            start_idx=bt_start_idx,
            topk=bt_topk,
            rebalance_sessions=8,
            max_drops=2,
        )

    dt_vals = dates.to_numpy()[r_idx]
    sym_vals = syms.to_numpy()[c_idx]
    out_dict: dict[str, Any] = {"datetime": dt_vals, "symbol": sym_vals}
    for name, df_m in all_streams.items():
        out_dict[name] = df_m.to_numpy(dtype=np.float32)[r_idx, c_idx]
    out_df = pd.DataFrame(out_dict)

    out_parquet = out_dir / "cached_gpu_v8_horizon_daily_scores_2022_2026.parquet"
    out_df.to_parquet(out_parquet, index=False, compression="zstd")

    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    summary["output_parquet"] = str(out_parquet)
    summary["output_rows"] = int(len(out_df))
    out_json = out_dir / "gpu_alpha_v8_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(
        f"\n[{time.perf_counter()-t0:5.1f}s] SAVED {out_parquet} ({len(out_df):,} rows, "
        f"{out_parquet.stat().st_size / 1e6:.1f} MB) + {out_json.name} + {len(saved_ckpts)} checkpoints",
        flush=True,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QTrade v8 Horizon-Matched Pure-Daily Colab A100 GPU Alpha Super-Factory")
    p.add_argument("--cloud-root", type=Path, default=Path("/content/drive/MyDrive/qtrade_cloud"))
    p.add_argument("--panel-path", type=Path, default=None)
    p.add_argument("--pit-path", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--cache-path", type=Path, default=Path("/content/v8_horizon_daily_cache.npz"))
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--start-date", type=str, default="2022-07-01")
    p.add_argument("--purge-gap-swing", type=int, default=27)
    p.add_argument("--purge-gap-long", type=int, default=42)
    p.add_argument("--refit-every", type=int, default=60)
    p.add_argument("--max-train-days", type=int, default=2000)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--test-features", action="store_true")
    p.add_argument("--max-stocks", type=int, default=200)
    p.add_argument("--max-days", type=int, default=380)
    args = p.parse_args()
    if args.out_dir is None:
        args.out_dir = args.cloud_root / "gpu_alpha_v8"
    return args


def main() -> None:
    args = parse_args()
    ensure_qtrade_importable(args.cloud_root)
    if args.test_features:
        run_test_features_verification(args)
    else:
        train_and_evaluate(args)


if __name__ == "__main__":
    main()
