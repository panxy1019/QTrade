"""QTrade v7 Mega-Scale Colab A100 GPU Alpha Super-Factory.

Strictly offline research (`LIVE_TRADING_ENABLED=false`). Never logs in to any
brokerage account or transmits any real order.

Empirical synthesis of QTrade Colab v5 & v6:
- Preserves un-neutralized cross-sectional price/vol/liquidity/microstructure
  features (View A, 35 features) that gave v5 huge Sealed Blind 2Y IC (0.091+)
  alongside PIT Shenwan industry-neutralized QTrade `alpha48_nextgen` (View B,
  48 features) + auto-joined strictly causal T-1 Drive minute-bar HF24
  microstructure (16 HF16 + 8 HF2) + daily fundamentals/valuation/turnover
  (8 FUND8) when available on Google Drive (83 core Dual-View features, expanding
  automatically up to 115 features!).
- Builds a strictly causal 20-day sequence tensor (`12` daily OHLCV/microstructure
  channels, automatically enriched up to `20` channels with 8 strictly T-1
  minute-derived intraday microstructure channels when HF16/HF2 are present!)
  to supercharge v6's 2026-positive Top-20 winner (`tcn_toptail`).
- Multi-Decade Historical Training Mode (`--full-history`, default auto-detect):
  supports longer lookback (`MAX_TRAIN_DAYS=1200`) with a `0.15` multi-regime
  structural memory floor + `HL=300` exponential decay (`0.15 + 0.85 * 0.5^(age/300)`)
  so crash regimes (2015 / 2018 / 2022 / 2024) are never forgotten!
- Eliminates noisy discrete LambdaRank relevance buckets (which overfit lottery
  spikes in v6) in favor of clean multi-horizon open-to-open continuous Gaussian
  rank targets (`0.25*5d + 0.50*8d + 0.25*15d`) + vol-adjusted 8d utility targets.
- Trains 7 diverse 3-seed bagged GPU model families under strict purged walk-forward
  (`PURGE_GAP=17`, `REFIT_EVERY=40`, `MAX_TRAIN_DAYS=1200` in full-history/auto mode):
    1. `sc_v7_lgb_huber`    : 3-seed LightGBM Huber (`num_leaves=15`, `min_child_samples=350`, `reg_lambda=30`)
    2. `sc_v7_cat_rmse`     : 3-seed GPU CatBoost RMSE (`depth=5`, `l2_leaf_reg=30`)
    3. `sc_v7_xgb_huber`    : 3-seed GPU XGBoost Pseudo-Huber (`max_depth=4`, `min_child_weight=200`, `reg_lambda=30`)
    4. `sc_v7_rank_mlp_res` : 3-seed bfloat16 Dual-Head Gated ResNet (0.48 Huber + 0.40 IC + 0.12 Gentle Top-Tail Util tau=0.90)
    5. `sc_v7_tcn_gru`      : 3-seed bfloat16 Multi-Scale Causal 1D-CNN (k=3,5,7) + GRU (20d x 12..20ch) + Tabular Fusion
    6. `sc_v7_cs_attn`      : 3-seed bfloat16 Cross-Sectional Induced Set Attention (ISAB, M=16, O(S*M))
    7. `sc_v7_raw_rank_mlp` : 3-seed bfloat16 Raw View-A Smooth RankMLP (un-neutralized View A ONLY, 0.55 Huber + 0.45 IC, 0% softmax!)
- Constructs parameter-free, asymmetric-veto & strictly causal meta-ensembles:
    - `sc_v7_tree_blend`, `sc_v7_nn_pure_blend`, `sc_v7_nn_pure_veto_tree20`, `sc_v7_tree_nn_5050`, `sc_v7_ens_equal`, `sc_v7_ens_icir`
- Evaluates Dev (`2022-07..2024-12`), Blind 2Y (`2025-01..2026-12`), and `2026`
  IC, IC-IR, Top-20 8d/20d, Top-5 8d, Bot-100 8d, plus a built-in 4-phase Top-20
  8d/Drop2 real-fee A-share portfolio backtest (`万2.5 不免五` + `千0.5` stamp + 5 bps slip).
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
from scipy.stats import norm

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
# CONSTANTS & SCHEMAS
# ---------------------------------------------------------------------------
VIEW_A_FEATURES: tuple[str, ...] = (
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
SEQ_LEN = 20

HF16_ALL_COLS: tuple[str, ...] = (
    "hf_rv",
    "hf_downside_rv_ratio",
    "hf_upside_rv_ratio",
    "hf_return_skew",
    "hf_return_kurt",
    "hf_close_vs_vwap",
    "hf_open30m_ret",
    "hf_midday_ret",
    "hf_last30m_ret",
    "hf_smart_money_spread",
    "hf_vol_price_corr",
    "hf_up_vol_share",
    "hf_vol_conc_top10pct",
    "hf_amihud_1m",
    "hf_intraday_max_dd",
    "hf_bar_efficiency",
)

HF2_ALL_COLS: tuple[str, ...] = (
    "hf2_bipower_jump",
    "hf2_realized_bipower_vol",
    "hf2_pm_minus_am_ret",
    "hf2_open_to_vwap",
    "hf2_am60_vol_share",
    "hf2_last30_vol_share",
    "hf2_vwap_slope_am_pm",
    "hf2_signed_vol_imb",
)

HF24_ALL_COLS: tuple[str, ...] = (*HF16_ALL_COLS, *HF2_ALL_COLS)

# Top 8 daily T-1 minute-bar channels dynamically appended to 20d sequence tensor when present
HF_SEQ_ENRICH_COLS: tuple[str, ...] = (
    "hf_rv",
    "hf_downside_rv_ratio",
    "hf_close_vs_vwap",
    "hf_smart_money_spread",
    "hf_last30m_ret",
    "hf2_bipower_jump",
    "hf2_pm_minus_am_ret",
    "hf2_signed_vol_imb",
)

FUND8_FEATURE_NAMES: tuple[str, ...] = (
    "fund_t1_ep_ttm",
    "fund_t1_bp",
    "fund_t1_sp_ttm",
    "fund_t1_dv_ttm",
    "fund_t1_neg_turnover_f20",
    "fund_t1_turnover_f_shock",
    "fund_t1_neg_vol_ratio5",
    "fund_t1_neg_log_cmv",
)

BASE_MODEL_NAMES: tuple[str, ...] = (
    "sc_v7_lgb_huber",
    "sc_v7_cat_rmse",
    "sc_v7_xgb_huber",
    "sc_v7_rank_mlp_res",
    "sc_v7_tcn_gru",
    "sc_v7_cs_attn",
    "sc_v7_raw_rank_mlp",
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


def cs_gauss_rank_wide(mat: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """Per-session Gaussianized rank transform N(0, 1) clipped to [-clip, clip]."""
    vals = mat.to_numpy(dtype=np.float64, copy=False)
    T, S = vals.shape
    out = np.full((T, S), np.nan, dtype=np.float32)
    for t in range(T):
        row = vals[t]
        m = np.isfinite(row)
        n = int(m.sum())
        if n < 20:
            continue
        valid_vals = row[m]
        order = np.argsort(valid_vals, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)
        # Average rank for exact ties
        sorted_v = valid_vals[order]
        if n > 1 and np.any(sorted_v[1:] == sorted_v[:-1]):
            idx = 0
            while idx < n:
                j = idx + 1
                while j < n and sorted_v[j] == sorted_v[idx]:
                    j += 1
                if j - idx > 1:
                    avg_r = 0.5 * (idx + 1 + j)
                    ranks[order[idx:j]] = avg_r
                idx = j
        u = (ranks - 0.5) / float(n)
        g = np.clip(norm.ppf(u), -clip, clip)
        out[t, m] = g.astype(np.float32)
    return pd.DataFrame(out, index=mat.index, columns=mat.columns)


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


# ---------------------------------------------------------------------------
# DATA LOADING (COLAB DRIVE + BUNDLE FALLBACK + OPTIONAL HF16/HF2 JOIN)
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


def load_market_and_external_data(
    cloud_root: Path,
    *,
    panel_path: Path | None = None,
    pit_path: Path | None = None,
    hf16_dir: Path | None = None,
    hf2_dir: Path | None = None,
    fund_dir: Path | None = None,
    full_history: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load stitched A-share panel (auto-detecting 2010-2026 multi-decade panels if present)
    + PIT Shenwan + optional external/HF24/daily_fundamentals cleanly."""
    repo_root = Path(__file__).resolve().parent.parent
    multi_decade_candidates = [
        cloud_root / "minute_bars" / "ashare_2010_2026_full_panel.parquet",
        cloud_root / "minute_bars" / "ashare_bundle_2759_full_2010_2026.parquet",
        cloud_root / "gpu_alpha_v7" / "ashare_2010_2026_stitched_panel.parquet",
        cloud_root / "gpu_alpha_v6" / "ashare_2010_2026_stitched_panel.parquet",
        cloud_root / "ashare_2010_2026_stitched_panel.parquet",
    ]
    standard_candidates = [
        cloud_root / "gpu_alpha_v6" / "ashare_2020_2026_stitched_panel.parquet",
        cloud_root / "minute_bars" / "ashare_bundle_2759_full_2020_2026.parquet",
        repo_root / "platform/runtime/opt_backtest/baidu_cleaned/ashare_bundle_2759_full_2020_2026.parquet",
    ]
    panel_candidates = [
        p
        for p in [
            panel_path,
            *multi_decade_candidates,
            *standard_candidates,
        ]
        if p is not None
    ]
    chosen_panel = next((p for p in panel_candidates if p.is_file()), None)

    if chosen_panel is not None:
        panel_df = pd.read_parquet(chosen_panel)
        panel_src = str(chosen_panel)
    else:
        # Fallback 1: stitch bundle + gcs_mirror exactly like Colab v5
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
                start_date="2010-01-01" if full_history else "2020-01-01",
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
                f"No A-share panel found. Checked {panel_candidates}, bundle_root, and {live_parquet}"
            )

    panel_df = normalize_panel_columns(panel_df)

    # PIT Shenwan industry classification + ALL 3 additional external context tables
    pit_candidates = [
        p
        for p in [
            pit_path,
            cloud_root / "gpu_alpha_v6" / "external_sw_pit_industry_hist.parquet",
            cloud_root / "gpu_alpha_v7" / "external_sw_pit_industry_hist.parquet",
            cloud_root / "gcs_mirror/qtrade-local-mirror/qtrade_research/live_panels/external_sw_pit_industry_hist/latest.parquet",
            Path("/content/qtrade/platform/runtime/opt_backtest/gcs_mirror/qtrade-local-mirror/qtrade_research/live_panels/external_sw_pit_industry_hist/latest.parquet"),
            repo_root / "platform/runtime/opt_backtest/gcs_mirror/qtrade-local-mirror/qtrade_research/live_panels/external_sw_pit_industry_hist/latest.parquet",
        ]
        if p is not None
    ]
    chosen_pit = next((p for p in pit_candidates if p.is_file()), None)
    pit_df = pd.read_parquet(chosen_pit) if chosen_pit is not None else None

    # External Shenwan L1 indices, CN/US yields, 19-ETF style spreads (check Drive mirror, v6/v7 dirs, unpacked bundle, local repo)
    mirror_panels = [
        cloud_root / "gcs_mirror/qtrade-local-mirror/qtrade_research/live_panels",
        Path("/content/qtrade/platform/runtime/opt_backtest/gcs_mirror/qtrade-local-mirror/qtrade_research/live_panels"),
        repo_root / "platform/runtime/opt_backtest/gcs_mirror/qtrade-local-mirror/qtrade_research/live_panels",
    ]
    def _load_optional_panel(name: str) -> tuple[pd.DataFrame | None, str]:
        direct_cands = [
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

    # Optional Drive HF16 + HF2 + daily_fundamentals directories (2010-2026, graceful if absent!)
    def _load_parquet_dir(
        explicit: Path | None,
        rel_sub: str,
        preferred_glob: str = "*.parquet",
    ) -> tuple[pd.DataFrame | None, str]:
        cands = [
            p
            for p in [
                explicit,
                cloud_root / "minute_bars" / rel_sub,
                cloud_root / rel_sub,
            ]
            if p is not None and p.is_dir()
        ]
        for d in cands:
            files = sorted(d.glob(preferred_glob))
            if not files and preferred_glob != "*.parquet":
                files = sorted(d.glob("*.parquet"))
            if not files:
                continue
            frames: list[pd.DataFrame] = []
            for fp in files:
                try:
                    part = pd.read_parquet(fp)
                    if not part.empty:
                        frames.append(part)
                except Exception:
                    continue
            if frames:
                merged = pd.concat(frames, ignore_index=True)
                dcol = "datetime" if "datetime" in merged.columns else ("date" if "date" in merged.columns else None)
                if dcol is not None and "symbol" in merged.columns:
                    merged["datetime"] = pd.to_datetime(merged[dcol]).dt.normalize()
                    merged["symbol"] = merged["symbol"].astype(str)
                    merged = merged.drop_duplicates(["datetime", "symbol"], keep="last")
                    span = f"{merged['datetime'].min().date()}..{merged['datetime'].max().date()} ({len(files)} files)"
                    return merged, f"{d} [{span}]"
        return None, "absent"

    hf16_df, hf16_info = _load_parquet_dir(hf16_dir, "hf16_daily_factors", "hf16_1m_*.parquet")
    hf2_df, hf2_info = _load_parquet_dir(hf2_dir, "hf2_smart_daily_factors", "hf2_1m_*.parquet")
    fund_df, fund_info = _load_parquet_dir(fund_dir, "daily_fundamentals", "stock_indicator_*.parquet")

    ext_ctx: dict[str, Any] = {
        "panel_source": panel_src,
        "pit_industry_df": pit_df,
        "sw_l1_index_df": sw_idx_df,
        "macro_yield_df": yield_df,
        "etf_19_df": etf_19_df,
        "hf16_df": hf16_df,
        "hf2_df": hf2_df,
        "stock_indicator_df": fund_df,
        "hf16_info": hf16_info,
        "hf2_info": hf2_info,
        "fund_info": fund_info,
        "external_context_status": external_context_status,
    }
    return panel_df, ext_ctx


# ---------------------------------------------------------------------------
# DUAL-VIEW FEATURE MATRIX (VIEW A RAW + VIEW B NEUTRALIZED ALPHA48 + HF T-1)
# AND 20D x 12CH CAUSAL SEQUENCE TENSOR
# ---------------------------------------------------------------------------
def build_view_a_and_seq_tensors(
    panel_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    syms: pd.Index,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Build View A (35 un-neutralized CS Z-score features) + 20d x 12ch causal sequence array."""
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

    log_v = np.log1p(v.clip(lower=0.0))
    pv_corr10 = _rolling_corr_wide(c, log_v, 10, 6)
    pv_corr20 = _rolling_corr_wide(c, log_v, 20, 12)

    dv5 = dv.rolling(5, min_periods=3).mean()
    dv20 = dv.rolling(20, min_periods=10).mean()
    dv60 = dv.rolling(60, min_periods=20).mean()
    illiq = r1.abs() / (dv / 1e8 + 1e-6)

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
        "raw_fip60": cs_z_wide(
            np.sign(r60) * (2.0 * (r1 > 0.0).astype(np.float32).rolling(60, min_periods=30).mean() - 1.0)
        ),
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
    }

    view_a_names = list(VIEW_A_FEATURES)
    X_view_a = np.stack(
        [np.nan_to_num(view_a_mats[k].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) for k in view_a_names],
        axis=-1,
    )

    # 12-channel strictly causal daily sequence tensor (T, S, 12)
    mkt_r1 = r1.median(axis=1)
    rel_r1 = r1.sub(mkt_r1, axis=0)
    v_ma20 = v.rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    log_v_ratio = np.log((v / v_ma20).clip(0.05, 20.0))
    signed_vol = np.tanh((r1 / 0.025).clip(-4.0, 4.0)) * np.log1p((v / v_ma20).clip(0.0, 20.0))
    amt_z_raw = np.log1p(dv.clip(lower=0.0))
    dist_ma20 = (c / c.rolling(20, min_periods=5).mean().replace(0.0, np.nan)) - 1.0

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


def build_optional_causal_hf_and_fund_blocks(
    ext_ctx: dict[str, Any],
    dates: pd.DatetimeIndex,
    syms: pd.Index,
    min_date_coverage: float = 0.25,
) -> tuple[np.ndarray | None, list[str], np.ndarray | None, list[str], np.ndarray | None, list[str]]:
    """Gracefully join strictly causal T-1 HF24 (16 HF16 + 8 HF2) + daily fundamentals (FUND8)
    AND extract up to 8 strictly causal T-1 daily minute-bar channels for 20d sequence enrichment.

    Returns:
      (X_hf_tab, hf_tab_names, X_fund_tab, fund_tab_names, X_hf_seq, hf_seq_names)
    """
    hf16_df = ext_ctx.get("hf16_df")
    hf2_df = ext_ctx.get("hf2_df")
    fund_df = ext_ctx.get("stock_indicator_df")

    hf_tab_arrays: list[np.ndarray] = []
    hf_tab_names: list[str] = []
    hf_seq_arrays: list[np.ndarray] = []
    hf_seq_names: list[str] = []

    min_stocks_per_day = max(20, int(0.05 * len(syms)))
    hf_seq_set = set(HF_SEQ_ENRICH_COLS)

    for col in HF24_ALL_COLS:
        src = hf16_df if col.startswith("hf_") else hf2_df
        if src is None or src.empty or col not in src.columns:
            continue
        sub = src[src["symbol"].isin(syms)]
        if sub.empty:
            continue
        piv = (
            sub.pivot(index="datetime", columns="symbol", values=col)
            .reindex(index=dates, columns=syms)
            .astype(np.float32)
        )
        # Strictly causal T-1 shift so day-t signal NEVER leaks day-t intraday/un-synced bars!
        piv_t1 = piv.shift(1)
        valid_days = float((piv_t1.notna().sum(axis=1) >= min_stocks_per_day).mean())
        if valid_days < min_date_coverage:
            continue
        # Tabular HF feature: 50% 5d + 50% 20d causal rolling average -> CS MAD Z-score
        sm = 0.5 * piv_t1.rolling(5, min_periods=1).mean() + 0.5 * piv_t1.rolling(20, min_periods=1).mean()
        z_tab = cs_z_wide(sm)
        hf_tab_arrays.append(np.nan_to_num(z_tab.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0))
        hf_tab_names.append(f"hf_t1_{col}")

        # Sequence HF channel: unsmoothed daily T-1 CS MAD Z-score so 20d TCN+GRU learns raw temporal dynamics!
        if col in hf_seq_set:
            z_seq = cs_z_wide(piv_t1)
            hf_seq_arrays.append(np.nan_to_num(z_seq.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0))
            hf_seq_names.append(f"seq_hf_t1_{col}")

    # Daily Fundamentals / Valuation / Turnover Indicators (strictly T-1 lagged!)
    fund_arrays: list[np.ndarray] = []
    fund_names: list[str] = []
    if isinstance(fund_df, pd.DataFrame) and not fund_df.empty:
        f_sub = fund_df[fund_df["symbol"].isin(syms)]
        if not f_sub.empty:
            def _piv_fund_t1(*col_aliases: str) -> pd.DataFrame | None:
                for cname in col_aliases:
                    if cname in f_sub.columns:
                        p = (
                            f_sub.pivot(index="datetime", columns="symbol", values=cname)
                            .reindex(index=dates, columns=syms)
                            .astype(np.float32)
                        )
                        p_t1 = p.shift(1)  # Strictly causal T-1!
                        cov = float((p_t1.notna().sum(axis=1) >= min_stocks_per_day).mean())
                        if cov >= min_date_coverage:
                            return p_t1
                return None

            pe_p = _piv_fund_t1("pe_ttm", "pe")
            pb_p = _piv_fund_t1("pb")
            ps_p = _piv_fund_t1("ps_ttm", "ps")
            dv_p = _piv_fund_t1("dv_ttm", "dv_ratio")
            tf_p = _piv_fund_t1("turnover_rate_f", "turnover_rate")
            vr_p = _piv_fund_t1("volume_ratio")
            lcmv_p = _piv_fund_t1("log_cmv")
            if lcmv_p is None:
                cmv_raw = _piv_fund_t1("circ_mv", "total_mv")
                if cmv_raw is not None:
                    lcmv_p = np.log1p(cmv_raw.clip(lower=0.0))

            fund_mats: dict[str, pd.DataFrame | None] = {
                "fund_t1_ep_ttm": ((1.0 / pe_p.where(pe_p > 0.0)).fillna(0.0).where(pe_p.notna()) if pe_p is not None else None),
                "fund_t1_bp": ((1.0 / pb_p.where(pb_p > 0.0)).fillna(0.0).where(pb_p.notna()) if pb_p is not None else None),
                "fund_t1_sp_ttm": ((1.0 / ps_p.where(ps_p > 0.0)).fillna(0.0).where(ps_p.notna()) if ps_p is not None else None),
                "fund_t1_dv_ttm": (dv_p.clip(lower=0.0, upper=25.0) if dv_p is not None else None),
                "fund_t1_neg_turnover_f20": (
                    -np.log1p(tf_p.clip(lower=0.0).rolling(20, min_periods=3).mean()) if tf_p is not None else None
                ),
                "fund_t1_turnover_f_shock": (
                    -(
                        tf_p.clip(lower=0.0).rolling(5, min_periods=2).mean()
                        / (tf_p.clip(lower=0.0).rolling(20, min_periods=3).mean() + 1e-4)
                        - 1.0
                    ).clip(-3.0, 5.0)
                    if tf_p is not None
                    else None
                ),
                "fund_t1_neg_vol_ratio5": (
                    -np.log1p(vr_p.clip(lower=0.0).rolling(5, min_periods=2).mean()) if vr_p is not None else None
                ),
                "fund_t1_neg_log_cmv": (-lcmv_p if lcmv_p is not None else None),
            }
            for fname in FUND8_FEATURE_NAMES:
                mat = fund_mats.get(fname)
                if mat is not None:
                    zf = cs_z_wide(mat)
                    fund_arrays.append(np.nan_to_num(zf.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0))
                    fund_names.append(fname)

    X_hf_tab = np.stack(hf_tab_arrays, axis=-1) if hf_tab_arrays else None
    X_fund_tab = np.stack(fund_arrays, axis=-1) if fund_arrays else None
    X_hf_seq = np.stack(hf_seq_arrays, axis=-1) if hf_seq_arrays else None
    return X_hf_tab, hf_tab_names, X_fund_tab, fund_names, X_hf_seq, hf_seq_names


def build_dual_view_dataset(
    panel_df: pd.DataFrame,
    ext_ctx: dict[str, Any],
    *,
    t0: float,
) -> dict[str, Any]:
    """Build complete Dual-View (View A + View B + optional T-1 HF) + 20d x 12ch Seq + Clean Targets."""
    from qtrade.research.external_data_enrichment import build_pit_industry_matrix
    from qtrade.research.strategy_optimization import (
        ALPHA36_FACTORS,
        compute_factor_panel,
        preprocess_cross_section,
    )

    tradable = sorted(s for s in panel_df["symbol"].unique() if s != "sh510300")
    pit_df = ext_ctx.get("pit_industry_df")

    # --- View B: exact QTrade alpha48_nextgen neutralized by PIT Shenwan industry ---
    ext_4_keys = ("pit_industry_df", "sw_l1_index_df", "macro_yield_df", "etf_19_df")
    passed_ext = {k: ext_ctx[k] for k in ext_4_keys if ext_ctx.get(k) is not None and not ext_ctx[k].empty}
    ext_summary_str = ", ".join(
        f"{k}={'OK(' + str(len(passed_ext[k])) + ')' if k in passed_ext else 'MISSING'}"
        for k in ext_4_keys
    )
    print(
        f"[{time.perf_counter()-t0:5.1f}s] External Context ({len(passed_ext)}/4 loaded -> compute_factor_panel): {ext_summary_str}",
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

    # Standardize raw-magnitude level_preserve/size columns inside View B so NN inputs are unit-scale
    for j, col in enumerate(view_b_raw_cols):
        if col in VIEW_B_RESCALE_COLS:
            mat = pd.DataFrame(X_view_b[:, :, j], index=dates, columns=syms)
            X_view_b[:, :, j] = cs_z_wide(mat, clip=3.5).to_numpy(dtype=np.float32)
    X_view_b = np.nan_to_num(np.clip(X_view_b, -4.0, 4.0), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    view_b_names = [f"neut_{c}" for c in view_b_raw_cols]

    print(
        f"[{time.perf_counter()-t0:5.1f}s] Built View B (PIT industry-neutralized Alpha48): "
        f"{X_view_b.shape} ({len(view_b_names)} features)",
        flush=True,
    )

    # --- View A (35 un-neutralized CS Z-scores) + 20d x 12ch Causal Sequence ---
    X_view_a, view_a_names, X_seq_all = build_view_a_and_seq_tensors(panel_df, dates, syms)
    print(
        f"[{time.perf_counter()-t0:5.1f}s] Built View A (un-neutralized CS Z-score): "
        f"{X_view_a.shape} ({len(view_a_names)} features) + Seq {X_seq_all.shape}",
        flush=True,
    )

    # --- Optional strictly causal T-1 HF24 (HF16+HF2) + Daily Fundamentals + Sequence Enrichment ---
    X_hf_tab, hf_names, X_fund_tab, fund_names, X_hf_seq, hf_seq_names = build_optional_causal_hf_and_fund_blocks(
        ext_ctx, dates, syms
    )
    blocks = [X_view_a, X_view_b]
    feature_cols = view_a_names + view_b_names
    seq_channel_names = list(SEQ_CHANNELS)

    if X_hf_tab is not None and hf_names:
        blocks.append(X_hf_tab)
        feature_cols.extend(hf_names)
        print(
            f"[{time.perf_counter()-t0:5.1f}s] Joined strictly causal T-1 minute HF24 tabular factors: "
            f"+{len(hf_names)} features ({hf_names[:4]}...)",
            flush=True,
        )
    else:
        print(
            f"[{time.perf_counter()-t0:5.1f}s] Minute HF16/HF2 factors absent or <25% coverage "
            f"(hf16={ext_ctx.get('hf16_info', 'absent')}, hf2={ext_ctx.get('hf2_info', 'absent')}).",
            flush=True,
        )

    if X_fund_tab is not None and fund_names:
        blocks.append(X_fund_tab)
        feature_cols.extend(fund_names)
        print(
            f"[{time.perf_counter()-t0:5.1f}s] Joined strictly causal T-1 daily fundamentals (FUND8): "
            f"+{len(fund_names)} features ({fund_names[:4]}...)",
            flush=True,
        )
    else:
        print(
            f"[{time.perf_counter()-t0:5.1f}s] Daily fundamentals absent or <25% coverage "
            f"(fund={ext_ctx.get('fund_info', 'absent')}).",
            flush=True,
        )

    if X_hf_seq is not None and hf_seq_names:
        X_seq_all = np.concatenate([X_seq_all, X_hf_seq], axis=-1).astype(np.float32)
        seq_channel_names.extend(hf_seq_names)
        print(
            f"[{time.perf_counter()-t0:5.1f}s] Enriched 20d Sequence Tensor with +{len(hf_seq_names)} "
            f"strictly causal T-1 minute channels -> {X_seq_all.shape}",
            flush=True,
        )

    X_tab = np.concatenate(blocks, axis=-1).astype(np.float32)
    X_tab = np.nan_to_num(X_tab, nan=0.0, posinf=0.0, neginf=0.0)
    # Zero out invalid (ineligible/unlisted) positions strictly
    X_tab[~valid_mask] = 0.0
    X_seq_all = np.nan_to_num(X_seq_all, nan=0.0, posinf=0.0, neginf=0.0)
    X_seq_all[~valid_mask] = 0.0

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

    # --- Clean Multi-Horizon Open-to-Open Targets (NO LambdaRank buckets!) ---
    ho = eq_sub.pivot(index="datetime", columns="symbol", values="hfq_open").reindex(index=dates, columns=syms).astype(np.float64)
    hc = eq_sub.pivot(index="datetime", columns="symbol", values="hfq_close").reindex(index=dates, columns=syms).astype(np.float64)
    r1 = _safe_pct_change(hc, 1)
    causal_vol20 = r1.rolling(20, min_periods=10).std(ddof=1).clip(lower=0.008)

    entry_o = ho.shift(-1).replace(0.0, np.nan)
    fwd5_oo = (ho.shift(-6) / entry_o) - 1.0
    fwd8_oo = (ho.shift(-9) / entry_o) - 1.0
    fwd15_oo = (ho.shift(-16) / entry_o) - 1.0
    fwd20_oo = (ho.shift(-21) / entry_o) - 1.0

    y_rank_5d = cs_gauss_rank_wide(fwd5_oo, clip=3.0)
    y_rank_8d = cs_gauss_rank_wide(fwd8_oo, clip=3.0)
    y_rank_15d = cs_gauss_rank_wide(fwd15_oo, clip=3.0)
    y_multi_raw = 0.25 * y_rank_5d + 0.50 * y_rank_8d + 0.25 * y_rank_15d
    y_multi_rank = cs_z_wide(y_multi_raw, clip=3.0)

    raw_voladj_8d = fwd8_oo / (causal_vol20 * math.sqrt(8.0))
    y_voladj_8d = cs_z_wide(raw_voladj_8d, clip=3.0)

    return {
        "X_tab": X_tab,
        "X_seq_all": X_seq_all,
        "valid_mask": valid_mask,
        "train_elig_mask": train_elig_mask,
        "Y_rank_8d": y_rank_8d.to_numpy(dtype=np.float32),
        "Y_multi_rank": y_multi_rank.to_numpy(dtype=np.float32),
        "Y_voladj_8d": y_voladj_8d.to_numpy(dtype=np.float32),
        "fwd8_oo": fwd8_oo.to_numpy(dtype=np.float32),
        "fwd20_oo": fwd20_oo.to_numpy(dtype=np.float32),
        "dates": dates,
        "syms": syms,
        "feature_cols": feature_cols,
        "seq_channels": seq_channel_names,
        "n_view_a": len(view_a_names),
        "n_view_b": len(view_b_names),
        "n_hf": len(hf_names),
        "n_fund": len(fund_names),
        "n_seq_hf": len(hf_seq_names),
    }


# ---------------------------------------------------------------------------
# PYTORCH DEEP MODEL FAMILIES (MODELS 4, 5, 6) + STABILIZED HYBRID LOSS
# ---------------------------------------------------------------------------
if torch is not None:

    class DualHeadGatedResNet(nn.Module):
        """Model 4: Dual-Head Gated Residual MLP (100% pure-NumPy inferable)."""

        def __init__(self, d_in: int, h1: int = 160, h2: int = 96, h3: int = 48, dropout: float = 0.25):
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

            self.head_rank = nn.Linear(h3, 1)
            self.skip_rank = nn.Linear(d_in, 1)
            self.head_util = nn.Linear(h3, 1)
            self.skip_util = nn.Linear(d_in, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h1 = F.silu(self.ln1(self.fc1(x))) * torch.sigmoid(self.gate1(x))
            h1 = self.drop1(h1)
            h2 = F.silu(self.ln2(self.fc2(h1))) * torch.sigmoid(self.gate2(h1))
            h2 = self.drop2(h2)
            h3 = F.silu(self.ln3(self.fc3(h2)))
            h3 = self.drop3(h3)
            out_rank = (self.head_rank(h3) + 0.25 * self.skip_rank(x)).squeeze(-1)
            out_util = (self.head_util(h3) + 0.25 * self.skip_util(x)).squeeze(-1)
            return out_rank, out_util

    class MultiScaleTCNGRU(nn.Module):
        """Model 5: Multi-Scale Causal 1D-CNN (k=3,5,7) + GRU (20d x 12ch) + Dual-View Fusion."""

        def __init__(self, d_tab: int, d_seq: int = 12, conv_ch: int = 24, gru_h: int = 48, dropout: float = 0.25):
            super().__init__()
            self.conv3 = nn.Conv1d(d_seq, conv_ch, kernel_size=3, padding=0)
            self.conv5 = nn.Conv1d(d_seq, conv_ch, kernel_size=5, padding=0)
            self.conv7 = nn.Conv1d(d_seq, conv_ch, kernel_size=7, padding=0)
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
            c7 = F.silu(self.conv7(F.pad(s, (6, 0))))
            cat_c = torch.cat([c3, c5, c7], dim=1).transpose(1, 2)  # (N, L, 72)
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
        """Multi-Head Attention Block with float32 softmax stability and pure-NumPy exportable weights."""

        def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.20):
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
            q_in: torch.Tensor,          # (B, Lq, H)
            kv_in: torch.Tensor,         # (B, Lk, H)
            kv_mask: torch.Tensor | None = None,  # (B, Lk) bool (True=valid)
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

    class CSContextAttentionISAB(nn.Module):
        """Model 6: Cross-Sectional Induced Set Attention Net (ISAB, M=16, O(S*M) memory/time)."""

        def __init__(
            self,
            d_in: int,
            d_model: int = 64,
            n_heads: int = 4,
            n_inducing: int = 16,
            dropout: float = 0.22,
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
            # x: (B, S, D), mask: (B, S) bool
            B = x.shape[0]
            e = self.in_drop(F.silu(self.in_ln(self.in_fc(x))))
            ind = self.inducing.expand(B, -1, -1)
            h_ctx = self.mab_to_ctx(ind, e, kv_mask=mask)        # (B, M=16, H)
            e_ctx = self.mab_to_stock(e, h_ctx, kv_mask=None)    # (B, S, H)
            rel_dev = e - e_ctx
            feat = torch.cat([e_ctx, rel_dev], dim=-1)
            h = self.read_drop(F.silu(self.read_ln1(self.read_fc1(feat))))
            return (self.read_head(h) + 0.25 * self.skip(x)).squeeze(-1)

    class RawViewARankMLP(nn.Module):
        """Model 7: Dedicated Smooth LayerNorm+SiLU Residual RankMLP strictly on View A
        un-neutralized features (zero top-tail softmax collapse; 100% pure-NumPy inferable)."""

        def __init__(self, d_in: int, h1: int = 96, h2: int = 48, dropout: float = 0.25):
            super().__init__()
            self.fc1 = nn.Linear(d_in, h1)
            self.ln1 = nn.LayerNorm(h1)
            self.drop1 = nn.Dropout(dropout)
            self.fc2 = nn.Linear(h1, h2)
            self.ln2 = nn.LayerNorm(h2)
            self.drop2 = nn.Dropout(dropout * 0.6)
            self.head = nn.Linear(h2, 1)
            self.skip = nn.Linear(d_in, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h1 = self.drop1(F.silu(self.ln1(self.fc1(x))))
            h2 = self.drop2(F.silu(self.ln2(self.fc2(h1))))
            return (self.head(h2) + 0.25 * self.skip(x)).squeeze(-1)

    def batched_smooth_rank_loss(
        pred_rank: torch.Tensor,     # (B, S)
        y_multi_rank: torch.Tensor,  # (B, S)
        mask: torch.Tensor,          # (B, S) bool
        day_w: torch.Tensor,         # (B,)
    ) -> torch.Tensor:
        """Pure smooth continuous rank loss (0.55 Huber + 0.45 -Pearson_IC, 0% Top-K softmax!)."""
        sr = pred_rank.float()
        yr = y_multi_rank.float()
        mf = mask.float()
        cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
        valid_day = (cnt.squeeze(1) >= 10.0).float()
        dw = day_w.float() * valid_day

        huber_elem = F.huber_loss(sr, yr, reduction="none", delta=1.0)
        loss_huber = (huber_elem * mf).sum(dim=1) / cnt.squeeze(1)

        sr_mean = (sr * mf).sum(dim=1, keepdim=True) / cnt
        sr_c = (sr - sr_mean) * mf
        yr_mean = (yr * mf).sum(dim=1, keepdim=True) / cnt
        yr_c = (yr - yr_mean) * mf
        loss_ic = -(sr_c * yr_c).sum(dim=1) / (
            sr_c.norm(dim=1).clamp_min(1e-6) * yr_c.norm(dim=1).clamp_min(1e-6)
        )
        loss_reg = 1e-3 * (((sr ** 2) * mf).sum(dim=1) / cnt.squeeze(1))
        per_day = 0.55 * loss_huber + 0.45 * loss_ic + loss_reg
        return (per_day * dw).sum() / dw.sum().clamp_min(1e-6)

    def batched_v7_hybrid_loss(
        pred_rank: torch.Tensor,     # (B, S)
        pred_util: torch.Tensor,     # (B, S)
        y_multi_rank: torch.Tensor,  # (B, S)
        y_voladj_8d: torch.Tensor,   # (B, S)
        mask: torch.Tensor,          # (B, S) bool
        day_w: torch.Tensor,         # (B,)
        *,
        tau_util: float = 0.90,
        w_huber: float = 0.48,
        w_ic: float = 0.40,
        w_util: float = 0.12,
    ) -> torch.Tensor:
        """Stabilized Hybrid Continuous Loss (gentle top-tail utility to prevent v6 lottery overfitting):
        0.48 * Huber(rank) + 0.40 * (-Pearson_IC) + 0.12 * (-Gentle Top-Tail Softmax Utility, tau=0.90)
        """
        sr = pred_rank.float()
        su = pred_util.float()
        yr = y_multi_rank.float()
        yv = y_voladj_8d.float()
        mf = mask.float()
        cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
        valid_day = (cnt.squeeze(1) >= 10.0).float()
        dw = day_w.float() * valid_day

        # 1) Masked Huber loss on continuous multi-horizon Gaussian rank target
        huber_elem = F.huber_loss(sr, yr, reduction="none", delta=1.0)
        loss_huber = (huber_elem * mf).sum(dim=1) / cnt.squeeze(1)

        # 2) Masked cross-sectional Pearson IC on rank head
        sr_mean = (sr * mf).sum(dim=1, keepdim=True) / cnt
        sr_c = (sr - sr_mean) * mf
        yr_mean = (yr * mf).sum(dim=1, keepdim=True) / cnt
        yr_c = (yr - yr_mean) * mf
        loss_ic = -(sr_c * yr_c).sum(dim=1) / (
            sr_c.norm(dim=1).clamp_min(1e-6) * yr_c.norm(dim=1).clamp_min(1e-6)
        )

        # 3) Gentle Top-Tail Softmax Utility (tau=0.90, w_util=0.12) on vol-adjusted 8d excess return
        su_mean = (su * mf).sum(dim=1, keepdim=True) / cnt
        su_var = (((su - su_mean) ** 2) * mf).sum(dim=1, keepdim=True) / cnt
        zu = (su - su_mean) / su_var.sqrt().clamp_min(1e-4)
        zu_masked = zu.masked_fill(~mask, -1e4)
        w_port = F.softmax(zu_masked / tau_util, dim=1)
        loss_util = -(w_port * (yv * mf)).sum(dim=1)

        # Mild scale regularization
        loss_reg = 1e-3 * ((((sr ** 2) + (su ** 2)) * 0.5 * mf).sum(dim=1) / cnt.squeeze(1))

        per_day = w_huber * loss_huber + w_ic * loss_ic + w_util * loss_util + loss_reg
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
# PURE-NUMPY LIVE INFERENCE HELPERS (ZERO PYTORCH NEEDED IN PRODUCTION!)
# ---------------------------------------------------------------------------
def _np_silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _np_layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps)) * w + b


def numpy_infer_dual_head_resnet(npz_path: Path, x_day: np.ndarray) -> np.ndarray:
    """Pure-NumPy inference for exported `v7_rank_mlp_res_live_weights.npz` on (S, D)."""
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
        out_r = (h3 @ z[p + "head_rank.weight"].T + z[p + "head_rank.bias"] + 0.25 * (x @ z[p + "skip_rank.weight"].T + z[p + "skip_rank.bias"])).squeeze(-1)
        out_u = (h3 @ z[p + "head_util.weight"].T + z[p + "head_util.bias"] + 0.25 * (x @ z[p + "skip_util.weight"].T + z[p + "skip_util.bias"])).squeeze(-1)
        preds.append(0.80 * cs_z_1d_np(out_r) + 0.20 * cs_z_1d_np(out_u))
    return cs_z_1d_np(np.mean(preds, axis=0))


def numpy_infer_raw_rank_mlp(npz_path: Path, x_view_a_day: np.ndarray) -> np.ndarray:
    """Pure-NumPy inference for exported `v7_raw_rank_mlp_live.npz` on View A (S, n_view_a)."""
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


def apply_bottom_quantile_veto(
    primary_arr: np.ndarray,
    veto_arr: np.ndarray,
    bottom_pct: float = 0.20,
) -> np.ndarray:
    """Asymmetric landmine veto: keep primary score order among non-vetoed stocks,
    pushing bottom `bottom_pct` of `veto_arr` strictly below all non-vetoed candidates."""
    T, S = primary_arr.shape
    out = primary_arr.astype(np.float32, copy=True)
    for t in range(T):
        p = primary_arr[t]
        v = veto_arr[t]
        m = np.isfinite(p) & np.isfinite(v)
        if int(m.sum()) < 20:
            continue
        q_cut = float(np.quantile(v[m], bottom_pct))
        vetoed = m & (v <= q_cut)
        if vetoed.any():
            min_ok = float(np.min(p[m]))
            out[t, vetoed] = (min_ok - 5.0) + 0.1 * p[vetoed]
    return out


# ---------------------------------------------------------------------------
# STRICTLY CAUSAL TRAILING-250D IC-IR META-ENSEMBLE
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
    model_preds: dict[str, np.ndarray],  # name -> (T, S) cs-z-scored float32
    fwd8_oo: np.ndarray,                 # (T, S) realized 8d open-to-open return
    valid_mask: np.ndarray,              # (T, S) bool
    *,
    purge_gap: int = 17,
    trailing_window: int = 250,
    min_obs: int = 40,
    dirichlet_shrink: float = 0.45,
    weight_floor: float = 0.06,
    weight_cap: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Strictly causal trailing-250d OOS IC-IR adaptive weights with Dirichlet shrinkage.

    Weights on day `t` use ONLY daily OOS ICs from `d <= t - purge_gap`, guaranteeing
    every label used in IC estimation exited strictly before day `t`.
    """
    names = list(model_preds.keys())
    M = len(names)
    T, S = fwd8_oo.shape
    stack = np.stack([model_preds[n] for n in names], axis=0)  # (M, T, S)

    # Precompute daily OOS Spearman IC matrix (T, M)
    daily_ic = np.full((T, M), np.nan, dtype=np.float64)
    for t in range(T):
        y_t = fwd8_oo[t]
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
            win = daily_ic[hist_start : hist_end + 1]  # (W, M)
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
# EVALUATION: DEV / BLIND 2Y / 2026 IC + TOP-20 / TOP-5 / BOT-100
# ---------------------------------------------------------------------------
def eval_v7_tail_metrics(
    pred_wide: pd.DataFrame,
    fwd8_wide: pd.DataFrame,
    fwd20_wide: pd.DataFrame,
    start: str,
    end: str,
) -> dict[str, Any]:
    ics, top20_8, top20_20, top5_8, bot100_8 = [], [], [], [], []
    sub_idx = pred_wide.loc[start:end].index
    for d in sub_idx:
        if d not in fwd8_wide.index:
            continue
        p = pred_wide.loc[d]
        y8 = fwd8_wide.loc[d]
        y20 = fwd20_wide.loc[d] if d in fwd20_wide.index else None
        m = p.notna() & y8.notna()
        n_m = int(m.sum())
        if n_m < 50:
            continue
        pm, ym = p[m], y8[m]
        ic = pm.corr(ym, method="spearman")
        if math.isfinite(ic):
            ics.append(float(ic))
        um8 = float(ym.mean())
        k20 = min(20, n_m)
        k5 = min(5, n_m)
        k100 = min(100, n_m)
        t20_idx = pm.nlargest(k20).index
        t5_idx = pm.nlargest(k5).index
        b100_idx = pm.nsmallest(k100).index
        top20_8.append(float(ym.loc[t20_idx].mean()) - um8)
        top5_8.append(float(ym.loc[t5_idx].mean()) - um8)
        bot100_8.append(float(ym.loc[b100_idx].mean()) - um8)
        if y20 is not None:
            m20 = p.notna() & y20.notna()
            if int(m20.sum()) >= 50:
                um20 = float(y20[m20].mean())
                valid_t20 = [s for s in t20_idx if s in y20.index and pd.notna(y20.loc[s])]
                if valid_t20:
                    top20_20.append(float(y20.loc[valid_t20].mean()) - um20)

    if not ics:
        return {}
    arr = np.asarray(ics, dtype=np.float64)
    return {
        "mean_ic": round(float(arr.mean()), 5),
        "ic_ir": round(float(arr.mean() / (arr.std() + 1e-9)), 3),
        "pos_rate": round(float((arr > 0.0).mean()), 3),
        "top20_8d_ex_pct": round(float(np.mean(top20_8) * 100.0), 3),
        "top20_20d_ex_pct": round(float(np.mean(top20_20) * 100.0), 3) if top20_20 else 0.0,
        "top5_8d_ex_pct": round(float(np.mean(top5_8) * 100.0), 3),
        "bot100_8d_ex_pct": round(float(np.mean(bot100_8) * 100.0), 3),
        "n_days": int(len(arr)),
    }


# ---------------------------------------------------------------------------
# FAST BUILT-IN 4-PHASE TOP-20 8D/DROP2 REAL-FEE A-SHARE BACKTEST
# ---------------------------------------------------------------------------
def build_backtest_market_arrays(
    panel_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    syms: pd.Index,
) -> dict[str, np.ndarray]:
    """Pre-pivot execution arrays once for fast 4-phase Top-20 real-fee backtests."""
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

    can_buy = valid_open & (~suspended) & buy_elig & (~at_limit_up)
    can_sell = valid_open & (~suspended) & sell_elig & (~at_limit_dn)
    return {
        "raw_open": raw_open,
        "raw_close": raw_close,
        "hfq_open": hfq_open,
        "hfq_close": hfq_close,
        "can_buy": can_buy,
        "can_sell": can_sell,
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
    score_arr: np.ndarray,       # (T, S)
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
    veto_score_arr: np.ndarray | None = None,
    veto_bottom_pct: float = 0.20,
) -> dict[str, Any]:
    """Fast 4-phase Top-20 8d/Drop2 real-fee A-share backtest (T+1 open execution).

    When `veto_score_arr` is provided, stocks in the bottom `veto_bottom_pct` of
    `veto_score_arr` (e.g. GBDT bottom-20% landmine detector) are excluded from
    buys/top-K and prioritized for drops (still respecting `max_drops` & T+1).
    """
    T, S = score_arr.shape
    raw_open = mkt["raw_open"]
    hfq_open = mkt["hfq_open"]
    hfq_close = mkt["hfq_close"]
    can_buy = mkt["can_buy"]
    can_sell = mkt["can_sell"]
    slip = slippage_bps * 1e-4

    # First execution day is start_idx + 1 (using score from start_idx strictly causally!)
    eval_start = min(start_idx + 1, T - 1)
    n_eval = T - eval_start
    if n_eval < 15:
        return {}
    eval_dates = dates[eval_start:]

    phase_results: list[dict[str, Any]] = []
    for ph in phases:
        cash = float(opening_cash)
        # Hold dictionary: sym_idx -> hfq_units (total return adjusted units!)
        holdings: dict[int, float] = {}
        buy_day: dict[int, int] = {}
        last_close = np.nan_to_num(hfq_close[eval_start], nan=0.0).copy()
        nav_curve = np.zeros(n_eval, dtype=np.float64)
        total_fees = 0.0
        total_traded = 0.0

        for step in range(n_eval):
            t = eval_start + step
            sig_t = t - 1  # Strictly T-1 close signal executed at day-t open!

            # Rebalance schedule
            if step >= ph and ((step - ph) % rebalance_sessions == 0):
                sc = score_arr[sig_t]
                valid_sc = np.isfinite(sc)
                if int(valid_sc.sum()) >= topk:
                    # Optional asymmetric bottom-quantile landmine veto (e.g. GBDT bottom-20%)
                    veto_set: set[int] = set()
                    if veto_score_arr is not None:
                        v_sc = veto_score_arr[sig_t]
                        v_m = valid_sc & np.isfinite(v_sc)
                        if int(v_m.sum()) >= topk * 2:
                            q_cut = float(np.quantile(v_sc[v_m], veto_bottom_pct))
                            veto_set = set(int(si) for si in np.flatnonzero(v_m & (v_sc <= q_cut)))

                    # Rank all finite-score stocks descending (vetoed stocks excluded from eligible top_set & buys)
                    cand_idx = np.flatnonzero(valid_sc)
                    order_all = cand_idx[np.argsort(-sc[cand_idx], kind="mergesort")]
                    order = [int(si) for si in order_all if int(si) not in veto_set] if veto_set else [int(si) for si in order_all]
                    rank_map = {int(sym_i): r for r, sym_i in enumerate(order_all)}
                    top_set = set(order[:topk])

                    # Mark holdings at day-t open (fallback to last close if suspended)
                    equity_open = cash
                    for si, units in holdings.items():
                        px = hfq_open[t, si] if (np.isfinite(hfq_open[t, si]) and hfq_open[t, si] > 0) else last_close[si]
                        equity_open += units * px

                    # 1) Determine drops (sellable holdings outside topk; vetoed landmines dropped first!)
                    sellable_held = [
                        si
                        for si in holdings
                        if can_sell[t, si] and (t > buy_day.get(si, -999))  # strict T+1!
                    ]
                    outside = [si for si in sellable_held if si not in top_set]
                    outside.sort(
                        key=lambda si: (1 if si in veto_set else 0, rank_map.get(si, 999_999)),
                        reverse=True,
                    )
                    to_sell = outside[:max_drops]

                    for si in to_sell:
                        units = holdings.pop(si)
                        buy_day.pop(si, None)
                        px_h = hfq_open[t, si]
                        gross = units * px_h * (1.0 - slip)
                        comm = max(min_commission, gross * commission_rate)
                        fees = comm + gross * (sell_tax_rate + transfer_rate)
                        cash += max(0.0, gross - fees)
                        total_fees += fees
                        total_traded += gross

                    # 2) Fill open slots up to topk with best buyable non-held candidates
                    slots_needed = max(0, topk - len(holdings))
                    if slots_needed > 0 and cash > 2500.0:
                        buy_cands = [
                            int(si) for si in order if (int(si) not in holdings) and can_buy[t, int(si)]
                        ][:slots_needed]
                        if buy_cands:
                            # Recompute open equity after sells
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
                                    # HFQ-equivalent units bought at open*(1+slip) -> gross/(h_px*(1+slip))
                                    holdings[si] = gross / (h_px * (1.0 + slip))
                                    buy_day[si] = t
                                    total_fees += fees
                                    total_traded += gross

            # Update last known close and mark-to-market at close[t]
            valid_c = np.isfinite(hfq_close[t]) & (hfq_close[t] > 0.0)
            last_close[valid_c] = hfq_close[t, valid_c]
            nav = cash
            for si, units in holdings.items():
                nav += units * last_close[si]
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
# FEATURE / CAUSALITY / PURGE-GAP VERIFICATION MODE (--test-features)
# ---------------------------------------------------------------------------
def run_test_features_verification(args: argparse.Namespace) -> None:
    """Validate exact Dual-View features, targets, ZERO leakage, purge-gap & causal meta on real data."""
    t0 = time.perf_counter()
    print("=== QTrade v7 --test-features STRICT CAUSALITY & INTEGRITY SUITE ===", flush=True)
    panel_df, ext_ctx = load_market_and_external_data(
        args.cloud_root,
        panel_path=args.panel_path,
        pit_path=args.pit_path,
        hf16_dir=args.hf16_dir,
        hf2_dir=args.hf2_dir,
        fund_dir=args.fund_dir,
        full_history=bool(args.full_history),
    )
    print(f"[{time.perf_counter()-t0:4.1f}s] Loaded panel: {panel_df.shape} from {ext_ctx['panel_source']}", flush=True)

    # Slice a clean real-data subset (all dates in last max_days, top max_stocks + sh510300)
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

    # 1) Build exact Dual-View dataset
    ds = build_dual_view_dataset(sub, ext_ctx, t0=t0)
    X_tab = ds["X_tab"]
    X_seq = ds["X_seq_all"]
    valid_mask = ds["valid_mask"]
    train_elig = ds["train_elig_mask"]
    Y_multi = ds["Y_multi_rank"]
    Y_va8 = ds["Y_voladj_8d"]
    dates = ds["dates"]
    syms = ds["syms"]
    T, S, D = X_tab.shape

    assert D >= 83, f"Expected >= 83 Dual-View features, got {D}"
    seq_ch = ds["seq_channels"]
    assert X_seq.shape == (T, S, len(seq_ch)) and len(seq_ch) >= len(SEQ_CHANNELS), f"Unexpected seq shape {X_seq.shape}"
    assert np.isfinite(X_tab).all(), "NaN/Inf detected in X_tab!"
    assert np.isfinite(X_seq).all(), "NaN/Inf detected in X_seq_all!"
    assert float(np.max(np.abs(X_tab))) <= 4.01, f"X_tab scale out of bounds: {np.max(np.abs(X_tab))}"
    assert float(np.max(np.abs(X_seq))) <= 3.51, f"X_seq scale out of bounds: {np.max(np.abs(X_seq))}"
    # Check non-trivial variance across core features (at least 85% non-constant in test slice)
    active_feat_std = X_tab[valid_mask].std(axis=0)
    n_active = int((active_feat_std > 1e-4).sum())
    print(
        f"[PASS 1/6] Feature tensors clean: X_tab={X_tab.shape} (ViewA={ds['n_view_a']}, "
        f"ViewB={ds['n_view_b']}, HF24={ds['n_hf']}, FUND8={ds['n_fund']}), active_cols={n_active}/{D}, "
        f"X_seq={X_seq.shape} (base={len(SEQ_CHANNELS)}+hf_seq={ds['n_seq_hf']}), 0 NaN/Inf",
        flush=True,
    )

    # 2) STRICT FUTURE-PERTURBATION CAUSALITY PROOF (mutate all rows after cutoff date!)
    cut_pos = max(120, T - 45)
    cut_date_str = str(dates[cut_pos].date())
    sub_pert = sub.copy()
    fut = sub_pert["date"] > cut_date_str
    rng = np.random.default_rng(777)
    noise = rng.uniform(0.65, 1.45, size=int(fut.sum()))
    for col in ("raw_open", "raw_high", "raw_low", "raw_close", "hfq_open", "hfq_high", "hfq_low", "hfq_close", "volume", "amount"):
        if col in sub_pert.columns:
            sub_pert.loc[fut, col] = sub_pert.loc[fut, col].to_numpy(dtype=np.float64) * noise
    ds_pert = build_dual_view_dataset(sub_pert, ext_ctx, t0=t0)
    common_dates = dates[: cut_pos + 1]
    idx_p = [ds_pert["dates"].get_loc(d) for d in common_dates]
    sym_p = [ds_pert["syms"].get_loc(s) for s in syms]
    tab_diff = float(np.max(np.abs(X_tab[: cut_pos + 1] - ds_pert["X_tab"][np.ix_(idx_p, sym_p)])))
    seq_diff = float(np.max(np.abs(X_seq[: cut_pos + 1] - ds_pert["X_seq_all"][np.ix_(idx_p, sym_p)])))
    assert tab_diff < 1e-5, f"LOOKAHEAD LEAKAGE DETECTED in X_tab! max_diff={tab_diff}"
    assert seq_diff < 1e-5, f"LOOKAHEAD LEAKAGE DETECTED in X_seq! max_diff={seq_diff}"
    print(
        f"[PASS 2/6] Zero lookahead leakage PROVED via future perturbation (> {cut_date_str}): "
        f"X_tab max_diff={tab_diff:.2e}, X_seq max_diff={seq_diff:.2e}",
        flush=True,
    )

    # 3) Target & Purge-Gap Mathematical Proof
    # Last 16 rows must have NaN Y_multi_rank (since 15d open-to-open needs shift(-16))
    assert np.isnan(Y_multi[-16:]).all(), "Y_multi_rank must be NaN on final 16 sessions!"
    assert np.isnan(Y_va8[-9:]).all(), "Y_voladj_8d must be NaN on final 9 sessions!"
    purge_gap = args.purge_gap
    assert purge_gap >= 17, f"PURGE_GAP must be >= 17 for 15d open-to-open maturity, got {purge_gap}"
    test_start = max(180, T - 120)
    tr_end = test_start - purge_gap
    # Max exit date index of training row tr_end for 15d open-to-open is tr_end + 16
    assert (tr_end + 16) < test_start, "Purge gap violated: training label matures at/after test_start!"
    print(
        f"[PASS 3/6] Target alignment & Purge-Gap PROVED: PURGE_GAP={purge_gap}, "
        f"max_tr_exit={tr_end + 16} < test_start={test_start}",
        flush=True,
    )

    # 4) Causal Trailing-250d IC-IR Meta-Ensemble Perturbation Proof
    syn_preds = {
        m_name: np.where(valid_mask, X_tab[:, :, i % D] + 0.1 * rng.standard_normal((T, S)), np.nan).astype(np.float32)
        for i, m_name in enumerate(BASE_MODEL_NAMES)
    }
    meta_a, w_a, _ = build_causal_icir_meta_ensemble(
        syn_preds, ds["fwd8_oo"], valid_mask, purge_gap=purge_gap, trailing_window=120, min_obs=20
    )
    fwd8_pert = ds["fwd8_oo"].copy()
    check_day = T - 15
    # Perturb realized returns AFTER check_day - purge_gap!
    fwd8_pert[check_day - purge_gap + 1 :] = -9.99
    meta_b, w_b, _ = build_causal_icir_meta_ensemble(
        syn_preds, fwd8_pert, valid_mask, purge_gap=purge_gap, trailing_window=120, min_obs=20
    )
    w_diff = float(np.nanmax(np.abs(w_a[: check_day + 1] - w_b[: check_day + 1])))
    sc_diff = float(np.nanmax(np.abs(np.nan_to_num(meta_a[: check_day + 1]) - np.nan_to_num(meta_b[: check_day + 1]))))
    assert w_diff < 1e-6 and sc_diff < 1e-6, f"Causal meta-ensemble leaked future ICs! w_diff={w_diff}"
    print(
        f"[PASS 4/6] Strictly causal IC-IR meta-ensemble PROVED (w_diff={w_diff:.2e}, sc_diff={sc_diff:.2e})",
        flush=True,
    )

    # 5) Strict T-1 Causality & Shape Proof for HF24 + FUND8 + Minute-Sequence Enrichment
    grid_dt = np.repeat(dates.to_numpy(), len(syms))
    grid_sym = np.tile(syms.to_numpy(), len(dates))
    n_grid = len(grid_dt)
    syn_hf16 = pd.DataFrame({"datetime": grid_dt, "symbol": grid_sym})
    for col in HF16_ALL_COLS:
        syn_hf16[col] = rng.standard_normal(n_grid).astype(np.float32)
    syn_hf2 = pd.DataFrame({"datetime": grid_dt, "symbol": grid_sym})
    for col in HF2_ALL_COLS:
        syn_hf2[col] = rng.standard_normal(n_grid).astype(np.float32)
    syn_fund = pd.DataFrame(
        {
            "datetime": grid_dt,
            "symbol": grid_sym,
            "pe_ttm": rng.uniform(5.0, 60.0, size=n_grid).astype(np.float32),
            "pb": rng.uniform(0.5, 8.0, size=n_grid).astype(np.float32),
            "ps_ttm": rng.uniform(0.5, 12.0, size=n_grid).astype(np.float32),
            "dv_ttm": rng.uniform(0.0, 6.0, size=n_grid).astype(np.float32),
            "turnover_rate_f": rng.uniform(0.2, 8.0, size=n_grid).astype(np.float32),
            "volume_ratio": rng.uniform(0.3, 3.0, size=n_grid).astype(np.float32),
            "log_cmv": rng.uniform(14.0, 20.0, size=n_grid).astype(np.float32),
        }
    )
    ext_syn = {"hf16_df": syn_hf16, "hf2_df": syn_hf2, "stock_indicator_df": syn_fund}
    xhf_a, nhf_a, xfu_a, nfu_a, xseq_a, nseq_a = build_optional_causal_hf_and_fund_blocks(ext_syn, dates, syms)
    assert xhf_a is not None and len(nhf_a) == 24, f"Expected 24 HF features, got {len(nhf_a)}"
    assert xfu_a is not None and len(nfu_a) == 8, f"Expected 8 FUND features, got {len(nfu_a)}"
    assert xseq_a is not None and len(nseq_a) == 8, f"Expected 8 HF seq channels, got {len(nseq_a)}"
    # Mutate ALL rows on date >= cut_date_str (including cut_pos itself!) -> strict T-1 lag means cut_pos MUST be unchanged!
    syn_hf16_p, syn_hf2_p, syn_fund_p = syn_hf16.copy(), syn_hf2.copy(), syn_fund.copy()
    cut_ts = dates[cut_pos]
    for col in HF16_ALL_COLS:
        syn_hf16_p.loc[syn_hf16_p["datetime"] >= cut_ts, col] = 999.0
    for col in HF2_ALL_COLS:
        syn_hf2_p.loc[syn_hf2_p["datetime"] >= cut_ts, col] = -999.0
    for col in ("pe_ttm", "pb", "ps_ttm", "dv_ttm", "turnover_rate_f", "volume_ratio", "log_cmv"):
        syn_fund_p.loc[syn_fund_p["datetime"] >= cut_ts, col] = 999.0
    ext_syn_p = {"hf16_df": syn_hf16_p, "hf2_df": syn_hf2_p, "stock_indicator_df": syn_fund_p}
    xhf_b, _, xfu_b, _, xseq_b, _ = build_optional_causal_hf_and_fund_blocks(ext_syn_p, dates, syms)
    hf_t1_diff = float(np.max(np.abs(xhf_a[: cut_pos + 1] - xhf_b[: cut_pos + 1])))
    fu_t1_diff = float(np.max(np.abs(xfu_a[: cut_pos + 1] - xfu_b[: cut_pos + 1])))
    sq_t1_diff = float(np.max(np.abs(xseq_a[: cut_pos + 1] - xseq_b[: cut_pos + 1])))
    assert max(hf_t1_diff, fu_t1_diff, sq_t1_diff) < 1e-6, (
        f"Strict T-1 lag violated for HF24/FUND8! diffs=({hf_t1_diff}, {fu_t1_diff}, {sq_t1_diff})"
    )
    print(
        f"[PASS 5/6] HF24 (+24 tab) + FUND8 (+8 tab) + Minute-Seq (+8 ch -> 20ch total) "
        f"STRICT T-1 causality PROVED (diffs: hf={hf_t1_diff:.1e}, fund={fu_t1_diff:.1e}, seq={sq_t1_diff:.1e})",
        flush=True,
    )

    # 6) Fast 4-Phase Top-20 8d/Drop2 Real-Fee Backtest + Asymmetric Tree Bottom-20% Veto Check
    veto_arr = syn_preds["sc_v7_lgb_huber"]
    vetoed_sc = apply_bottom_quantile_veto(meta_a, veto_arr, bottom_pct=0.20)
    # Verify 0 overlap between Top-20 of vetoed_sc and bottom-20% of veto_arr on every valid day
    for td in range(T):
        mm = np.isfinite(meta_a[td]) & np.isfinite(veto_arr[td])
        if int(mm.sum()) >= 50:
            q20 = float(np.quantile(veto_arr[td, mm], 0.20))
            bot20_set = set(np.flatnonzero(mm & (veto_arr[td] <= q20)).tolist())
            v_idx = np.flatnonzero(mm)
            t20_set = set(v_idx[np.argsort(-vetoed_sc[td, v_idx])[:20]].tolist())
            assert len(bot20_set & t20_set) == 0, "Bottom-20% landmine leaked into Top-20!"
    mkt = build_backtest_market_arrays(sub, dates, syms)
    bt = run_fast_4phase_top20_backtest(
        meta_a, mkt, dates, start_idx=max(100, T - 140), topk=min(20, S // 4)
    )
    bt_veto = run_fast_4phase_top20_backtest(
        meta_a,
        mkt,
        dates,
        start_idx=max(100, T - 140),
        topk=min(20, S // 4),
        veto_score_arr=veto_arr,
        veto_bottom_pct=0.20,
    )
    fwd8_df = pd.DataFrame(ds["fwd8_oo"], index=dates, columns=syms)
    fwd20_df = pd.DataFrame(ds["fwd20_oo"], index=dates, columns=syms)
    ev = eval_v7_tail_metrics(
        pd.DataFrame(meta_a, index=dates, columns=syms),
        fwd8_df,
        fwd20_df,
        str(dates[0].date()),
        str(dates[-1].date()),
    )
    assert bt and bt.get("full") and bt_veto and bt_veto.get("full") and ev, "Backtest or evaluation returned empty!"
    ext_st = ext_ctx.get("external_context_status", {})
    n_ext_ok = sum(1 for v in ext_st.values() if v.get("loaded"))
    print(
        f"[PASS 6/6] 4-Phase Top-20 + Tree Bottom-20% Veto (0/20 leaks) + External({n_ext_ok}/4) OK: "
        f"full={bt['full']} | veto_full={bt_veto['full']} | mean_ic={ev['mean_ic']} | elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


# ---------------------------------------------------------------------------
# MAIN WALK-FORWARD TRAINING FACTORY (FULL COLAB A100 OR --dry-run)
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
        f"=== QTrade v7 Mega-Scale GPU Alpha Super-Factory | mode={'DRY-RUN' if args.dry_run else 'FULL'} | "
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
                f"Full v7 GPU training requires packages {missing}. "
                f"Run on Colab A100 or use --test-features / --dry-run locally."
            )

    out_dir: Path = args.out_dir
    ckpt_dir = out_dir / "live_checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    panel_df, ext_ctx = load_market_and_external_data(
        args.cloud_root,
        panel_path=args.panel_path,
        pit_path=args.pit_path,
        hf16_dir=args.hf16_dir,
        hf2_dir=args.hf2_dir,
        fund_dir=args.fund_dir,
        full_history=bool(args.full_history),
    )
    print(
        f"[{time.perf_counter()-t0:5.1f}s] Loaded panel: {panel_df.shape} "
        f"({panel_df['date'].min()}..{panel_df['date'].max()}) from {ext_ctx['panel_source']} | "
        f"hf16={ext_ctx['hf16_info']} | hf2={ext_ctx['hf2_info']} | fund={ext_ctx['fund_info']}",
        flush=True,
    )

    if args.dry_run:
        # Slice to a compact real slice for fast 2-fold verification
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

    # Load or build Dual-View dataset cache (with automatic source/HF/date fingerprint check!)
    cache_sig = "|".join(
        [
            str(ext_ctx["panel_source"]),
            str(len(panel_df)),
            str(panel_df["date"].min()),
            str(panel_df["date"].max()),
            str(ext_ctx.get("hf16_info", "")),
            str(ext_ctx.get("hf2_info", "")),
            str(ext_ctx.get("fund_info", "")),
            json.dumps(ext_ctx.get("external_context_status", {}), sort_keys=True),
        ]
    )
    cache_path: Path | None = None if (args.no_cache or args.dry_run) else args.cache_path
    cache_hit = False
    if cache_path is not None and cache_path.is_file():
        try:
            z = np.load(cache_path, allow_pickle=True)
            saved_sig = str(z["cache_sig"].item()) if "cache_sig" in z else ""
            if saved_sig == cache_sig:
                ds = {
                    "X_tab": z["X_tab"],
                    "X_seq_all": z["X_seq_all"],
                    "valid_mask": z["valid_mask"],
                    "train_elig_mask": z["train_elig_mask"],
                    "Y_rank_8d": z["Y_rank_8d"],
                    "Y_multi_rank": z["Y_multi_rank"],
                    "Y_voladj_8d": z["Y_voladj_8d"],
                    "fwd8_oo": z["fwd8_oo"],
                    "fwd20_oo": z["fwd20_oo"],
                    "dates": pd.DatetimeIndex(pd.to_datetime(z["dates"])),
                    "syms": pd.Index(z["syms"].tolist()),
                    "feature_cols": z["feature_cols"].tolist(),
                    "seq_channels": z["seq_channels"].tolist() if "seq_channels" in z else list(SEQ_CHANNELS),
                    "n_view_a": int(z["n_view_a"]),
                    "n_view_b": int(z["n_view_b"]),
                    "n_hf": int(z["n_hf"]),
                    "n_fund": int(z["n_fund"]) if "n_fund" in z else 0,
                    "n_seq_hf": int(z["n_seq_hf"]) if "n_seq_hf" in z else 0,
                }
                cache_hit = True
                print(
                    f"[{time.perf_counter()-t0:5.1f}s] Loaded cached v7 tensors from {cache_path}: "
                    f"X_tab={ds['X_tab'].shape}, X_seq={ds['X_seq_all'].shape}",
                    flush=True,
                )
            else:
                print(f"[{time.perf_counter()-t0:5.1f}s] Cache fingerprint changed; rebuilding v7 tensors...", flush=True)
        except Exception:
            cache_hit = False

    if not cache_hit:
        ds = build_dual_view_dataset(panel_df, ext_ctx, t0=t0)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                cache_path,
                cache_sig=np.array(cache_sig, dtype=object),
                X_tab=ds["X_tab"],
                X_seq_all=ds["X_seq_all"],
                valid_mask=ds["valid_mask"],
                train_elig_mask=ds["train_elig_mask"],
                Y_rank_8d=ds["Y_rank_8d"],
                Y_multi_rank=ds["Y_multi_rank"],
                Y_voladj_8d=ds["Y_voladj_8d"],
                fwd8_oo=ds["fwd8_oo"],
                fwd20_oo=ds["fwd20_oo"],
                dates=ds["dates"].astype(str).to_numpy(),
                syms=np.array(ds["syms"].tolist(), dtype=object),
                feature_cols=np.array(ds["feature_cols"], dtype=object),
                seq_channels=np.array(ds["seq_channels"], dtype=object),
                n_view_a=np.array(ds["n_view_a"], dtype=np.int32),
                n_view_b=np.array(ds["n_view_b"], dtype=np.int32),
                n_hf=np.array(ds["n_hf"], dtype=np.int32),
                n_fund=np.array(ds["n_fund"], dtype=np.int32),
                n_seq_hf=np.array(ds["n_seq_hf"], dtype=np.int32),
            )
            print(f"[{time.perf_counter()-t0:5.1f}s] Cached v7 feature tensors -> {cache_path}", flush=True)

    X_tab: np.ndarray = ds["X_tab"]
    X_seq_all: np.ndarray = ds["X_seq_all"]
    valid_mask: np.ndarray = ds["valid_mask"]
    train_elig_mask: np.ndarray = ds["train_elig_mask"]
    Y_multi_rank: np.ndarray = ds["Y_multi_rank"]
    Y_voladj_8d: np.ndarray = ds["Y_voladj_8d"]
    fwd8_oo: np.ndarray = ds["fwd8_oo"]
    fwd20_oo: np.ndarray = ds["fwd20_oo"]
    dates: pd.DatetimeIndex = ds["dates"]
    syms: pd.Index = ds["syms"]
    feature_cols: list[str] = ds["feature_cols"]
    seq_channels: list[str] = ds["seq_channels"]
    T, S, D = X_tab.shape
    D_SEQ = X_seq_all.shape[-1]

    Y_multi_clean = np.nan_to_num(np.clip(Y_multi_rank, -3.0, 3.0), nan=0.0).astype(np.float32)
    Y_va8_clean = np.nan_to_num(np.clip(Y_voladj_8d, -3.0, 3.0), nan=0.0).astype(np.float32)
    tr_finite_mask = train_elig_mask & np.isfinite(Y_multi_rank) & np.isfinite(Y_voladj_8d)

    # Keep tensors resident on A100 VRAM (~1.8 GB total)
    if torch is not None:
        X_tab_gpu = torch.tensor(X_tab, dtype=torch.float32, device=device)
        X_seq_gpu = torch.tensor(X_seq_all, dtype=torch.float32, device=device)
        Y_rank_gpu = torch.tensor(Y_multi_clean, dtype=torch.float32, device=device)
        Y_va8_gpu = torch.tensor(Y_va8_clean, dtype=torch.float32, device=device)
        M_tr_gpu = torch.tensor(tr_finite_mask, dtype=torch.bool, device=device)
        M_val_gpu = torch.tensor(valid_mask, dtype=torch.bool, device=device)
        seq_offsets = torch.arange(-SEQ_LEN + 1, 1, device=device)  # (-19..0)
    else:
        X_tab_gpu = X_seq_gpu = Y_rank_gpu = Y_va8_gpu = M_tr_gpu = M_val_gpu = seq_offsets = None

    # Walk-forward fold schedule & Multi-Decade / Multi-Regime Auto-Detection
    PURGE_GAP = int(args.purge_gap)
    assert PURGE_GAP >= 17, f"PURGE_GAP must be >= 17, got {PURGE_GAP}"
    REFIT_EVERY = int(args.refit_every)
    full_history_active = bool(
        args.full_history
        or (len(dates) >= 1650)
        or (ds["n_hf"] > 0)
        or (ds["n_fund"] > 0)
    )
    MAX_TRAIN_DAYS = int(args.max_train_days) if args.max_train_days is not None else (1200 if full_history_active else 700)
    STRUCTURAL_FLOOR = 0.15

    if args.dry_run:
        start_idx = max(SEQ_LEN + 60, T - 60)
        folds = [(start_idx, min(T, start_idx + 30)), (min(T, start_idx + 30), T)]
        folds = [(a, b) for a, b in folds if b > a]
        n_seeds = 1
        nn_epochs = 2
        tcn_epochs = 2
        attn_epochs = 2
        lgb_iters, cat_iters, xgb_iters = 25, 30, 25
        min_day_stocks = 30
        min_tr_days = 30
    else:
        start_idx = max(240, int(np.searchsorted(dates, pd.Timestamp(args.start_date))))
        folds = []
        cur = start_idx
        while cur < T:
            folds.append((cur, min(T, cur + REFIT_EVERY)))
            cur += REFIT_EVERY
        n_seeds = 3
        nn_epochs = 16
        tcn_epochs = 12
        attn_epochs = 14
        lgb_iters, cat_iters, xgb_iters = 320, 500, 350
        min_day_stocks = 200
        min_tr_days = 80

    print(
        f"[{time.perf_counter()-t0:5.1f}s] Running {len(folds)} purged WF folds "
        f"({dates[folds[0][0]].date()}..{dates[folds[-1][1]-1].date()}) | "
        f"full_history={full_history_active}, MAX_TRAIN_DAYS={MAX_TRAIN_DAYS}, "
        f"floor={STRUCTURAL_FLOOR}+HL300, PURGE_GAP={PURGE_GAP}, REFIT_EVERY={REFIT_EVERY}, "
        f"D={D} tab + {SEQ_LEN}d x {D_SEQ}ch seq, seeds={n_seeds}",
        flush=True,
    )

    preds: dict[str, np.ndarray] = {name: np.full((T, S), np.nan, dtype=np.float32) for name in BASE_MODEL_NAMES}

    last_lgb_models: list[Any] = []
    last_cat_models: list[Any] = []
    last_xgb_models: list[Any] = []
    last_mlp_models: list[Any] = []
    last_tcn_models: list[Any] = []
    last_attn_models: list[Any] = []
    last_raw_mlp_models: list[Any] = []
    n_view_a = int(ds["n_view_a"])
    final_fold_date = ""

    # Fallback lightweight Ridge proxy ONLY used in --dry-run when optional GPU libs are missing on local Mac
    from sklearn.linear_model import Ridge

    def _fit_dryrun_proxy(X_tr_f: np.ndarray, y_tr_f: np.ndarray, w_tr_f: np.ndarray, X_te_f: np.ndarray, alpha: float) -> np.ndarray:
        mdl = Ridge(alpha=alpha)
        mdl.fit(X_tr_f, y_tr_f, sample_weight=w_tr_f)
        return mdl.predict(X_te_f).astype(np.float32)

    for fi, (te_s, te_e) in enumerate(folds):
        tf0 = time.perf_counter()
        tr_end = te_s - PURGE_GAP
        assert (tr_end + 16) < te_s, "Strict purge-gap invariant violated!"
        tr_start = max(SEQ_LEN, tr_end - MAX_TRAIN_DAYS)
        tr_days = np.array(
            [d for d in range(tr_start, tr_end + 1) if int(tr_finite_mask[d].sum()) >= min_day_stocks],
            dtype=np.int64,
        )
        if len(tr_days) < min_tr_days:
            continue
        final_fold_date = str(dates[te_s].date())

        # Multi-Regime Structural Memory Floor (0.15) + HL=300 Exponential Decay
        # Ensures crash regimes (2015/2018/2022/2024) never decay to zero weight!
        age = (tr_end - tr_days).astype(np.float32)
        raw_w = STRUCTURAL_FLOOR + (1.0 - STRUCTURAL_FLOOR) * np.power(0.5, age / 300.0)
        day_w_np = (raw_w / raw_w.mean()).astype(np.float32)

        # Flat training & test matrices for GBDT models
        tr_mask_fold = tr_finite_mask[tr_days]  # (R, S)
        X_tr_flat = X_tab[tr_days][tr_mask_fold]
        y_tr_flat = Y_multi_clean[tr_days][tr_mask_fold]
        counts_per_day = tr_mask_fold.sum(axis=1).astype(np.int32)
        w_tr_flat = np.repeat(day_w_np, counts_per_day)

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

        # --- Model 1: 3-seed LightGBM Huber ---
        if lgb is not None:
            lgb_models = []
            p_lgb_seeds = []
            for si in range(n_seeds):
                m_lgb = lgb.LGBMRegressor(
                    objective="huber",
                    alpha=1.0,
                    n_estimators=lgb_iters,
                    learning_rate=0.03,
                    num_leaves=15,
                    max_depth=4,
                    min_child_samples=350 if not args.dry_run else 30,
                    subsample=0.75 if len(X_tr_flat) > 1_800_000 else 0.80,
                    subsample_freq=1,
                    colsample_bytree=0.55,
                    reg_alpha=2.0,
                    reg_lambda=30.0,
                    max_bin=63,
                    random_state=7101 + si * 100 + fi * 13,
                    n_jobs=-1,
                    verbose=-1,
                )
                m_lgb.fit(X_tr_flat, y_tr_flat, sample_weight=w_tr_flat)
                p_lgb_seeds.append(m_lgb.predict(X_te_flat).astype(np.float32))
                lgb_models.append(m_lgb)
            last_lgb_models = lgb_models
            _scatter_oos(np.mean(p_lgb_seeds, axis=0), preds["sc_v7_lgb_huber"])
        else:
            _scatter_oos(_fit_dryrun_proxy(X_tr_flat, y_tr_flat, w_tr_flat, X_te_flat, alpha=500.0), preds["sc_v7_lgb_huber"])

        if has_cuda:
            torch.cuda.empty_cache()

        # --- Model 2: 3-seed GPU CatBoost RMSE ---
        if CatBoostRegressor is not None:
            cat_models = []
            p_cat_seeds = []
            for si in range(n_seeds):
                cb_kwargs: dict[str, Any] = {
                    "loss_function": "RMSE",
                    "iterations": cat_iters,
                    "learning_rate": 0.035,
                    "depth": 5,
                    "l2_leaf_reg": 30.0,
                    "random_strength": 1.5,
                    "border_count": 64,
                    "task_type": "GPU" if has_cuda else "CPU",
                    "random_seed": 7201 + si * 100 + fi * 17,
                    "verbose": 0,
                }
                if has_cuda:
                    cb_kwargs["gpu_ram_part"] = 0.45
                m_cat = CatBoostRegressor(**cb_kwargs)
                m_cat.fit(X_tr_flat, y_tr_flat, sample_weight=w_tr_flat)
                p_cat_seeds.append(m_cat.predict(X_te_flat).astype(np.float32))
                cat_models.append(m_cat)
            last_cat_models = cat_models
            _scatter_oos(np.mean(p_cat_seeds, axis=0), preds["sc_v7_cat_rmse"])
        else:
            _scatter_oos(_fit_dryrun_proxy(X_tr_flat, y_tr_flat, w_tr_flat, X_te_flat, alpha=1000.0), preds["sc_v7_cat_rmse"])

        # --- Model 3: 3-seed GPU XGBoost Pseudo-Huber ---
        if xgb is not None:
            xgb_models = []
            p_xgb_seeds = []
            for si in range(n_seeds):
                m_xgb = xgb.XGBRegressor(
                    objective="reg:pseudohubererror",
                    huber_slope=1.0,
                    tree_method="hist",
                    device=device,
                    n_estimators=xgb_iters,
                    learning_rate=0.03,
                    max_depth=4,
                    min_child_weight=200 if not args.dry_run else 20,
                    subsample=0.8,
                    colsample_bytree=0.55,
                    reg_alpha=2.0,
                    reg_lambda=30.0,
                    max_bin=64,
                    random_state=7301 + si * 100 + fi * 19,
                    verbosity=0,
                )
                m_xgb.fit(X_tr_flat, y_tr_flat, sample_weight=w_tr_flat)
                p_xgb_seeds.append(m_xgb.predict(X_te_flat).astype(np.float32))
                xgb_models.append(m_xgb)
            last_xgb_models = xgb_models
            _scatter_oos(np.mean(p_xgb_seeds, axis=0), preds["sc_v7_xgb_huber"])
        else:
            _scatter_oos(_fit_dryrun_proxy(X_tr_flat, y_tr_flat, w_tr_flat, X_te_flat, alpha=2000.0), preds["sc_v7_xgb_huber"])

        del X_tr_flat, y_tr_flat, w_tr_flat

        # --- PyTorch Deep Model Families (Models 4, 5, 6) ---
        if torch is not None:
            tr_days_t = torch.tensor(tr_days, dtype=torch.long, device=device)
            day_w_t = torch.tensor(day_w_np, dtype=torch.float32, device=device)
            te_idx = torch.arange(te_s, te_e, device=device)

            # --- Model 4: 3-seed Dual-Head Gated ResNet ---
            mlp_models: list[DualHeadGatedResNet] = []
            for si in range(n_seeds):
                torch.manual_seed(7401 + si * 100 + fi * 23)
                mdl = DualHeadGatedResNet(D, h1=160, h2=96, h3=48, dropout=0.25).to(device)
                opt = torch.optim.AdamW(mdl.parameters(), lr=1.8e-3, weight_decay=3e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=nn_epochs)
                mdl.train()
                for _ in range(nn_epochs):
                    perm = torch.randperm(len(tr_days_t), device=device)
                    for bi in range(0, len(perm), 32):
                        idx_b = perm[bi : bi + 32]
                        d_b = tr_days_t[idx_b]
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                            out_r, out_u = mdl(X_tab_gpu[d_b])
                        loss = batched_v7_hybrid_loss(
                            out_r, out_u, Y_rank_gpu[d_b], Y_va8_gpu[d_b], M_tr_gpu[d_b], day_w_t[idx_b],
                            tau_util=0.90, w_huber=0.48, w_ic=0.40, w_util=0.12,
                        )
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                        opt.step()
                    sched.step()
                mdl.eval()
                mlp_models.append(mdl)
            last_mlp_models = mlp_models

            # --- Model 5: 3-seed Multi-Scale Causal TCN (k=3,5,7) + GRU (20d x D_SEQ ch) ---
            tcn_n = min(len(tr_days_t), 600 if full_history_active else 450)
            tcn_days_t = tr_days_t[-tcn_n:]
            tcn_w_t = day_w_t[-tcn_n:]
            tcn_models: list[MultiScaleTCNGRU] = []
            for si in range(n_seeds):
                torch.manual_seed(7501 + si * 100 + fi * 29)
                mdl_t = MultiScaleTCNGRU(D, d_seq=D_SEQ, conv_ch=24, gru_h=48, dropout=0.25).to(device)
                opt_t = torch.optim.AdamW(mdl_t.parameters(), lr=1.5e-3, weight_decay=3e-2)
                sched_t = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=tcn_epochs)
                mdl_t.train()
                for _ in range(tcn_epochs):
                    perm = torch.randperm(len(tcn_days_t), device=device)
                    for bi in range(0, len(perm), 12):
                        idx_b = perm[bi : bi + 12]
                        d_b = tcn_days_t[idx_b]
                        win_idx = d_b[:, None] + seq_offsets[None, :]
                        seq_b = X_seq_gpu[win_idx].permute(0, 2, 1, 3)  # (B, S, 20, D_SEQ)
                        opt_t.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                            sc_b = mdl_t(X_tab_gpu[d_b], seq_b)
                        loss = batched_v7_hybrid_loss(
                            sc_b, sc_b, Y_rank_gpu[d_b], Y_va8_gpu[d_b], M_tr_gpu[d_b], tcn_w_t[idx_b],
                            tau_util=0.90, w_huber=0.48, w_ic=0.40, w_util=0.12,
                        )
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(mdl_t.parameters(), 2.0)
                        opt_t.step()
                    sched_t.step()
                mdl_t.eval()
                tcn_models.append(mdl_t)
            last_tcn_models = tcn_models

            # --- Model 6: 3-seed Cross-Sectional Context Attention ISAB (M=16, O(S*M)) ---
            attn_models: list[CSContextAttentionISAB] = []
            for si in range(n_seeds):
                torch.manual_seed(7601 + si * 100 + fi * 31)
                mdl_a = CSContextAttentionISAB(D, d_model=64, n_heads=4, n_inducing=16, dropout=0.22).to(device)
                opt_a = torch.optim.AdamW(mdl_a.parameters(), lr=1.5e-3, weight_decay=3e-2)
                sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=attn_epochs)
                mdl_a.train()
                for _ in range(attn_epochs):
                    perm = torch.randperm(len(tr_days_t), device=device)
                    for bi in range(0, len(perm), 24):
                        idx_b = perm[bi : bi + 24]
                        d_b = tr_days_t[idx_b]
                        opt_a.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                            sc_a = mdl_a(X_tab_gpu[d_b], M_val_gpu[d_b])
                        loss = batched_v7_hybrid_loss(
                            sc_a, sc_a, Y_rank_gpu[d_b], Y_va8_gpu[d_b], M_tr_gpu[d_b], day_w_t[idx_b],
                            tau_util=0.90, w_huber=0.48, w_ic=0.40, w_util=0.12,
                        )
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(mdl_a.parameters(), 2.0)
                        opt_a.step()
                    sched_a.step()
                mdl_a.eval()
                attn_models.append(mdl_a)
            last_attn_models = attn_models

            # --- Model 7: 3-seed RawViewARankMLP (View A ONLY, pure Huber+IC, 0% Top-K softmax!) ---
            raw_mlp_models: list[RawViewARankMLP] = []
            for si in range(n_seeds):
                torch.manual_seed(7701 + si * 100 + fi * 37)
                mdl_r = RawViewARankMLP(n_view_a, h1=96, h2=48, dropout=0.25).to(device)
                opt_r = torch.optim.AdamW(mdl_r.parameters(), lr=1.8e-3, weight_decay=3e-2)
                sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=nn_epochs)
                mdl_r.train()
                for _ in range(nn_epochs):
                    perm = torch.randperm(len(tr_days_t), device=device)
                    for bi in range(0, len(perm), 32):
                        idx_b = perm[bi : bi + 32]
                        d_b = tr_days_t[idx_b]
                        opt_r.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                            sc_r = mdl_r(X_tab_gpu[d_b, :, :n_view_a])
                        loss = batched_smooth_rank_loss(sc_r, Y_rank_gpu[d_b], M_tr_gpu[d_b], day_w_t[idx_b])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(mdl_r.parameters(), 2.0)
                        opt_r.step()
                    sched_r.step()
                mdl_r.eval()
                raw_mlp_models.append(mdl_r)
            last_raw_mlp_models = raw_mlp_models

            # --- Strictly OOS Inference on [te_s .. te_e) ---
            with torch.no_grad():
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                    p_mlp_r_list, p_mlp_u_list = [], []
                    for mdl in mlp_models:
                        pr, pu = mdl(X_tab_gpu[te_idx])
                        p_mlp_r_list.append(pr.float().cpu().numpy())
                        p_mlp_u_list.append(pu.float().cpu().numpy())

                    win_te = te_idx[:, None] + seq_offsets[None, :]
                    seq_te = X_seq_gpu[win_te].permute(0, 2, 1, 3)
                    p_tcn_list = [mdl(X_tab_gpu[te_idx], seq_te).float().cpu().numpy() for mdl in tcn_models]
                    p_attn_list = [
                        mdl(X_tab_gpu[te_idx], M_val_gpu[te_idx]).float().cpu().numpy() for mdl in attn_models
                    ]
                    p_raw_list = [
                        mdl(X_tab_gpu[te_idx, :, :n_view_a]).float().cpu().numpy() for mdl in raw_mlp_models
                    ]

            for off in range(te_e - te_s):
                d = te_s + off
                m = valid_mask[d]
                if int(m.sum()) < 10:
                    continue
                mlp_blends = [
                    0.80 * cs_z_1d_np(pr[off, m]) + 0.20 * cs_z_1d_np(pu[off, m])
                    for pr, pu in zip(p_mlp_r_list, p_mlp_u_list)
                ]
                preds["sc_v7_rank_mlp_res"][d, m] = cs_z_1d_np(np.mean(mlp_blends, axis=0))
                preds["sc_v7_tcn_gru"][d, m] = cs_z_1d_np(
                    np.mean([cs_z_1d_np(p[off, m]) for p in p_tcn_list], axis=0)
                )
                preds["sc_v7_cs_attn"][d, m] = cs_z_1d_np(
                    np.mean([cs_z_1d_np(p[off, m]) for p in p_attn_list], axis=0)
                )
                preds["sc_v7_raw_rank_mlp"][d, m] = cs_z_1d_np(
                    np.mean([cs_z_1d_np(p[off, m]) for p in p_raw_list], axis=0)
                )
        else:
            # Dry-run fallback ONLY when PyTorch is absent on local Mac host
            tr_mask_f2 = tr_finite_mask[tr_days]
            X_tr_2 = X_tab[tr_days][tr_mask_f2]
            y_tr_2 = Y_multi_clean[tr_days][tr_mask_f2]
            w_tr_2 = np.repeat(day_w_np, tr_mask_f2.sum(axis=1).astype(np.int32))
            for m_name, alpha_v in (
                ("sc_v7_rank_mlp_res", 3000.0),
                ("sc_v7_tcn_gru", 4500.0),
                ("sc_v7_cs_attn", 6000.0),
            ):
                _scatter_oos(_fit_dryrun_proxy(X_tr_2, y_tr_2, w_tr_2, X_te_flat, alpha=alpha_v), preds[m_name])
            # View A only proxy for Model 7
            _scatter_oos(
                _fit_dryrun_proxy(X_tr_2[:, :n_view_a], y_tr_2, w_tr_2, X_te_flat[:, :n_view_a], alpha=800.0),
                preds["sc_v7_raw_rank_mlp"],
            )

        print(
            f"[{time.perf_counter()-t0:5.1f}s] Fold {fi+1:02d}/{len(folds)} ({time.perf_counter()-tf0:4.1f}s) "
            f"OOS {dates[te_s].date()}..{dates[te_e-1].date()} (tr_days={len(tr_days)})",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # EXPORT FINAL FOLD LIVE CHECKPOINTS
    # -----------------------------------------------------------------------
    saved_ckpts: list[str] = []
    for si, m in enumerate(last_lgb_models):
        p = ckpt_dir / f"v7_lgb_huber_seed{si}.txt"
        m.booster_.save_model(str(p))
        saved_ckpts.append(p.name)
    for si, m in enumerate(last_cat_models):
        p = ckpt_dir / f"v7_cat_rmse_seed{si}.cbm"
        m.save_model(str(p))
        saved_ckpts.append(p.name)
    for si, m in enumerate(last_xgb_models):
        p = ckpt_dir / f"v7_xgb_huber_seed{si}.json"
        m.save_model(str(p))
        saved_ckpts.append(p.name)
    if torch is not None and last_mlp_models:
        p = ckpt_dir / "v7_rank_mlp_res_live_weights.npz"
        export_torch_npz(last_mlp_models, feature_cols, p)
        saved_ckpts.append(p.name)
        # Self-verify pure-NumPy inference parity against PyTorch on final day!
        x_chk = X_tab[-1, valid_mask[-1]]
        if len(x_chk) >= 20:
            np_out = numpy_infer_dual_head_resnet(p, x_chk)
            with torch.no_grad():
                xt = torch.tensor(x_chk, dtype=torch.float32, device=device)
                pt_blends = []
                for mdl in last_mlp_models:
                    pr, pu = mdl(xt)
                    pt_blends.append(
                        0.80 * cs_z_1d_np(pr.cpu().numpy()) + 0.20 * cs_z_1d_np(pu.cpu().numpy())
                    )
                pt_out = cs_z_1d_np(np.mean(pt_blends, axis=0))
            max_err = float(np.max(np.abs(np_out - pt_out)))
            print(f"[{time.perf_counter()-t0:5.1f}s] Verified DualHeadResNet pure-NumPy parity: max_err={max_err:.2e}", flush=True)
    if torch is not None and last_raw_mlp_models:
        p_raw = ckpt_dir / "v7_raw_rank_mlp_live.npz"
        export_torch_npz(last_raw_mlp_models, feature_cols[:n_view_a], p_raw, extra_meta={"view": "view_a_raw_only"})
        saved_ckpts.append(p_raw.name)
        x_chk_a = X_tab[-1, valid_mask[-1], :n_view_a]
        if len(x_chk_a) >= 20:
            np_out_r = numpy_infer_raw_rank_mlp(p_raw, x_chk_a)
            with torch.no_grad():
                xt_a = torch.tensor(x_chk_a, dtype=torch.float32, device=device)
                pt_out_r = cs_z_1d_np(np.mean([cs_z_1d_np(mdl(xt_a).cpu().numpy()) for mdl in last_raw_mlp_models], axis=0))
            max_err_r = float(np.max(np.abs(np_out_r - pt_out_r)))
            print(f"[{time.perf_counter()-t0:5.1f}s] Verified RawViewARankMLP pure-NumPy parity: max_err={max_err_r:.2e}", flush=True)
    if torch is not None and last_tcn_models:
        p_npz = ckpt_dir / "v7_tcn_gru_live_weights.npz"
        p_pt = ckpt_dir / "v7_tcn_gru_live.pt"
        export_torch_npz(last_tcn_models, feature_cols, p_npz, extra_meta={"seq_channels": seq_channels, "seq_len": SEQ_LEN})
        torch.save({"state_dicts": [m.state_dict() for m in last_tcn_models], "feature_cols": feature_cols, "seq_channels": seq_channels, "seq_len": SEQ_LEN}, p_pt)
        saved_ckpts.extend([p_npz.name, p_pt.name])
    if torch is not None and last_attn_models:
        p_npz = ckpt_dir / "v7_cs_attn_live_weights.npz"
        p_pt = ckpt_dir / "v7_cs_attn_live.pt"
        export_torch_npz(last_attn_models, feature_cols, p_npz, extra_meta={"n_inducing": 16, "d_model": 64, "n_heads": 4})
        torch.save({"state_dicts": [m.state_dict() for m in last_attn_models], "feature_cols": feature_cols, "n_inducing": 16, "d_model": 64, "n_heads": 4}, p_pt)
        saved_ckpts.extend([p_npz.name, p_pt.name])

    # -----------------------------------------------------------------------
    # BUILD META-ENSEMBLES (PARAMETER-FREE + STRICTLY CAUSAL IC-IR)
    # -----------------------------------------------------------------------
    df_models: dict[str, pd.DataFrame] = {
        name: cs_z_wide(pd.DataFrame(preds[name], index=dates, columns=syms))
        for name in BASE_MODEL_NAMES
    }
    df_tree = cs_z_wide(
        (df_models["sc_v7_lgb_huber"] + df_models["sc_v7_cat_rmse"] + df_models["sc_v7_xgb_huber"]) / 3.0
    )
    df_nn_pure = cs_z_wide(
        (
            df_models["sc_v7_raw_rank_mlp"]
            + df_models["sc_v7_rank_mlp_res"]
            + df_models["sc_v7_tcn_gru"]
            + df_models["sc_v7_cs_attn"]
        )
        / 4.0
    )
    df_tree_nn_5050 = cs_z_wide(0.50 * df_tree + 0.50 * df_nn_pure)
    df_ens_equal = cs_z_wide(sum(df_models.values()) / float(len(df_models)))
    veto_tree20_arr = apply_bottom_quantile_veto(
        df_nn_pure.to_numpy(dtype=np.float32),
        df_tree.to_numpy(dtype=np.float32),
        bottom_pct=0.20,
    )
    df_nn_pure_veto_tree20 = pd.DataFrame(veto_tree20_arr, index=dates, columns=syms)

    icir_arr, icir_weights_hist, icir_names = build_causal_icir_meta_ensemble(
        {n: df_models[n].to_numpy(dtype=np.float32) for n in BASE_MODEL_NAMES},
        fwd8_oo,
        valid_mask,
        purge_gap=PURGE_GAP,
        trailing_window=250 if not args.dry_run else 60,
        min_obs=40 if not args.dry_run else 15,
    )
    df_ens_icir = cs_z_wide(pd.DataFrame(icir_arr, index=dates, columns=syms))

    all_streams: dict[str, pd.DataFrame] = {
        **df_models,
        "sc_v7_tree_blend": df_tree,
        "sc_v7_nn_pure_blend": df_nn_pure,
        "sc_v7_nn_pure_veto_tree20": df_nn_pure_veto_tree20,
        "sc_v7_tree_nn_5050": df_tree_nn_5050,
        "sc_v7_ens_equal": df_ens_equal,
        "sc_v7_ens_icir": df_ens_icir,
    }

    # Final causal IC-IR weights snapshot
    valid_w_rows = np.isfinite(icir_weights_hist).all(axis=1)
    final_icir_weights = (
        {n: round(float(v), 4) for n, v in zip(icir_names, icir_weights_hist[valid_w_rows][-1])}
        if valid_w_rows.any()
        else {n: round(1.0 / len(icir_names), 4) for n in icir_names}
    )

    manifest = {
        "schema_version": "qtrade.gpu-alpha-v7-superfactory.v1",
        "live_trading_enabled": False,
        "final_fold_date": final_fold_date,
        "panel_date_range": [str(dates[0].date()), str(dates[-1].date())],
        "window": [str(dates[folds[0][0]].date()), str(dates[-1].date())],
        "full_history_mode": full_history_active,
        "structural_memory_floor": STRUCTURAL_FLOOR,
        "n_features": D,
        "n_view_a": ds["n_view_a"],
        "n_view_b": ds["n_view_b"],
        "n_hf": ds["n_hf"],
        "n_fund": ds["n_fund"],
        "n_seq_hf": ds["n_seq_hf"],
        "feature_cols": feature_cols,
        "seq_channels": seq_channels,
        "seq_len": SEQ_LEN,
        "purge_gap": PURGE_GAP,
        "refit_every": REFIT_EVERY,
        "max_train_days": MAX_TRAIN_DAYS,
        "external_context_status": ext_ctx.get("external_context_status", {}),
        "final_causal_icir_weights": final_icir_weights,
        "saved_checkpoints": saved_ckpts,
    }
    (ckpt_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    # -----------------------------------------------------------------------
    # EVALUATION: DEV / BLIND 2Y / 2026 + CORR MATRIX + 4-PHASE TOP-20 BACKTEST
    # -----------------------------------------------------------------------
    fwd8_wide = pd.DataFrame(fwd8_oo, index=dates, columns=syms)
    fwd20_wide = pd.DataFrame(fwd20_oo, index=dates, columns=syms)

    # Cross-model diversity correlation matrix (sampled OOS rows for speed)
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
        "schema_version": "qtrade.gpu-alpha-v7-superfactory.v1",
        "live_trading_enabled": False,
        "dry_run": bool(args.dry_run),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "device": device,
        "gpu_name": gpu_name,
        "bf16": use_bf16,
        "panel_date_range": [str(dates[0].date()), str(dates[-1].date())],
        "window": [str(dates[bt_start_idx].date()), str(dates[-1].date())],
        "full_history_mode": full_history_active,
        "structural_memory_floor": STRUCTURAL_FLOOR,
        "n_folds": len(folds),
        "purge_gap": PURGE_GAP,
        "refit_every": REFIT_EVERY,
        "max_train_days": MAX_TRAIN_DAYS,
        "n_features": D,
        "feature_breakdown": {
            "view_a_raw_cs": ds["n_view_a"],
            "view_b_neut_alpha48": ds["n_view_b"],
            "hf24_t1_causal": ds["n_hf"],
            "fund8_t1_causal": ds["n_fund"],
            "seq_shape": [SEQ_LEN, D_SEQ],
            "seq_base_daily": len(SEQ_CHANNELS),
            "seq_hf_t1_enriched": ds["n_seq_hf"],
        },
        "external_context_status": ext_ctx.get("external_context_status", {}),
        "final_causal_icir_weights": final_icir_weights,
        "model_spearman_corr": corr_dict,
        "models": {},
        "backtest_4phase_top20_8d_drop2": {},
    }

    for name, df_m in all_streams.items():
        summary["models"][name] = {
            "dev_22_24": eval_v7_tail_metrics(df_m, fwd8_wide, fwd20_wide, "2022-07-01", "2024-12-31"),
            "blind_25_26": eval_v7_tail_metrics(df_m, fwd8_wide, fwd20_wide, "2025-01-01", "2026-12-31"),
            "yr_2026": eval_v7_tail_metrics(df_m, fwd8_wide, fwd20_wide, "2026-01-01", "2026-12-31"),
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

    # Explicit Asymmetric Landmine Veto Portfolio Backtest: rank by sc_v7_nn_pure_blend, veto bottom-20% of sc_v7_tree_blend!
    summary["backtest_4phase_top20_8d_drop2"]["v7_nn_pure_veto_tree20"] = run_fast_4phase_top20_backtest(
        df_nn_pure.to_numpy(dtype=np.float32),
        mkt,
        dates,
        start_idx=bt_start_idx,
        topk=bt_topk,
        rebalance_sessions=8,
        max_drops=2,
        veto_score_arr=df_tree.to_numpy(dtype=np.float32),
        veto_bottom_pct=0.20,
    )

    # Save ZSTD compressed OOS scores parquet directly from NumPy indices (pandas 2.x/3.x safe!)
    dt_vals = dates.to_numpy()[r_idx]
    sym_vals = syms.to_numpy()[c_idx]
    out_dict: dict[str, Any] = {"datetime": dt_vals, "symbol": sym_vals}
    for name, df_m in all_streams.items():
        out_dict[name] = df_m.to_numpy(dtype=np.float32)[r_idx, c_idx]
    out_df = pd.DataFrame(out_dict)

    out_parquet = out_dir / "cached_gpu_v7_super_scores_2022_2026.parquet"
    out_df.to_parquet(out_parquet, index=False, compression="zstd")

    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    summary["output_parquet"] = str(out_parquet)
    summary["output_rows"] = int(len(out_df))
    out_json = out_dir / "gpu_alpha_v7_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(
        f"\n[{time.perf_counter()-t0:5.1f}s] SAVED {out_parquet} ({len(out_df):,} rows, "
        f"{out_parquet.stat().st_size / 1e6:.1f} MB) + {out_json.name} + {len(saved_ckpts)} checkpoints",
        flush=True,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QTrade v7 Mega-Scale Colab A100 GPU Alpha Super-Factory")
    p.add_argument("--cloud-root", type=Path, default=Path("/content/drive/MyDrive/qtrade_cloud"))
    p.add_argument("--panel-path", type=Path, default=None)
    p.add_argument("--pit-path", type=Path, default=None)
    p.add_argument("--hf16-dir", type=Path, default=None)
    p.add_argument("--hf2-dir", type=Path, default=None)
    p.add_argument("--fund-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--cache-path", type=Path, default=Path("/content/v7_feature_cache.npz"))
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--full-history", action="store_true", help="Force multi-decade full-history training mode (MAX_TRAIN_DAYS=1200 + 0.15 structural floor; also auto-detected)")
    p.add_argument("--start-date", type=str, default="2022-07-01")
    p.add_argument("--purge-gap", type=int, default=17)
    p.add_argument("--refit-every", type=int, default=40)
    p.add_argument("--max-train-days", type=int, default=None, help="Training lookback window (default: auto 1200 in full-history/HF mode, 700 otherwise)")
    p.add_argument("--dry-run", action="store_true", help="Run compact 2-fold verification pipeline")
    p.add_argument("--test-features", action="store_true", help="Run strict causality, feature, purge-gap & backtest checks")
    p.add_argument("--max-stocks", type=int, default=200, help="Max stocks for --test-features / --dry-run")
    p.add_argument("--max-days", type=int, default=360, help="Max days for --test-features / --dry-run")
    args = p.parse_args()
    if args.out_dir is None:
        args.out_dir = args.cloud_root / "gpu_alpha_v7"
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
