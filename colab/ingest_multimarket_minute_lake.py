#!/usr/bin/env python3
"""Unified Multi-Market Minute-Level Lake Ingestion & HF24 Factor Engine.

Designed for both Google Colab (gigabit stream -> 30TB Google Drive at
`/content/drive/MyDrive/qtrade_cloud/us_hk_minute_lake/`) and local Mac execution.

Safety Guardrails (NON-NEGOTIABLE):
- Strictly enforces `LIVE_TRADING_ENABLED=false` (read-only public market data &
  offline research feature extraction ONLY).
- Never connects to brokerage/trading endpoints, never hardcodes or prints API keys.
- Optional Alpaca tail (`--us-alpaca-tail`) reads `APCA_API_KEY_ID` /
  `APCA_API_SECRET_KEY` strictly from environment variables in memory.

Verified Free / Open Data Sources Wired Into This Engine:
1. Hong Kong (`--market hk` -> `<out>/hk/`):
   - `Traders-Lab/TroveLedger` (HF open): 82 Hang Seng Index (HSI) stocks at
     1m (`2025-11..present`), 1h (`2023-11..present`), and 1d (`2000..present`).
   - Yahoo Finance v8 Chart API (free, no key): FULL HK133 liquid universe
     (124 HK blue chips/tech/SOEs + 9 stamp-duty-exempt ETFs `2800/2840/3033/3110/
     7200/7226/7300/7500/7552.HK`) at 1m (7d), 5m (60d), 15m (60d), 1h (2y), 1d (max 20y+).
   - `bunqi/OANDA_HK33HKD_Hong-Kong-33` & `bunqi/OANDA_USDHKD_USDHKD` (HF open):
     23-24 years of 1m Hang Seng Index (`2003..present`) & USD/HKD (`2004..present`).
   - `XiangJinYu/quant-h-share-prices` (HF open, optional `--hk-include-xiangjinyu`):
     ~1,800+ HKEX stocks daily (`2015..2026-04`).

2. US Equities (`--market us` -> `<out>/us/`):
   - `fja05680/sp500` (GitHub open): Survivorship-free historical S&P 500
     constituents (`1996-01..2026-12`, 765 change snapshots) + ticker intervals.
   - `mito0o852/OHLCV-1m` (HF open): 411 monthly 1m Parquets (`1992-01..2026-03`,
     81.7 GB total, up to 22,057 tickers/month, 495/503 S&P 500) streamed one
     month at a time with PyArrow predicate pushdown & immediate temp cleanup.
   - `Traders-Lab/TroveLedger` (HF open): ALL 503 S&P 500 stocks at 1m
     (`2025-05..present`, ~158k bars/stock) + 1h (`2023-05..present`) + 1d
     (`1980..present`) — seamlessly closes the `2026-04..present` 1m gap!
   - Yahoo Finance v8 Chart API (free, no key): 5m (60d), 15m (60d), 1h (2y),
     1d (max 35y) for US107 + Macro ETFs + non-SPX ADRs/NDX names (`SPY/QQQ/GLD/
     TLT/SHY/TSM/ASML/ARM/SHOP/MSTR/...`).
   - Optional Alpaca Market Data v2 (`--us-alpaca-tail`, free IEX key via env).

3. Global 24/7 Macro & Cross-Asset (`--market macro` -> `<out>/macro/`):
   - Binance Vision public S3 archive (`data.binance.vision`, no key): 1m
     monthly (`2017-08..last month`) + daily (`current month`) ZIPs for
     `BTCUSDT`, `ETHUSDT`, `PAXGUSDT` (24/7 tokenized physical gold, `2020-08..`).
   - `bunqi/OANDA_*` (HF open): Multi-decade 1m Parquets for `XAUUSD` (Gold,
     `2006..`), `SPX500USD` (`2003..`), `NAS100USD` (`2003..`), `HK33HKD`
     (`2003..`), `CN50USD` (FTSE A50), `USDCNH`, `USDHKD` (`2004..`),
     `USDJPY` (`2002..`), `USB10YUSD` (US 10Y Treasury).
   - Yahoo Finance Macro ETFs & Indices (`SPY/QQQ/IWM/DIA/GLD/SLV/TLT/IEF/SHY/
     HYG/UUP/^VIX/^TNX/FXI/KWEB/MCHI/EWH/ASHR/^HSI`) at 5m (60d), 1h (2y), 1d (max).
   - Synthesizes `cross_market_overnight_leadlag.parquet` (Asia/Europe/US/Late
     session returns & vol regimes aligned to UTC trading dates).

4. A-Share Light 2026 Tail Supplement (`--market cn_tail` -> `<out>/cn_tail/`):
   - Complements the existing 2010..2026-04-10 Baidu A-share 1m/5m archive in
     `/MyDrive/qtrade_cloud/minute_bars/`.
   - Streams `neigezhu/china-etf-1min-ohlcv` (7 flagship CN ETFs `2015..2026-08`),
     optional `neigezhu/china-a-share-1min-ohlcv` (`2026-04..2026-08`, Apache-2.0),
     and live free Sina CN 5m (`2026-07..present`) / 15m (`2025-09..present`) bars.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import sys
import time
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# =============================================================================
# 0. NON-NEGOTIABLE SAFETY LOCK
# =============================================================================


def assert_offline_research_safety() -> None:
    """Hard safety lock: refuse to run if LIVE_TRADING_ENABLED is anything other than false."""
    raw = os.environ.get("LIVE_TRADING_ENABLED", "false").strip().lower()
    if raw not in {"false", "0", "no", ""}:
        raise RuntimeError(
            f"SAFETY VIOLATION: LIVE_TRADING_ENABLED={raw!r}. "
            "ingest_multimarket_minute_lake.py is strictly offline/read-only research ingestion."
        )
    os.environ["LIVE_TRADING_ENABLED"] = "false"


# =============================================================================
# 1. CANONICAL UNIVERSES & ENDPOINTS
# =============================================================================

HK_EXEMPT_ETFS: tuple[str, ...] = (
    "2800.HK",
    "2840.HK",
    "3033.HK",
    "3110.HK",
    "7200.HK",
    "7226.HK",
    "7300.HK",
    "7500.HK",
    "7552.HK",
)

# Full 124-ticker liquid HK research universe (from QTrade hk95_1d_5y.parquet)
HK_LIQUID_124: tuple[str, ...] = (
    "0001.HK", "0002.HK", "0003.HK", "0005.HK", "0006.HK", "0012.HK", "0016.HK", "0027.HK",
    "0066.HK", "0175.HK", "0241.HK", "0267.HK", "0268.HK", "0285.HK", "0288.HK", "0291.HK",
    "0316.HK", "0386.HK", "0388.HK", "0390.HK", "0522.HK", "0669.HK", "0688.HK", "0700.HK",
    "0728.HK", "0762.HK", "0763.HK", "0772.HK", "0780.HK", "0823.HK", "0836.HK", "0857.HK",
    "0868.HK", "0883.HK", "0916.HK", "0939.HK", "0941.HK", "0960.HK", "0966.HK", "0968.HK",
    "0981.HK", "0992.HK", "1024.HK", "1038.HK", "1088.HK", "1093.HK", "1099.HK", "1109.HK",
    "1113.HK", "1171.HK", "1177.HK", "1209.HK", "1211.HK", "1288.HK", "1299.HK", "1336.HK",
    "1347.HK", "1378.HK", "1398.HK", "1658.HK", "1766.HK", "1797.HK", "1801.HK", "1810.HK",
    "1833.HK", "1876.HK", "1898.HK", "1919.HK", "1928.HK", "1929.HK", "1997.HK", "2015.HK",
    "2018.HK", "2020.HK", "2238.HK", "2269.HK", "2313.HK", "2318.HK", "2319.HK", "2328.HK",
    "2331.HK", "2333.HK", "2359.HK", "2382.HK", "2388.HK", "2400.HK", "2600.HK", "2601.HK",
    "2628.HK", "2688.HK", "2800.HK", "2840.HK", "2899.HK", "3033.HK", "3328.HK", "3690.HK",
    "3692.HK", "3800.HK", "3888.HK", "3908.HK", "3968.HK", "3988.HK", "3993.HK", "6030.HK",
    "6098.HK", "6160.HK", "6618.HK", "6690.HK", "6862.HK", "7300.HK", "7500.HK", "7552.HK",
    "9618.HK", "9626.HK", "9633.HK", "9866.HK", "9868.HK", "9888.HK", "9896.HK", "9926.HK",
    "9961.HK", "9988.HK", "9992.HK", "9999.HK",
)

# QTrade US107 core universe + major non-SPX Nasdaq-100 & liquid ETFs
US_CORE_107: tuple[str, ...] = (
    "SPY", "QQQ", "GLD", "TLT", "SHY",
    "AAPL", "ABBV", "ABNB", "ADBE", "ADI", "AMAT", "AMD", "AMGN", "AMZN", "ANET",
    "APP", "ARM", "ASML", "AVGO", "AXP", "BAC", "BKNG", "BLK", "CAT", "CDNS",
    "CEG", "COIN", "COP", "COST", "CRM", "CRWD", "CVX", "DASH", "DDOG", "DE",
    "DELL", "ETN", "FCX", "FTNT", "GE", "GILD", "GOOG", "GOOGL", "GS", "HD",
    "HON", "INTC", "INTU", "ISRG", "JNJ", "JPM", "KLAC", "KO", "LIN", "LLY",
    "LMT", "LOW", "LRCX", "MA", "MCD", "MCHP", "META", "MRK", "MRVL", "MS",
    "MSFT", "MU", "NEE", "NEM", "NET", "NFLX", "NKE", "NOW", "NVDA", "NXPI",
    "ON", "ORCL", "PANW", "PEP", "PG", "PLTR", "PM", "PYPL", "QCOM", "REGN",
    "RTX", "SBUX", "SHOP", "SLB", "SMCI", "SNOW", "SNPS", "TEAM", "TMO", "TSLA",
    "TSM", "TXN", "UBER", "UNH", "UNP", "V", "VRTX", "VST", "WDAY", "WMT",
    "XOM", "ZS",
)

US_NDX_EXTRA: tuple[str, ...] = (
    "MSTR", "MELI", "PDD", "BABA", "JD", "BIDU", "NIO", "XPEV", "LI",
    "AZN", "CCEP", "GFS", "MDLZ", "MNST", "ODFL", "PAYX", "PCAR", "ROP",
    "ROST", "TTD", "TTWO", "VRSK", "WBD", "XEL", "ZS", "IWM", "DIA", "XLK",
    "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB", "XLRE", "SMH",
    "SOXX", "IBIT", "HYG", "IEF", "UUP", "FXI", "KWEB", "EWH", "ASHR",
)

MACRO_YAHOO_TICKERS: tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "DIA", "GLD", "SLV", "TLT", "IEF", "SHY", "HYG",
    "UUP", "^VIX", "^TNX", "FXI", "KWEB", "MCHI", "EWH", "ASHR", "^HSI",
)

BINANCE_VISION_SYMBOLS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "PAXGUSDT")

# Verified bunqi/OANDA multi-decade 1-minute Parquet repos (all open, updated 2026-12)
OANDA_REPOS_DEFAULT: dict[str, str] = {
    "HK33HKD": "bunqi/OANDA_HK33HKD_Hong-Kong-33",
    "XAUUSD": "bunqi/OANDA_XAUUSD_Gold",
    "SPX500USD": "bunqi/OANDA_SPX500USD_US-SPX-500",
    "NAS100USD": "bunqi/OANDA_NAS100USD_US-Nas-100",
    "CN50USD": "bunqi/OANDA_CN50USD_China-A50",
    "USDHKD": "bunqi/OANDA_USDHKD_USDHKD",
    "USDCNH": "bunqi/OANDA_USDCNH_USDCNH",
    "USDJPY": "bunqi/OANDA_USDJPY_USDJPY",
    "USB10YUSD": "bunqi/OANDA_USB10YUSD_US-10Y-T-Note",
}

TROVELEDGER_REPO = "Traders-Lab/TroveLedger"
MITO_1M_REPO = "mito0o852/OHLCV-1m"
NEIGEZHU_CN_ETF_REPO = "neigezhu/china-etf-1min-ohlcv"
NEIGEZHU_CN_STOCK_REPO = "neigezhu/china-a-share-1min-ohlcv"
XIANGJINYU_HK_REPO = "XiangJinYu/quant-h-share-prices"

SP500_HIST_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components.csv"
)
SP500_INTERVALS_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Ticker%20Intervals.csv"
)
SP500_CURRENT_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
)

HF16_MICROSTRUCTURE_FACTORS: tuple[str, ...] = (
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

HF2_SMART_MICROSTRUCTURE_FACTORS: tuple[str, ...] = (
    "hf2_bipower_jump",
    "hf2_realized_bipower_vol",
    "hf2_pm_minus_am_ret",
    "hf2_open_to_vwap",
    "hf2_am60_vol_share",
    "hf2_last30_vol_share",
    "hf2_vwap_slope_am_pm",
    "hf2_signed_vol_imb",
)

# =============================================================================
# 2. HTTP CLIENT & PARQUET / MANIFEST UTILITIES
# =============================================================================


def build_http_session(pool_size: int = 24) -> requests.Session:
    """Create a pooled requests session with automatic exponential backoff retries."""
    sess = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=0.8,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("HEAD", "GET"),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=pool_size, pool_maxsize=pool_size)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": "Mozilla/5.0"})
    return sess


def http_get_with_ssl_retry(
    sess: requests.Session,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    timeout: int = 35,
    max_attempts: int = 4,
    stream: bool = False,
) -> requests.Response:
    """GET with extra retry guard for transient TLS EOF / connection resets."""
    last_err: Exception | None = None
    for attempt in range(max_attempts):
        try:
            resp = sess.get(url, params=params, timeout=timeout, stream=stream)
            if resp.status_code == 429 and attempt < max_attempts - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            return resp
        except requests.RequestException as exc:
            last_err = exc
            if attempt < max_attempts - 1:
                time.sleep(1.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def write_zstd_parquet(df: pd.DataFrame, path: Path, *, level: int = 3) -> dict[str, Any]:
    """Atomically write a DataFrame as ZSTD Parquet and return summary metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, tmp_path, compression="zstd", compression_level=level)
    tmp_path.replace(path)
    sz = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    meta: dict[str, Any] = {
        "path": str(path),
        "rows": len(df),
        "size_mb": round(sz / (1024 * 1024), 3),
        "sha256": h.hexdigest(),
        "columns": list(df.columns),
    }
    for col in ("symbol", "ticker", "instrument"):
        if col in df.columns and len(df):
            meta["unique_symbols"] = int(df[col].nunique())
            break
    for col in ("date", "timestamp", "datetime"):
        if col in df.columns and len(df):
            meta["min_" + col] = str(df[col].min())
            meta["max_" + col] = str(df[col].max())
            break
    return meta


def iter_months(start_ym: str, end_ym: str) -> list[str]:
    sy, sm = (int(x) for x in start_ym.split("-"))
    ey, em = (int(x) for x in end_ym.split("-"))
    months: list[str] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        months.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return months


# =============================================================================
# 3. VECTORIZED HF24 (HF16 + HF2) MICROSTRUCTURE ENGINE & 15m RESAMPLER
# =============================================================================


def compute_hf24_daily_factors(
    minute_df: pd.DataFrame,
    *,
    market: str = "us",
) -> pd.DataFrame:
    """Vectorized O(N) HF16 + HF2 (= HF24) daily microstructure factor extractor.

    Matches `qtrade.research.minute_bar_pipeline` formulas exactly while adapting
    open30m / midday / last30m clock cuts to each exchange's local session:
      - `us` (America/New_York): 09:30..15:59 -> open30m<=10:00 (600), mid<=15:30 (930)
      - `hk` (Asia/Hong_Kong):   09:30..16:00 -> open30m<=10:00 (600), mid<=15:30 (930)
      - `cn` (Asia/Shanghai):    09:30..15:00 -> open30m<=10:00 (600), mid<=14:30 (870)
      - `macro` (UTC 24h):       00:00..23:59 -> open<=06:00 (360), mid<=18:00 (1080)

    Input columns required: `symbol`, `date`, `timestamp` (local naive datetime),
    `open`, `high`, `low`, `close`, `volume` (optional `amount`).
    """
    cols = [
        "date",
        "symbol",
        "bar_count",
        "intraday_vwap",
        *HF16_MICROSTRUCTURE_FACTORS,
        *HF2_SMART_MICROSTRUCTURE_FACTORS,
    ]
    if minute_df is None or minute_df.empty:
        return pd.DataFrame(columns=cols)

    df = minute_df.copy()
    if "amount" not in df.columns:
        typ = (df["high"].astype("float64") + df["low"].astype("float64") + df["close"].astype("float64")) / 3.0
        df["amount"] = typ * df["volume"].astype("float64")

    df = df.sort_values(["date", "symbol", "timestamp"], kind="mergesort").reset_index(drop=True)
    n = len(df)
    ts = pd.to_datetime(df["timestamp"])
    mod = (ts.dt.hour * 60 + ts.dt.minute).to_numpy()

    close = df["close"].astype("float64").to_numpy()
    open_p = df["open"].astype("float64").to_numpy()
    high_p = df["high"].astype("float64").to_numpy()
    low_p = df["low"].astype("float64").to_numpy()
    vol = np.maximum(df["volume"].astype("float64").to_numpy(), 0.0)
    amt = np.maximum(df["amount"].astype("float64").to_numpy(), 0.0)
    sym_arr = df["symbol"].astype(str).to_numpy()
    date_arr = df["date"].astype(str).to_numpy()

    is_start = np.empty(n, dtype=bool)
    is_start[0] = True
    if n > 1:
        is_start[1:] = (sym_arr[1:] != sym_arr[:-1]) | (date_arr[1:] != date_arr[:-1])
    starts = np.flatnonzero(is_start)
    ends = np.append(starts[1:], n)
    counts = ends - starts
    g = len(starts)
    group_id = np.repeat(np.arange(g, dtype=np.int64), counts)
    within_idx = np.arange(n, dtype=np.int64) - np.repeat(starts, counts)
    eps = 1e-12

    # --- HF16 Core ---
    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = open_p[0]
    if n > 1:
        prev_c[1:] = close[:-1]
    prev_c[starts] = np.where(open_p[starts] > 0, open_p[starts], close[starts])
    r = close / np.maximum(prev_c, eps) - 1.0
    r = np.clip(r, -0.30, 0.30)

    r2 = r * r
    tot_r2 = np.add.reduceat(r2, starts)
    hf_rv = np.sqrt(tot_r2)
    down_r2 = np.add.reduceat(np.where(r < 0.0, r2, 0.0), starts)
    up_r2 = np.add.reduceat(np.where(r > 0.0, r2, 0.0), starts)
    hf_down_ratio = np.where(tot_r2 > 0.0, down_r2 / (tot_r2 + eps), 0.5)
    hf_up_ratio = np.where(tot_r2 > 0.0, up_r2 / (tot_r2 + eps), 0.5)

    r_mean = np.add.reduceat(r, starts) / np.maximum(counts, 1)
    dr = r - r_mean[group_id]
    var_g = np.add.reduceat(dr * dr, starts) / np.maximum(counts, 1)
    std_g = np.sqrt(np.maximum(var_g, 0.0))
    valid_mom = (counts >= 4) & (std_g > 1e-8)
    safe_std = np.where(valid_mom, std_g, 1.0)[group_id]
    z = dr / safe_std
    m3 = np.add.reduceat(z**3, starts) / np.maximum(counts, 1)
    m4 = np.add.reduceat(z**4, starts) / np.maximum(counts, 1) - 3.0
    hf_skew = np.where(valid_mom, np.clip(m3, -8.0, 8.0), 0.0)
    hf_kurt = np.where(valid_mom, np.clip(m4, -3.0, 25.0), 0.0)

    tot_vol = np.add.reduceat(vol, starts)
    tot_amt = np.add.reduceat(amt, starts)
    sum_c = np.add.reduceat(close, starts)
    sum_cv = np.add.reduceat(close * vol, starts)
    last_idx = ends - 1
    p_open = np.where(open_p[starts] > 0, open_p[starts], close[starts])
    p_close = close[last_idx]

    raw_vwap = np.where(tot_vol > 0, tot_amt / np.maximum(tot_vol, eps), sum_c / counts)
    ratio_vwap = raw_vwap / np.maximum(p_close, eps)
    vwap = np.where(
        (ratio_vwap > 50.0) & (ratio_vwap < 150.0),
        raw_vwap / 100.0,
        np.where(
            (ratio_vwap < 0.2) | (ratio_vwap > 5.0),
            np.where(tot_vol > 0, sum_cv / np.maximum(tot_vol, eps), sum_c / counts),
            raw_vwap,
        ),
    )
    hf_close_vs_vwap = p_close / np.maximum(vwap, eps) - 1.0

    if market == "cn":
        open_cut, mid_cut = 600, 870
    elif market in {"us", "hk"}:
        open_cut, mid_cut = 600, 930
    else:
        open_cut, mid_cut = 360, 1080

    idx_arr = np.arange(n, dtype=np.int64)
    last_am_idx = np.maximum.reduceat(np.where(mod <= open_cut, idx_arr, -1), starts)
    p_open30 = np.where(last_am_idx >= starts, close[np.maximum(last_am_idx, 0)], close[starts])
    last_mid_idx = np.maximum.reduceat(np.where(mod <= mid_cut, idx_arr, -1), starts)
    p_mid_cut = np.where(last_mid_idx >= starts, close[np.maximum(last_mid_idx, 0)], p_open30)

    hf_open30m_ret = p_open30 / np.maximum(p_open, eps) - 1.0
    hf_midday_ret = p_mid_cut / np.maximum(p_open30, eps) - 1.0
    hf_last30m_ret = p_close / np.maximum(p_mid_cut, eps) - 1.0

    v_mean = tot_vol / np.maximum(counts, 1)
    c_mean = sum_c / np.maximum(counts, 1)
    dc = close - c_mean[group_id]
    dv = vol - v_mean[group_id]
    cov_cv = np.add.reduceat(dc * dv, starts)
    var_c = np.add.reduceat(dc * dc, starts)
    var_v = np.add.reduceat(dv * dv, starts)
    denom_cv = np.sqrt(np.maximum(var_c * var_v, 0.0))
    hf_vp_corr = np.where(
        (counts >= 4) & (denom_cv > 1e-12), cov_cv / np.maximum(denom_cv, eps), 0.0
    )
    hf_vp_corr = np.nan_to_num(np.clip(hf_vp_corr, -1.0, 1.0), nan=0.0)

    up_amt = np.add.reduceat(np.where(r > 0.0, amt, 0.0), starts)
    hf_up_vol_share = np.where(tot_amt > 0.0, up_amt / np.maximum(tot_amt, eps), 0.5)
    hf_amihud = np.add.reduceat(np.abs(r) / (amt / 1e8 + 1e-4), starts) / np.maximum(counts, 1)
    path_len = np.add.reduceat(np.abs(close - prev_c), starts)
    hf_bar_eff = np.where(path_len > 0.0, np.abs(p_close - p_open) / (path_len + eps), 0.0)

    smart_spread = np.zeros(g, dtype=np.float64)
    vol_conc = np.full(g, 0.1, dtype=np.float64)
    intraday_dd = np.zeros(g, dtype=np.float64)
    smart_metric = np.abs(r) / np.sqrt(np.maximum(amt, 1.0))
    bar_hi = np.maximum(high_p, close)
    bar_lo = np.minimum(low_p, close)

    for g_i in range(g):
        s_i = int(starts[g_i])
        e_i = int(ends[g_i])
        cnt = e_i - s_i
        a_seg = amt[s_i:e_i]
        c_seg = close[s_i:e_i]
        v_seg = np.maximum(vol[s_i:e_i], 1.0)
        t_amt = float(tot_amt[g_i])

        peaks = np.maximum.accumulate(bar_hi[s_i:e_i])
        intraday_dd[g_i] = float(np.max(1.0 - bar_lo[s_i:e_i] / np.maximum(peaks, eps)))

        if t_amt > 0.0:
            top_k = max(1, cnt // 10)
            vol_conc[g_i] = float(np.sum(np.partition(a_seg, -top_k)[-top_k:]) / t_amt)

        order_sm = np.argsort(-smart_metric[s_i:e_i])
        cum_a = np.cumsum(a_seg[order_sm])
        cut = min(cnt, max(1, int(np.searchsorted(cum_a, 0.20 * max(t_amt, 1.0)) + 1)))
        sm_idx = order_sm[:cut]
        sm_vwap = float(np.sum(c_seg[sm_idx] * v_seg[sm_idx]) / np.sum(v_seg[sm_idx]))
        smart_spread[g_i] = sm_vwap / max(float(vwap[g_i]), eps) - 1.0

    # --- HF2 Smart Microstructure (BNS jump, bipower vol, AM/PM split, signed vol) ---
    log_r = np.where((prev_c > 0.0) & (close > 0.0), np.log(close / np.maximum(prev_c, eps)), 0.0)
    log_r = np.clip(log_r, -0.25, 0.25)
    abs_lr = np.abs(log_r)
    prev_abs_lr = np.roll(abs_lr, 1)
    prev_abs_lr[starts] = 0.0

    rv_log = np.add.reduceat(log_r * log_r, starts)
    bv = (np.pi / 2.0) * np.add.reduceat(abs_lr * prev_abs_lr, starts)
    hf2_bipower_jump = np.clip(
        np.where(rv_log > 1e-12, np.maximum(0.0, rv_log - bv) / (rv_log + eps), 0.0), 0.0, 1.0
    )
    hf2_realized_bipower_vol = np.sqrt(np.maximum(bv, 0.0))
    hf2_open_to_vwap = np.clip(vwap / np.maximum(p_open, eps) - 1.0, -0.25, 0.25)

    frac = within_idx / np.maximum(counts[group_id] - 1, 1)
    am_mask = frac <= 0.50
    pm_mask = ~am_mask
    am60_mask = frac <= 0.25
    last30_mask = frac >= 0.875

    idx_mid = starts + np.minimum(counts - 1, np.maximum(0, counts // 2))
    p_mid = close[idx_mid]
    am_ret = np.clip(p_mid / np.maximum(p_open, eps) - 1.0, -0.25, 0.25)
    pm_ret = np.clip(p_close / np.maximum(p_mid, eps) - 1.0, -0.25, 0.25)
    hf2_pm_minus_am_ret = np.clip(pm_ret - am_ret, -0.35, 0.35)

    am60_vol = np.add.reduceat(np.where(am60_mask, vol, 0.0), starts)
    last30_vol = np.add.reduceat(np.where(last30_mask, vol, 0.0), starts)
    hf2_am60_vol_share = np.where(tot_vol > 0.0, am60_vol / np.maximum(tot_vol, eps), 0.25)
    hf2_last30_vol_share = np.where(tot_vol > 0.0, last30_vol / np.maximum(tot_vol, eps), 0.125)

    am_amt = np.add.reduceat(np.where(am_mask, amt, 0.0), starts)
    am_vol = np.add.reduceat(np.where(am_mask, vol, 0.0), starts)
    pm_amt = np.add.reduceat(np.where(pm_mask, amt, 0.0), starts)
    pm_vol = np.add.reduceat(np.where(pm_mask, vol, 0.0), starts)
    am_vwap = np.where(am_vol > 0.0, am_amt / np.maximum(am_vol, eps), p_open)
    pm_vwap = np.where(pm_vol > 0.0, pm_amt / np.maximum(pm_vol, eps), p_close)
    hf2_vwap_slope_am_pm = np.clip(pm_vwap / np.maximum(am_vwap, eps) - 1.0, -0.25, 0.25)

    signed_v = np.add.reduceat(vol * np.sign(log_r), starts)
    hf2_signed_vol_imb = np.clip(
        np.where(tot_vol > 0.0, signed_v / np.maximum(tot_vol, eps), 0.0), -1.0, 1.0
    )

    out = pd.DataFrame(
        {
            "date": date_arr[starts],
            "symbol": sym_arr[starts],
            "bar_count": counts.astype("int32"),
            "intraday_vwap": np.round(vwap, 6),
            "hf_rv": hf_rv.astype("float32"),
            "hf_downside_rv_ratio": hf_down_ratio.astype("float32"),
            "hf_upside_rv_ratio": hf_up_ratio.astype("float32"),
            "hf_return_skew": hf_skew.astype("float32"),
            "hf_return_kurt": hf_kurt.astype("float32"),
            "hf_close_vs_vwap": hf_close_vs_vwap.astype("float32"),
            "hf_open30m_ret": hf_open30m_ret.astype("float32"),
            "hf_midday_ret": hf_midday_ret.astype("float32"),
            "hf_last30m_ret": hf_last30m_ret.astype("float32"),
            "hf_smart_money_spread": smart_spread.astype("float32"),
            "hf_vol_price_corr": hf_vp_corr.astype("float32"),
            "hf_up_vol_share": hf_up_vol_share.astype("float32"),
            "hf_vol_conc_top10pct": vol_conc.astype("float32"),
            "hf_amihud_1m": hf_amihud.astype("float32"),
            "hf_intraday_max_dd": intraday_dd.astype("float32"),
            "hf_bar_efficiency": hf_bar_eff.astype("float32"),
            "hf2_bipower_jump": hf2_bipower_jump.astype("float32"),
            "hf2_realized_bipower_vol": hf2_realized_bipower_vol.astype("float32"),
            "hf2_pm_minus_am_ret": hf2_pm_minus_am_ret.astype("float32"),
            "hf2_open_to_vwap": hf2_open_to_vwap.astype("float32"),
            "hf2_am60_vol_share": hf2_am60_vol_share.astype("float32"),
            "hf2_last30_vol_share": hf2_last30_vol_share.astype("float32"),
            "hf2_vwap_slope_am_pm": hf2_vwap_slope_am_pm.astype("float32"),
            "hf2_signed_vol_imb": hf2_signed_vol_imb.astype("float32"),
        },
        columns=cols,
    )
    return out.sort_values(["date", "symbol"]).reset_index(drop=True)


def resample_to_15m_seq(minute_df: pd.DataFrame) -> pd.DataFrame:
    """Resample clean 1m/5m bars into compact 15m sequence bars for GPU Conv1D/Transformer models."""
    if minute_df is None or minute_df.empty:
        return pd.DataFrame(
            columns=["symbol", "date", "timestamp", "open", "high", "low", "close", "volume", "amount"]
        )
    df = minute_df.copy()
    ts = pd.to_datetime(df["timestamp"])
    df["bucket_15m"] = ts.dt.floor("15min")
    if "amount" not in df.columns:
        df["amount"] = df["close"].astype("float64") * df["volume"].astype("float64")
    agg = (
        df.sort_values(["symbol", "timestamp"])
        .groupby(["symbol", "date", "bucket_15m"], as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            amount=("amount", "sum"),
        )
        .rename(columns={"bucket_15m": "timestamp"})
    )
    for c in ("open", "high", "low", "close"):
        agg[c] = agg[c].astype("float32")
    agg["volume"] = agg["volume"].astype("float64")
    agg["amount"] = agg["amount"].astype("float64")
    return agg.sort_values(["date", "symbol", "timestamp"]).reset_index(drop=True)


# =============================================================================
# 4. SOURCE CONNECTORS (TROVELEDGER, YAHOO V8, MITO0O852, OANDA, BINANCE, SINA)
# =============================================================================


def fetch_troveledger_symbol_list(sess: requests.Session, index_file: str) -> list[str]:
    """Fetch component symbols from Traders-Lab/TroveLedger `Symbols/<index_file>`."""
    url = f"https://huggingface.co/datasets/{TROVELEDGER_REPO}/raw/main/Symbols/{index_file}"
    r = http_get_with_ssl_retry(sess, url, timeout=20)
    r.raise_for_status()
    syms: list[str] = []
    for line in r.text.splitlines():
        clean = line.split("#")[0].strip()
        if clean:
            syms.append(clean)
    return syms


def fetch_troveledger_one(
    sess: requests.Session,
    symbol: str,
    granularity: str,
    tz_name: str,
    session_windows: list[tuple[int, int]] | None = None,
) -> pd.DataFrame:
    """Download one `<symbol>.<granularity>.valid.parquet` from Traders-Lab/TroveLedger."""
    url = (
        f"https://huggingface.co/datasets/{TROVELEDGER_REPO}/resolve/main/"
        f"Stock/{symbol}/{symbol}.{granularity}.valid.parquet"
    )
    r = http_get_with_ssl_retry(sess, url, timeout=40)
    if r.status_code == 404:
        return pd.DataFrame()
    r.raise_for_status()
    df = pq.read_table(io.BytesIO(r.content)).to_pandas()
    if df.empty or "time" not in df.columns:
        return pd.DataFrame()
    df["symbol"] = symbol
    dt_utc = pd.to_datetime(df["time"], unit="s", utc=True, errors="coerce")
    df = df[dt_utc.notna()].copy()
    dt_utc_valid = dt_utc.loc[df.index]
    if tz_name == "Asia/Hong_Kong" and granularity in {"minutes", "hours"}:
        # TroveLedger HK intraday files contain mixed UTC epochs (01:30..08:15 UTC = true UTC)
        # and naive-HKT-stamped-as-UTC epochs (09:30..16:15 UTC, esp. after 2026-06-26).
        # The two bands are disjoint; normalize both cleanly to naive HKT wall-clock!
        mod_utc = dt_utc_valid.dt.hour * 60 + dt_utc_valid.dt.minute
        is_naive_hkt_as_utc = (mod_utc >= 570) & (mod_utc <= 975)
        dt_hkt_converted = dt_utc_valid.dt.tz_convert(ZoneInfo(tz_name)).dt.tz_localize(None)
        dt_utc_naive = dt_utc_valid.dt.tz_localize(None)
        dt_loc = dt_hkt_converted.where(~is_naive_hkt_as_utc, dt_utc_naive)
    else:
        dt_loc = dt_utc_valid.dt.tz_convert(ZoneInfo(tz_name)).dt.tz_localize(None)
    df["timestamp"] = dt_loc
    df["date"] = dt_loc.dt.strftime("%Y-%m-%d")

    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0.0).clip(lower=0.0)
    valid = (
        (df["open"] > 0)
        & (df["high"] > 0)
        & (df["low"] > 0)
        & (df["close"] > 0)
        & (df["high"] >= df["low"])
    )
    df = df.loc[valid].copy()
    if session_windows and granularity in {"minutes", "hours"} and not df.empty:
        mod = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
        mask = np.zeros(len(df), dtype=bool)
        for lo, hi in session_windows:
            mask |= (mod >= lo) & (mod <= hi)
        df = df.loc[mask].copy()
    if df.empty:
        return pd.DataFrame()

    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype("float32")
    df["volume"] = df["volume"].astype("float64")
    df["amount"] = ((df["high"] + df["low"] + df["close"]) / 3.0).astype("float64") * df["volume"]
    return (
        df[["symbol", "date", "timestamp", "open", "high", "low", "close", "volume", "amount"]]
        .drop_duplicates(["symbol", "timestamp"], keep="last")
        .sort_values(["symbol", "timestamp"])
        .reset_index(drop=True)
    )


def fetch_yahoo_v8_one(
    _sess: requests.Session,
    symbol: str,
    *,
    interval: str,
    range_str: str,
    tz_name: str,
    session_windows: list[tuple[int, int]] | None = None,
) -> pd.DataFrame:
    """Fetch OHLCV bars from Yahoo Finance v8 Chart API (zero key, supports 1m/5m/15m/60m/1d).

    Uses isolated per-request connections with short connect/read timeouts (`Connection: close`)
    to prevent urllib3 keep-alive pool hangs behind proxies or Yahoo TLS resets.
    """
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    if interval == "1d" and range_str == "max":
        # Yahoo silently downgrades `interval=1d&range=max` to monthly bars;
        # explicit `period1=0&period2=<now>` returns full multi-decade daily history!
        params: dict[str, Any] = {
            "interval": "1d",
            "period1": 0,
            "period2": int(time.time()),
            "includePrePost": "false",
        }
    else:
        params = {"interval": interval, "range": range_str, "includePrePost": "false"}
    headers = {"User-Agent": "Mozilla/5.0"}
    r: requests.Response | None = None
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=(6, 12))
            if r.status_code == 200:
                break
            if r.status_code == 429:
                time.sleep(1.2 * (attempt + 1))
                continue
            return pd.DataFrame()
        except requests.RequestException:
            if attempt < 2:
                time.sleep(0.8 * (attempt + 1))
            else:
                return pd.DataFrame()
    if r is None or r.status_code != 200:
        return pd.DataFrame()
    payload = r.json()
    res_list = (payload.get("chart") or {}).get("result") or []
    if not res_list:
        return pd.DataFrame()
    res = res_list[0]
    ts = res.get("timestamp") or []
    if not ts:
        return pd.DataFrame()
    q = ((res.get("indicators") or {}).get("quote") or [{}])[0]
    adj = ((res.get("indicators") or {}).get("adjclose") or [{}])[0].get("adjclose")

    data: dict[str, Any] = {
        "time": ts,
        "open": q.get("open"),
        "high": q.get("high"),
        "low": q.get("low"),
        "close": q.get("close"),
        "volume": q.get("volume"),
    }
    if interval == "1d" and adj is not None and len(adj) == len(ts):
        data["adj_close"] = adj

    df = pd.DataFrame(data)
    df["symbol"] = symbol
    dt_utc = pd.to_datetime(df["time"], unit="s", utc=True, errors="coerce")
    df = df[dt_utc.notna()].copy()
    dt_loc = dt_utc.loc[df.index].dt.tz_convert(ZoneInfo(tz_name)).dt.tz_localize(None)
    df["timestamp"] = dt_loc
    df["date"] = dt_loc.dt.strftime("%Y-%m-%d")

    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0.0).clip(lower=0.0)
    valid = (
        (df["open"] > 0)
        & (df["high"] > 0)
        & (df["low"] > 0)
        & (df["close"] > 0)
        & (df["high"] >= df["low"])
    )
    df = df.loc[valid].copy()
    if session_windows and interval != "1d" and not df.empty:
        mod = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
        mask = np.zeros(len(df), dtype=bool)
        for lo, hi in session_windows:
            mask |= (mod >= lo) & (mod <= hi)
        df = df.loc[mask].copy()
    if df.empty:
        return pd.DataFrame()

    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype("float32")
    df["volume"] = df["volume"].astype("float64")
    df["amount"] = ((df["high"] + df["low"] + df["close"]) / 3.0).astype("float64") * df["volume"]
    out_cols = ["symbol", "date", "timestamp", "open", "high", "low", "close", "volume", "amount"]
    if "adj_close" in df.columns:
        df["adj_close"] = pd.to_numeric(df["adj_close"], errors="coerce").astype("float32")
        out_cols.append("adj_close")
    dedup_keys = ["symbol", "date"] if interval == "1d" else ["symbol", "timestamp"]
    return (
        df[out_cols]
        .drop_duplicates(dedup_keys, keep="last")
        .sort_values(dedup_keys)
        .reset_index(drop=True)
    )


def parallel_fetch(
    items: list[str],
    worker_fn: Any,
    *,
    workers: int = 8,
    label: str = "fetch",
) -> pd.DataFrame:
    """Run a per-symbol fetch function concurrently and concatenate valid DataFrames."""
    frames: list[pd.DataFrame] = []
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(worker_fn, sym): sym for sym in items}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                part = fut.result()
                if part is not None and not part.empty:
                    frames.append(part)
                    ok += 1
            except (requests.RequestException, ValueError, KeyError, OSError, pa.ArrowInvalid) as exc:
                sym = futs[fut]
                print(f"  [{label}] WARN {sym}: {type(exc).__name__}: {exc}", flush=True)
            if i % 20 == 0 or i == len(items):
                print(f"  [{label}] progress {i}/{len(items)} (ok={ok})", flush=True)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def fetch_oanda_1m_repo(
    sess: requests.Session,
    symbol_tag: str,
    repo_id: str,
    *,
    start_year: int = 2020,
    workers: int = 8,
) -> pd.DataFrame:
    """Stream 1-minute monthly Parquets from a verified `bunqi/OANDA_*` HF repository."""
    tree_url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main/1"
    r = http_get_with_ssl_retry(sess, tree_url, timeout=25)
    if r.status_code != 200:
        return pd.DataFrame()
    files = [
        x["path"]
        for x in r.json()
        if x.get("type") == "file" and str(x.get("path", "")).endswith(".parquet")
    ]
    selected: list[str] = []
    for p in sorted(files):
        # e.g. 1/OANDA_HK33HKD_Hong-Kong-33_1_2025-01-01_to_2025-01-31.parquet
        parts = Path(p).stem.split("_")
        yr = None
        for tok in parts:
            if len(tok) == 10 and tok[4] == "-" and tok[:4].isdigit():
                yr = int(tok[:4])
                break
        if yr is not None and yr >= start_year:
            selected.append(p)
    if not selected:
        return pd.DataFrame()

    def _one(fpath: str) -> pd.DataFrame:
        u = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{fpath}"
        rr = http_get_with_ssl_retry(sess, u, timeout=35)
        if rr.status_code != 200:
            return pd.DataFrame()
        df = pq.read_table(io.BytesIO(rr.content)).to_pandas()
        if df.empty or "time" not in df.columns:
            return pd.DataFrame()
        dt = pd.to_datetime(df["time"], unit="s", utc=True, errors="coerce").dt.tz_localize(None)
        df = df[dt.notna()].copy()
        df["timestamp"] = dt.loc[df.index]
        df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
        df["symbol"] = symbol_tag
        for c in ("open", "high", "low", "close"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
        df["volume"] = pd.to_numeric(df.get("volume", 0.0), errors="coerce").fillna(0.0).astype("float64")
        df["amount"] = df["close"].astype("float64") * df["volume"]
        return df[["symbol", "date", "timestamp", "open", "high", "low", "close", "volume", "amount"]]

    merged = parallel_fetch(selected, _one, workers=workers, label=f"OANDA:{symbol_tag}")
    if merged.empty:
        return merged
    return (
        merged.drop_duplicates(["symbol", "timestamp"], keep="last")
        .sort_values(["symbol", "timestamp"])
        .reset_index(drop=True)
    )


def fetch_binance_vision_1m(
    sess: requests.Session,
    symbol: str,
    *,
    start_ym: str = "2020-01",
    end_ym: str | None = None,
    include_current_month_daily: bool = True,
    workers: int = 8,
) -> pd.DataFrame:
    """Download public 1m spot kline ZIPs from `https://data.binance.vision` (zero key!)."""
    now_utc = datetime.now(UTC)
    if end_ym is None:
        prev_month = (now_utc.replace(day=1) - timedelta(days=1))
        end_ym = prev_month.strftime("%Y-%m")
    months = iter_months(start_ym, end_ym)
    urls = [
        f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/1m/{symbol}-1m-{ym}.zip"
        for ym in months
    ]
    if include_current_month_daily:
        cur = now_utc.replace(day=1)
        while cur.date() < now_utc.date():
            dstr = cur.strftime("%Y-%m-%d")
            urls.append(
                f"https://data.binance.vision/data/spot/daily/klines/{symbol}/1m/{symbol}-1m-{dstr}.zip"
            )
            cur += timedelta(days=1)

    def _one_zip(u: str) -> pd.DataFrame:
        r = http_get_with_ssl_retry(sess, u, timeout=30)
        if r.status_code != 200:
            return pd.DataFrame()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_names:
                return pd.DataFrame()
            with zf.open(csv_names[0]) as fh:
                df = pd.read_csv(
                    fh,
                    header=None,
                    usecols=[0, 1, 2, 3, 4, 5, 7],
                    names=["open_time", "open", "high", "low", "close", "volume", "amount"],
                )
        if df.empty:
            return pd.DataFrame()
        # Binance switched open_time from milliseconds (13 digits) to microseconds (16 digits) in 2025
        t_raw = pd.to_numeric(df["open_time"], errors="coerce")
        valid_t = t_raw.notna()
        df = df.loc[valid_t].copy()
        t_raw = t_raw.loc[valid_t]
        t_ms = pd.Series(np.where(t_raw > 1e14, t_raw / 1000.0, t_raw), index=df.index)
        ts = pd.to_datetime(t_ms, unit="ms", utc=True, errors="coerce").dt.tz_localize(None)
        df = df.loc[ts.notna()].copy()
        df["timestamp"] = ts.loc[df.index]
        df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
        df["symbol"] = symbol
        for c in ("open", "high", "low", "close"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
        for c in ("volume", "amount"):
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype("float64")
        return df[["symbol", "date", "timestamp", "open", "high", "low", "close", "volume", "amount"]]

    merged = parallel_fetch(urls, _one_zip, workers=workers, label=f"Binance:{symbol}")
    if merged.empty:
        return merged
    return (
        merged.drop_duplicates(["symbol", "timestamp"], keep="last")
        .sort_values(["symbol", "timestamp"])
        .reset_index(drop=True)
    )


def fetch_sina_cn_minute(
    sess: requests.Session,
    symbol: str,
    *,
    scale: int = 5,
    datalen: int = 5001,
) -> pd.DataFrame:
    """Fetch free A-share 5m/15m/30m/60m bars from Sina Finance (5m ~5mo, 15m ~15mo)."""
    url = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
    r = http_get_with_ssl_retry(
        sess, url, params={"symbol": symbol, "scale": scale, "ma": "no", "datalen": datalen}, timeout=20
    )
    if r.status_code != 200 or not r.text.strip().startswith("["):
        return pd.DataFrame()
    arr = r.json()
    if not arr:
        return pd.DataFrame()
    df = pd.DataFrame(arr)
    df["symbol"] = symbol.lower()
    df["timestamp"] = pd.to_datetime(df["day"], errors="coerce")
    df = df[df["timestamp"].notna()].copy()
    df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).astype("float64")
    df["amount"] = df["close"].astype("float64") * df["volume"]
    return (
        df[["symbol", "date", "timestamp", "open", "high", "low", "close", "volume", "amount"]]
        .drop_duplicates(["symbol", "timestamp"], keep="last")
        .sort_values(["symbol", "timestamp"])
        .reset_index(drop=True)
    )


# =============================================================================
# 5. MARKET PIPELINES (HK, US, MACRO, CN_TAIL)
# =============================================================================


def ingest_hk_lake(
    out_root: Path,
    sess: requests.Session,
    *,
    workers: int = 8,
    oanda_start_year: int = 2020,
    include_xiangjinyu: bool = False,
    smoke_test: bool = False,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Ingest full Hong Kong minute (1m/5m/15m/1h) & multi-decade daily lake."""
    hk_dir = out_root / "hk"
    hk_dir.mkdir(parents=True, exist_ok=True)
    hsi_syms = fetch_troveledger_symbol_list(sess, "HSI.txt")
    full_hk_universe = sorted(set(HK_LIQUID_124) | set(HK_EXEMPT_ETFS) | set(hsi_syms))
    if smoke_test:
        hsi_syms = ["0700.HK", "9988.HK", "0005.HK", "3690.HK", "1211.HK"]
        full_hk_universe = sorted(set(hsi_syms) | {"2800.HK", "2840.HK", "7500.HK", "3033.HK"})

    print(
        f"\n=== [HK LAKE] Universe={len(full_hk_universe)} tickers "
        f"(TroveLedger HSI={len(hsi_syms)}, exempt ETFs={len(HK_EXEMPT_ETFS)}) ===",
        flush=True,
    )
    if dry_run:
        return {
            "market": "hk",
            "dry_run": True,
            "universe_count": len(full_hk_universe),
            "troveledger_hsi_count": len(hsi_syms),
            "target_dir": str(hk_dir),
        }

    manifest: dict[str, Any] = {
        "market": "hk",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "universe_count": len(full_hk_universe),
        "artifacts": {},
    }
    hk_sessions = [(570, 720), (780, 960)]  # 09:30-12:00, 13:00-16:00 HKT

    # 1. TroveLedger 1m (2025-11..present) across HSI components
    p_1m_tl = hk_dir / "hk_1m_troveledger.parquet"
    df_1m_tl = pd.DataFrame()
    if p_1m_tl.is_file() and not force:
        print(f"  [SKIP] {p_1m_tl.name} exists", flush=True)
        df_1m_tl = pd.read_parquet(p_1m_tl)
        manifest["artifacts"]["hk_1m_troveledger"] = {"status": "CACHED", "rows": len(df_1m_tl)}
    else:
        df_1m_tl = parallel_fetch(
            hsi_syms,
            lambda s: fetch_troveledger_one(sess, s, "minutes", "Asia/Hong_Kong", hk_sessions),
            workers=workers,
            label="HK-TroveLedger-1m",
        )
        if not df_1m_tl.empty:
            manifest["artifacts"]["hk_1m_troveledger"] = write_zstd_parquet(df_1m_tl, p_1m_tl)

    # 2. Yahoo v8 5m (60d), 15m (60d), 1h (2y), 1d (max 20y+) across FULL HK133 universe
    yahoo_specs = [
        ("hk_5m_yahoo_60d", "5m", "60d"),
        ("hk_15m_yahoo_60d", "15m", "60d"),
        ("hk_1h_yahoo_2y", "60m", "2y"),
        ("hk_1d_yahoo_multidecade", "1d", "max"),
    ]
    df_5m_y = pd.DataFrame()
    for name, iv, rng in yahoo_specs:
        out_p = hk_dir / f"{name}.parquet"
        if out_p.is_file() and not force:
            print(f"  [SKIP] {out_p.name} exists", flush=True)
            if name == "hk_5m_yahoo_60d":
                df_5m_y = pd.read_parquet(out_p)
            manifest["artifacts"][name] = {"status": "CACHED"}
            continue
        df_y = parallel_fetch(
            full_hk_universe,
            lambda s, _iv=iv, _rng=rng: fetch_yahoo_v8_one(
                sess, s, interval=_iv, range_str=_rng, tz_name="Asia/Hong_Kong", session_windows=hk_sessions
            ),
            workers=min(4, workers),
            label=f"HK-Yahoo-{iv}",
        )
        if not df_y.empty:
            manifest["artifacts"][name] = write_zstd_parquet(df_y, out_p)
            if name == "hk_5m_yahoo_60d":
                df_5m_y = df_y

    # 3. TroveLedger 1h (2023-11..present) stitched with Yahoo 1h -> 3+ years 1h!
    p_1h_tl = hk_dir / "hk_1h_troveledger_3y.parquet"
    if not p_1h_tl.is_file() or force:
        df_1h_tl = parallel_fetch(
            hsi_syms,
            lambda s: fetch_troveledger_one(sess, s, "hours", "Asia/Hong_Kong", hk_sessions),
            workers=workers,
            label="HK-TroveLedger-1h",
        )
        if not df_1h_tl.empty:
            manifest["artifacts"]["hk_1h_troveledger_3y"] = write_zstd_parquet(df_1h_tl, p_1h_tl)

    # 4. OANDA Hang Seng Index (HK33HKD) 1m macro index (multi-decade!)
    p_hk33 = hk_dir / "hk_oanda_hk33_1m.parquet"
    if not p_hk33.is_file() or force:
        yr_start = 2026 if smoke_test else oanda_start_year
        df_hk33 = fetch_oanda_1m_repo(
            sess, "HK33HKD", OANDA_REPOS_DEFAULT["HK33HKD"], start_year=yr_start, workers=workers
        )
        if not df_hk33.empty:
            manifest["artifacts"]["hk_oanda_hk33_1m"] = write_zstd_parquet(df_hk33, p_hk33)

    # 5. Compute unified HF24 daily microstructure factors + 15m sequence bars!
    hf_parts: list[pd.DataFrame] = []
    seq_parts: list[pd.DataFrame] = []
    if not df_1m_tl.empty:
        hf_1m = compute_hf24_daily_factors(df_1m_tl, market="hk")
        hf_1m["source_granularity"] = "1m_troveledger"
        hf_parts.append(hf_1m)
        seq_parts.append(resample_to_15m_seq(df_1m_tl))
    if not df_5m_y.empty:
        hf_5m = compute_hf24_daily_factors(df_5m_y, market="hk")
        hf_5m["source_granularity"] = "5m_yahoo"
        hf_parts.append(hf_5m)
        seq_parts.append(resample_to_15m_seq(df_5m_y))

    if hf_parts:
        # Prefer 1m_troveledger when both exist for same (date, symbol)
        hf_all = (
            pd.concat(hf_parts, ignore_index=True)
            .sort_values(["date", "symbol", "source_granularity"])
            .drop_duplicates(["date", "symbol"], keep="first")
            .reset_index(drop=True)
        )
        manifest["artifacts"]["hk_hf24_daily_factors"] = write_zstd_parquet(
            hf_all, hk_dir / "hk_hf24_daily_factors.parquet"
        )
    if seq_parts:
        seq_all = (
            pd.concat(seq_parts, ignore_index=True)
            .drop_duplicates(["symbol", "timestamp"], keep="first")
            .sort_values(["date", "symbol", "timestamp"])
            .reset_index(drop=True)
        )
        manifest["artifacts"]["hk_15m_intraday_seq"] = write_zstd_parquet(
            seq_all, hk_dir / "hk_15m_intraday_seq.parquet"
        )

    # 6. Optional full-market ~1,800 HKEX daily from XiangJinYu/quant-h-share-prices
    if include_xiangjinyu and not smoke_test:
        print("  [HK] Optional XiangJinYu/quant-h-share-prices sync requested (256 buckets)...", flush=True)
        p_xj = hk_dir / "hk_xiangjinyu_all_1d_2015_2026.parquet"
        if not p_xj.is_file() or force:
            top = http_get_with_ssl_retry(
                sess, f"https://huggingface.co/api/datasets/{XIANGJINYU_HK_REPO}/tree/main", timeout=25
            ).json()
            dirs = [x["path"] for x in top if x.get("type") == "directory"]
            file_paths: list[str] = []
            for d in dirs:
                ch = http_get_with_ssl_retry(
                    sess, f"https://huggingface.co/api/datasets/{XIANGJINYU_HK_REPO}/tree/main/{d}", timeout=20
                ).json()
                file_paths.extend([c["path"] for c in ch if str(c.get("path", "")).endswith(".parquet")])

            def _one_xj(fp: str) -> pd.DataFrame:
                rr = http_get_with_ssl_retry(
                    sess, f"https://huggingface.co/datasets/{XIANGJINYU_HK_REPO}/resolve/main/{fp}", timeout=25
                )
                if rr.status_code != 200:
                    return pd.DataFrame()
                df = pq.read_table(io.BytesIO(rr.content)).to_pandas()
                if df.empty:
                    return pd.DataFrame()
                df = df.reset_index()
                df.columns = [str(c).lower() for c in df.columns]
                dcol = next((c for c in df.columns if "date" in c or "index" in c), df.columns[0])
                df["date"] = pd.to_datetime(df[dcol], errors="coerce").dt.strftime("%Y-%m-%d")
                df["symbol"] = Path(fp).stem
                for c in ("open", "high", "low", "close"):
                    df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
                df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).astype("float64")
                return df.dropna(subset=["date", "close"])[["symbol", "date", "open", "high", "low", "close", "volume"]]

            xj_df = parallel_fetch(file_paths, _one_xj, workers=workers, label="HK-XiangJinYu-1d")
            if not xj_df.empty:
                manifest["artifacts"]["hk_xiangjinyu_all_1d"] = write_zstd_parquet(xj_df, p_xj)

    (hk_dir / "manifest_hk.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def load_us_survivorship_free_universe(
    us_dir: Path, sess: requests.Session
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Download fja05680/sp500 historical S&P 500 constituents (1996..2026) + current S&P 500."""
    meta: dict[str, Any] = {}
    all_hist_tickers: set[str] = set(US_CORE_107) | set(US_NDX_EXTRA)
    current_spx: set[str] = set()

    for fname, url in [
        ("constituents_sp500_historical.csv", SP500_HIST_URL),
        ("constituents_sp500_ticker_intervals.csv", SP500_INTERVALS_URL),
        ("constituents_sp500_current.csv", SP500_CURRENT_URL),
    ]:
        dst = us_dir / fname
        r = http_get_with_ssl_retry(sess, url, timeout=25)
        if r.status_code == 200:
            dst.write_text(r.text, encoding="utf-8")
            meta[fname] = {"rows": len(r.text.splitlines()) - 1, "path": str(dst)}
            if fname == "constituents_sp500_current.csv":
                cdf = pd.read_csv(io.StringIO(r.text))
                current_spx.update(cdf["Symbol"].astype(str).str.strip().str.upper().tolist())
            elif fname == "constituents_sp500_historical.csv":
                hdf = pd.read_csv(io.StringIO(r.text))
                for tstr in hdf["tickers"].dropna().astype(str):
                    all_hist_tickers.update(x.strip().upper() for x in tstr.split(",") if x.strip())

    # Current ~550 liquid universe (S&P 500 + QTrade US107 + NDX extras)
    active_550 = sorted(current_spx | set(US_CORE_107) | set(US_NDX_EXTRA))
    # Full survivorship-free historical universe (for mito0o852/OHLCV-1m multi-decade stream!)
    hist_all = sorted(all_hist_tickers | current_spx)
    meta["active_universe_count"] = len(active_550)
    meta["survivorship_free_historical_count"] = len(hist_all)
    return active_550, hist_all, meta


def ingest_us_lake(
    out_root: Path,
    sess: requests.Session,
    *,
    us_mode: str = "live_tail",
    start_ym: str = "2015-01",
    end_ym: str = "2026-03",
    max_tickers: int = 0,
    save_raw_1m_monthly: bool = False,
    workers: int = 8,
    smoke_test: bool = False,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Ingest US S&P 500 + NDX 100 1m/5m/1h/1d lake + survivorship-free constituents.

    Modes:
      - `live_tail`: downloads survivorship-free S&P 500 history (`1996..2026-12`),
        TroveLedger 1m (`2025-05..present`, closing `2026-04..present` gap!), and
        Yahoo v8 5m/15m/1h/1d-max -> computes HF24 + 15m_seq. Fast on Mac or Colab!
      - `full`: everything in `live_tail` PLUS streams `mito0o852/OHLCV-1m`
        monthly 1m Parquets (`start_ym..end_ym`, up to `1992-01..2026-03`) filtered
        to ALL historical + current S&P500/NDX100 tickers with PyArrow predicate
        pushdown and immediate temp cleanup -> computes multi-decade HF24 + 15m_seq!
    """
    us_dir = out_root / "us"
    us_dir.mkdir(parents=True, exist_ok=True)
    active_550, hist_all, const_meta = load_us_survivorship_free_universe(us_dir, sess)
    tl_spx = fetch_troveledger_symbol_list(sess, "SPX.txt")

    if smoke_test:
        tl_targets = ["AAPL", "NVDA", "MSFT", "AMZN", "META"]
        yahoo_targets = ["AAPL", "NVDA", "MSFT", "SPY", "QQQ", "GLD", "TLT"]
    else:
        if us_mode == "live_tail" and max_tickers > 0:
            # Prioritize QTrade US107 overlap first, then top S&P 500 by market cap
            core_set = set(US_CORE_107)
            prioritized = [s for s in tl_spx if s in core_set] + [s for s in tl_spx if s not in core_set]
            tl_targets = prioritized[:max_tickers]
            yahoo_targets = list(US_CORE_107)
        elif max_tickers > 0:
            tl_targets = tl_spx[:max_tickers]
            yahoo_targets = active_550[:max_tickers]
        else:
            tl_targets = tl_spx
            yahoo_targets = active_550

    print(
        f"\n=== [US LAKE] mode={us_mode} | active={len(active_550)} | "
        f"survivorship_free_hist={len(hist_all)} | TroveLedger_SPX_targets={len(tl_targets)} | "
        f"Yahoo_targets={len(yahoo_targets)} ===",
        flush=True,
    )
    if dry_run:
        return {
            "market": "us",
            "dry_run": True,
            "us_mode": us_mode,
            "constituents": const_meta,
            "mito_months": len(iter_months(start_ym, end_ym)) if us_mode == "full" else 0,
            "troveledger_targets": len(tl_targets),
            "yahoo_targets": len(yahoo_targets),
            "target_dir": str(us_dir),
        }

    manifest: dict[str, Any] = {
        "market": "us",
        "us_mode": us_mode,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "constituents": const_meta,
        "artifacts": {},
    }
    us_sessions = [(570, 959)]  # 09:30-15:59 America/New_York

    # 1. TroveLedger SPX 1m (2025-05..present — zero-key fill of 2026-04..2026-12!)
    p_tl_1m = us_dir / "us_1m_troveledger_2025_2026.parquet"
    df_tl_1m = pd.DataFrame()
    if p_tl_1m.is_file() and not force:
        print(f"  [SKIP] {p_tl_1m.name} exists", flush=True)
        df_tl_1m = pd.read_parquet(p_tl_1m)
        manifest["artifacts"]["us_1m_troveledger"] = {"status": "CACHED", "rows": len(df_tl_1m)}
    else:
        df_tl_1m = parallel_fetch(
            tl_targets,
            lambda s: fetch_troveledger_one(sess, s, "minutes", "America/New_York", us_sessions),
            workers=workers,
            label="US-TroveLedger-1m",
        )
        if not df_tl_1m.empty:
            manifest["artifacts"]["us_1m_troveledger"] = write_zstd_parquet(df_tl_1m, p_tl_1m)

    # 2. Yahoo v8 5m (60d) & 1d (max 35y) for US universe (covers ETFs/ADRs not in SPX!)
    df_us_5m = pd.DataFrame()
    for name, iv, rng in [
        ("us_5m_yahoo_60d", "5m", "60d"),
        ("us_1d_yahoo_multidecade", "1d", "max"),
    ]:
        out_p = us_dir / f"{name}.parquet"
        if out_p.is_file() and not force:
            print(f"  [SKIP] {out_p.name} exists", flush=True)
            if name == "us_5m_yahoo_60d":
                df_us_5m = pd.read_parquet(out_p)
            manifest["artifacts"][name] = {"status": "CACHED"}
            continue
        df_y = parallel_fetch(
            yahoo_targets,
            lambda s, _iv=iv, _rng=rng: fetch_yahoo_v8_one(
                sess, s, interval=_iv, range_str=_rng, tz_name="America/New_York", session_windows=us_sessions
            ),
            workers=min(4, workers),
            label=f"US-Yahoo-{iv}",
        )
        if not df_y.empty:
            manifest["artifacts"][name] = write_zstd_parquet(df_y, out_p)
            if name == "us_5m_yahoo_60d":
                df_us_5m = df_y

    # 3. Compute HF24 + 15m_seq from TroveLedger 1m + Yahoo 5m tail
    hf_parts: list[pd.DataFrame] = []
    seq_parts: list[pd.DataFrame] = []
    if not df_tl_1m.empty:
        hf_tl = compute_hf24_daily_factors(df_tl_1m, market="us")
        hf_tl["source_granularity"] = "1m_troveledger"
        hf_parts.append(hf_tl)
        seq_parts.append(resample_to_15m_seq(df_tl_1m))
    if not df_us_5m.empty:
        hf_y5 = compute_hf24_daily_factors(df_us_5m, market="us")
        hf_y5["source_granularity"] = "5m_yahoo"
        hf_parts.append(hf_y5)
        seq_parts.append(resample_to_15m_seq(df_us_5m))

    if hf_parts:
        hf_tail = (
            pd.concat(hf_parts, ignore_index=True)
            .sort_values(["date", "symbol", "source_granularity"])
            .drop_duplicates(["date", "symbol"], keep="first")
            .reset_index(drop=True)
        )
        manifest["artifacts"]["us_hf24_daily_factors_tail"] = write_zstd_parquet(
            hf_tail, us_dir / "us_hf24_daily_factors_2025_2026.parquet"
        )
    if seq_parts:
        seq_tail = (
            pd.concat(seq_parts, ignore_index=True)
            .drop_duplicates(["symbol", "timestamp"], keep="first")
            .sort_values(["date", "symbol", "timestamp"])
            .reset_index(drop=True)
        )
        manifest["artifacts"]["us_15m_intraday_seq_tail"] = write_zstd_parquet(
            seq_tail, us_dir / "us_15m_intraday_seq_2025_2026.parquet"
        )

    # 4. Full multi-decade mito0o852/OHLCV-1m streaming (Colab gigabit mode or explicit --us-mode full)
    if us_mode == "full":
        months = [end_ym] if smoke_test else iter_months(start_ym, end_ym)
        hf_monthly_dir = us_dir / "mito_hf24_monthly"
        seq_monthly_dir = us_dir / "mito_15m_monthly"
        raw_monthly_dir = us_dir / "mito_1m_monthly"
        tmp_dir = us_dir / "_tmp_mito"
        hf_monthly_dir.mkdir(parents=True, exist_ok=True)
        seq_monthly_dir.mkdir(parents=True, exist_ok=True)
        if save_raw_1m_monthly:
            raw_monthly_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        allowed_list = sorted(set(hist_all))
        allowed_set = set(allowed_list)
        mito_receipt: dict[str, Any] = {}
        ny_tz = ZoneInfo("America/New_York")

        for ym in months:
            p_hf = hf_monthly_dir / f"us_hf24_{ym}.parquet"
            p_seq = seq_monthly_dir / f"us_15m_{ym}.parquet"
            if p_hf.is_file() and p_seq.is_file() and not force:
                mito_receipt[ym] = {"status": "SKIPPED_CACHED"}
                continue

            url = f"https://huggingface.co/datasets/{MITO_1M_REPO}/resolve/main/data/ohlcv_{ym}.parquet"
            raw_p = tmp_dir / f"ohlcv_{ym}.parquet"
            try:
                with http_get_with_ssl_retry(sess, url, timeout=180, stream=True) as resp:
                    if resp.status_code == 404:
                        mito_receipt[ym] = {"status": "NOT_FOUND"}
                        continue
                    resp.raise_for_status()
                    with raw_p.open("wb") as fh:
                        for chunk in resp.iter_content(chunk_size=2 * 1024 * 1024):
                            if chunk:
                                fh.write(chunk)

                # PyArrow predicate pushdown keeps RAM tiny even on 440MB monthly files
                tbl = pq.read_table(raw_p, filters=[("ticker", "in", allowed_list)])
                rdf = tbl.to_pandas()
                if rdf.empty:
                    mito_receipt[ym] = {"status": "EMPTY_AFTER_FILTER"}
                    continue

                rdf = rdf.rename(columns={"ticker": "symbol"})
                rdf["symbol"] = rdf["symbol"].astype(str).str.strip().str.upper()
                rdf = rdf[rdf["symbol"].isin(allowed_set)].copy()
                dt_ny = pd.to_datetime(rdf["timestamp"], utc=True, errors="coerce").dt.tz_convert(ny_tz)
                rdf = rdf[dt_ny.notna()].copy()
                dt_loc = dt_ny.loc[rdf.index].dt.tz_localize(None)
                mod = dt_loc.dt.hour * 60 + dt_loc.dt.minute
                in_reg = (mod >= 570) & (mod <= 959)
                rdf = rdf.loc[in_reg].copy()
                rdf["timestamp"] = dt_loc.loc[rdf.index]
                rdf["date"] = rdf["timestamp"].dt.strftime("%Y-%m-%d")

                for c in ("open", "high", "low", "close"):
                    rdf[c] = pd.to_numeric(rdf[c], errors="coerce").astype("float32")
                rdf["volume"] = pd.to_numeric(rdf["volume"], errors="coerce").fillna(0.0).astype("float64")
                valid = (
                    (rdf["open"] > 0)
                    & (rdf["high"] > 0)
                    & (rdf["low"] > 0)
                    & (rdf["close"] > 0)
                    & (rdf["high"] >= rdf["low"])
                    & (rdf["volume"] >= 0)
                )
                rdf = rdf.loc[valid].copy()
                rdf["amount"] = ((rdf["high"] + rdf["low"] + rdf["close"]) / 3.0).astype("float64") * rdf["volume"]
                rdf = rdf[["symbol", "date", "timestamp", "open", "high", "low", "close", "volume", "amount"]]

                if rdf.empty:
                    mito_receipt[ym] = {"status": "EMPTY_AFTER_CLEAN"}
                    continue

                hf_m = compute_hf24_daily_factors(rdf, market="us")
                hf_m["source_granularity"] = "1m_mito0o852"
                seq_m = resample_to_15m_seq(rdf)
                rec_hf = write_zstd_parquet(hf_m, p_hf)
                rec_seq = write_zstd_parquet(seq_m, p_seq)
                if save_raw_1m_monthly:
                    write_zstd_parquet(rdf, raw_monthly_dir / f"us_1m_{ym}.parquet")
                mito_receipt[ym] = {
                    "status": "CLEANED",
                    "bars_1m": len(rdf),
                    "daily_hf24_rows": rec_hf["rows"],
                    "seq_15m_rows": rec_seq["rows"],
                    "unique_symbols": rec_hf.get("unique_symbols", 0),
                }
                print(
                    f"  [US-mito {ym}] {len(rdf):,} 1m bars -> {rec_hf['rows']:,} HF24 rows "
                    f"({rec_hf.get('unique_symbols', 0)} tickers)",
                    flush=True,
                )
            finally:
                if raw_p.is_file():
                    raw_p.unlink()

        manifest["artifacts"]["mito_1m_monthly_stream"] = mito_receipt

    (us_dir / "manifest_us.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def build_overnight_leadlag_table(
    binance_frames: list[pd.DataFrame],
    oanda_frames: list[pd.DataFrame],
) -> pd.DataFrame:
    """Synthesize daily UTC session-split returns (Asia/EU/US/Late) for cross-market lead-lag."""
    all_frames = [f for f in [*binance_frames, *oanda_frames] if f is not None and not f.empty]
    if not all_frames:
        return pd.DataFrame()
    df = pd.concat(all_frames, ignore_index=True)
    ts = pd.to_datetime(df["timestamp"])
    hr = ts.dt.hour
    # 4 global trading sessions in UTC:
    # Asia: 00:00..07:59 UTC (08:00..15:59 HKT/CST — covers CN & HK cash sessions!)
    # Europe: 08:00..13:29 UTC
    # US: 13:30..19:59 UTC (09:30..15:59 ET)
    # Late/After-hours: 20:00..23:59 UTC
    df["session"] = np.select(
        [hr < 8, (hr >= 8) & (hr < 14), (hr >= 14) & (hr < 20)],
        ["asia", "europe", "us"],
        default="late",
    )
    df = df.sort_values(["symbol", "timestamp"])
    grp = df.groupby(["date", "symbol", "session"], as_index=False).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        bars=("close", "count"),
    )
    grp["session_ret"] = (grp["close"] / grp["open"].replace(0.0, np.nan) - 1.0).astype("float32")
    grp["session_range"] = ((grp["high"] - grp["low"]) / grp["open"].replace(0.0, np.nan)).astype("float32")
    piv_ret = grp.pivot(index=["date", "symbol"], columns="session", values="session_ret")
    piv_ret.columns = [f"ret_{c}" for c in piv_ret.columns]
    piv_rng = grp.pivot(index=["date", "symbol"], columns="session", values="session_range")
    piv_rng.columns = [f"range_{c}" for c in piv_rng.columns]
    out = pd.concat([piv_ret, piv_rng], axis=1).reset_index()
    return out.sort_values(["date", "symbol"]).reset_index(drop=True)


def ingest_macro_lake(
    out_root: Path,
    sess: requests.Session,
    *,
    macro_start_ym: str = "2020-01",
    oanda_start_year: int = 2020,
    workers: int = 8,
    smoke_test: bool = False,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Ingest 24/7 global macro 1m (Binance Vision + OANDA) & Yahoo Macro ETFs."""
    macro_dir = out_root / "macro"
    macro_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        return {
            "market": "macro",
            "dry_run": True,
            "binance_symbols": list(BINANCE_VISION_SYMBOLS),
            "oanda_symbols": list(OANDA_REPOS_DEFAULT.keys()),
            "yahoo_macro_etfs": list(MACRO_YAHOO_TICKERS),
            "target_dir": str(macro_dir),
        }

    manifest: dict[str, Any] = {
        "market": "macro",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "artifacts": {},
    }

    # 1. Binance Vision 1m (BTCUSDT, ETHUSDT, PAXGUSDT)
    b_syms = ["BTCUSDT", "PAXGUSDT"] if smoke_test else list(BINANCE_VISION_SYMBOLS)
    b_start = "2026-11" if smoke_test else macro_start_ym
    b_frames: list[pd.DataFrame] = []
    for sym in b_syms:
        # PAXGUSDT launched 2020-08 on Binance
        eff_start = max(b_start, "2020-08") if sym == "PAXGUSDT" else b_start
        p_b = macro_dir / f"binance_{sym.lower()}_1m.parquet"
        if p_b.is_file() and not force:
            df_b = pd.read_parquet(p_b)
            manifest["artifacts"][p_b.stem] = {"status": "CACHED", "rows": len(df_b)}
        else:
            df_b = fetch_binance_vision_1m(sess, sym, start_ym=eff_start, workers=workers)
            if not df_b.empty:
                manifest["artifacts"][p_b.stem] = write_zstd_parquet(df_b, p_b)
        if not df_b.empty:
            b_frames.append(df_b)

    # 2. OANDA multi-decade 1m indices & FX (XAUUSD, SPX500, NAS100, HK33, CN50, USDCNH, USDHKD, USDJPY, USB10Y)
    oanda_keys = ["XAUUSD", "SPX500USD", "NAS100USD", "HK33HKD"] if smoke_test else list(OANDA_REPOS_DEFAULT.keys())
    o_yr = 2026 if smoke_test else oanda_start_year
    o_frames: list[pd.DataFrame] = []
    for key in oanda_keys:
        repo = OANDA_REPOS_DEFAULT[key]
        p_o = macro_dir / f"oanda_{key.lower()}_1m.parquet"
        if p_o.is_file() and not force:
            df_o = pd.read_parquet(p_o)
            manifest["artifacts"][p_o.stem] = {"status": "CACHED", "rows": len(df_o)}
        else:
            df_o = fetch_oanda_1m_repo(sess, key, repo, start_year=o_yr, workers=workers)
            if not df_o.empty:
                manifest["artifacts"][p_o.stem] = write_zstd_parquet(df_o, p_o)
        if not df_o.empty:
            o_frames.append(df_o)

    # 3. Yahoo Macro ETFs & Indices (5m 60d + 1d max)
    y_macro = ["SPY", "QQQ", "GLD", "TLT", "^VIX", "FXI"] if smoke_test else list(MACRO_YAHOO_TICKERS)
    for name, iv, rng in [
        ("yahoo_macro_etfs_5m_60d", "5m", "60d"),
        ("yahoo_macro_etfs_1h_2y", "60m", "2y"),
        ("yahoo_macro_etfs_1d_max", "1d", "max"),
    ]:
        p_ym = macro_dir / f"{name}.parquet"
        if p_ym.is_file() and not force:
            manifest["artifacts"][name] = {"status": "CACHED"}
            continue
        df_ym = parallel_fetch(
            y_macro,
            lambda s, _iv=iv, _rng=rng: fetch_yahoo_v8_one(
                sess, s, interval=_iv, range_str=_rng, tz_name="America/New_York"
            ),
            workers=min(4, workers),
            label=f"Macro-Yahoo-{iv}",
        )
        if not df_ym.empty:
            manifest["artifacts"][name] = write_zstd_parquet(df_ym, p_ym)

    # 4. Cross-market overnight/intraday session lead-lag table
    leadlag = build_overnight_leadlag_table(b_frames, o_frames)
    if not leadlag.empty:
        manifest["artifacts"]["cross_market_overnight_leadlag"] = write_zstd_parquet(
            leadlag, macro_dir / "cross_market_overnight_leadlag.parquet"
        )

    (macro_dir / "manifest_macro.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def ingest_cn_tail_supplement(
    out_root: Path,
    sess: requests.Session,
    *,
    workers: int = 4,
    smoke_test: bool = False,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Lightweight 2026-04..present A-share tail supplement (user already has 2010..2026-04 Baidu 1m!).

    Pulls:
      1. `neigezhu/china-etf-1min-ohlcv` (7 flagship SH/SZ ETFs `2015..2026-08`, 51 MB total).
      2. Sina Finance CN 5m (`2026-07..present`) & 15m (`2025-09..present`) live tail for
         core CN ETFs + bellwether A-shares.
    """
    cn_dir = out_root / "cn_tail"
    cn_dir.mkdir(parents=True, exist_ok=True)
    sina_syms = (
        ["sh600519", "sz000001", "sh510300", "sh518880"]
        if smoke_test
        else [
            "sh510300", "sh510500", "sh510050", "sz159915", "sh588000", "sh518880",
            "sh511010", "sh511260", "sh513100", "sh513050", "sh512880", "sh512480",
            "sh600519", "sz000001", "sz300750", "sh601318", "sh600036", "sz002594",
        ]
    )
    if dry_run:
        return {
            "market": "cn_tail",
            "dry_run": True,
            "sina_symbols": sina_syms,
            "neigezhu_etf_repo": NEIGEZHU_CN_ETF_REPO,
            "target_dir": str(cn_dir),
        }

    manifest: dict[str, Any] = {
        "market": "cn_tail",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "artifacts": {},
    }

    # 1. Sina 5m & 15m live tail (bridges 2026-04..2026-12!)
    for scale in (5, 15):
        out_p = cn_dir / f"cn_sina_{scale}m_tail.parquet"
        if out_p.is_file() and not force:
            manifest["artifacts"][out_p.stem] = {"status": "CACHED"}
            continue
        df_s = parallel_fetch(
            sina_syms,
            lambda s, _sc=scale: fetch_sina_cn_minute(sess, s, scale=_sc, datalen=5001),
            workers=workers,
            label=f"CN-Sina-{scale}m",
        )
        if not df_s.empty:
            manifest["artifacts"][out_p.stem] = write_zstd_parquet(df_s, out_p)
            if scale == 5:
                hf_cn = compute_hf24_daily_factors(df_s, market="cn")
                manifest["artifacts"]["cn_sina_5m_hf24"] = write_zstd_parquet(
                    hf_cn, cn_dir / "cn_sina_5m_hf24.parquet"
                )

    # 2. neigezhu/china-etf-1min-ohlcv (flagship SH/SZ ETFs 2015..2026-08)
    p_etf = cn_dir / "cn_etf_1m_neigezhu_2015_2026.parquet"
    if not p_etf.is_file() or force:
        etf_paths = ["data/etf_1m/SH/510300.parquet"] if smoke_test else []
        if not smoke_test:
            for ex in ("SH", "SZ"):
                r = http_get_with_ssl_retry(
                    sess,
                    f"https://huggingface.co/api/datasets/{NEIGEZHU_CN_ETF_REPO}/tree/main/data/etf_1m/{ex}",
                    timeout=20,
                )
                if r.status_code == 200:
                    etf_paths.extend(
                        [x["path"] for x in r.json() if str(x.get("path", "")).endswith(".parquet")]
                    )

        def _one_etf(fp: str) -> pd.DataFrame:
            u = f"https://huggingface.co/datasets/{NEIGEZHU_CN_ETF_REPO}/resolve/main/{fp}"
            rr = http_get_with_ssl_retry(sess, u, timeout=40)
            if rr.status_code != 200:
                return pd.DataFrame()
            df = pq.read_table(io.BytesIO(rr.content)).to_pandas()
            if df.empty:
                return pd.DataFrame()
            ex_prefix = str(df["exchange"].iloc[0]).lower()
            df["symbol"] = ex_prefix + df["symbol"].astype(str).str.zfill(6)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
            df = df.rename(columns={"turnover": "amount"})
            for c in ("open", "high", "low", "close"):
                df[c] = df[c].astype("float32")
            df["volume"] = df["volume"].astype("float64")
            df["amount"] = df["amount"].astype("float64")
            return df[["symbol", "date", "timestamp", "open", "high", "low", "close", "volume", "amount"]]

        etf_df = parallel_fetch(etf_paths, _one_etf, workers=workers, label="CN-ETF-1m")
        if not etf_df.empty:
            manifest["artifacts"]["cn_etf_1m_neigezhu"] = write_zstd_parquet(etf_df, p_etf)

    (cn_dir / "manifest_cn_tail.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


# =============================================================================
# 6. CLI ENTRYPOINT
# =============================================================================


def default_output_dir() -> Path:
    colab_drive = Path("/content/drive/MyDrive/qtrade_cloud/us_hk_minute_lake")
    if Path("/content/drive/MyDrive").exists():
        return colab_drive
    return Path.cwd() / "runtime" / "us_hk_minute_lake"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="QTrade Multi-Market Minute-Level Lake Ingestion & HF24 Factor Engine"
    )
    p.add_argument(
        "--market",
        choices=("hk", "us", "macro", "cn_tail", "all"),
        default="all",
        help="Which market lake to ingest (default: all)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=default_output_dir(),
        help="Destination directory (defaults to /content/drive/MyDrive/qtrade_cloud/us_hk_minute_lake on Colab)",
    )
    p.add_argument(
        "--us-mode",
        choices=("live_tail", "full"),
        default="live_tail",
        help="`live_tail` pulls TroveLedger 1m (2025-05..present) + Yahoo + historical S&P500; "
        "`full` also streams mito0o852/OHLCV-1m multi-decade monthly 1m Parquets (ideal on Colab).",
    )
    p.add_argument("--us-start-ym", default="2015-01", help="Start YYYY-MM for mito0o852/OHLCV-1m (min 1992-01)")
    p.add_argument("--us-end-ym", default="2026-03", help="End YYYY-MM for mito0o852/OHLCV-1m")
    p.add_argument(
        "--us-max-tickers",
        type=int,
        default=0,
        help="Optional cap on US TroveLedger/Yahoo tickers (0 = ALL 503+ S&P500/NDX100)",
    )
    p.add_argument(
        "--us-save-raw-1m",
        action="store_true",
        help="Also save filtered raw monthly 1m US Parquets in addition to HF24 & 15m_seq",
    )
    p.add_argument(
        "--hk-include-xiangjinyu",
        action="store_true",
        help="Also pull full ~1,800 HKEX stock daily panel (2015..2026-04) from XiangJinYu/quant-h-share-prices",
    )
    p.add_argument("--macro-start-ym", default="2020-01", help="Start YYYY-MM for Binance Vision 1m (min 2017-08)")
    p.add_argument("--oanda-start-year", type=int, default=2020, help="Start year for bunqi/OANDA 1m (min 2003)")
    p.add_argument("--workers", type=int, default=8, help="Concurrent HTTP download threads")
    p.add_argument("--force", action="store_true", help="Overwrite existing cached Parquet shards")
    p.add_argument("--dry-run", action="store_true", help="Verify endpoints & print execution plan without downloading")
    p.add_argument("--smoke-test", action="store_true", help="Fast end-to-end sample ingestion across selected markets")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    assert_offline_research_safety()
    args = parse_args(argv)
    t0 = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sess = build_http_session(pool_size=max(16, args.workers * 2))

    summary: dict[str, Any] = {
        "schema": "qtrade.multimarket_minute_lake_run.v1",
        "live_trading_enabled": False,
        "output_dir": str(args.output_dir),
        "market": args.market,
        "dry_run": args.dry_run,
        "smoke_test": args.smoke_test,
        "results": {},
    }

    markets = ["hk", "us", "macro", "cn_tail"] if args.market == "all" else [args.market]
    for m in markets:
        if m == "hk":
            summary["results"]["hk"] = ingest_hk_lake(
                args.output_dir,
                sess,
                workers=args.workers,
                oanda_start_year=args.oanda_start_year,
                include_xiangjinyu=args.hk_include_xiangjinyu,
                smoke_test=args.smoke_test,
                force=args.force,
                dry_run=args.dry_run,
            )
        elif m == "us":
            summary["results"]["us"] = ingest_us_lake(
                args.output_dir,
                sess,
                us_mode=args.us_mode,
                start_ym=args.us_start_ym,
                end_ym=args.us_end_ym,
                max_tickers=args.us_max_tickers,
                save_raw_1m_monthly=args.us_save_raw_1m,
                workers=args.workers,
                smoke_test=args.smoke_test,
                force=args.force,
                dry_run=args.dry_run,
            )
        elif m == "macro":
            summary["results"]["macro"] = ingest_macro_lake(
                args.output_dir,
                sess,
                macro_start_ym=args.macro_start_ym,
                oanda_start_year=args.oanda_start_year,
                workers=args.workers,
                smoke_test=args.smoke_test,
                force=args.force,
                dry_run=args.dry_run,
            )
        elif m == "cn_tail":
            summary["results"]["cn_tail"] = ingest_cn_tail_supplement(
                args.output_dir,
                sess,
                workers=min(4, args.workers),
                smoke_test=args.smoke_test,
                force=args.force,
                dry_run=args.dry_run,
            )

    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    receipt_path = args.output_dir / "ingestion_run_summary.json"
    receipt_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== INGESTION COMPLETE ({summary['elapsed_sec']}s) -> {receipt_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
