"""Unit tests for QTrade $0 GitHub Actions Cloud Checkpoint Runner."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _load_mod():
    p = Path(__file__).resolve().parents[1] / "scripts/run_github_cloud_step.py"
    spec = importlib.util.spec_from_file_location("run_github_cloud_step", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_render_live_dashboard_markdown(tmp_path: Path) -> None:
    mod = _load_mod()
    env = tmp_path / "platform/runtime/paper_live_env"
    for sub in ("us_100k", "cn_100w", "cn_5w", "hk_100w", "hk_5w"):
        (env / sub).mkdir(parents=True)

    (env / "us_100k/ledger.json").write_text(
        json.dumps(
            {
                "strategy": "US_U100_ST_Top8_3d_InstCore_HFExt3_CC82_SM20_GLD45_BullDip75_DRDB13",
                "regime": "CAUTIOUS",
                "nav_usd": 101241.57,
                "total_pnl_usd": 1241.57,
                "total_return_pct": 1.242,
                "updated_at_shanghai": "2026-12-26T05:10:00+08:00",
                "open_positions": [
                    {
                        "ticker": "GLD",
                        "side": "LONG",
                        "shares": 45,
                        "entry_px": 330.0,
                        "last_px": 335.0,
                        "unrealized_pnl_usd": 225.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (env / "cn_100w/ledger.json").write_text(
        json.dumps(
            {
                "strategy": "CN100w_Top20_8d_Drop2_A36MM_DB60bm07_EMA3_CSB50_65_Bond511090_L2P50",
                "regime": "SLOW_BLEED_DEFENSE",
                "nav_cny": 969207.24,
                "total_pnl_cny": -30792.76,
                "total_return_pct": -3.079,
                "updated_at_shanghai": "2026-12-28T09:35:00+08:00",
                "open_positions": [
                    {
                        "symbol": "sh511090",
                        "quantity": 3800,
                        "avg_cost": 124.45,
                        "last_px": 124.80,
                        "unrealized_pnl_cny": 1330.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (env / "hk_100w/ledger.json").write_text(
        json.dumps(
            {
                "strategy": "HK100w_BI50_DB30_MDD120_12_Top5_8d_Drop2_ConvSqrt_BM7552S50_Vol32_TNX5_SB10_GLD2025",
                "regime": "BEAR_DEFENSIVE",
                "nav_hkd": 1003060.51,
                "total_pnl_hkd": 3060.51,
                "total_return_pct": 0.306,
                "updated_at_hk": "2026-12-28T09:35:00+08:00",
                "open_positions": [
                    {
                        "ticker": "7500.HK",
                        "shares": 100000,
                        "entry_px": 2.12,
                        "last_px": 2.15,
                        "unrealized_pnl_hkd": 3000.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    md = mod.render_live_dashboard_markdown(tmp_path)
    assert "LIVE_TRADING_ENABLED=false" in md
    assert "101,241.57" in md
    assert "969,207.24" in md
    assert "1,003,060.51" in md
    assert "sh511090" in md
    assert "7500.HK" in md
    assert (tmp_path / "LIVE_DASHBOARD.md").is_file()


def test_github_cloud_step_refuses_live_trading(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_mod()
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(Exception, match="LIVE_TRADING_ENABLED"):
        mod.run_hk_step(Path("."))
