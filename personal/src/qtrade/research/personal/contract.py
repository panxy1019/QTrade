"""Closed S3 software-validation contract, separate from every old experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import re
from typing import Any

from .fees import FeeSchedule, number, require
from .risk import RiskPolicy

NATIVE_MODULES = ("qlib.backtest.exchange", "qlib.backtest.executor", "qlib.backtest.account",
                  "qlib.backtest.position", "qlib.backtest.decision", "qlib.contrib.strategy.signal_strategy")


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def mainboard_code(code: Any) -> bool:
    return type(code) is str and re.fullmatch(r"(?:SH60[0135]|SZ00[0123])\d{3}", code) is not None


@dataclass(frozen=True)
class PersonalContract:
    purpose: str
    initial_cash_cny: str
    max_positive_positions: int
    topk: int
    normal_min_holding_sessions: int
    normal_max_holding_sessions: int
    rebalance_sessions: int
    label_id: str
    max_buy_gap_fraction: str
    fees: FeeSchedule
    risk: RiskPolicy
    native_source_sha256: dict[str, str]
    live_trading_enabled: bool

    def __post_init__(self) -> None:
        require(self.purpose == "SOFTWARE_VALIDATION_ONLY", "NO_RESEARCH_OR_ACCOUNT_ADMISSION")
        require(number(self.initial_cash_cny, "INITIAL_CASH") == 30000, "INITIAL_CASH_MUST_BE_30000")
        require(type(self.max_positive_positions) is int and self.max_positive_positions == 5, "MAX_FIVE_POSITIONS")
        require(type(self.topk) is int and 1 <= self.topk <= 5, "TOPK")
        require(type(self.normal_min_holding_sessions) is int and self.normal_min_holding_sessions == 5 and
                type(self.normal_max_holding_sessions) is int and self.normal_max_holding_sessions == 20,
                "NORMAL_HOLDING_PREFERENCE")
        require(type(self.rebalance_sessions) is int and self.rebalance_sessions == 5 and
                self.label_id == "hfq_next_open_5session_v1", "H5_LABEL_POLICY_COMPATIBILITY")
        require(number(self.max_buy_gap_fraction, "BUY_GAP") <= 1, "BUY_GAP")
        require(isinstance(self.fees, FeeSchedule) and isinstance(self.risk, RiskPolicy), "ECONOMIC_CONTRACT_REQUIRED")
        require(type(self.live_trading_enabled) is bool and self.live_trading_enabled is False, "LIVE_MUST_REMAIN_FALSE")
        require(type(self.native_source_sha256) is dict and set(self.native_source_sha256) == set(NATIVE_MODULES) and
                all(type(pin) is str and len(pin) == 64 and all(c in "0123456789abcdef" for c in pin)
                    for pin in self.native_source_sha256.values()), "NATIVE_SOURCE_PINS_REQUIRED")

    def descriptor(self) -> dict[str, Any]:
        return {"schema_version": "qtrade.personal-economic-software-contract.v1", **asdict(self),
                "cash": "PRIOR_SESSION_CONFIRMED_CASH_NO_PLANNED_SELL_PROCEEDS",
                "slots": "POSITIVE_RAW_HOLDINGS_UNION_PENDING_BUY_NAMES_NO_PLANNED_SELL_RELEASE",
                "holding": "NORMAL_5_TO_20_PREFERENCE_RISK_EXIT_AFTER_T1_BLOCKED_EXITS_MAY_EXCEED_20",
                "corporate_actions": "REJECT_HELD_FACTOR_CHANGE_PENDING_CERTIFIED_ACTION_LEDGER",
                "personal_economic_admission": False, "account_or_live_authority": False}

    @property
    def identity(self) -> str:
        return digest(self.descriptor())
