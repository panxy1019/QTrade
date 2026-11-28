"""Explicit software-only held-asset valuation and corporate-action boundaries.

Reuse the existing native retained-price audit. A confirmed halt mark is not a
new observed quote, execution price, corporate action, or certified fair value.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
import math
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash

from .contract import digest
from .fees import number, require

VALUATION_SOURCE = "src/qtrade/research/combinatorial_native.py"


@dataclass(frozen=True)
class HoldingPolicy:
    purpose: str
    valuation_policy: str
    maximum_stale_sessions: int
    maximum_stale_nav_fraction: str
    stale_new_risk: str
    delisting_policy: str
    corporate_action_policy: str
    native_valuation_source_sha256: str

    def __post_init__(self) -> None:
        require(self.purpose == "SOFTWARE_VALIDATION_ONLY", "HOLDING_NO_ECONOMIC_ADMISSION")
        require(self.valuation_policy == "CONFIRMED_SUSPENSION_LAST_MARK", "HOLDING_VALUATION_POLICY")
        require(type(self.maximum_stale_sessions) is int and 1 <= self.maximum_stale_sessions <= 20,
                "HOLDING_STALE_SESSION_LIMIT")
        require(0 < number(self.maximum_stale_nav_fraction, "HOLDING_STALE_FRACTION") <= 1,
                "HOLDING_STALE_FRACTION")
        require(self.stale_new_risk == "BLOCK_UNTIL_HUMAN_RECONCILIATION", "HOLDING_STALE_RISK_ACTION")
        require(self.delisting_policy == "REJECT_WITHOUT_VERIFIED_SETTLEMENT", "HOLDING_DELISTING_POLICY")
        require(self.corporate_action_policy == "REJECT_UNCERTIFIED_HELD_FACTOR_CHANGE",
                "HOLDING_CORPORATE_ACTION_POLICY")
        require(type(self.native_valuation_source_sha256) is str and
                len(self.native_valuation_source_sha256) == 64 and
                all(c in "0123456789abcdef" for c in self.native_valuation_source_sha256),
                "HOLDING_NATIVE_SOURCE_PIN")

    def descriptor(self) -> dict[str, Any]:
        body = {"schema_version": "qtrade.personal-holding-policy.v1", **asdict(self),
                "corporate_action_ledger_implemented": False,
                "personal_economic_admission": False, "live_trading_enabled": False}
        return {**body, "holding_policy_id": digest(body)}


def valuation_source_pin() -> str:
    return file_hash(Path(__file__).resolve().parents[4] / VALUATION_SOURCE)


class HoldingAudit:
    """Retain native-account marks only for proven halts, with explicit limits."""

    def __init__(self, calendar: list[str], quotes: Any, controls: Any,
                 policy: HoldingPolicy, risk_state: Any):
        import pandas as pd
        from qtrade.research.combinatorial_native import _ValuationAudit

        policy.__post_init__()
        require(policy.native_valuation_source_sha256 == valuation_source_pin(), "HOLDING_NATIVE_SOURCE_CHANGED")
        require(controls is not None and controls.index.names == ["datetime", "instrument"] and
                not controls.index.has_duplicates and
                {"candidate", "list_state", "tradestatus"} <= set(controls.columns), "HOLDING_CONTROLS")
        require(all(str(controls[name].dtype) == "bool" and controls[name].notna().all()
                    for name in ("candidate",)), "HOLDING_CONTROL_FLAGS")
        expected = pd.MultiIndex.from_tuples([(day, code) for code, day in quotes.index],
                                            names=["datetime", "instrument"]).sort_values()
        require(controls.index.sort_values().equals(expected), "HOLDING_EXPLICIT_CONTROL_GRID")
        self.policy, self.risk_state = policy, risk_state
        self.inner = _ValuationAudit({"calendar": calendar, "valuation_controls": controls.copy(deep=True)},
                                     quotes, policy.valuation_policy)
        self.controls_sha256 = digest(controls.sort_index().reset_index().assign(
            datetime=lambda frame: frame.datetime.astype(str)).to_dict(orient="records"))
        self.limit_breaches: list[dict[str, Any]] = []

    @property
    def snapshots(self) -> dict[str, Any]:
        return self.inner.snapshots

    @property
    def days(self) -> list[dict[str, Any]]:
        return self.inner.days

    def mark(self, position: Any, day: Any) -> None:
        from qtrade.research.factor_strategy_backtest import HeldMarkUnavailable

        # A finite vendor quote cannot silently override a delisting/unknown
        # lifecycle state, or turn a confirmed suspension into a fresh close.
        for code in position.get_stock_list():
            key = (code, day)
            control = self.inner.controls.loc[key] if key in self.inner.controls.index else None
            listed = (control is not None and bool(control.get("candidate")) and
                      control.get("list_state") == "LISTED" and control.get("tradestatus") in {"0", "1"})
            close = float(self.inner.quotes.loc[key, "$close"]) if key in self.inner.quotes.index else float("nan")
            contradictory_halt = listed and control.get("tradestatus") == "0" and math.isfinite(close) and close > 0
            if not listed or contradictory_halt:
                self.risk_state.halt("HELD_LIFECYCLE_OR_MARK_PROVENANCE_UNVERIFIED")
                raise HeldMarkUnavailable({"session": str(day.date()), "instrument": code,
                    "state": "REJECTED_HELD_LIFECYCLE_OR_MARK_PROVENANCE", "accepted_nav": None,
                    "reason": "FINITE_QUOTE_DURING_CONFIRMED_HALT" if contradictory_halt else "NOT_CONFIRMED_LISTED_STATUS",
                    "holding_policy": self.policy.descriptor(), "native_position_mutated": False})
        self.inner.mark(position, day)
        audit = self.inner.days[-1]
        stale = audit["stale_holdings"]
        if stale:
            self.risk_state.stop_new = True
            if not self.risk_state.halted:
                self.risk_state.reason = "STALE_HELD_MARK_REQUIRES_HUMAN_RECONCILIATION"
        age = max((row["stale_age_sessions"] for row in stale), default=0)
        excess = (age > self.policy.maximum_stale_sessions or
                  Decimal(str(audit["stale_exposure_fraction"])) > Decimal(self.policy.maximum_stale_nav_fraction))
        if excess:
            session = str(day.date())
            self.risk_state.halt("STALE_MARK_POLICY_LIMIT_EXCEEDED")
            self.inner.snapshots.pop(session)
            context = {"state": "REJECTED_STALE_MARK_POLICY_LIMIT", "session": session,
                       "maximum_stale_age": age, "stale_exposure_fraction": audit["stale_exposure_fraction"],
                       "holding_policy": self.policy.descriptor(), "accepted_nav": None,
                       "quote_price_filled": False, "native_position_price_modified": False}
            self.limit_breaches.append(context)
            raise HeldMarkUnavailable(context)

    def planning_marks(self, current: Any, signal_day: Any, symbols: set[str]) -> tuple[Any, Any]:
        return self.inner.planning_marks(current, signal_day, symbols)

    def snapshot(self, position: Any, day: Any) -> dict[str, Any]:
        return self.inner.snapshot(position, day)

    def summary(self) -> dict[str, Any]:
        return {**self.inner.summary(), "holding_policy": self.policy.descriptor(),
                "controls_sha256": self.controls_sha256, "limit_breaches": self.limit_breaches,
                "new_risk_requires_human_reconciliation": self.risk_state.stop_new}
