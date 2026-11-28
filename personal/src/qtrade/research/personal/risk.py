"""Daily research risk state. All exposure/trigger choices are explicit inputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Any

from .fees import number, require


@dataclass(frozen=True)
class RiskPolicy:
    status: str
    gross_equity_cap: str
    single_stock_cap: str
    correlated_theme_cap: str
    drawdown_budget: str
    warning_drawdown: str | None
    stop_new_drawdown: str | None
    halt_drawdown: str | None

    def __post_init__(self) -> None:
        require(self.status in {"RESEARCH_SCENARIO", "USER_FROZEN"}, "RISK_STATUS_REQUIRED")
        gross = number(self.gross_equity_cap, "GROSS_CAP")
        single = number(self.single_stock_cap, "SINGLE_CAP")
        theme = number(self.correlated_theme_cap, "THEME_CAP")
        require(0 < single <= gross <= 1 and 0 < theme <= 1, "EXPOSURE_CAPS_REQUIRED")
        budget = number(self.drawdown_budget, "DRAWDOWN_BUDGET")
        require(budget == Decimal("0.10"), "PERSONAL_DRAWDOWN_BUDGET")
        values = [value for value in (self.warning_drawdown, self.stop_new_drawdown, self.halt_drawdown)
                  if value is not None]
        require(all(0 < number(value, "DRAWDOWN_TRIGGER") <= budget for value in values), "TRIGGER_RANGE")
        require([number(value, "TRIGGER") for value in values] == sorted(number(value, "TRIGGER") for value in values),
                "TRIGGER_ORDER")

    def descriptor(self) -> dict[str, Any]:
        return asdict(self)


class RiskState:
    def __init__(self, policy: RiskPolicy, initial_cash: str) -> None:
        self.policy = policy
        self.high_water = number(initial_cash, "INITIAL_CASH")
        self.drawdown = Decimal(0)
        self.halted = False
        self.stop_new = False
        self.reason: str | None = None
        self.observations: list[dict[str, Any]] = []

    @property
    def accepts_new_risk(self) -> bool:
        return not (self.halted or self.stop_new)

    def observe(self, session: str, nav: str) -> dict[str, Any]:
        value = number(nav, "OBSERVED_NAV")
        self.high_water = max(self.high_water, value)
        self.drawdown = Decimal(1) - value / self.high_water
        budget_breach = self.drawdown >= Decimal(self.policy.drawdown_budget)
        halt_trigger = self.policy.halt_drawdown
        if budget_breach or (halt_trigger is not None and self.drawdown >= Decimal(halt_trigger)):
            self.halted = True
            self.reason = "DRAWDOWN_BUDGET_BREACH" if budget_breach else "EXPLICIT_RESEARCH_HALT_TRIGGER"
        if self.policy.stop_new_drawdown is not None and self.drawdown >= Decimal(self.policy.stop_new_drawdown):
            self.stop_new = True
        row = {"session": session, "nav": str(value), "high_water": str(self.high_water),
               "drawdown": str(self.drawdown), "halted": self.halted, "stop_new": self.stop_new,
               "warning": self.policy.warning_drawdown is not None and
                          self.drawdown >= Decimal(self.policy.warning_drawdown),
               "budget_breached": budget_breach, "reason": self.reason,
               "next_legal_session_execution_only": True}
        self.observations.append(row)
        return row

    def halt(self, reason: str) -> None:
        require(type(reason) is str and bool(reason.strip()), "HALT_REASON")
        self.halted, self.reason = True, reason

    def recover(self, *, human_action: bool, reconciliation_succeeded: bool) -> None:
        require(human_action is True and reconciliation_succeeded is True, "RECOVERY_REQUIRES_HUMAN_AND_RECONCILIATION")
        self.halted = self.stop_new = False
        self.reason = None
        # High water and observed history are deliberately retained.
