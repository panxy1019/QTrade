"""Explicit fee scenarios; no account-specific fee is inferred from the brief."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import Any


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("PERSONAL_" + code)


def number(value: Any, name: str) -> Decimal:
    require(isinstance(value, (str, Decimal)) and not isinstance(value, bool), name)
    try:
        result = Decimal(value)
    except Exception as error:
        raise ValueError("PERSONAL_" + name) from error
    require(result.is_finite() and result >= 0, name)
    return result


@dataclass(frozen=True)
class FeeBand:
    effective_from: str
    effective_until: str
    commission_rate: str
    minimum_commission_cny: str
    commission_includes_regulatory_fees: bool
    additional_regulatory_rate: str
    transfer_rate: str
    sell_stamp_rate: str

    def __post_init__(self) -> None:
        require(date.fromisoformat(self.effective_from) <= date.fromisoformat(self.effective_until), "FEE_DATES")
        for field in ("commission_rate", "minimum_commission_cny", "additional_regulatory_rate",
                      "transfer_rate", "sell_stamp_rate"):
            number(getattr(self, field), "FEE_" + field.upper())
        require(number(self.commission_rate, "COMMISSION") == Decimal("0.0005"), "COMMISSION_MUST_BE_5BP")
        require(type(self.commission_includes_regulatory_fees) is bool, "REGULATORY_INCLUSION_REQUIRED")
        require(not self.commission_includes_regulatory_fees or
                number(self.additional_regulatory_rate, "REGULATORY") == 0, "REGULATORY_DOUBLE_COUNT")
        require(all(number(getattr(self, field), field) <= 1 for field in
                    ("commission_rate", "additional_regulatory_rate", "transfer_rate", "sell_stamp_rate")),
                "FEE_RATE_RANGE")


@dataclass(frozen=True)
class FeeSchedule:
    status: str
    aggregation: str
    rounding: str
    historical_basis: str
    bands: tuple[FeeBand, ...]

    def __post_init__(self) -> None:
        require(self.status in {"RESEARCH_SCENARIO", "VERIFIED_PERSONAL"}, "FEE_STATUS_REQUIRED")
        # Daily Qlib returns one aggregate fill per execution invocation. Order/day
        # grouping would require an independent broker grouping key and settlement.
        require(self.aggregation == "PER_EXECUTION_FILL", "UNSUPPORTED_FEE_AGGREGATION")
        require(self.rounding == "EACH_COMPONENT_HALF_UP_FEN", "UNSUPPORTED_FEE_ROUNDING")
        require(self.historical_basis in {"DATE_EFFECTIVE_SCENARIO", "CURRENT_SCENARIO_REPLAY"}, "FEE_BASIS_REQUIRED")
        require(type(self.bands) is tuple and bool(self.bands) and
                all(isinstance(band, FeeBand) for band in self.bands), "FEE_BANDS_REQUIRED")
        require(tuple(sorted(self.bands, key=lambda band: band.effective_from)) == self.bands, "FEE_BAND_ORDER")
        require(all(left.effective_until < right.effective_from
                    for left, right in zip(self.bands, self.bands[1:])), "FEE_BAND_OVERLAP")

    def calculate(self, value: str | Decimal, direction: int, session: str) -> dict[str, Decimal]:
        require(type(direction) is int and direction in (0, 1), "FEE_DIRECTION")
        date.fromisoformat(session)
        matches = [band for band in self.bands if band.effective_from <= session <= band.effective_until]
        require(len(matches) == 1, "FEE_DATE_UNCOVERED")
        gross = number(value, "TRADE_VALUE")
        if gross == 0:
            return {key: Decimal("0.00") for key in ("commission", "regulatory", "transfer", "stamp", "total")}
        band = matches[0]
        fen = lambda amount: amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        result = {
            "commission": fen(max(gross * Decimal(band.commission_rate), Decimal(band.minimum_commission_cny))),
            "regulatory": fen(gross * Decimal(band.additional_regulatory_rate)),
            "transfer": fen(gross * Decimal(band.transfer_rate)),
            "stamp": fen(gross * Decimal(band.sell_stamp_rate)) if direction == 0 else Decimal("0.00"),
        }
        result["total"] = sum(result.values(), Decimal("0.00"))
        return result

    def descriptor(self) -> dict[str, Any]:
        return asdict(self)


def affordable_raw_shares(*, raw_limit: int, factor: float, normalized_price: float,
                          cash_limit: float, fees: FeeSchedule, session: str) -> int:
    """Largest legal buy lot using the same fee function as native settlement.

    Check the actual float expression used by native Position as well as Decimal
    planning arithmetic. Never use Qlib's +0.1-share rounding after cash clipping.
    """
    import math

    require(type(raw_limit) is int and raw_limit >= 0, "RAW_LIMIT")
    require(all(math.isfinite(v) for v in (factor, normalized_price, cash_limit)) and
            factor > 0 and normalized_price > 0 and cash_limit >= 0, "BUY_SOLVER_INPUT")
    low, high = 0, raw_limit // 100
    while low < high:
        middle = (low + high + 1) // 2
        value = (middle * 100 / factor) * normalized_price
        fee = fees.calculate(str(value), 1, session)["total"]
        fits = (Decimal(str(value)) + fee <= Decimal(str(cash_limit)) and
                cash_limit - (value + float(fee)) >= 0)
        if fits:
            low = middle
        else:
            high = middle - 1
    return low * 100
