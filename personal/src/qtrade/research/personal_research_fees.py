"""Explicit zero-transaction-fee research contract for the native personal pipeline.

The source/gap audit found that personal.fees.FeeBand fixes commission at 5bp.
This independent band closes the zero-fee case while FeeSchedule supplies its
existing Decimal settlement formula and descriptor. Both existing affordability
solvers consume that same formula. The schema and fee mode are dataclass fields
so the inherited PersonalContract identity records them through asdict.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date
from decimal import Decimal
from typing import Any

from .personal.fees import FeeSchedule, number, require

SCHEMA = "qtrade.personal-zero-transaction-fee-research.v1"
FEE_MODE = "ZERO_TRANSACTION_FEES"
TRANSACTION_FEE_FIELDS = (
    "commission_rate",
    "minimum_commission_cny",
    "additional_regulatory_rate",
    "transfer_rate",
    "sell_stamp_rate",
)


def _canonical_day(value: Any) -> str:
    require(type(value) is str, "ZERO_FEE_CANONICAL_DATE")
    try:
        canonical = date.fromisoformat(value).isoformat()
    except ValueError as error:
        raise ValueError("PERSONAL_ZERO_FEE_CANONICAL_DATE") from error
    require(value == canonical, "ZERO_FEE_CANONICAL_DATE")
    return canonical


@dataclass(frozen=True)
class ZeroFeeBand:
    """Standalone bands keep the legacy fee schedule's 5bp type boundary closed."""

    effective_from: str
    effective_until: str
    commission_rate: str
    minimum_commission_cny: str
    commission_includes_regulatory_fees: bool
    additional_regulatory_rate: str
    transfer_rate: str
    sell_stamp_rate: str

    def __post_init__(self) -> None:
        require(
            _canonical_day(self.effective_from) <= _canonical_day(self.effective_until),
            "FEE_DATES",
        )
        for name in TRANSACTION_FEE_FIELDS:
            value = getattr(self, name)
            require(
                type(value) is str and number(value, "FEE_" + name.upper()) == 0,
                "ZERO_FEE_COMPONENT_REQUIRED",
            )
        require(
            type(self.commission_includes_regulatory_fees) is bool,
            "REGULATORY_INCLUSION_REQUIRED",
        )


@dataclass(frozen=True)
class ZeroFeeSchedule(FeeSchedule):
    """Research-only schedule compatible with PersonalContract and native fees."""

    bands: tuple[Any, ...]
    schema_version: str = SCHEMA
    fee_mode: str = FEE_MODE

    def __post_init__(self) -> None:
        text_fields = (
            "status", "aggregation", "rounding", "historical_basis", "schema_version", "fee_mode"
        )
        require(
            all(type(getattr(self, name)) is str for name in text_fields), "ZERO_FEE_TEXT_FIELDS"
        )
        require(
            self.schema_version == SCHEMA and self.fee_mode == FEE_MODE, "ZERO_FEE_SCHEMA_OR_MODE"
        )
        require(self.status == "RESEARCH_SCENARIO", "ZERO_FEE_RESEARCH_SCENARIO_ONLY")
        require(self.aggregation == "PER_EXECUTION_FILL", "UNSUPPORTED_FEE_AGGREGATION")
        require(self.rounding == "EACH_COMPONENT_HALF_UP_FEN", "UNSUPPORTED_FEE_ROUNDING")
        require(
            self.historical_basis in {"DATE_EFFECTIVE_SCENARIO", "CURRENT_SCENARIO_REPLAY"},
            "FEE_BASIS_REQUIRED",
        )
        require(
            type(self.bands) is tuple and bool(self.bands)
            and all(type(band) is ZeroFeeBand for band in self.bands),
            "ZERO_FEE_BANDS_REQUIRED",
        )
        require(
            tuple(sorted(self.bands, key=lambda band: band.effective_from)) == self.bands,
            "FEE_BAND_ORDER",
        )
        require(
            all(left.effective_until < right.effective_from
                for left, right in zip(self.bands, self.bands[1:], strict=False)),
            "FEE_BAND_OVERLAP",
        )

    def calculate(self, value: str | Decimal, direction: int, session: str) -> dict[str, Decimal]:
        return super().calculate(value, direction, _canonical_day(session))

    @classmethod
    def from_descriptor(cls, value: Any) -> ZeroFeeSchedule:
        require(
            type(value) is dict and set(value) == {field.name for field in fields(cls)},
            "ZERO_FEE_DESCRIPTOR_FIELDS",
        )
        bands = value["bands"]
        band_fields = {field.name for field in fields(ZeroFeeBand)}
        require(
            type(bands) in (list, tuple) and bool(bands)
            and all(type(band) is dict and set(band) == band_fields for band in bands),
            "ZERO_FEE_DESCRIPTOR_BANDS",
        )
        return cls(**{**value, "bands": tuple(ZeroFeeBand(**band) for band in bands)})
