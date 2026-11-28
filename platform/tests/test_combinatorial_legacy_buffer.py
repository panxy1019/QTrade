"""Bit-exact regression against the retained scalar-loc scorer implementation.

The 80-session sz.300547 HFQ excerpt below is actual retained vendor history,
2024-01-02..2024-05-07. Its aggregate source SHA256 is
fc087045fdba9eb1853506a74939e401d2bed6bdc9d8af3d1e5bdba0e41ade5b.
Only close/date data are used; validity perturbations are explicit software
fixtures. This regression does not certify a market dataset or PIT eligibility.
"""
from __future__ import annotations

from decimal import ROUND_DOWN, ROUND_HALF_EVEN, Context, Decimal, localcontext
from typing import Any

import numpy as np
import pandas as pd
import pytest

from qtrade.research.combinatorial_data import legacy_factors
from qtrade.research.factor_registry import builtin_definitions
from qtrade.research.factors import PriceFactorSpec

DATES = [
    "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08",
    "2024-01-09", "2024-01-10", "2024-01-11", "2024-01-12", "2024-01-15",
    "2024-01-16", "2024-01-17", "2024-01-18", "2024-01-19", "2024-01-22",
    "2024-01-23", "2024-01-24", "2024-01-25", "2024-01-26", "2024-01-29",
    "2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02", "2024-02-05",
    "2024-02-06", "2024-02-07", "2024-02-08", "2024-02-19", "2024-02-20",
    "2024-02-21", "2024-02-22", "2024-02-23", "2024-02-26", "2024-02-27",
    "2024-02-28", "2024-02-29", "2024-03-01", "2024-03-04", "2024-03-05",
    "2024-03-06", "2024-03-07", "2024-03-08", "2024-03-11", "2024-03-12",
    "2024-03-13", "2024-03-14", "2024-03-15", "2024-03-18", "2024-03-19",
    "2024-03-20", "2024-03-21", "2024-03-22", "2024-03-25", "2024-03-26",
    "2024-03-27", "2024-03-28", "2024-03-29", "2024-04-01", "2024-04-02",
    "2024-04-03", "2024-04-08", "2024-04-09", "2024-04-10", "2024-04-11",
    "2024-04-12", "2024-04-15", "2024-04-16", "2024-04-17", "2024-04-18",
    "2024-04-19", "2024-04-22", "2024-04-23", "2024-04-24", "2024-04-25",
    "2024-04-26", "2024-04-29", "2024-04-30", "2024-05-06", "2024-05-07",
]
CLOSES = [
    "70.3651075800", "69.2774186400", "68.7335741700", "67.1020407600", "65.6796783000",
    "65.9306834400", "65.3868389700", "66.7673672400", "66.9347040000", "67.2693775200",
    "67.3530459000", "66.7255330500", "66.0561860100", "65.6796783000", "61.7472644400",
    "61.8727670100", "62.4166114800", "63.5879688000", "63.0022901400", "61.1197515900",
    "60.9524148300", "60.1575652200", "60.7850780700", "57.3546744900", "51.7070588400",
    "54.1752760500", "53.1294213000", "58.0658557200", "59.6137207500", "59.0698762800",
    "59.6137207500", "60.5759071200", "63.2951294700", "63.5461346100", "67.1020407600",
    "62.5421140500", "65.1358338300", "65.2613364000", "67.5203826600", "67.2693775200",
    "69.1100818800", "68.3989006500", "70.1141024400", "70.1141024400", "69.9467656800",
    "74.0465163000", "78.7737797700", "79.4849610000", "79.1921216700", "82.6225252500",
    "79.3176242400", "78.3972720600", "76.6820702700", "75.2597078100", "76.5565677000",
    "74.1301846800", "76.5984018900", "78.2299353000", "78.3136036800", "77.9789301600",
    "78.6064430100", "75.8453864700", "76.2637283700", "74.7158633400", "75.9708890400",
    "75.8453864700", "74.7995317200", "70.7834494800", "73.8373453500", "73.3771692600",
    "75.5943813300", "72.6659880300", "73.0006615500", "76.7657386500", "77.6024224500",
    "78.3136036800", "79.4012926200", "77.3932515000", "79.2757900500", "79.6941319500",
]


def scalar_loc_reference(
    daily: Any, calendar: list[str], definitions: list[dict[str, Any]], decisions: list[str],
) -> Any:
    """Original legacy_factors body, retained independently as the regression oracle."""
    rows = daily.set_index("date").reindex(calendar)
    values = []
    for value, valid in zip(rows["hfq_close"], rows["adjustment_valid"], strict=True):
        values.append(
            Decimal(str(value)) if valid is True or isinstance(valid, np.bool_) and valid else None
        )
    positions = {day: i for i, day in enumerate(calendar)}
    result = pd.DataFrame(
        index=pd.DatetimeIndex(decisions, name="datetime"),
        columns=[definition["alias"] for definition in definitions],
        dtype=float,
    )
    context = Context(
        prec=28, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999, capitals=1, clamp=0
    )
    with localcontext(context):
        for definition in definitions:
            params = definition["parameters"]
            scorer = PriceFactorSpec(params["name"], params["lookback"])
            for day in decisions:
                position = positions[day]
                history = values[max(0, position - scorer.required_closes + 1):position + 1]
                if len(history) == scorer.required_closes and all(
                    value is not None for value in history
                ):
                    result.loc[pd.Timestamp(day), definition["alias"]] = float(
                        scorer.value(tuple(value for value in history if value is not None))
                    )
    return result


def source_fixture() -> tuple[Any, list[str], list[dict[str, Any]]]:
    assert len(DATES) == len(CLOSES) == 80
    daily = pd.DataFrame({"date": DATES, "hfq_close": [float(value) for value in CLOSES],
                          "adjustment_valid": [True] * len(DATES)})
    definitions = list(builtin_definitions(
        source_revision="0" * 40, price_basis="QLIB_NORMALIZED_ADJUSTMENT_UNCERTIFIED",
    )[:3])
    return daily, list(DATES), definitions


@pytest.mark.parametrize("case", ["actual", "gaps", "missing_row", "order", "warmup",
                                 "empty_factors", "empty_decisions", "empty_calendar",
                                 "momentum", "reversal", "lowvol", "ambient_context"])
def test_legacy_buffer_matches_scalar_loc_bitwise(case: str) -> None:
    daily, calendar, definitions = source_fixture()
    decisions = calendar[20:]
    if case == "gaps":
        daily.loc[[10, 30, 31, 64], "adjustment_valid"] = False
        daily.loc[[10, 30, 31, 64], "hfq_close"] = np.nan
    elif case == "missing_row":
        daily = daily.drop(index=35)
    elif case == "order":
        daily = daily.sample(frac=1, random_state=41)
        definitions, decisions = list(reversed(definitions)), list(reversed(decisions))
    elif case == "warmup":
        decisions = calendar
    elif case == "empty_factors":
        definitions = []
    elif case == "empty_decisions":
        decisions = []
    elif case == "empty_calendar":
        calendar, decisions = [], []
    elif case in ("momentum", "reversal", "lowvol"):
        definitions = [definitions[("momentum", "reversal", "lowvol").index(case)]]
    with localcontext(Context(prec=9, rounding=ROUND_DOWN)) as ambient:
        before_context = str(ambient)
        expected = scalar_loc_reference(daily, calendar, definitions, decisions)
        actual = legacy_factors(daily, calendar, definitions, decisions)
        assert str(ambient) == before_context
    pd.testing.assert_frame_equal(expected, actual, check_exact=True)
    left, right = expected.to_numpy(dtype="float64"), actual.to_numpy(dtype="float64")
    assert np.array_equal(left, right, equal_nan=True)
    assert np.array_equal(left.view("uint64"), right.view("uint64"))
    if case in ("gaps", "missing_row", "warmup"):
        assert np.isnan(right).any()


@pytest.mark.parametrize("invalid", [np.nan, np.inf, 0.0, -1.0])
def test_legacy_buffer_preserves_invalid_input_exception(invalid: float) -> None:
    daily, calendar, definitions = source_fixture()
    daily.loc[20, "hfq_close"] = invalid
    failures = []
    for function in (scalar_loc_reference, legacy_factors):
        with pytest.raises(ValueError) as caught:
            function(daily, calendar, definitions, calendar[20:])
        failures.append((type(caught.value), str(caught.value)))
    assert failures[0] == failures[1]
