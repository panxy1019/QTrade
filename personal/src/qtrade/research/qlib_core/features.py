"""Versioned native expressions; original Decimal definitions remain immutable."""

from __future__ import annotations

import hashlib
import inspect
import re
from importlib import import_module
from pathlib import Path
from typing import Any

from qtrade.research import library_factors
from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import require
from qtrade.research.workflow import digest

FEATURE_SET_IDS = ("legacy9", "native9", "alpha158")
NATIVE9 = (
    ("momentum20", "$close/Ref($close,20)-1"),
    ("reversal5", "1-$close/Ref($close,5)"),
    ("lowvol20", "0-Std($close/Ref($close,1)-1,20)"),
    *((row[0], row[1]) for row in library_factors.REVIEWED),
)


def descriptor(feature_set: str) -> dict[str, Any]:
    require(feature_set in FEATURE_SET_IDS, "FEATURE_SET")
    if feature_set == "legacy9":
        return {"id": feature_set, "factor_ids": list(library_factors.ALIASES),
                "numeric_policy": "ORIGINAL_DECIMAL3_PLUS_AUDITED_NATIVE6"}
    if feature_set == "native9":
        expressions, names = [row[1] for row in NATIVE9], [row[0] for row in NATIVE9]
    else:
        # This is exactly Alpha158's default field configuration, not a similarly
        # named hand-written subset. Labels are supplied by the frozen data contract.
        loader = import_module("qlib.contrib.data.loader")
        source = Path(inspect.getfile(loader))
        expected = library_factors.NATIVE_SOURCES["qlib.contrib.data.loader"]
        # The personal preparation adapter already admits the audited Windows
        # source after this exact CRLF-to-LF normalization.
        require(file_hash(source) == expected
                or hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                == expected, "ALPHA158_SOURCE")
        expressions, names = loader.Alpha158DL.get_feature_config(
            {"kbar": {}, "price": {"windows": [0],
                                    "feature": ["OPEN", "HIGH", "LOW", "VWAP"]},
             "rolling": {}})
        require(len(expressions) == len(names) == 158 and len(set(names)) == 158,
                "COMPLETE_ALPHA158")
    require(all(not re.search(r"Ref\([^,]+,\s*-", expression) for expression in expressions),
            "FUTURE_FEATURE_EXPRESSION")
    fields = sorted(set(re.findall(r"\$([a-z_]+)", " ".join(expressions))))
    aliases = {"$vwap": "$alpha_vwap"} if feature_set == "alpha158" else {}
    original_expressions = list(expressions)
    expressions = [expression.replace("$vwap", "$alpha_vwap") for expression in expressions]
    fields = sorted(set(re.findall(r"\$([a-z_]+)", " ".join(expressions))))
    definition = {"id": feature_set, "factor_ids": list(names), "expressions": list(expressions),
                  "native_expressions_before_field_alias": original_expressions,
                  "input_field_aliases": aliases,
                  "required_fields": fields, "qlib_version": "0.9.7",
                  "numeric_policy": "QLIB_FLOAT32_PROVIDER_NATIVE_STD_DDOF1",
                  "label": "PINNED_FLOAT64_HFQ_NEXT_CLOSE_LABEL_AND_ORIGINAL_ENDPOINTS",
                  "legacy_semantic_change": feature_set == "native9",
                  "future_label_validity_used_for_score_mask": False}
    pin = digest(definition)
    return {**definition, "feature_version": pin,
            "factor_refs": [{"factor_id": f"qtrade.qlib-core.{feature_set}.{name}",
                             "factor_version": pin,
                             "definition_sha256": digest({"definition": definition,
                                                           "name": name, "expression": expression})}
                            for name, expression in zip(names, expressions, strict=True)]}


def _vwap_validity(rows: Any) -> tuple[Any, dict[str, Any]]:
    """Require actual raw-share volume and CNY amount, with observed bar bounds."""
    import numpy as np

    required = {"volume", "amount", "low", "high", "adjustment_valid"}
    require(required <= set(rows.columns), "ALPHA158_SOURCE_FIELDS")
    selected = rows["adjustment_valid"].fillna(False).to_numpy(dtype=bool)
    amount, volume, low, high = (rows[name].to_numpy(dtype=float)
                                 for name in ("amount", "volume", "low", "high"))
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap = amount / volume
    finite = (np.isfinite(vwap) & np.isfinite(volume) & np.isfinite(amount)
              & np.isfinite(low) & np.isfinite(high))
    positive = (volume > 0) & (amount > 0)
    bounds = (vwap >= low - 0.02) & (vwap <= high + 0.02)
    valid = selected & finite & positive & bounds
    return valid, {"rows_checked": int(selected.sum()), "valid_observed_rows": int(valid.sum()),
            "invalid_observed_rows": int((selected & ~valid).sum()),
            "reasons": {"NONFINITE_SOURCE": int((selected & ~finite).sum()),
                        "NONPOSITIVE_AMOUNT_OR_VOLUME": int((selected & finite & ~positive).sum()),
                        "OUTSIDE_OBSERVED_RAW_BAR": int((selected & finite & positive
                                                         & ~bounds).sum())},
            "amount_units": "CNY",
            "volume_units": "RAW_SHARES", "vwap_formula": "OBSERVED_AMOUNT_DIV_RAW_VOLUME",
            "raw_ohlc_tolerance_cny": 0.02, "guessed_or_filled": False,
            "invalid_input_policy": "MISSING_ALPHA_VWAP_ONLY_NO_CAUSAL_SCORE_MASK_CHANGE"}


def validate_vwap_source(rows: Any) -> dict[str, Any]:
    return _vwap_validity(rows)[1]


def write_alpha_vwap(provider: Path, code: str, rows: Any,
                     calendar: list[str]) -> dict[str, Any]:
    """A verified feature field leaves original Provider/quote parity intact."""
    import numpy as np

    from qtrade.research.combinatorial_data import normalize_quotes

    require(rows["date"].tolist() == calendar, "ALPHA158_SOURCE_CALENDAR")
    valid, report = _vwap_validity(rows)
    original = normalize_quotes(rows, calendar)["$vwap"].to_numpy()
    values = np.where(valid, original, np.nan).astype("float32")
    destination = provider / "features" / code.lower() / "alpha_vwap.day.bin"
    require(not destination.exists(), "CREATE_ONLY_ALPHA_VWAP")
    with destination.open("xb") as stream:
        np.r_[np.float32(0), values].astype("<f4").tofile(stream)
    return {**report, "instrument": code,
            "provider_finite_rows": int(np.isfinite(values).sum()),
            "provider_field": "$alpha_vwap", "original_vwap_field_unchanged": True}


def evaluate(provider: Path, instruments: list[str], index: Any,
             definition: dict[str, Any]) -> Any:
    """Evaluate native Qlib in bounded shards and preserve the full original grid."""
    import numpy as np
    import pandas as pd

    for code in instruments:
        for field in definition["required_fields"]:
            require((provider / "features" / code.lower() / f"{field}.day.bin").is_file(),
                    "NATIVE_REQUIRED_PROVIDER_FIELD")
    days = sorted(set(index.get_level_values("datetime").strftime("%Y-%m-%d")))
    observed = (provider / "calendars/day.txt").read_text().splitlines()
    require(set(days) <= set(observed), "FEATURE_OBSERVED_CALENDAR_ONLY")
    parts = []
    for start in range(0, len(days), 64):
        chunk = days[start:start + 64]
        for offset in range(0, len(instruments), 100):
            frame = import_module("qlib.data").D.features(
                instruments[offset:offset + 100], definition["expressions"],
                start_time=chunk[0], end_time=chunk[-1])
            require(frame.index.is_unique, "NATIVE_FEATURE_DUPLICATE")
            parts.append(frame.reorder_levels(["datetime", "instrument"]))
    result = pd.concat(parts).sort_index().reindex(index)
    result.columns = definition["factor_ids"]
    # ProcessInf is an explicit feature transform (not an observed price fill).
    # Alpha158 contains divisions that naturally yield inf on flat bars.
    infinity_count = int(np.isinf(result.to_numpy()).sum())
    result = result.replace([np.inf, -np.inf], np.nan)
    result.attrs["nonfinite_to_missing"] = infinity_count
    require(result.index.equals(index), "NATIVE_FEATURE_GRID")
    return result
