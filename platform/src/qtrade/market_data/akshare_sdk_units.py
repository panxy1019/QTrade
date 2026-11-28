"""Pure, narrow AKShare unit metadata for reviewed A-share SDK contracts.

This does not import the SDK, inspect an installation, infer units from values,
normalize a frame, or admit data. The caller must independently verify the
physical source file whose full-file hash it supplies.
"""

from __future__ import annotations

import re

SCHEMA = "qtrade.reviewed-akshare-sdk-units.v1"
SDK_VERSION = "1.18.84"
REVIEWED = {
    "AKSHARE_TENCENT": {
        "function": "stock_zh_a_hist_tx",
        "sdk_file": "akshare/stock_feature/stock_hist_tx.py",
        "sdk_file_sha256": "79b658e91560081610497d80b33f28323c9b0628c5100820daa5fcf8dcc69a82",
    },
    "AKSHARE_SINA": {
        "function": "stock_zh_a_daily",
        "sdk_file": "akshare/stock/stock_zh_a_sina.py",
        "sdk_file_sha256": "59dbb63d730751625f17a13bf28ae4de174a30a004a60b421828aaf35292f314",
    },
    "AKSHARE_EASTMONEY": {
        "function": "stock_zh_a_hist",
        "sdk_file": "akshare/stock_feature/stock_hist_em.py",
        "sdk_file_sha256": "749a94a192bcd79ee76867fb8dfc7c563613cf08afb1dd72ca5a97c471bcd3d8",
    },
}
# Code-family scope only: this is not a current or historical listing assertion.
A_SHARE_FAMILY = re.compile(r"(?:SH(?:600|601|603|605|688)|SZ(?:000|001|002|003|300|301))\d{3}")
OFFICIAL_STOCK_DOC = "https://akshare.akfamily.xyz/data/stock/stock.html"
OFFICIAL_EM_UNIT_DOC = (
    "https://raw.githubusercontent.com/akfamily/akshare/main/docs/data/stock/stock_quote.md"
)


def _require(condition, code):
    if not condition:
        raise ValueError("REVIEWED_AKSHARE_UNITS_" + code)


def reviewed_units(*, symbol, asset_class, source_id, function, sdk_version, sdk_sources):
    """Return explicit original SDK-output units for an exact reviewed contract.

    Input is metadata only. There is deliberately no observation/ratio argument.
    Unknown assets, code families, functions, versions or relevant file pins
    fail closed. These declarations can populate an existing normalizer's units
    field after physical verification; its admission gates remain unchanged.
    """
    _require(asset_class == "A_SHARE", "A_SHARE_ONLY")
    _require(
        type(symbol) is str and A_SHARE_FAMILY.fullmatch(symbol) is not None,
        "SUPPORTED_SH_SZ_A_SHARE_FAMILY_ONLY",
    )
    _require(type(source_id) is str and source_id in REVIEWED, "SOURCE")
    contract = REVIEWED[source_id]
    _require(function == contract["function"], "SOURCE_FUNCTION")
    _require(sdk_version == SDK_VERSION, "SDK_VERSION")
    _require(type(sdk_sources) is dict and bool(sdk_sources), "FULL_FILE_PIN_REQUIRED")
    for path, digest in sdk_sources.items():
        _require(
            type(path) is str
            and path.startswith("akshare/")
            and path.endswith(".py")
            and "\\" not in path
            and ".." not in path.split("/")
            and type(digest) is str
            and re.fullmatch(r"[0-9a-f]{64}", digest) is not None,
            "SOURCE_PIN_FORMAT",
        )
    _require(
        sdk_sources.get(contract["sdk_file"]) == contract["sdk_file_sha256"],
        "REVIEWED_COMPLETE_SOURCE_FILE_PIN_MISMATCH",
    )
    volume, reason = "SHARES", "SINA_A_SHARE_REVIEWED_OUTPUT_SHARES"
    if source_id == "AKSHARE_TENCENT":
        if symbol.startswith("SZ000"):
            volume, reason = (
                "LOTS_100_SHARES",
                "TENCENT_SZ000_A_SHARE_UNMULTIPLIED_LOTS_STATIC_BRANCH",
            )
        elif symbol.startswith("SH688"):
            reason = "TENCENT_SH688_NATIVE_SHARES_STATIC_BRANCH"
        else:
            reason = "TENCENT_A_SHARE_SDK_MULTIPLIES_LOTS_BY_100"
    elif source_id == "AKSHARE_EASTMONEY":
        volume, reason = "LOTS_100_SHARES", "EASTMONEY_OFFICIAL_A_SHARE_HISTORY_LOTS_AND_CNY"
    return {
        "schema": SCHEMA,
        "asset_class": "A_SHARE",
        "symbol": symbol,
        "source_id": source_id,
        "function": function,
        "sdk_version": SDK_VERSION,
        "unit_source_file": contract["sdk_file"],
        "unit_source_file_sha256": contract["sdk_file_sha256"],
        "units": {"price": "CNY", "volume": volume, "amount": "CNY"},
        "canonical_volume_to_shares_multiplier": 100 if volume == "LOTS_100_SHARES" else 1,
        "canonical_amount_to_cny_multiplier": 1,
        "reason": reason,
        "official_documentation": OFFICIAL_EM_UNIT_DOC
        if source_id == "AKSHARE_EASTMONEY"
        else OFFICIAL_STOCK_DOC,
        "official_unit_doc_section": "stock_zh_a_hist"
        if source_id == "AKSHARE_EASTMONEY"
        else None,
        "inferred_from_observed_ratio": False,
        "sdk_sources_physically_verified_here": False,
        "listing_membership_or_pit_certified": False,
        "frame_values_changed_here": False,
        "dataset_accepted": False,
        "paper_or_live_authority": False,
    }
