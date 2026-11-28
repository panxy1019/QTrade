"""Metadata-only unit contract counterexamples; no SDK or I/O dependencies."""

from __future__ import annotations

import copy
import unittest

from qtrade.market_data import akshare_sdk_units as units


def declaration(source="AKSHARE_TENCENT", symbol="SZ000001", **changes):
    contract = units.REVIEWED[source]
    kwargs = {
        "symbol": symbol,
        "asset_class": "A_SHARE",
        "source_id": source,
        "function": contract["function"],
        "sdk_version": units.SDK_VERSION,
        "sdk_sources": {contract["sdk_file"]: contract["sdk_file_sha256"]},
    }
    kwargs.update(changes)
    return units.reviewed_units(**kwargs)


class ReviewedUnitsTests(unittest.TestCase):
    def test_tencent_sz000_a_share_original_output_is_lots(self):
        result = declaration()
        self.assertEqual("LOTS_100_SHARES", result["units"]["volume"])
        self.assertEqual(100, result["canonical_volume_to_shares_multiplier"])
        self.assertIn("STATIC_BRANCH", result["reason"])
        self.assertFalse(result["inferred_from_observed_ratio"])

    def test_tencent_star_and_normal_sh_sz_stocks_output_shares(self):
        for symbol in ("SH688001", "SH600000", "SZ001001", "SZ002001", "SZ300750", "SZ301001"):
            with self.subTest(symbol=symbol):
                result = declaration(symbol=symbol)
                self.assertEqual("SHARES", result["units"]["volume"])
                self.assertEqual(1, result["canonical_volume_to_shares_multiplier"])

    def test_sina_shares_and_eastmoney_lots_both_amounts_cny(self):
        for source, volume in (
            ("AKSHARE_SINA", "SHARES"),
            ("AKSHARE_EASTMONEY", "LOTS_100_SHARES"),
        ):
            result = declaration(source=source, symbol="SZ000001")
            self.assertEqual(volume, result["units"]["volume"])
            self.assertEqual("CNY", result["units"]["amount"])
            self.assertEqual(1, result["canonical_amount_to_cny_multiplier"])

    def test_indices_etfs_b_shares_beijing_and_unreviewed_families_rejected(self):
        for symbol in (
            "SZ399001",
            "SH000001",
            "SH510300",
            "SZ159919",
            "SH900901",
            "SZ200001",
            "BJ830001",
            "SH689009",
            "SH999999",
            "sz000001",
            "000001",
        ):
            with self.subTest(symbol=symbol), self.assertRaises(ValueError):
                declaration(symbol=symbol)
        with self.assertRaisesRegex(ValueError, "A_SHARE_ONLY"):
            declaration(asset_class="INDEX")

    def test_unknown_version_function_source_and_changed_full_file_pin_rejected(self):
        for changes in (
            {"sdk_version": "1.18.85"},
            {"sdk_version": None},
            {"function": "stock_zh_index_daily"},
            {"source_id": "UNKNOWN"},
            {"sdk_sources": {}},
            {"sdk_sources": {units.REVIEWED["AKSHARE_TENCENT"]["sdk_file"]: "0" * 64}},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                declaration(**changes)

    def test_pin_metadata_is_not_mutated_and_never_claims_physical_verification_or_admission(self):
        contract = units.REVIEWED["AKSHARE_TENCENT"]
        pins = {contract["sdk_file"]: contract["sdk_file_sha256"]}
        original = copy.deepcopy(pins)
        result = declaration(sdk_sources=pins)
        result["units"]["volume"] = "CHANGED_BY_CALLER"
        self.assertEqual(original, pins)
        self.assertEqual("LOTS_100_SHARES", declaration()["units"]["volume"])
        self.assertFalse(result["sdk_sources_physically_verified_here"])
        self.assertFalse(result["dataset_accepted"])
        self.assertFalse(result["paper_or_live_authority"])

    def test_no_observation_or_ratio_parameter_is_accepted(self):
        with self.assertRaises(TypeError):
            declaration(observed_volume_ratio=100)


if __name__ == "__main__":
    unittest.main()
