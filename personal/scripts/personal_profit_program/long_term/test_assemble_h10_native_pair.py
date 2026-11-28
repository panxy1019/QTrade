"""Run the actual P3 merge with explicitly synthetic fit, score and action input."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from assemble_h10_native_pair import ARMS, FIRST, FOLDS, LAST, sha256, write_json
from audit_h10_native_pair import audit


ASSEMBLER = Path(__file__).with_name("assemble_h10_native_pair.py")
SOURCE = Path(__file__).resolve().parents[3]


def digest(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def synthetic_axis():
    dates = [day.date().isoformat() for day in pd.bdate_range("2024-01-02", LAST)
             if day != pd.Timestamp("2025-01-01")]
    all_execution = [day for day in dates if day >= FIRST]
    omitted = set(all_execution[3:-1:10][:len(all_execution) - 440])
    calendar = [day for day in dates if day not in omitted]
    return calendar, [day for day in calendar if day >= FIRST]


def score_frame(days, value):
    return pd.DataFrame({"score": float(value)}, index=pd.MultiIndex.from_product(
        [pd.to_datetime(days), ["SH600000", "SZ000001"]], names=["datetime", "instrument"]))


class SyntheticAssemblerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "assembled"
        self.common_path = self.root / "common" / "common-folds.json"
        self.base_path = self.root / "m4" / "request.json"
        self.first_pair = self.root / "first"
        self.remaining = self.root / "remaining"
        original = self.root / "actions-47"
        self.expanded = self.root / "actions-49"
        prep = self.root / "preparation"
        for folder in (self.base_path.parent, self.common_path.parent, original, self.expanded, prep):
            folder.mkdir()
        self.calendar, self.sessions = synthetic_axis()
        self.prior_days = self.calendar[self.calendar.index(FIRST) - 1:-1]
        self.assertEqual(len(self.prior_days), 440)
        self.action_doc(self.expanded, 49)
        self.action_doc(original, 47)
        prep_path = prep / "market-preparation.json"
        write_json(prep_path, {"calendar": self.calendar, "proposal": {"economics": {
            "initial_cash_cny": "30000", "risk": {"drawdown_budget": "0.10"}, "fees": "SYNTHETIC",
        }}})
        market = prep / "market-closes.parquet"
        market.write_bytes(b"SYNTHETIC pinned market resource")
        reference = self.base_path.parent / "predictions.parquet"
        score_frame(self.prior_days, -1).to_parquet(reference)
        self.base = {
            "model_id": "M4", "policy_ids": ["S1"], "market_filter": True, "unknown_bucket_cap": "0.50",
            "execution_sessions": self.sessions, "preparation_root": str(prep), "preparation_sha256": sha256(prep_path),
            "prediction_path": str(reference), "prediction_sha256": sha256(reference),
            "market_closes_path": str(market), "market_closes_sha256": sha256(market),
            "readiness_path": str(prep / "readiness.json.gz"), "readiness_sha256": digest("synthetic-readiness"),
            "corporate_actions": {"root": str(original), "sha256": sha256(original / "corporate-actions.json")},
            "regulatory_risk": {"root": str(prep / "risk"), "sha256": digest("synthetic-risk")},
        }
        write_json(self.base_path, self.base)
        self.common = {"schema_version": "qtrade.personal-h10-common-folds.v1", "scope": "ARCHIVED_OBSERVED_HISTORY_ONLY",
                       "live_trading_enabled": False, "actual_fit_count": 0, "alpha158_sha256": digest("synthetic-features"),
                       "joint_labels_sha256": digest("synthetic-joint"), "lightgbm_parameters": {"num_boost_round": 100},
                       "folds": [], "coverage": []}
        for fold_id in FOLDS:
            quarter = pd.Period(fold_id, freq="Q")
            test = [day for day in self.sessions if pd.Period(day, freq="Q") == quarter]
            valid = [day for day in self.calendar if pd.Period(day, freq="Q") == quarter - 1]
            train_end = self.calendar[self.calendar.index(valid[0]) - 1]
            self.common["folds"].append({"id": fold_id, "segments": {"train": [self.calendar[0], train_end],
                                                                    "valid": [valid[0], valid[-1]],
                                                                    "test": [test[0], test[-1]]}})
            self.common["coverage"].append({"id": fold_id, "first_prior_close_signal_session": valid[-1],
                                           "segments": {"train": {"common_mature_rows": 456,
                                                                  "common_mature_index_sha256": digest("FIT:" + fold_id)}}})
        write_json(self.common_path, self.common)
        self.features = [f"SYNTHETIC_FEATURE_{index}" for index in range(158)]
        for offset, (fold, coverage) in enumerate(zip(self.common["folds"], self.common["coverage"], strict=True)):
            for arm in ARMS:
                self.write_fit(arm, fold, coverage, offset)

    def action_doc(self, root, count):
        path = root / "corporate-actions.json"
        write_json(path, {"synthetic": True, "events": [{"event_id": str(i), "value": "1"} for i in range(count)],
                          "references": [{"reference_id": str(i)} for i in range(count)]})

    def write_fit(self, arm, fold, coverage, offset):
        model_id, recipe, units = ARMS[arm]
        root = self.first_pair / arm if offset == 0 else self.remaining / f"{fold['id']}-{arm}"
        model = root / "model"
        model.mkdir(parents=True)
        state = model / "processor-state.npz"
        np.savez(state, mean=np.arange(158, dtype=np.float64), scale=np.ones(158), ignore=np.zeros(158, dtype=bool))
        fit_index = coverage["segments"]["train"]["common_mature_index_sha256"]
        processor = {"fit_index_sha256": fit_index, "feature_order": self.features,
                     "recipe": {"id": recipe}, "state_sha256": sha256(state)}
        self.write_sealed(model / "processor-recipe.json", processor, "receipt_id")
        first, last = fold["segments"]["test"]
        anchor = coverage["first_prior_close_signal_session"]
        block = score_frame([anchor, *(day for day in self.sessions if first <= day <= last)],
                            offset + (10 if arm == "h5" else 20))
        prediction = root / "predictions.parquet"
        block.to_parquet(prediction)
        fit = {"schema_version": "qtrade.personal-h10-paired-offline-fit.v1", "arm": arm, "model_id": model_id,
               "fold": fold, "common_receipt_sha256": sha256(self.common_path),
               **{key: self.common[key] for key in ("scope", "alpha158_sha256", "joint_labels_sha256", "lightgbm_parameters")},
               "fit_index_sha256": fit_index, "fit_rows": 456, "processor_recipe_id": recipe,
               "source_sha256": {"driver": digest("synthetic-driver")}, "label_units": units,
               "first_prior_close_signal_session": anchor, "last_fit_label_endpoint": fold["segments"]["train"][1],
               "model_fit_count": 1, "fit_seconds": 1.0, "score_index_sha256": digest("GRID:" + fold["id"]),
               "prediction_rows": len(block), "feature_order": self.features, "processor_receipt_id": processor["receipt_id"],
               "predictions_sha256": sha256(prediction), "live_trading_enabled": False, "online_auto_retraining": False,
               "safe_restore_predictions_match": True, "features_normalized_on_joint_train_only": True,
               "validation_in_fit": False, "historical_pit_certified": False}
        self.write_sealed(root / "result.json", fit, "training_id")

    def write_sealed(self, path, body, field):
        body.pop(field, None)
        body[field] = digest(body)
        path.write_text(json.dumps(body), encoding="utf-8")

    def run_assembler(self):
        args = [sys.executable, "-B", str(ASSEMBLER), "--source", str(SOURCE),
                "--common", str(self.common_path), "--common-sha256", sha256(self.common_path),
                "--first-pair", str(self.first_pair), "--remaining", str(self.remaining),
                "--base-request", str(self.base_path), "--actions-root", str(self.expanded),
                "--actions-sha256", sha256(self.expanded / "corporate-actions.json"), "--output", str(self.output)]
        return subprocess.run(args, capture_output=True, text=True, env={**os.environ, "LIVE_TRADING_ENABLED": "false"})

    def test_normal_cli_uses_p3_for_every_execution_fold_and_preserves_archived_inputs(self):
        before = {path: sha256(path) for path in self.root.rglob("*") if path.is_file()}
        run = self.run_assembler()
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout)["state"], "READY_NATIVE_REQUESTS")
        result = json.loads((self.output / "result.json").read_bytes())
        self.assertEqual(result["score_rows_per_arm"], 880)
        self.assertEqual(result["paired_existing_model_fit_count"], 16)
        self.assertEqual(result["native_replay_count"], 0)
        reference = result["matched_m4"]
        matched = self.output / "request-m4-matched.json"
        expected = json.loads(self.base_path.read_bytes())
        expected["corporate_actions"] = {k: result["corporate_actions"][k] for k in ("root", "sha256")}
        self.assertEqual(json.loads(matched.read_bytes()), expected)
        self.assertEqual(reference["request_sha256"], sha256(matched))
        for name, normal in (("h10", self.output / "request-h10.json"), ("matched_m4", matched)):
            descriptor = result["pressure_requests"][name]
            stress = Path(descriptor["request_path"])
            self.assertEqual(descriptor["request_sha256"], sha256(stress))
            self.assertEqual(json.loads(stress.read_bytes()),
                             {**json.loads(normal.read_bytes()), "extra_slippage_bps_per_side": 5})
        self.assertEqual(result["p3_merge_source_sha256"], sha256(SOURCE / "scripts" / "run_personal_p3_stages.py"))
        for arm, offset in (("h5", 10), ("h10", 20)):
            request = json.loads((self.output / f"request-{arm}.json").read_bytes())
            self.assertTrue(Path(request["corporate_actions"]["root"]).samefile(self.expanded))
            shared = {key: self.base[key] for key in self.base if key not in
                      {"model_id", "prediction_path", "prediction_sha256", "corporate_actions"}}
            self.assertEqual({key: request[key] for key in shared}, shared)
            scores = pd.read_parquet(request["prediction_path"])["score"]
            for index, coverage in enumerate(self.common["coverage"]):
                anchor = pd.Timestamp(coverage["first_prior_close_signal_session"])
                self.assertEqual(scores.loc[anchor].tolist(), [float(index + offset)] * 2)
        self.check_economics_handoff()
        self.assertEqual({path: sha256(path) for path in before}, before)

    def check_economics_handoff(self):
        # Native lane I/O and arithmetic are exercised separately on the original
        # M4 archive. This checks the frozen request and decision wiring.
        results = ("h5", "h10", "matched_m4", "archived_m4")
        roots = {name: self.root / name for name in results}
        pressure = {name: self.root / ("stress-" + name) for name in ("h10", "matched_m4")}
        profits = {"h5": 100, "h10": 350, "matched_m4": 250, "archived_m4": 200,
                   "stress-h10": 160, "stress-matched_m4": 190}

        def completed_lane(root, request, slippage_bps=5):
            self.assertEqual(slippage_bps, 10 if "extra_slippage_bps_per_side" in request else 5)
            profit = Decimal(profits[root.name])
            return {
                "contract": {"fees": "SYNTHETIC"}, "native_source_sha256": "SYNTHETIC", "personal_source_sha256": "SYNTHETIC",
                "summary": {"net_profit_cny": str(profit), "maximum_drawdown": "0.08"},
                "rows": [{"session": day, "nav_cny": str(30000 + profit)} for day in request["execution_sessions"]],
                "orders": [],
            }

        benchmark = self.root / "benchmark.parquet", digest("synthetic-etf")

        def attributed_lane(root, request, lane, source, actions=None):
            self.assertEqual(source, benchmark)
            self.assertEqual("extra_slippage_bps_per_side" in request, root.name.startswith("stress-"))
            net = Decimal(lane["summary"]["net_profit_cny"])
            return {"whole_account": {"native_net_cny": net,
                                      "native_net_less_closed_etf_cny": None if root.name == "stress-h10" else net / 2,
                                      "native_paid_dividend_cny": Decimal(0), "native_brokerage_fee_cny": Decimal(5),
                                      "native_slippage_as_recorded_cny": Decimal(1)}}

        manifest = self.output / "result.json"
        with (patch.object(sys, "path", [str(SOURCE / "src"), *sys.path]),
              patch("audit_h10_native_pair.native_lane", side_effect=completed_lane) as lanes,
              patch("pressure_repricing.reprice_pressure", return_value={"state": "SYNTHETIC"}) as repriced,
              patch("audit_h10_native_pair.attribute_lane", side_effect=attributed_lane) as attributed):
            report = audit(manifest, sha256(manifest), roots, pressure, benchmark=benchmark)
        self.assertEqual(lanes.call_count, 6)
        self.assertEqual(attributed.call_count, 6)
        self.assertEqual(repriced.call_count, 2)
        self.assertEqual(report["pressure"]["repricing"]["h10"]["state"], "SYNTHETIC")
        self.assertEqual(report["state"], "HISTORICAL_PASS_PRESSURE_MEASURED_PENDING_FORWARD")
        self.assertEqual(report["pressure"]["h10_relative"]["terminal_nav_difference_cny"], "-30")
        fifo = report["entry_batch_attribution"]
        self.assertEqual(fifo["h10_relative"]["matched_m4"]["matched_etf_gross_difference_cny"], "50")
        self.assertIsNone(fifo["pressure_h10_relative_to_matched_m4"]["matched_etf_gross_difference_cny"])
        self.assertFalse(report["forward_admitted"])

    def test_train_index_disagreement_rejects_before_merging(self):
        path = self.first_pair / "h10" / "result.json"
        value = json.loads(path.read_bytes())
        value["fit_index_sha256"] = digest("synthetic-other-fit-index")
        self.write_sealed(path, value, "training_id")
        run = self.run_assembler()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("FROZEN_FIT_BINDING:2025Q1:h10", run.stderr)
        self.assertFalse(self.output.exists())

    def test_self_consistent_but_different_normalization_is_rejected(self):
        root = self.first_pair / "h10"
        states = root / "model" / "processor-state.npz"
        np.savez(states, mean=np.zeros(158), scale=np.ones(158), ignore=np.zeros(158, dtype=bool))
        processor_path = root / "model" / "processor-recipe.json"
        processor = json.loads(processor_path.read_bytes())
        processor["state_sha256"] = sha256(states)
        self.write_sealed(processor_path, processor, "receipt_id")
        result_path = root / "result.json"
        fit = json.loads(result_path.read_bytes())
        fit["processor_receipt_id"] = processor["receipt_id"]
        self.write_sealed(result_path, fit, "training_id")
        run = self.run_assembler()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("PAIRED_FIT_FINGERPRINT_OR_SCORE_GRID_MISMATCH:2025Q1", run.stderr)
        self.assertFalse(self.output.exists())

    def test_archived_score_index_rejects_missing_symbol_even_when_all_sessions_are_present(self):
        root = self.remaining / "2025Q2-h10"
        predictions = root / "predictions.parquet"
        frame = pd.read_parquet(predictions).iloc[1:]
        frame.to_parquet(predictions)
        fit = json.loads((root / "result.json").read_bytes())
        fit["predictions_sha256"] = sha256(predictions)
        self.write_sealed(root / "result.json", fit, "training_id")
        run = self.run_assembler()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("MERGED_SCORE_KEYS_MUST_EQUAL_ARCHIVED_M4:h10", run.stderr)
        self.assertFalse((self.output / "result.json").exists())
        self.assertFalse((self.output / "request-h5.json").exists())

    def test_expanded_actions_must_keep_existing_economic_facts(self):
        path = self.expanded / "corporate-actions.json"
        value = json.loads(path.read_bytes())
        value["events"][0]["value"] = "2"
        path.write_text(json.dumps(value), encoding="utf-8")
        run = self.run_assembler()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("ACTION_EXPANSION_MUST_RETAIN_47_AND_ADD_2:events", run.stderr)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
