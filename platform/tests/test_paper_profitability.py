from __future__ import annotations

import json
import sqlite3
import unittest
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory

from qtrade.domain import RuntimeMode, Side
from qtrade.execution import FeeSchedule
from qtrade.research.data_versions import file_hash
from qtrade.research.forward_paper import (
    ForwardMarkOnlyTarget,
    ForwardPaperBook,
    ForwardTarget,
    ObservedSecurity,
    ObservedSession,
)
from qtrade.research.paper_profitability import ETF_FEES, build_paper_profitability


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, default=str), encoding="utf-8")


class PaperProfitabilityTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "account"
        self.database_root = Path(temporary.name) / "runtime"
        self.config = {
            "account_id": "attribution-fixture",
            "opening_cash": "100000",
            "runtime_root": str(self.database_root),
            "first_session": "2026-11-17",
            "sessions": ["2026-11-17", "2026-11-18", "2026-11-19"],
            "universe": ["sh.600000", "sh.600001"],
        }
        write(self.root / "config.json", self.config)
        self.book = ForwardPaperBook(
            self.database_root,
            strategy_id=self.config["account_id"],
            mode=RuntimeMode.PAPER,
            opening_cash=D("100000"),
            fees=FeeSchedule("stocks", D("0.0008"), D("0.0005"), D(5)),
        )
        self.addCleanup(self.book.db.close)
        self.book.recover(actor="synthetic integration operator")
        self.benchmark_paths = []
        self.now = datetime(2026, 11, 20, 12, tzinfo=UTC)

    def observe(self, day=17, *, opening="50", closing="52", action="BUY"):
        stamp = datetime(2026, 11, day, tzinfo=UTC)
        target_class = ForwardMarkOnlyTarget if action == "HOLD" else ForwardTarget
        target = target_class(
            self.config["account_id"],
            f"signal-{day}",
            "fixture-data",
            "fixture-source",
            stamp - timedelta(hours=12),
            stamp + timedelta(hours=1, minutes=30),
            {"SH600000": D("0.5")} if action == "BUY" else {},
            ("Synthetic input",),
        )
        market = ObservedSession(
            date(2026, 11, day),
            date(2026, 11, day - 1),
            date(2026, 11, day + 1),
            stamp + timedelta(hours=1, minutes=30),
            stamp + timedelta(hours=7),
            stamp + timedelta(hours=8),
            "fixture-calendar",
            "fixture-source",
            {
                "SH600000": ObservedSecurity(
                    "SH600000",
                    "SSE",
                    D(opening),
                    D(closing),
                    100_000_000,
                    100,
                    D("0.01"),
                    False,
                    False,
                    D("60"),
                    D("40"),
                    True,
                    "fixture-evidence",
                    previous_session_volume=100_000_000,
                )
            },
        )
        self.book.freeze(target, now=target.generated_at + timedelta(seconds=1))
        result = self.book.observe(target, market, now=market.observed_at)
        write(self.root / "sessions" / (str(market.trading_day) + ".json"), result)
        return result

    def benchmark(self, day, opening="4", closing="4.1", previous="4", observed_hour=7):
        stamp = f"2026-11-{day:02d}T{observed_hour:02d}:30:00+00:00"
        observations = {}
        for basis, factor in (("raw", D(1)), ("hfq", D(2))):
            observations[basis] = {
                "body_complete": True,
                "observed_at": stamp,
                "system_available_at": stamp,
                "rows": [
                    {
                        "date": f"2026-11-{day:02d}",
                        "code": "sh.510300",
                        "open": str(D(opening) * factor),
                        "close": str(D(closing) * factor),
                        "preclose": str(D(previous) * factor),
                        "volume": "100000000",
                        "tradestatus": "1",
                        "isST": "1",
                    }
                ],
            }
        path = self.root.parent / (f"benchmark-{day}.json")
        write(path, {"state": "OBSERVED", "instrument": "sh.510300", "observations": observations})
        write(
            self.root / "sessions" / (f"2026-11-{day:02d}-benchmark.json"),
            {
                "open": str(D(opening) * 2),
                "close": str(D(closing) * 2),
                "source_sha256": file_hash(path),
                "observed_at": stamp,
            },
        )
        self.benchmark_paths.append(path)
        return path

    def report(self, **kwargs):
        return build_paper_profitability(
            self.root, benchmark_observations=self.benchmark_paths, now=self.now, **kwargs
        )

    def test_actual_book_buy_sell_attribution_reconciles_and_is_read_only(self):
        first = self.observe()
        second = self.observe(18, opening="51", closing="53", action="SELL")
        self.benchmark(17)
        self.benchmark(18, opening="4.11", closing="4.2", previous="4.1")
        inputs = list(self.root.rglob("*.json")) + [self.database_root / "forward.sqlite"]
        pins = {path: file_hash(path) for path in inputs}
        report = self.report()
        self.assertEqual(report["state"], "RECONCILED")
        self.assertEqual(
            D(report["daily"][0]["net_pnl_cny"]), D(first["net_asset_value"]) - D(100000)
        )
        self.assertEqual(D(report["daily"][0]["price_pnl_cny"]), D(2000))
        sale = report["daily"][1]
        self.assertEqual(D(sale["holding_price_pnl_cny"]), D(1000))
        self.assertEqual(D(sale["trade_price_pnl_cny"]), D(-2000))
        self.assertEqual(D(sale["fees_cny"]), D("66.30"))
        self.assertEqual(D(report["net_pnl_cny"]), D(second["net_asset_value"]) - D(100000))
        self.assertEqual(sale["securities"][0]["holding_age_before_sessions"], 1)
        self.assertEqual(sale["execution"]["fill_count"], 1)
        self.assertEqual(report["daily"][0]["coverage"]["unknown_universe_count"], 1)
        self.assertEqual(pins, {path: file_hash(path) for path in inputs})

    def test_mark_only_age_and_zero_order_count(self):
        self.observe()
        self.observe(18, opening="52", closing="53", action="HOLD")
        second = self.report()["daily"][1]
        self.assertEqual(second["securities"][0]["holding_age_after_sessions"], 2)
        self.assertEqual(second["execution"]["submitted_order_count"], 0)
        self.assertEqual(D(second["net_pnl_cny"]), D(1000))
        self.assertEqual(D(second["cohort_net_pnl_cny"]["RETAINED"]), D(1000))

    def test_zero_sessions_and_future_observation_do_not_create_today_point(self):
        self.benchmark(17)
        report = self.report()
        self.assertEqual(report["state"], "WAITING_REAL_CLOSE")
        self.assertEqual(report["daily"], [])
        self.assertEqual(report["net_etf_benchmark"]["series"], [])
        self.assertIsNone(report["net_etf_benchmark"]["net_return"])
        self.observe()
        self.now = datetime(2026, 11, 17, 6, tzinfo=UTC)
        report = self.report()
        self.assertEqual(report["completed_sessions"], 0)
        self.assertTrue(report["input_issues"])

    def test_missing_prior_mark_stays_unknown_despite_later_prices(self):
        self.observe()
        self.observe(18, opening="52", closing="53", action="HOLD")
        with closing(sqlite3.connect(self.database_root / "forward.sqlite")) as db:
            payload = json.loads(
                db.execute("SELECT input_payload FROM sessions WHERE day='2026-11-17'").fetchone()[
                    0
                ]
            )
            payload["securities"]["SH600000"].pop("raw_close")
            db.execute(
                "UPDATE sessions SET input_payload=? WHERE day='2026-11-17'", (json.dumps(payload),)
            )
            db.commit()
        report = self.report()
        self.assertIsNone(report["daily"][1]["holding_price_pnl_cny"])
        self.assertIsNone(report["daily"][1]["securities"][0]["opening_raw_close_cny"])
        self.assertEqual(D(report["daily"][1]["net_pnl_cny"]), D(1000))
        self.assertEqual(report["state"], "UNKNOWN_OR_UNRECONCILED")

    def test_raw_etf_lots_fee_budget_and_asset_specific_tax(self):
        self.observe()
        self.benchmark(17)
        benchmark = self.report()["net_etf_benchmark"]
        row = benchmark["series"][0]
        self.assertEqual(benchmark["state"], "OBSERVED_NET_BENCHMARK")
        self.assertEqual(row["quantity"], 19900)
        self.assertEqual(D(row["cash_cny"]), D("20336.32"))
        self.assertEqual(D(row["nav_cny"]), D("101926.32"))
        self.assertEqual(D(row["fees_cny"]), D("63.68"))
        self.assertEqual(ETF_FEES.calculate(Side.SELL, D(1), 100), D("5.00"))
        self.assertEqual(ETF_FEES.breakdown(Side.SELL, D(4), 20000).stamp_tax, D(0))

    def test_missing_or_late_etf_input_never_uses_future_or_starts_late(self):
        self.observe()
        self.observe(18, opening="52", closing="53", action="HOLD")
        self.benchmark(18, previous="4.1")
        report = self.report()
        self.assertTrue(
            all(row["nav_cny"] is None for row in report["net_etf_benchmark"]["series"])
        )
        self.benchmark(17, observed_hour=9)
        report = self.report()
        self.assertEqual(
            report["net_etf_benchmark"]["series"][0]["reason"],
            "BENCHMARK_OUTSIDE_COMPLETED_PAPER_OBSERVATION_CLOCK",
        )

    def test_etf_corporate_action_does_not_become_a_cash_return(self):
        self.observe()
        self.observe(18, opening="52", closing="53", action="HOLD")
        self.benchmark(17)
        self.benchmark(18, opening="4", closing="4.1", previous="4")
        report = self.report()
        second = report["net_etf_benchmark"]["series"][1]
        self.assertEqual(second["reason"], "ETF_CORPORATE_ACTION_REQUIRES_RECONCILIATION")
        self.assertIsNone(second["nav_cny"])
        self.assertIsNone(report["excess_to_net_etf"])

    def test_conflicting_json_and_sqlite_are_rejected(self):
        row = self.observe()
        write(self.root / "sessions" / "2026-11-17.json", {**row, "cash": "0"})
        with self.assertRaisesRegex(ValueError, "CONFLICT"):
            self.report()

    def test_dated_snapshot_takes_precedence_over_initial_snapshot(self):
        snapshots = self.root / "ledger-snapshots"
        for name, after_fill in (("initial", False), ("target-2026-11-18", True)):
            if after_fill:
                self.observe()
            destination = snapshots / name / "forward.sqlite"
            destination.parent.mkdir(parents=True)
            with closing(sqlite3.connect(destination)) as db:
                self.book.db.backup(db)
        report = self.report()
        self.assertEqual(report["completed_sessions"], 1)
        self.assertIn("target-2026-11-18", report["forward_database"])

    def test_json_only_preserves_known_net_and_unknown_price_attribution(self):
        result = self.observe()
        self.config.pop("runtime_root")
        write(self.root / "config.json", self.config)
        report = self.report()
        self.assertEqual(D(report["net_pnl_cny"]), D(result["net_asset_value"]) - D(100000))
        self.assertIsNone(report["daily"][0]["price_pnl_cny"])
        self.assertIsNone(report["forward_database"])
        self.assertEqual(report["state"], "UNKNOWN_OR_UNRECONCILED")


if __name__ == "__main__":
    unittest.main()
