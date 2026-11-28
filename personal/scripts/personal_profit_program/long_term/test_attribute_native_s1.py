"""Exercise actual-prefix open positions and deliberately missing/partial evidence."""

from decimal import Decimal
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from qtrade.research.personal_execution_attribution import fifo_tables

from attribute_native_s1 import allocate_dividends, classify_fifo, concentration, pin, total


archive_setting = os.environ.get("QTRADE_M4_ARCHIVED_S1")
ARCHIVE = Path(archive_setting) if archive_setting else None
DAYS = ["2025-01-02", "2025-01-03", "2025-01-06"]
CODE = "SH600000"


def order(day, direction, qty, raw, key):
    opening = Decimal(raw)
    price = opening * (Decimal("1.0005") if direction == 1 else Decimal("0.9995"))
    return {"session": day, "instrument": CODE, "direction": direction, "raw_shares": qty, "order_id": key,
            "price": str(price), "factor": 1.0, "trade_value": str(price * qty), "fee": "5.00",
            "slippage_cost_cny": str(abs(opening - price) * qty), "raw_reference_open": raw,
            "execution_price_basis": "RAW_OPEN_ADVERSE_RESEARCH_SLIPPAGE"}


def small_inputs():
    orders = [order(DAYS[0], 1, 100, "10.00", "buy1"), order(DAYS[1], 1, 200, "11.00", "buy2"),
              order(DAYS[2], 0, 150, "12.00", "sell")]
    fifo = {"closed": [{"instrument": CODE, "entry_session": DAYS[i], "exit_session": DAYS[2],
                        "raw_shares": qty, "sessions": 2 - i} for i, qty in enumerate((100, 50))],
            "right_censored": [{"instrument": CODE, "entry_session": DAYS[1], "raw_shares": 150,
                               "observed_sessions": 1, "right_censored": True}], "action_credits": []}
    daily = [{"session": d, "bonus_share_credits": {}, "cash_credit_cny": "0.00"} for d in DAYS]
    return orders, fifo, daily


class AttributionTests(unittest.TestCase):
    def test_partial_sell_and_missing_benchmark_keep_all_stock_economics(self):
        orders, fifo, daily = small_inputs()
        rows, affected = classify_fifo(DAYS, orders, daily, fifo, {CODE: "11.80"}, {}, {},
                                       {DAYS[0]: 4.0, DAYS[1]: 4.1}, fifo_tables)
        self.assertFalse(affected)
        self.assertEqual([r["raw_shares"] for r in rows], [100, 50, 150])
        self.assertEqual(total(rows, "entry_debit_cny"), sum((Decimal(r["trade_value"]) + Decimal(r["fee"]) for r in orders[:2])))
        self.assertEqual(total(rows, "sale_credit_cny"), Decimal(orders[2]["trade_value"]) - Decimal(orders[2]["fee"]))
        self.assertEqual(total(rows, "fee_cny"), 15)
        self.assertEqual(rows[-1]["terminal_mark_value_cny"], Decimal("1770.00"))
        self.assertEqual([r["benchmark_state"] for r in rows], ["ETF_EXIT_SESSION_ABSENT", "ETF_EXIT_SESSION_ABSENT",
                                                                 "UNMATCHED_RIGHT_CENSORED_NO_EXIT_OPEN"])
        self.assertTrue(all(r["etf_market_pnl_cny"] is None for r in rows))
        self.assertIsNone(concentration(rows, "stock_net_less_etf_ex_paid_dividend_cny")["net_cny"])

    @unittest.skipUnless(ARCHIVE is not None and (ARCHIVE / "positions.json").is_file(), "Requires the actual frozen M4 archive")
    def test_actual_native_m4_prefix_retains_unclosed_principal_and_marks(self):
        assert ARCHIVE is not None
        snapshots = json.loads((ARCHIVE / "positions.json").read_bytes())["positions"][:10]
        dates = [s["session"] for s in snapshots]
        end = snapshots[-1]
        orders = [r for r in json.loads((ARCHIVE / "execution-orders.json").read_bytes())["orders"] if r["session"] in dates]
        fifo = {"closed": [], "right_censored": [{"instrument": code, "entry_session": dates[0], "raw_shares": qty,
                                                 "observed_sessions": len(dates) - 1, "right_censored": True}
                                                for code, qty in sorted(end["holdings"].items())]}
        rows, affected = classify_fifo(dates, orders, [], fifo, end["close_prices"], {}, {}, {}, fifo_tables)
        self.assertFalse(affected)
        self.assertEqual(len(rows), 3)
        self.assertEqual(total(rows, "terminal_mark_value_cny"), Decimal(str(end["market_value"])))
        self.assertEqual(total(rows, "stock_net_ex_paid_dividend_cny"), Decimal(str(end["net_asset_value"])) - 30000)
        self.assertTrue(all(r["state"] == "RIGHT_CENSORED_TERMINAL_POSITION" for r in rows))

    def test_record_close_cash_allocation_and_same_day_exit(self):
        orders, fifo, daily = small_inputs()
        rows, _ = classify_fifo(DAYS, orders, daily, fifo, {CODE: "11.80"}, {}, {}, {}, fifo_tables)
        credit = "2025-01-07"
        daily.append({"session": credit, "cash_credit_cny": "15.00"})
        event = {"event_id": "d", "instrument": CODE, "action_type": "CASH_DIVIDEND", "record_session": DAYS[-1],
                 "ex_session": credit, "credit_session": credit, "gross_cash_per_raw_share": "0.125",
                 "tax_per_raw_share_scenario": "0.025"}
        with TemporaryDirectory() as temporary:
            file = Path(temporary) / "corporate-actions.json"
            file.write_text(json.dumps({"events": [event]}), encoding="utf-8")
            identity = pin(file)
            events = allocate_dividends(file, identity, {"included_event_ids": ["d"], "original_document_sha256": identity},
                                        [{"session": d, "holdings": {CODE: 150}} for d in [*DAYS, credit]], daily, rows, {})
        self.assertEqual(events[0]["state"], "RECONCILED_LOT_ALLOCATION")
        self.assertEqual([r["allocated_paid_dividend_cny"] for r in rows], [0, 0, 15])

    def test_unsupported_bonus_keeps_observed_terminal_amount_and_reason(self):
        orders, fifo, daily = small_inputs()
        fifo["action_credits"] = [{"instrument": CODE}]
        rows, affected = classify_fifo(DAYS, orders, daily, fifo, {CODE: "11.80"}, {}, {}, {}, fifo_tables)
        self.assertEqual(affected[CODE], "BONUS_LOT_SOURCE_TERMS_REQUIRED")
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[-1]["terminal_mark_value_cny"], 1770)
        self.assertTrue(all(r["stock_net_ex_paid_dividend_cny"] is None for r in rows))


if __name__ == "__main__":
    unittest.main()
