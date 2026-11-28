"""Math, provenance and failure counterexamples; no native execution acceptance."""

from __future__ import annotations

import copy
import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from qtrade.research.qlib_core import alpha_diagnostics as diagnostic
from qtrade.research.workflow import digest
from scripts.analyze_qlib_alpha_failure import run


def signal_case(labels=None):
    days = ["2024-01-02", "2024-01-03", "2024-01-04"]
    symbols = [f"SH60000{i}" for i in range(6)]
    index = pd.MultiIndex.from_product([pd.to_datetime(days[:2]), symbols],
                                      names=["datetime", "instrument"])
    scores = pd.Series(np.tile(np.arange(6, dtype=float), 2), index=index, name="score")
    labels = [5, 4, 3, 2, 1, 100] if labels is None else labels
    fields = pd.DataFrame({"label": np.tile(labels, 2),
                           "label_endpoint": np.repeat(pd.to_datetime(days[1:]), 6),
                           "score_eligible": True, "learning_eligible": True}, index=index)
    quote_index = pd.MultiIndex.from_product([pd.to_datetime(days), symbols],
                                            names=["datetime", "instrument"])
    quotes = pd.DataFrame({"$open": 11., "$close": 10., "$factor": 2.,
                           "$volume": 1000., "$capacity": 10.}, index=quote_index)
    return scores, fields, {"test": [days[0], days[1]]}, days, quotes


def test_positive_pearson_can_coexist_with_negative_rank_ic():
    scores, fields, segments, calendar, quotes = signal_case()
    actual = diagnostic.signal_diagnostics(scores, fields, segments, calendar, quotes,
                                            minimum=6, quantiles=2)
    first = actual["daily"][0]
    assert first["close"]["pearson"] > 0
    assert first["close"]["rank_ic"] < 0
    assert actual["daily"][1]["close"]["reason"] == "INSUFFICIENT_PAIRS"


def test_topk_membership_never_uses_label_availability():
    scores, fields, segments, calendar, _ = signal_case()
    fields.loc[(pd.Timestamp(calendar[0]), "SH600005"), "label"] = np.nan
    actual = diagnostic.signal_diagnostics(scores, fields, segments, calendar,
                                            minimum=6, quantiles=2, topk=1)
    first = actual["daily"][0]
    assert first["topk_instruments"] == ["SH600005"]
    assert first["topk_valid_close_labels"] == 0
    assert first["topk_close_label_mean"] is None
    assert actual["intraday_state"] == "NOT_MEASURABLE"


def test_next_open_intraday_is_not_the_close_label_and_endpoint_is_purged():
    scores, fields, segments, calendar, quotes = signal_case([.1] * 6)
    actual = diagnostic.signal_diagnostics(scores, fields, segments, calendar, quotes,
                                            minimum=6, quantiles=2, topk=2)
    first, last = actual["daily"]
    assert first["topk_close_label_mean"] == pytest.approx(.1)
    assert first["topk_next_open_intraday_mean"] == pytest.approx(10 / 11 - 1)
    assert first["topk_overnight_mean"] == pytest.approx(.1)
    assert last["topk_close_label_mean"] is None  # Endpoint beyond test.
    assert last["topk_next_open_intraday_mean"] is not None  # Separate executed interval.


def test_lexical_ties_and_no_valid_day_gap_does_not_skip_turnover():
    scores, fields, segments, calendar, quotes = signal_case()
    scores[:] = 1.
    actual = diagnostic.signal_diagnostics(scores, fields, segments, calendar, quotes,
                                            minimum=6, quantiles=2, topk=2)
    assert actual["daily"][0]["topk_instruments"] == ["SH600000", "SH600001"]
    assert actual["daily"][0]["close"]["reason"] == "CONSTANT_SCORE"
    assert actual["daily"][1]["new_top_fraction"] == 0


def account_case():
    index = pd.to_datetime(["2024-01-02", "2024-01-03"])
    report = pd.DataFrame({"account": [999., 1009.], "return": [0., 10 / 999],
                           "cost": [.001, 0.], "turnover": [.1, 0.], "bench": 0.}, index=index)
    positions = [{"session": str(day.date()), "cash": 899., "holdings": {"SH600000": 10.},
                  "close_prices": {"SH600000": price}, "market_value": 10 * price,
                  "net_asset_value": 899. + 10 * price}
                 for day, price in zip(index, [10., 11.], strict=True)]
    orders = [{"session": str(index[0].date()), "instrument": "SH600000", "direction": 1,
               "deal_amount": 10., "requested_amount": 10., "trade_value": 100.,
               "price": 10., "fee": 1., "factor": 10.}]
    ages = [{"session": str(day.date()), "holding_steps": {"SH600000": i + 1}}
            for i, day in enumerate(index)]
    return report, positions, orders, ages


def test_exact_account_pnl_and_compound_fee_drag_is_not_sum_of_costs():
    report, positions, orders, ages = account_case()
    actual = diagnostic.account_attribution(report, positions, orders, ages, 1000.)
    assert actual["net_pnl_cny"] == 9.
    assert actual["gross_market_pnl_cny_on_actual_capital"] == 10.
    assert actual["fees_cny"] == 1.
    assert actual["net_return_compounded"] == pytest.approx(.009)
    assert actual["terminal_compound_fee_drag"] > actual["sum_daily_cost_fractions"]
    assert sum(r["terminal_fee_drag_contribution"] for r in actual["daily"]) \
        == pytest.approx(actual["terminal_compound_fee_drag"])
    assert actual["realized_holding_intervals"]["mean_closed_fragment_sessions"] is None
    assert len(actual["realized_holding_intervals"]["terminal_right_censored_lots"]) == 1


@pytest.mark.parametrize("damage", ["fee", "cash", "age"])
def test_bad_ledger_cannot_receive_return_attribution(damage):
    report, positions, orders, ages = account_case()
    if damage == "fee":
        orders[0]["fee"] = 0.
    elif damage == "cash":
        positions[-1]["cash"] = 999.
    else:
        ages[-1]["holding_steps"]["SH600000"] = 1
    with pytest.raises(ValueError):
        diagnostic.account_attribution(report, positions, orders, ages, 1000.)


def test_capacity_uses_actual_units_and_never_claims_sensitivity_rerun():
    _, _, orders, _ = account_case()
    index = pd.MultiIndex.from_tuples([(pd.Timestamp("2024-01-02"), "SH600000")],
                                     names=["datetime", "instrument"])
    quotes = pd.DataFrame({"$factor": [2.], "$volume": [1000.], "$capacity": [20.]}, index=index)
    actual = diagnostic.capacity_diagnostics(orders, quotes)
    assert actual["orders"][0]["filled_raw_shares"] == 20.
    assert actual["orders"][0]["observed_same_day_raw_volume"] == 2000.
    assert actual["maximum_same_day_participation"] == .01
    assert actual["capital_or_cost_sensitivity_rerun"] is False
    assert diagnostic.capacity_diagnostics(orders, None)["value"] is None


def test_market_regime_uses_only_lagged_prices():
    days = pd.bdate_range("2024-01-02", periods=25)
    index = pd.MultiIndex.from_product([days, ["SH510300"]], names=["datetime", "instrument"])
    quotes = pd.DataFrame({"$close": np.arange(1., 26.)}, index=index)
    report = pd.DataFrame({"return": [.1, -.2], "cost": [0., 0.], "turnover": [.1, .2]},
                          index=days[-2:])
    original = diagnostic.regime_diagnostics(report, quotes)
    quotes.loc[(days[-1], "SH510300"), "$close"] = .00001
    assert diagnostic.regime_diagnostics(report, quotes) == original
    assert original["groups"][0]["days"] == 2


def projection_case():
    benchmark = {"state": "COMPLETE_RESEARCH_ONLY", "instrument": "SH510300",
                 "metrics": {"total_return_net": .1}}
    rejected = {"segment": "valid", "policy_id": "topk_dropout", "state": "REJECTED",
                "metrics": None, "annual_performance": None, "execution_diagnostics": None,
                "accepted_nav": None, "error_code": "HELD_MARK_UNAVAILABLE"}
    complete = {"segment": "test", "policy_id": "topk_dropout", "state": "COMPLETE_RESEARCH_ONLY",
                "metrics": {"total_return_net": -.2}, "annual_performance": [],
                "execution_diagnostics": {"total_fees_cny": 5.}}
    return {"state": "FINAL_ACCEPTED_OBSERVED_HISTORY_PROJECTION", "live_trading_enabled": False,
            "replay_performed": False, "plan_id": "test", "null_metric_slots": 1,
            "portfolio_outcome_counts": {"COMPLETE_RESEARCH_ONLY": 1}, "results": [{
                "job_id": "a" * 32, "task_name": "fixture", "portfolios": [rejected, complete],
                "market_benchmarks": {"valid": benchmark, "test": benchmark},
                "diagnostics": {key: {"ic": .1, "rank_ic": -.1} for key in ["valid", "test"]}}]}


def test_rejection_stays_null_and_real_etf_never_uses_zero_cash_bench():
    actual = diagnostic.projection_summary(projection_case())
    assert actual["slots"][0]["metrics"] is None
    assert actual["slots"][0]["arithmetic_excess_total_return"] is None
    assert actual["slots"][1]["arithmetic_excess_total_return"] == pytest.approx(-.3)
    assert actual["pit_industry_attribution"]["value"] is None
    damaged = projection_case()
    damaged["results"][0]["portfolios"][0]["metrics"] = {"total_return_net": 0}
    with pytest.raises(ValueError, match="REJECTED_FINANCIALS"):
        diagnostic.projection_summary(damaged)


def test_cli_is_create_only_pinned_and_never_opens_sqlite(tmp_path, monkeypatch):
    import sqlite3

    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: pytest.fail("SQLite opened"))
    path = tmp_path / "projection.json"
    raw = json.dumps(projection_case()).encode()
    path.write_bytes(raw)
    before = path.read_bytes()
    result = run(projection=path, projection_sha256=sha256(raw).hexdigest(),
                 output=tmp_path / "new-report")
    assert result["state"] == "PROJECTION_ONLY_DIAGNOSTICS"
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="NEW_OUTPUT"):
        run(projection=path, projection_sha256=sha256(raw).hexdigest(),
            output=tmp_path / "new-report")
    with pytest.raises(ValueError, match="INPUT_HASH"):
        run(projection=path, projection_sha256="0" * 64, output=tmp_path / "bad-report")


def test_live_disabled_and_database_files_rejected_before_read(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(ValueError, match="LIVE_DISABLED"):
        diagnostic.projection_summary(copy.deepcopy(projection_case()))
    with pytest.raises(ValueError, match="READABLE_FILE_KIND"):
        diagnostic.PinnedReader().raw(tmp_path / "original.sqlite", "0" * 64)


def test_full_frozen_archive_diagnosis_reconciles_ledgers_and_preserves_rejection(tmp_path):
    """Synthetic archived inputs exercise I/O; this is not an actual native run."""
    reader = diagnostic.PinnedReader()
    projection = projection_case()
    job = projection["results"][0]
    job_id = job["job_id"]
    archive = tmp_path / "archive" / job_id
    preparation = tmp_path / "preparation"
    archive.mkdir(parents=True)
    preparation.mkdir()

    def document(root, name, value):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return {"sha256": sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}

    def frame(root, name, value):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        value.to_parquet(path)
        return {"sha256": sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}

    scores, fields, segments, calendar, quotes = signal_case()
    bench_quotes = quotes.xs("SH600000", level="instrument", drop_level=False).rename(
        index={"SH600000": "SH510300"})
    prep_files = {"quotes.parquet": frame(preparation, "quotes.parquet", quotes),
                  "benchmark-quotes.parquet": frame(preparation, "benchmark-quotes.parquet",
                                                     bench_quotes)}
    prep_pin = document(preparation, "preparation.json", {
        "dataset": {"dataset_id": "fixture"}, "calendar": calendar, "files": prep_files})
    spec = {"dataset_id": "fixture", "segments": segments,
            "preparation_sha256": prep_pin["sha256"]}
    files = {"spec.json": document(archive, "spec.json", spec),
             "scores.parquet": frame(archive, "scores.parquet", scores.to_frame()),
             "inputs/eligibility-labels.parquet": frame(
                 archive, "inputs/eligibility-labels.parquet", fields)}
    report, positions, orders, ages = account_case()
    prefix = "portfolios/test-topk_dropout/"
    files[prefix + "report.parquet"] = frame(archive, prefix + "report.parquet", report)
    complete = {"state": "COMPLETE_RESEARCH_ONLY", "segment": "test",
                "policy_id": "topk_dropout", "initial_cash": 1000.,
                "metrics": {"total_return_net": .009}}
    for name, value in {"positions.json": {"positions": positions},
                        "execution-orders.json": {"orders": orders},
                        "holding-steps.json": {"ages": ages},
                        "summary.json": complete}.items():
        files[prefix + name] = document(archive, prefix + name, value)
    prefix = "portfolios/valid-topk_dropout/"
    for name, value in {"failed-valuation.json": {"session": "2025-04-30", "cash": 123.,
                                                  "unpriced_holdings": [
                                                      {"instrument": "SH600004"}]},
                        "failed-execution-orders.json": {"orders": []},
                        "failed-decisions.json": {"decisions": []},
                        "failed-valuation-audit.json": {"days": []}}.items():
        files[prefix + name] = document(archive, prefix + name, value)
    rejected = copy.deepcopy(job["portfolios"][0])
    rejected["rejection_session"] = "2025-04-30"
    rejected["failure_artifacts"] = {
        name: files[prefix + name]["sha256"] for name in (
            "failed-valuation.json", "failed-execution-orders.json", "failed-decisions.json")}
    job["portfolios"][0] = copy.deepcopy(rejected)
    files[prefix + "rejection.json"] = document(archive, prefix + "rejection.json", rejected)
    benchmark = report.copy()
    benchmark[["return", "cost"]] = 0.
    files["market-benchmarks/test/report.parquet"] = frame(
        archive, "market-benchmarks/test/report.parquet", benchmark)
    benchmarks = {segment: {"state": "COMPLETE_RESEARCH_ONLY", "metrics": {"total_return_net": 0.}}
                  for segment in ("valid", "test")}
    joined = []
    for summary in (rejected, complete):
        b = benchmarks[summary["segment"]]
        joined.append({**summary, "market_benchmark_state": b["state"],
                       "market_benchmark_sha256": digest(b), "alpha": None,
                       "market_excess_total_return_net": .009 if summary is complete else None})
    result = {"run_id": "fixture-run", "model_ref": "fixture-model", "files": files,
              "portfolio_runs": joined, "market_benchmarks": benchmarks,
              "spec_sha256": digest(spec)}
    result["result_sha256"] = digest(result)
    pin = document(archive, "result.json", result)
    job.update(run_id="fixture-run", model_ref="fixture-model", prediction_rows=len(scores),
               analysis_reference={"native_result_file_sha256": pin["sha256"]})
    job["portfolios"][1]["metrics"]["total_return_net"] = .009
    job["market_benchmarks"]["test"]["metrics"]["total_return_net"] = 0.
    actual = diagnostic.analyze_archives(projection, archive.parent, preparation, reader)
    assert actual["state"] == "FROZEN_ARCHIVE_ALPHA_DIAGNOSTICS"
    assert actual["slots"][0]["metrics"] is None
    failed = actual["slots"][0]["detailed_attribution"]
    assert failed["accepted_nav"] is None
    assert failed["failure_context"]["unpriced_holdings"][0]["instrument"] == "SH600004"
    assert actual["slots"][1]["detailed_attribution"]["fees_cny"] == 1.
    assert actual["slots"][1]["detailed_attribution"]["actual_etf_net_return_recomputed"] == 0.
    # Changing a consumed physical file cannot be covered by an unchanged old result pin.
    (archive / "positions.json").write_text("unused")
    (archive / "portfolios/test-topk_dropout/positions.json").write_text("{}")
    with pytest.raises(ValueError, match="INPUT_CHANGED_AFTER_ANALYSIS"):
        reader.recheck()


def test_original_benchmark_join_rejects_unknown_fields_and_changed_finance():
    summary = {"state": "COMPLETE_RESEARCH_ONLY", "metrics": {"total_return_net": .02}}
    benchmark = {"state": "COMPLETE_RESEARCH_ONLY", "metrics": {"total_return_net": .01}}
    joined = {**summary, "market_benchmark_state": benchmark["state"],
              "market_benchmark_sha256": digest(benchmark), "alpha": None,
              "market_excess_total_return_net": .01}
    diagnostic.verify_portfolio_join(summary, joined, benchmark)
    with pytest.raises(ValueError, match="ORIGINAL_PORTFOLIO_BENCHMARK_JOIN"):
        diagnostic.verify_portfolio_join(summary, {**joined, "unknown": True}, benchmark)
    with pytest.raises(ValueError, match="ORIGINAL_PORTFOLIO_BENCHMARK_JOIN"):
        diagnostic.verify_portfolio_join(summary, {**joined, "metrics": {"total_return_net": 0.}}, benchmark)
