"""Regressions for the bounded factor scores, stress budget and signal clocks."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.research.personal_p4_research import (
    FACTORS,
    SOURCE_FILES,
    cash_attribution,
    common_scores,
    plan_research,
    select_stress,
    signal_diagnostics,
)


def grid(days=("2025-01-02",), codes=("SH600001", "SH600002", "SH600003", "SH600004")):
    return pd.MultiIndex.from_product([pd.to_datetime(days), codes],
                                      names=["datetime", "instrument"])


def metric(name, period, profit="2600", drawdown="0.04"):
    return dict(model_id=name, period=period, net_profit_cny=profit,
                maximum_drawdown=drawdown)


def test_common_panel_reuses_original_values_without_fit_or_label_mask():
    index = grid()
    features = pd.DataFrame({"momentum20": [0.15, 0.4, -0.1, 0.9],
                             "reversal5": [-0.3, 0.1, 0.2, 0.7]}, index=index)
    reference = pd.DataFrame({"score": [1.0, 2.0, 3.0, 4.0]}, index=index)
    scores, coverage = common_scores(features, reference)
    for name in FACTORS:
        pd.testing.assert_series_equal(scores[name]["score"],
                                       features[name].rename("score"))
    pd.testing.assert_frame_equal(scores["M4"], reference)
    assert not coverage["future_label_used_for_membership"]
    assert not coverage["reference_replay_required"]


def test_missing_either_factor_changes_all_three_panels_and_requires_reference_replay():
    index = grid()
    features = pd.DataFrame({"momentum20": [1, np.nan, 3, 4],
                             "reversal5": [4, 3, np.inf, 1]}, index=index)
    reference = pd.DataFrame({"score": [1, 2, 3, 4]}, index=index)
    scores, coverage = common_scores(features, reference)
    assert coverage["reference_replay_required"]
    assert coverage["dropped_rows"] == 2
    assert coverage["missing_by_factor"] == dict(momentum20=1, reversal5=1)
    for frame in scores.values():
        assert frame.index.tolist() == [index[0], index[3]]


def test_reference_with_unsorted_or_duplicate_rows_is_rejected():
    features = pd.DataFrame({"momentum20": [1, 2, 3, 4],
                             "reversal5": [4, 3, 2, 1]}, index=grid())
    reference = pd.DataFrame({"score": [1, 2, 3, 4]}, index=grid()[::-1])
    with pytest.raises(ValueError, match="SORTED_UNIQUE"):
        common_scores(features, reference)


@pytest.mark.parametrize("profit,valid_dd,full_dd,qualified", [
    ("2600", "0.04", "0.09", False),
    ("2600.01", "0.0400001", "0.09", False),
    ("2601", "0.04", "0.10", False),
    ("2601", "0.04", "0.099999", True),
])
def test_stress_gate_uses_strict_profit_and_full_budget_boundary(
    profit, valid_dd, full_dd, qualified,
):
    rows = [metric("M4", "valid"), metric("momentum20", "valid", profit, valid_dd),
            metric("momentum20", "continuous", profit, full_dd)]
    selected = select_stress(rows)
    assert (selected["selected_factor"] == "momentum20") is qualified
    assert selected["extra_slippage_bps_per_side"] == ([5, 10] if qualified else [])


def test_both_qualify_only_one_gets_two_stresses_and_2026_does_not_select():
    rows = [metric("M4", "valid"),
            metric("momentum20", "valid", "2700", "0.03"),
            metric("momentum20", "continuous", "-10000", "0.09"),
            metric("reversal5", "valid", "2800", "0.04"),
            metric("reversal5", "continuous", "-20000", "0.08")]
    selected = select_stress(rows)
    assert selected["selected_factor"] == "reversal5"
    assert selected["extra_slippage_bps_per_side"] == [5, 10]
    rows[3]["net_profit_cny"] = "2700"
    assert select_stress(rows)["selected_factor"] == "momentum20"


def test_incomplete_factor_never_gets_stress_budget():
    selected = select_stress([metric("M4", "valid"),
                              metric("momentum20", "valid", "99999")])
    assert selected["selected_factor"] is None
    assert all(not row["eligible"] for row in selected["candidates"])


def test_head_is_selected_before_missing_or_unmature_label_and_halt_signals_are_retained():
    index = grid()
    scores = pd.DataFrame({"score": [4.0, 3.0, 2.0, 1.0]}, index=index)
    labels = pd.DataFrame({"raw_label": [np.nan, 0.2, 0.4, 99.0],
                           "label_endpoint": pd.to_datetime(["2025-01-10"] * 4)}, index=index)
    decisions = [dict(session="2025-01-03", signal_session="2025-01-02",
                      risk_accepts_new=False)]
    rows = signal_diagnostics(scores, labels, decisions, evaluation_asof="2025-01-10")
    top3 = rows.loc[rows["top_n"] == 3].iloc[0]
    assert top3["head_evaluated"] == 2
    assert top3["head_missing_or_unmature"] == 1
    assert top3["head_mean_gross_h5"] == pytest.approx(0.3)
    assert not top3["risk_accepts_new"]
    unmature = signal_diagnostics(scores, labels, decisions, evaluation_asof="2025-01-09")
    assert unmature["head_evaluated"].eq(0).all()


def test_prior_eligibility_is_applied_before_ranking_and_year_uses_execution_clock():
    index = grid(("2025-12-31",))
    scores = pd.DataFrame({"score": [4.0, 3.0, 2.0, 1.0]}, index=index)
    labels = pd.DataFrame({"raw_label": [1, 0.1, 0.2, 0.3],
                           "label_endpoint": pd.to_datetime(["2026-01-12"] * 4)}, index=index)
    decisions = [dict(session="2026-01-05", signal_session="2025-12-31",
                      risk_accepts_new=True)]
    eligible = pd.Series([False, True, True, True], index=index)
    rows = signal_diagnostics(scores, labels, decisions, evaluation_asof="2026-01-12",
                              prior_eligible=eligible)
    prior = rows.loc[(rows["cohort"] == "PRIOR_ELIGIBLE") & (rows["top_n"] == 3)].iloc[0]
    assert prior["period"] == "test"
    assert prior["head_evaluated"] == 3
    assert prior["head_mean_gross_h5"] == pytest.approx(0.2)


def test_cash_attribution_keeps_close_trigger_and_next_decision_distinct(tmp_path: Path):
    policy = tmp_path / "S1"
    policy.mkdir()
    days = ["2026-05-15", "2026-05-18", "2026-05-19"]
    pd.DataFrame([dict(policy_id="S1", session=day, cash_fraction=value)
                  for day, value in zip(days, ["0.8", "1", "1"], strict=True)]).to_csv(
                      tmp_path / "p3_daily.csv", index=False)
    decisions = [dict(session=day, risk_accepts_new=index == 0, exclusions=[])
                 for index, day in enumerate(days)]
    risks = [dict(session=day, stop_new=True, halted=False, reason="STOP_NEW_DRAWDOWN")
             for day in days]
    for name, data in (("decisions.json", dict(decisions=decisions)),
                        ("risk.json", dict(observations=risks)),
                        ("execution-orders.json", dict(orders=[]))):
        (policy / name).write_text(json.dumps(data), encoding="utf-8")
    report = cash_attribution(tmp_path)
    assert report["first_stop_new_close"] == "2026-05-15"
    assert report["first_new_risk_blocked_decision"] == "2026-05-18"
    assert report["stop_new_closes"] == 3
    assert report["blocked_new_risk_decisions"] == 2
    assert report["trailing_all_cash_closes"] == 2


def test_plan_normal_entry_point_emits_two_same_contract_requests_and_checks_pins(tmp_path):
    from scripts.run_personal_p3_stages import sha256

    source, features = tmp_path / "source", tmp_path / "features"
    reference, preparation = tmp_path / "reference", tmp_path / "prep"
    for folder in (features, reference / "requests", reference / "paths" / "ma60" / "S1"):
        folder.mkdir(parents=True)
    for name in SOURCE_FILES:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# isolated fixture source\n", encoding="utf-8")
    frame = pd.DataFrame({"momentum20": [1.0, 2.0, 3.0, 4.0],
                          "reversal5": [4.0, 3.0, 2.0, 1.0]}, index=grid())
    native = features / "native9.parquet"
    frame.to_parquet(native)
    labels = features / "labels.parquet"
    pd.DataFrame({"raw_label": [np.nan] * 4}, index=grid()).to_parquet(labels)
    prediction = features / "M4.parquet"
    frame[["momentum20"]].rename(columns={"momentum20": "score"}).to_parquet(prediction)
    actions = dict(root=str(tmp_path / "actions"), sha256="a" * 64)
    actions_descriptor = tmp_path / "actions-descriptor.json"
    actions_descriptor.write_text(json.dumps(actions), encoding="utf-8")
    # Dates and account metadata are synthetic plan fixtures. No market replay occurs.
    sessions = pd.bdate_range("2025-01-02", periods=439).strftime("%Y-%m-%d").tolist()
    sessions.append("2026-10-29")
    request = dict(model_id="M4", policy_ids=["S1"], market_filter=True,
                   unknown_bucket_cap="0.50", execution_sessions=sessions,
                   corporate_actions=actions, preparation_root=str(preparation),
                   preparation_sha256="b" * 64, prediction_path=str(prediction),
                   prediction_sha256=sha256(prediction),
                   readiness_path=str(tmp_path / "p2" / "basis"))
    request_path = reference / "requests" / "ma60.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    receipt = dict(files={"native9.parquet": sha256(native), "labels.parquet": sha256(labels)},
                   parent_inputs_sha256={str(preparation / "market-preparation.json"): "b" * 64})
    (features / "features.json").write_text(json.dumps(receipt), encoding="utf-8")
    contract = dict(initial_cash_cny="30000", max_positive_positions=3, rebalance_sessions=10,
                    risk=dict(warning_drawdown="0.05", stop_new_drawdown="0.07",
                              halt_drawdown="0.08", drawdown_budget="0.10"),
                    risk_high_water_reset=False, live_trading_enabled=False)
    (reference / "paths" / "ma60" / "S1" / "contract.json").write_text(
        json.dumps(contract), encoding="utf-8")
    (reference / "paths" / "ma60" / "acceptance.json").write_text("{}", encoding="utf-8")
    output = tmp_path / "research"
    plan = plan_research(source=source, qpy=Path(sys.executable), features_path=native,
                         reference_root=reference, actions_descriptor=actions_descriptor,
                         output=output)
    assert plan["actual_fit_count"] == 0
    assert plan["new_base_economic_paths"] == 2
    assert [row["name"] for row in plan["base_jobs"]] == list(FACTORS)
    for name in FACTORS:
        actual = json.loads((output / "requests" / (name + ".json")).read_text())
        differences = {key for key in actual if actual[key] != request.get(key)}
        assert differences <= {"model_id", "prediction_path", "prediction_sha256",
                               "source_cache_max_symbols"}
        assert {"model_id", "prediction_path", "source_cache_max_symbols"} <= differences
        assert actual["prediction_sha256"] == sha256(Path(actual["prediction_path"]))
        assert actual["source_cache_max_symbols"] == 128
    native.write_bytes(b"changed input")
    with pytest.raises(ValueError, match="NATIVE9_FEATURE_PIN"):
        plan_research(source=source, qpy=Path(sys.executable), features_path=native,
                      reference_root=reference, actions_descriptor=actions_descriptor,
                      output=tmp_path / "next")
