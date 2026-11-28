"""Deny-only source and real Qlib execution checks on labelled synthetic inputs."""
from copy import deepcopy
from datetime import datetime
import json

import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.contract import digest
from qtrade.research.personal.regulatory_risk import (
    MODE, SCHEMA, SPEC_SHA256, RegulatoryEvidence, RegulatoryGuard, reconcile_regulatory_risk,
)
from qtrade.research.personal.portfolio import run_personal_portfolio
from test_personal_cninfo_sources import query_bundle, repin
from test_personal_observed_sources import files, write_json
from test_personal_native_execution import market as market, native as native, exchange_for, order, start

ISSUER = "合成测试发行人"
QUOTE = ISSUER + "可能触及重大违法强制退市情形。"


def regulatory_bundle(tmp_path, day="2024-01-02", code="SH600000", *, captured_at=None):
    root = tmp_path / "regulatory-source"
    root.mkdir()
    publication, manifest, query, receipts = query_bundle(root)
    entry = manifest["entries"][0]
    url = "https://static.cninfo.com.cn/finalpage/" + day + "/1234567890.PDF"
    entry.update(stock_code=code[2:], notice_url=url)
    query["announcements"][0].update(secCode=code[2:], adjunctUrl=url.split(".com.cn/")[1],
        announcementTime=int(datetime.fromisoformat(day + "T00:00:00+08:00").timestamp() * 1000))
    receipts[0]["request_form"].update(column="sse" if code.startswith("SH") else "szse",
        searchkey=code[2:], seDate=day + "~" + day)
    receipts[1]["request_url"] = url
    receipts[1]["transport_receipt"][2] = url
    if captured_at is not None:
        for receipt in receipts:
            receipt.update(query_started_at=captured_at, system_observed_at=captured_at)
    repin(publication, manifest, query, receipts)
    text = "证券代码：" + code[2:] + "。" + QUOTE
    review = dict(schema_version="qtrade.reviewed-issuer-text.v1",
        notice_sha256=file_hash(publication.parent / "notice.pdf"),
        notice_bytes=(publication.parent / "notice.pdf").stat().st_size,
        left_pages=[text], right_pages=[text],
        extractors=[dict(name=name, version="SYNTHETIC_1") for name in ["SYNTHETIC_LEFT", "SYNTHETIC_RIGHT"]],
        identity_and_risk_regions_reviewed=True)
    regulator = dict(url="https://www.csrc.gov.cn/csrc/c100028/cfixture/content.shtml",
        title="SYNTHETIC ISSUER CASE NOT GENERAL POLICY", contentHtml="<p>" + QUOTE + "</p>",
        publishedTimeStr=day + " 00:00:00")
    write_json(root / "review.json", review)
    write_json(root / "regulator.json", regulator)
    value = dict(schema_version=SCHEMA, purpose=MODE, material_kind="LABELLED_SYNTHETIC_FIXTURE",
        research_spec_sha256=SPEC_SHA256,
        publication_evidence=dict(root="query-publication", sha256=file_hash(publication)),
        files=files(root, ["review.json", "regulator.json"]), events=[dict(event_id="synthetic-issuer-risk",
            instrument=code, publication_id="issuer-date", issuer_name=ISSUER,
            semantics="PRELIMINARY_MAJOR_ILLEGAL_DELISTING_RISK", issuer_text_source="review.json",
            regulator_source="regulator.json", regulator_kind="ISSUER_PRELIMINARY_DELISTING_RISK",
            issuer_risk_quote=QUOTE, regulator_risk_quote=QUOTE)])
    path = root / "regulatory-risk-evidence.json"
    write_json(path, value)
    return path, value, review, regulator


def load(path):
    return RegulatoryEvidence(path.parent, file_hash(path))


def reseal(path, value, review, regulator):
    write_json(path.parent / "review.json", review)
    write_json(path.parent / "regulator.json", regulator)
    value["files"] = files(path.parent, ["review.json", "regulator.json"])
    write_json(path, value)


def test_bound_notice_uses_prior_session_end_and_never_infers_intraday_or_expiry(tmp_path):
    path, _, _, _ = regulatory_bundle(tmp_path, day="2024-01-03")
    evidence = load(path)
    days = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    guard = RegulatoryGuard(evidence, days, days[1:])
    assert not guard.check("SH600000", days[1], "DIRECT_BUY")["blocked"]
    assert guard.check("SH600000", days[2], "DIRECT_BUY")["event_ids"] == ["synthetic-issuer-risk"]
    assert guard.check("SH600000", days[3], "DIRECT_BUY")["blocked"]
    clear = guard.check("SH600001", days[3], "DIRECT_BUY")
    assert clear["state"].endswith("NOT_CLEARANCE") and not clear["blocked"]
    assert evidence.descriptor()["historical_pit_certified"] is False
    assert evidence.events[0].available_by == "2024-01-03T23:59:59.999999+08:00"


@pytest.mark.parametrize("semantics,kind,clause", [
    ("CONFIRMED_MAJOR_ILLEGAL_DELISTING_OR_PROCEDURE", "ISSUER_CONFIRMED_DELISTING_OR_PROCEDURE", "已触及重大违法强制退市情形。"),
    ("CONFIRMED_MAJOR_ILLEGAL_DELISTING_OR_PROCEDURE", "MULTI_ISSUER_CONFIRMED_DELISTING", "已触及重大违法强制退市情形。"),
    ("ISSUANCE_FRAUD_DELISTING_PROCEDURE", "ISSUER_CONFIRMED_DELISTING_OR_PROCEDURE", "因欺诈发行已启动退市程序。"),
])
def test_each_qualifying_semantic_class_requires_a_subject_bound_positive_clause(tmp_path, semantics, kind, clause):
    path, value, review, regulator = regulatory_bundle(tmp_path)
    quote = ISSUER + clause
    review["left_pages"] = review["right_pages"] = ["证券代码：600000。" + quote]
    regulator["contentHtml"] = "<p>" + quote + "</p>"
    value["events"][0].update(semantics=semantics, regulator_kind=kind, issuer_risk_quote=quote, regulator_risk_quote=quote)
    reseal(path, value, review, regulator)
    assert load(path).events[0].semantics == semantics


def test_conditional_warning_cannot_be_upgraded_to_confirmed_procedure(tmp_path):
    path, value, review, regulator = regulatory_bundle(tmp_path)
    quote = "如根据正式结论，" + ISSUER + "触及重大违法强制退市情形，公司股票将被终止上市。"
    review["left_pages"] = review["right_pages"] = ["证券代码：600000。" + quote]
    regulator["contentHtml"] = "<p>" + quote + "</p>"
    value["events"][0].update(semantics="CONFIRMED_MAJOR_ILLEGAL_DELISTING_OR_PROCEDURE",
        regulator_kind="ISSUER_CONFIRMED_DELISTING_OR_PROCEDURE", issuer_risk_quote=quote, regulator_risk_quote=quote)
    reseal(path, value, review, regulator)
    with pytest.raises(ValueError, match="CONDITIONAL_IS_NOT_CONFIRMED"): load(path)


@pytest.mark.parametrize("change", ["wrong_security", "postal_code", "general_policy", "negative_crop",
    "uncertain_as_confirmed", "late_corroboration", "wrong_subject", "unreviewed", "different_decoders",
    "unequal_text", "wrong_pdf", "foreign_regulator", "old_spec", "extra_field", "nonmainboard"])
def test_keyword_or_unbound_identity_clock_text_and_policy_cannot_grant_a_risk_event(tmp_path, change):
    path, value, review, regulator = regulatory_bundle(tmp_path)
    event = value["events"][0]
    if change == "wrong_security": event["instrument"] = "SH600001"
    elif change == "postal_code": review["left_pages"] = review["right_pages"] = ["邮政编码：600000。" + QUOTE]
    elif change == "general_policy": regulator["contentHtml"] = "<p>一般上市公司可能触及重大违法强制退市情形。</p>"
    elif change == "negative_crop":
        review["left_pages"] = review["right_pages"] = ["证券代码：600000。" + ISSUER + "不可能触及重大违法强制退市情形。"]
        event["issuer_risk_quote"] = "可能触及重大违法强制退市情形。"
    elif change == "uncertain_as_confirmed": event["semantics"] = "CONFIRMED_MAJOR_ILLEGAL_DELISTING_OR_PROCEDURE"
    elif change == "late_corroboration": regulator["publishedTimeStr"] = "2024-01-03 00:00:00"
    elif change == "wrong_subject": event["issuer_name"] = "另一个发行人"
    elif change == "unreviewed": review["identity_and_risk_regions_reviewed"] = False
    elif change == "different_decoders": value["material_kind"] = "MANUALLY_REVIEWED_ACTUAL_ORIGINALS"
    elif change == "unequal_text": review["right_pages"] = ["different"]
    elif change == "wrong_pdf": review["notice_sha256"] = "0" * 64
    elif change == "foreign_regulator": regulator["url"] = "https://other.example/csrc/cfixture/content.shtml"
    elif change == "old_spec": value["research_spec_sha256"] = "0" * 64
    elif change == "extra_field": value["personal_economic_admission"] = True
    else: event["instrument"] = "SZ300000"
    reseal(path, value, review, regulator)
    with pytest.raises(ValueError): load(path)


@pytest.mark.parametrize("target", ["manifest", "review", "pdf", "query", "mutable_object"])
def test_original_bytes_or_loaded_facts_changed_after_binding_reject_before_use(tmp_path, target):
    path, _, _, _ = regulatory_bundle(tmp_path)
    evidence = load(path)
    guard = RegulatoryGuard(evidence, ["2024-01-02", "2024-01-03"], ["2024-01-03"])
    targets = {"manifest": path, "review": path.parent / "review.json",
        "pdf": path.parent / "query-publication/notice.pdf", "query": path.parent / "query-publication/query.json"}
    if target == "mutable_object": evidence.files["review.json"]["sha256"] = "0" * 64
    else:
        with targets[target].open("ab") as stream: stream.write(b" ")
    with pytest.raises(ValueError): guard.check("SH600000", "2024-01-03", "DIRECT_BUY")


def run_case(case, output, evidence=None):
    from dataclasses import replace
    from test_personal_contract import software_contract
    from qtrade.research.personal.exchange import native_source_fingerprint
    contract = replace(software_contract(), native_source_sha256=native_source_fingerprint())
    return run_personal_portfolio(provider_root=case.provider, calendar=case.sessions,
        execution_sessions=case.sessions[1:16], instruments=case.codes, quotes=case.quotes, scores=case.scores,
        eligibility=case.eligibility, themes=case.themes, contract=contract, output=output,
        regulatory_evidence=evidence)


def test_actual_native_candidate_filter_precedes_topk_and_backfills_without_changing_rank_scores(tmp_path, market):
    case = market()
    path, _, _, _ = regulatory_bundle(tmp_path)
    output = tmp_path / "native-guarded"
    result = run_case(case, output, load(path))
    decision = json.loads((output / "decisions.json").read_text())["decisions"][0]
    assert decision["score_selected_before_affordability"] == case.codes[1:6]
    assert any(r["instrument"] == case.codes[0] and r["reason"] == "REGULATORY_RISK_NEW_BUY" for r in decision["exclusions"])
    orders = json.loads((output / "execution-orders.json").read_text())["orders"]
    assert any(r["direction"] == 1 and r["raw_shares"] > 0 for r in orders)
    assert not any(r["direction"] == 1 and r["instrument"] == case.codes[0] for r in orders)
    assert result["regulatory_checks_reconciled"] is True
    assert result["personal_economic_admission"] is result["historical_pit_certified"] is False
    receipt = json.loads((output / "regulatory-risk-reconciliation.json").read_text())
    assert receipt["native_fill_checks"] > 0 and receipt["candidate_checks"] > 0


def test_native_late_notice_does_not_remove_old_fill_force_sale_or_release_fifo_and_slot(tmp_path, market):
    case = market()
    # Hold the same original ranking so the new rule cannot hide an invented exit
    # behind an independently changed signal. Fifteen days precede normal expiry.
    case.scores.iloc[:] = [20 - int(code[-1]) for _, code in case.scores.index]
    path, _, _, _ = regulatory_bundle(tmp_path, day=case.sessions[2])
    baseline, guarded = tmp_path / "baseline", tmp_path / "guarded"
    run_case(case, baseline)
    run_case(case, guarded, load(path))
    for name in ["positions.json", "fifo.json", "report.parquet", "accounting.json"]:
        assert (baseline / name).read_bytes() == (guarded / name).read_bytes()
    decisions = json.loads((guarded / "decisions.json").read_text())["decisions"]
    assert any(case.codes[0] in d["held_names"] and any(c["blocked"] for c in d["regulatory_checks"]) for d in decisions)
    final = json.loads((guarded / "fifo.json").read_text())["right_censored"]
    assert any(row["instrument"] == case.codes[0] for row in final)


def test_direct_native_buy_and_unbound_base_entry_cannot_bypass_denial_or_mutate_cash(tmp_path, market, native):
    from collections import defaultdict
    from qlib.backtest.exchange import Exchange
    case = market()
    path, _, _, _ = regulatory_bundle(tmp_path)
    guard = RegulatoryGuard(load(path), case.sessions, case.sessions[1:])
    exchange, position, _ = exchange_for(case, native)
    exchange.regulatory_guard = guard
    start(exchange, case, position, 1)
    before = deepcopy(position.position)
    buy = order(case, offset=1)
    assert exchange.deal_order(buy, position=position)[:2] == (0, 0)
    assert exchange.events[-1]["rejection"] == "REGULATORY_RISK_NEW_BUY"
    assert exchange.events[-1]["raw_shares"] == 0 and exchange.events[-1]["fee"] == 0
    assert position.position == before and not exchange.reservations and not exchange.ledger.names()
    bypass = order(case, offset=1, raw=200)
    assert Exchange.deal_order(exchange, bypass, position=position, dealt_order_amount=defaultdict(float))[:2] == (0, 0)
    assert position.position == before and bypass.deal_amount == 0
    assert any(c["phase"] == "NATIVE_FILL" and c["blocked"] for c in guard.checks)


def test_existing_native_held_raw_shares_and_age_remain_and_only_additions_are_blocked(tmp_path, market, native):
    case = market()
    path, _, _, _ = regulatory_bundle(tmp_path, day=case.sessions[1])
    exchange, position, _ = exchange_for(case, native)
    exchange.regulatory_guard = RegulatoryGuard(load(path), case.sessions, case.sessions[1:])
    start(exchange, case, position, 1)
    assert exchange.deal_order(order(case, offset=1, raw=300), position=position)[0] == 3000
    lots = deepcopy(exchange.ledger.lots)
    start(exchange, case, position, 2)
    cash = position.get_cash()
    assert exchange.deal_order(order(case, offset=2), position=position)[:2] == (0, 0)
    assert exchange.ledger.lots == lots and exchange.ledger.quantity(case.codes[0]) == 300
    assert position.get_cash() == cash and case.codes[0] in exchange.ledger.names()
    # A genuine subsequent legal sale still follows native T+1 and FIFO.
    assert exchange.deal_order(order(case, offset=2, direction=0, raw=300), position=position)[0] == 3000
    assert exchange.ledger.closed[0]["sessions"] == 1


@pytest.mark.parametrize("change", ["clock", "coverage", "blocked_selection", "missing_direct", "forged_receipt"])
def test_independent_replay_rejects_consistently_resealed_guard_logs_or_removed_checks(tmp_path, market, change):
    case = market()
    path, _, _, _ = regulatory_bundle(tmp_path)
    evidence = load(path)
    output = tmp_path / "tampered"
    run_case(case, output, evidence)
    audit = json.loads((output / "regulatory-risk-audit.json").read_text())
    decisions = json.loads((output / "decisions.json").read_text())
    orders = json.loads((output / "execution-orders.json").read_text())
    if change == "clock": audit["checks"][0]["decision_cutoff"] = case.sessions[1] + "T23:59:59.999999+08:00"
    elif change == "coverage": decisions["decisions"][0]["regulatory_checks"].pop()
    elif change == "blocked_selection": decisions["decisions"][0]["score_selected_before_affordability"].append(case.codes[0])
    elif change == "missing_direct": orders["orders"][0].pop("regulatory_check")
    else: audit["checks"][0].update(blocked=False, event_ids=[])
    audit["regulatory_audit_id"] = digest({k: v for k, v in audit.items() if k != "regulatory_audit_id"})
    write_json(output / "regulatory-risk-audit.json", audit)
    write_json(output / "decisions.json", decisions)
    write_json(output / "execution-orders.json", orders)
    with pytest.raises(ValueError): reconcile_regulatory_risk(output, evidence, case.sessions, case.sessions[1:16])
