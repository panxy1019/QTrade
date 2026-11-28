"""Exact source, raw-share and cash entitlement checks; all data are synthetic."""

from copy import deepcopy
import json

import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.corporate_actions import ActionEvidence, EntitlementBook

DAYS = ["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06"]
BASIS = "RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES"


def cash_event(**changes):
    return dict(event_id="dividend-1", instrument="SH600000", action_type="CASH_DIVIDEND",
        record_session=DAYS[0], ex_session=DAYS[1], credit_session=DAYS[3], tradable_session=None,
        share_multiplier_numerator=None, share_multiplier_denominator=None,
        gross_cash_per_raw_share="1", tax_per_raw_share_scenario="0.20",
        first_public_at="2026-10-29T16:00:00+08:00", vendor_published_at="2026-10-29T16:01:00+08:00",
        system_observed_at="2026-10-29T16:02:00+08:00", source="announcement.txt") | changes


def bonus_event(**changes):
    return cash_event(action_type="BONUS_SHARES", event_id="bonus-1", credit_session=DAYS[2],
        tradable_session=DAYS[3], share_multiplier_numerator=3, share_multiplier_denominator=2,
        gross_cash_per_raw_share=None, tax_per_raw_share_scenario=None) | changes


def bundle(tmp_path, events):
    root = tmp_path / "action-evidence"
    root.mkdir()
    original = root / "announcement.txt"
    original.write_text("SYNTHETIC_ANNOUNCEMENT_NOT_REAL_CORPORATE_ACTION_EVIDENCE")
    value = dict(schema_version="qtrade.personal-corporate-actions.v1", purpose="SOFTWARE_VALIDATION_ONLY",
        price_basis=BASIS, tax_policy="EXPLICIT_PER_EVENT_RESEARCH_SCENARIO_NOT_PERSONAL_TAX_VERIFICATION",
        files={"announcement.txt": {"bytes": original.stat().st_size, "sha256": file_hash(original)}}, events=events)
    path = root / "corporate-actions.json"
    path.write_text(json.dumps(value))
    evidence = ActionEvidence(root, file_hash(path), DAYS)
    return EntitlementBook(evidence, DAYS, price_basis=BASIS)


def test_cash_entitlement_survives_sale_and_cash_is_unavailable_until_pay_day(tmp_path):
    book = bundle(tmp_path, [cash_event()])
    assert book.begin_session(DAYS[0])["cash_credit_cny"] == "0.00"
    book.record_close(DAYS[0], {"SH600000": 100})
    for day in DAYS[1:3]:
        assert book.begin_session(day)["cash_credit_cny"] == "0.00"
        assert book.unpaid_cash_claims(day)["net_receivable_cny"] == "80.00"
        assert book.unpaid_cash_claims(day)["available_for_buying"] is False
        book.record_close(day, {})  # Original100 shares sold; entitlement remains.
    credit = book.begin_session(DAYS[3])
    assert book.unpaid_cash_claims(DAYS[3])["net_receivable_cny"] == "0.00"
    assert credit["cash_credit_cny"] == "80.00" and credit["raw_share_credits"] == {}
    assert credit["entries"][0]["gross_cash_cny"] == "100.00"
    assert credit["entries"][0]["tax_scenario_cny"] == "20.00"
    check = book.reconcile_credit(DAYS[3], before_cash="29900", after_cash="29980",
        before_holdings={}, after_holdings={})
    assert check["cash_and_shares_reconciled"] and not check["personal_economic_admission"]
    with pytest.raises(ValueError, match="CASH_RECONCILIATION"):
        book.reconcile_credit(DAYS[3], before_cash="29900", after_cash="30000",
            before_holdings={}, after_holdings={})


def test_bonus_record_credits_exact_odd_shares_and_unlocks_on_declared_session(tmp_path):
    book = bundle(tmp_path, [bonus_event()])
    book.begin_session(DAYS[0]); book.record_close(DAYS[0], {"SH600000": 100})
    assert book.pending_entitlement_names(DAYS[0]) == {"SH600000"}
    book.begin_session(DAYS[1]); book.record_close(DAYS[1], {})
    credit = book.begin_session(DAYS[2])
    assert credit["raw_share_credits"] == {"SH600000": 50}
    assert book.locked_bonus_shares(DAYS[2]) == {"SH600000": 50}
    assert book.locked_bonus_shares(DAYS[3]) == {}
    check = book.reconcile_credit(DAYS[2], before_cash="30000", after_cash="30000",
        before_holdings={}, after_holdings={"SH600000": 50})
    assert check["native_settlement_integration_implemented"] is False
    assert book.pending_entitlement_names(DAYS[2]) == set()


def test_share_reconciliation_preserves_existing_positions_and_blocks_sixth_name(tmp_path):
    book = bundle(tmp_path, [bonus_event()])
    book.begin_session(DAYS[0]); book.record_close(DAYS[0], {"SH600000": 100})
    book.begin_session(DAYS[1]); book.record_close(DAYS[1], {})
    book.begin_session(DAYS[2])
    five = {f"SH60000{i}": 100 for i in range(1,6)}
    with pytest.raises(ValueError, match="NAME_LIMIT"):
        book.reconcile_credit(DAYS[2], before_cash="0", after_cash="0",
            before_holdings=five, after_holdings={**five, "SH600000": 50})


def test_fractional_bonus_requires_allotment_evidence_no_rounding_or_state_mutation(tmp_path):
    book = bundle(tmp_path, [bonus_event()])
    book.begin_session(DAYS[0]); book.record_close(DAYS[0], {"SH600000": 101})
    book.begin_session(DAYS[1]); book.record_close(DAYS[1], {})
    before = deepcopy((book.credited, book.opened, book.credits))
    with pytest.raises(ValueError, match="FRACTIONAL_ALLOTMENT"):
        book.begin_session(DAYS[2])
    assert before == (book.credited, book.opened, book.credits)


def test_hfq_total_return_cannot_receive_separate_cash_or_factor_inferred_bonus(tmp_path):
    book = bundle(tmp_path, [cash_event()])
    with pytest.raises(ValueError, match="DOUBLE_COUNT_PRICE_BASIS"):
        EntitlementBook(book.evidence, DAYS, price_basis="HFQ_ADJUSTED_TOTAL_RETURN")
    with pytest.raises(TypeError):
        cash_event_record = dict(cash_event(), inferred_factor=2)
        from qtrade.research.personal.corporate_actions import Action
        Action(**cash_event_record)


@pytest.mark.parametrize("change", [dict(tax_per_raw_share_scenario=None),dict(tax_per_raw_share_scenario="1.01"),
    dict(system_observed_at="2026-11-02T16:00:00+08:00"),dict(system_observed_at="2026-10-29T16:02:00"),
    dict(credit_session="2026-11-07"),dict(action_type="RIGHTS_OFFERING"),dict(ex_session=DAYS[0]),
    dict(source="unknown.txt")])
def test_unknown_tax_dates_action_types_or_sources_reject(tmp_path, change):
    with pytest.raises(ValueError):
        bundle(tmp_path, [cash_event(**change)])


def test_replay_missing_record_and_skipped_credit_reject(tmp_path):
    book = bundle(tmp_path, [cash_event()])
    with pytest.raises(ValueError, match="RECORD_CLOSE_MISSING"):
        book.begin_session(DAYS[1])
    book.begin_session(DAYS[0]); book.record_close(DAYS[0], {"SH600000": 100})
    with pytest.raises(ValueError, match="REPLAY"):
        book.record_close(DAYS[0], {})
    with pytest.raises(ValueError, match="SKIPPED_CREDIT"):
        book.begin_session(DAYS[4])
    book.begin_session(DAYS[3])
    with pytest.raises(ValueError, match="REPLAY"):
        book.begin_session(DAYS[3])


def test_source_tampering_between_record_and_credit_fails(tmp_path):
    book = bundle(tmp_path, [cash_event()])
    book.begin_session(DAYS[0]); book.record_close(DAYS[0], {"SH600000": 100})
    (book.evidence.root/"announcement.txt").write_text("changed")
    with pytest.raises(ValueError):
        book.begin_session(DAYS[1])
