from copy import copy
from datetime import datetime
from hashlib import sha256
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from forward_day_input_pins import day_validation_inputs, load_calendar_proof, paired_frozen_inputs
from prove_forward_calendar import APPROVAL_SCHEMA, BASE_FILE, PROOF_FILE, json_bytes, prove
from qtrade.research.personal.account_scope import flat_account_view
from qtrade.research.personal.contract import digest
from qtrade.research.personal.corporate_actions import ActionEvidence
from qtrade.research.personal.observed_sources import METHOD, MODE
from qtrade.research.personal_p3_paper import _frozen_inputs


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json_bytes(value)
    path.write_bytes(data)
    return sha256(data).hexdigest()


@pytest.fixture
def calendars(tmp_path):
    official_hosts = ["https://www.sse.com.cn/test-only", "https://www.szse.cn/test-only"]
    seed = {
        "valid_from": "2025-12-26", "valid_through": "2025-12-31",
        "timezone": "Asia/Shanghai", "sources": official_hosts,
        "weekday_closures": [], "limitation": "SYNTHETIC TEST ONLY",
    }
    base = tmp_path / "seed-input" / BASE_FILE
    base_pin = write(base, seed)
    old = tmp_path / "seed-proof"
    prove(base, base_pin, old, synthetic=True)
    prior = old / PROOF_FILE
    prior_pin = sha256(prior.read_bytes()).hexdigest()
    extension = tmp_path / "append-input" / BASE_FILE
    next_pin = write(extension, {
        **seed, "valid_through": "2026-01-09", "weekday_closures": ["2026-01-01", "2026-01-02"],
    })
    notices = []
    for exchange, url in zip(("SSE", "SZSE"), official_hosts, strict=True):
        notice = extension.parent / f"{exchange}-synthetic.json"
        notice_pin = write(notice, {"kind": "SYNTHETIC TEST ONLY", "exchange": exchange})
        notices.append({"exchange": exchange, "url": url, "document": notice.name,
                        "sha256": notice_pin, "observed_at": "2025-12-30T09:00:00+08:00"})
    approval = extension.parent / "approval.json"
    approval_pin = write(approval, {
        "schema_version": APPROVAL_SCHEMA, "evidence_kind": "SYNTHETIC", "state": "APPROVED",
        "approval_id": "synthetic-extension", "base_calendar_sha256": base_pin,
        "extended_calendar_sha256": next_pin, "append_from": "2026-01-01", "append_through": "2026-01-09",
        "approved_at": "2025-12-30T10:00:00+08:00", "official_notices": notices,
    })
    new = tmp_path / "append-proof"
    prove(old / BASE_FILE, base_pin, new, extension=extension, approval=approval,
          approval_pin=approval_pin, prior_proof=prior, prior_proof_pin=prior_pin,
          synthetic=True, now=datetime.fromisoformat("2025-12-30T11:00:00+08:00"))
    new_path = new / PROOF_FILE
    return prior, prior_pin, new_path, sha256(new_path.read_bytes()).hexdigest()


def event(event_id, record, ex, credit, *, gross="0.1", tax="0.02"):
    return {
        "event_id": event_id, "instrument": "SH600929", "action_type": "CASH_DIVIDEND",
        "record_session": record, "ex_session": ex, "credit_session": credit,
        "tradable_session": None, "share_multiplier_numerator": None, "share_multiplier_denominator": None,
        "gross_cash_per_raw_share": gross, "tax_per_raw_share_scenario": tax,
        "first_public_at": "2025-12-26T09:00:00+08:00", "vendor_published_at": "2025-12-26T09:01:00+08:00",
        "system_observed_at": "2025-12-26T09:02:00+08:00", "source": f"{event_id}.json",
    }


def arguments(root, calendar, end, events):
    axis = list(calendar.sessions)
    quote_dates = axis[:axis.index(end) + 1]
    days = quote_dates[1:]
    files, references = {}, []
    for row in events:
        name = row["source"]
        source = root / name
        name_pin = write(source, {"kind": "SYNTHETIC TEST ONLY", "terms": row})
        files[name] = {"sha256": name_pin, "bytes": source.stat().st_size}
        references.append({
            "reference_id": row["event_id"] + "-reference", "event_ids": [row["event_id"]],
            "basis": "SOURCE_EXPLICIT_DISTRIBUTION_INPUTS_PER_TOTAL_ISSUED_SHARE",
            "participating_raw_shares": 100, "total_issued_raw_shares": 100,
            "cash_per_total_issued_share": row["gross_cash_per_raw_share"], "share_multiplier": "1",
            "coefficient_rounding": "HALF_UP_DECIMAL_PLACES", "coefficient_decimal_places": 3,
            "reference_price_rounding": "HALF_UP_FEN", "source": name,
        })
    pin = write(root / "corporate-actions.json", {
        "schema_version": "qtrade.personal-corporate-actions.v3", "purpose": "SOFTWARE_VALIDATION_ONLY",
        "price_basis": "RAW_PRICES_SEPARATE_ACTION_CASH_AND_SHARES",
        "tax_policy": "EXPLICIT_PER_EVENT_RESEARCH_SCENARIO_NOT_PERSONAL_TAX_VERIFICATION",
        "files": files, "events": events, "references": references, "distributions": [],
    })
    view = flat_account_view(ActionEvidence(root, pin, axis), axis, days)
    code = "SH600929"
    quote_rows = [{"date": day, "raw_open": "6.10", "raw_close": "6.20"} for day in quote_dates]
    source = SimpleNamespace(
        instruments=[code], offsets={day: offset for offset, day in enumerate(quote_dates)},
        read_symbol=lambda _: quote_rows,
        action_validation_input={"observer_calendar_sha256": calendar.observer_calendar_sha256,
                                 "original_document_sha256": pin, "calendar_id": digest(axis)},
    )
    index = pd.MultiIndex.from_product([[code], pd.to_datetime(quote_dates)], names=["instrument", "datetime"])
    return {
        "calendar": axis, "execution_sessions": days, "action_evidence": view, "source_controls": source,
        "quotes": pd.DataFrame({"$open": 6.1, "$close": 6.2}, index=index),
        "eligibility": {(day, code): {"eligible": True} for day in quote_dates},
    }, [{"execution_session": day, "intent_id": digest(day)} for day in days]


def test_verified_extension_preserves_earlier_days_with_pending_right(tmp_path, calendars):
    old_path, old_pin, new_path, new_pin = calendars
    old = load_calendar_proof(old_path, old_pin, synthetic=True)
    new = load_calendar_proof(new_path, new_pin, synthetic=True)
    assert new.parent_proof_sha256 == old.proof_sha256
    assert new.evidence_kind == "SYNTHETIC" and old.observer_calendar_sha256 != new.observer_calendar_sha256
    seen = event("known", "2025-12-29", "2025-12-30", "2025-12-31")
    future = event("future", "2025-12-31", "2026-01-05", "2026-01-07")
    old_args, old_intents = arguments(tmp_path / "old-actions", old, "2025-12-30", [seen])
    new_args, new_intents = arguments(tmp_path / "new-actions", new, "2026-01-05", [seen, future])
    assert _frozen_inputs(old_args, old_intents) != _frozen_inputs(new_args, old_intents)
    committed = paired_frozen_inputs(old_args, old_intents, calendar_proof=old)
    actual = paired_frozen_inputs(new_args, new_intents, calendar_proof=new, committed_pins=committed)
    assert all(actual[day] == value for day, value in committed.items())
    projections = day_validation_inputs(new, new_args["action_evidence"], new_args["execution_sessions"])
    record_close = projections["2025-12-29"]["events"]
    assert [row["terms"]["event_id"] for row in record_close] == ["known"]
    assert record_close[0]["terms"]["credit_session"] == "2025-12-31"
    assert {row["terms"]["event_id"] for row in projections["2025-12-31"]["events"]} == {"known", "future"}
    assert hasattr(new_args["source_controls"], "action_validation_input")


@pytest.mark.parametrize("change", ["action", "quote", "eligibility", "raw_row", "intent"])
def test_existing_input_changes_are_rejected(tmp_path, calendars, change):
    path, pin = calendars[:2]
    calendar = load_calendar_proof(path, pin, synthetic=True)
    known = event("known", "2025-12-29", "2025-12-30", "2025-12-31")
    native, intents = arguments(tmp_path / "old-actions", calendar, "2025-12-30", [known])
    frozen = paired_frozen_inputs(native, intents, calendar_proof=calendar)
    event_terms = {**known, "credit_session": "2025-12-30"} if change == "action" else known
    derived, retained = arguments(tmp_path / "new-actions", calendar, "2025-12-30", [event_terms])
    if change == "quote":
        derived["quotes"].loc[("SH600929", pd.Timestamp("2025-12-26")), "$open"] = 6.09
    if change == "eligibility":
        derived["eligibility"][("2025-12-26", "SH600929")] = {"eligible": False}
    if change == "raw_row":
        derived["source_controls"].read_symbol("SH600929")[0]["raw_open"] = "6.11"
    if change == "intent":
        retained[0]["intent_id"] = "changed"
    with pytest.raises(ValueError, match="PAIRED_FORWARD_COMMITTED_INPUT_CHANGED"):
        paired_frozen_inputs(derived, retained, calendar_proof=calendar, committed_pins=frozen)


def test_rejects_untrusted_or_unapproved_calendar(calendars):
    path, pin = calendars[:2]
    with pytest.raises(ValueError, match="PAIRED_FORWARD_CALENDAR_PROOF_REQUIRED"):
        load_calendar_proof(path, pin)
    with pytest.raises(ValueError, match="INPUT_SHA256_MISMATCH"):
        load_calendar_proof(path, "0" * 64, synthetic=True)
    calendar = load_calendar_proof(path, pin, synthetic=True)
    with pytest.raises(ValueError, match="PAIRED_FORWARD_APPROVED_SESSION_REQUIRED"):
        day_validation_inputs(calendar, None, ["2026-01-05"])


def test_rejects_scoped_reference_mutation_and_wrong_context(tmp_path, calendars):
    path, pin = calendars[:2]
    calendar = load_calendar_proof(path, pin, synthetic=True)
    known = event("known", "2025-12-29", "2025-12-30", "2025-12-31")
    native, intents = arguments(tmp_path / "old-actions", calendar, "2025-12-30", [known])
    with pytest.raises(ValueError, match="PAIRED_FORWARD_NATIVE_SOURCE_CONTEXT_BINDING"):
        context = native["source_controls"].action_validation_input
        native["source_controls"].action_validation_input = {**context, "original_document_sha256": "0" * 64}
        paired_frozen_inputs(native, intents, calendar_proof=calendar)
    evidence = copy(native["action_evidence"])
    evidence.references = ()
    with pytest.raises(ValueError, match="PAIRED_FORWARD_ACTION_RELATIONS_CHANGED"):
        day_validation_inputs(calendar, evidence, native["execution_sessions"])


@pytest.mark.parametrize("late", [None, "index.html", "known.json"])
def test_observed_history_requires_timely_index_and_notice(tmp_path, calendars, late):
    path, pin = calendars[:2]
    calendar = load_calendar_proof(path, pin, synthetic=True)
    known = event("known", "2025-12-29", "2025-12-30", "2025-12-31")
    seed = tmp_path / "synthetic-original"
    arguments(seed, calendar, "2025-12-29", [known])
    body = json.loads((seed / "corporate-actions.json").read_bytes())
    root = tmp_path / "synthetic-observed"
    pub = root / "publication"
    pub.mkdir(parents=True)
    notice = "known.json"
    raw_notice = (seed / notice).read_bytes()
    (root / notice).write_bytes(raw_notice)
    (pub / notice).write_bytes(raw_notice)
    (pub / "index.html").write_text(
        '<ul><li><span class="c_date">2025-12-26</span><a href="/known.json">TEST</a></li></ul>',
        encoding="utf-8",
    )
    files, captures, clocks = {}, [], {}
    for name in ("index.html", notice):
        raw = (pub / name).read_bytes()
        url = f"https://synthetic.invalid/{name}"
        clocks[name] = "2025-12-29T15:00:01+08:00" if name == late else "2025-12-29T14:00:02+08:00"
        files[name] = {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}
        captures.append({
            **files[name], "request_url": url, "path": name, "transport": "SYNTHETIC TEST ONLY",
            "query_started_at": "2025-12-29T14:00:00+08:00", "system_observed_at": clocks[name],
            "exit_code": 0, "tls_verification_disabled": False,
            "transport_receipt": ["200", "0", url, str(len(raw))],
            "historical_system_availability_proved": False, "personal_economic_admission": False,
        })
    capture = pub / "capture.json"
    files[capture.name] = {"sha256": write(capture, captures), "bytes": capture.stat().st_size}
    pub_pin = write(pub / "publication-evidence.json", {
        "schema_version": "qtrade.personal-observed-publication.v1", "purpose": MODE, "files": files,
        "entries": [{"publication_id": "known-publication", "method": METHOD, "index_source": "index.html",
                     "notice_source": notice, "capture_receipt": capture.name,
                     "index_url": "https://synthetic.invalid/index.html", "notice_url": "https://synthetic.invalid/known.json"}],
    })
    body["events"] = [{**known, "first_public_at": None, "vendor_published_at": None,
                       "system_observed_at": clocks[notice], "publication_id": "known-publication"}]
    pin = write(root / "corporate-actions.json", {
        **body, "schema_version": "qtrade.personal-corporate-actions.v4", "purpose": MODE,
        "publication_evidence": {"root": "publication", "sha256": pub_pin},
    })
    days = ["2025-12-29"]
    axis = list(calendar.sessions)
    view = flat_account_view(ActionEvidence(root, pin, axis), axis, days)
    if late is None:
        row, = day_validation_inputs(calendar, view, days)[days[0]]["events"]
        assert row["publication"]["index_observed_at"] == clocks["index.html"]
        assert row["publication"]["notice_observed_at"] == clocks[notice]
    else:
        with pytest.raises(ValueError, match="PAIRED_FORWARD_ACTION_OBSERVED_AFTER_RECORD_CLOSE:known"):
            day_validation_inputs(calendar, view, days)
