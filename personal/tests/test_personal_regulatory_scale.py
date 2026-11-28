"""Full mainboard-sized traces exercise the runtime/source size boundary."""
from datetime import date, timedelta
import json

import pytest

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.regulatory_risk import RegulatoryEvidence, RegulatoryGuard, reconcile_regulatory_risk
from test_personal_regulatory_risk import regulatory_bundle


def test_full_mainboard_candidate_audit_above_source_size_limit_reconciles(tmp_path):
    path, _, _, _ = regulatory_bundle(tmp_path)
    evidence = RegulatoryEvidence(path.parent, file_hash(path))
    # These are declared synthetic session clocks and securities, not a claim
    # that these codes/dates are an actual historical listing/calendar panel.
    calendar = [str(date(2024, 1, 2) + timedelta(days=i)) for i in range(101)]
    codes = [f"SH{prefix}{suffix:03d}" for prefix in [600, 601, 603] for suffix in range(1000)][:2759]
    guard = RegulatoryGuard(evidence, calendar, calendar[1:])
    decisions = []
    for offset, session in enumerate(calendar[1:]):
        batch = guard.candidates(codes, session) if offset % 5 == 0 else []
        decisions.append(dict(session=session, held_names=[], regulatory_guard_id=guard.identity,
            regulatory_ranked_mainboard_candidates=codes if batch else [], regulatory_checks=batch,
            score_selected_before_affordability=codes[1:6] if batch else []))
    for name, value in [("regulatory-risk-audit.json", guard.report()),
                        ("decisions.json", {"decisions": decisions}), ("execution-orders.json", {"orders": []})]:
        (tmp_path / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    assert (tmp_path / "regulatory-risk-audit.json").stat().st_size > 16 * 1024**2
    assert (tmp_path / "decisions.json").stat().st_size > 16 * 1024**2
    checked = reconcile_regulatory_risk(tmp_path, evidence, calendar, calendar[1:])
    assert checked["candidate_checks"] == 20 * 2759
    assert checked["independent_source_clocks_and_buy_constraints_reconciled"] is True
    assert checked["personal_economic_admission"] is False


def test_larger_runtime_audit_allowance_does_not_expand_external_source_document_limit(tmp_path):
    path, _, _, _ = regulatory_bundle(tmp_path)
    with path.open("ab") as stream:
        stream.write(b" " * (16 * 1024**2))
    with pytest.raises(ValueError, match="REGULATORY_INPUT_SIZE"):
        RegulatoryEvidence(path.parent, file_hash(path))
