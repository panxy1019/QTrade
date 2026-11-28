import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

from scripts.audit_qlib_history_and_heads_20261106 import evaluate_head


def test_missing_future_label_never_replaces_a_score_selected_member():
    row=evaluate_head(['A','B','C'],{'B':.1,'C':9.0},set(),2)
    assert row['members']==['A','B'] and row['evaluated']==1
    assert row['head_mean']==.1


def test_new_and_retained_use_recorded_prior_decision_members():
    row=evaluate_head(['B','C','D'],{'B':.2,'C':-.1,'D':.9},{'A','B'},2)
    assert row['new_selected']==1 and row['new_mean']==-.1 and row['retained_mean']==.2
