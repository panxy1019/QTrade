from __future__ import annotations

import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

from contextlib import nullcontext

import pytest

from scripts import reconcile_unified_daily_committed_v1 as reconciliation
from scripts.recover_unified_daily_owner_v2 import load_helper
from tests.test_unified_daily_recovery_v2 import FROZEN


def exited():
    return {"name": "qtrade-unified-daily", "group": "qtrade-unified-daily", "pid": 0,
            "state": 100, "statename": "Exited", "exitstatus": 0, "spawnerr": ""}


@pytest.mark.parametrize("change", [None, {"pid": 42}, {"state": 20, "statename": "Running"},
                                    {"exitstatus": 1}, {"statename": "Unknown"},
                                    {"spawnerr": "unexpected"}])
def test_exact_exited_zero_is_required(change):
    helper = load_helper(FROZEN)
    value = exited() | (change or {})
    if change is None:
        assert reconciliation.terminal_target(helper, value) == exited()
    else:
        with pytest.raises(ValueError, match="QUIESCENT_EXITED"):
            reconciliation.terminal_target(helper, value)


def test_only_named_group_reloads_without_state_writes_or_budget_reset(tmp_path, monkeypatch):
    helper = load_helper(FROZEN)
    calls, others = [], {"code-server": 79, "jupyterlab": 80, "tensorboard": 78}

    class RPC:
        def __init__(self):
            self.supervisor = self
            self.visible, self.started = True, False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def getProcessInfo(self, name):
            assert name == helper.NAME
            return {"pid": 999, "statename": "Running"} if self.started else exited()

        def getAllProcessInfo(self):
            return [{"name": k, "pid": v} for k, v in others.items()]

        def removeProcessGroup(self, name):
            calls.append(("remove", name))
            self.visible = False

        def reloadConfig(self):
            calls.append(("reload", helper.NAME))
            return [[[helper.NAME], [], []]]

        def addProcessGroup(self, name):
            calls.append(("add", name))
            self.started = True

    rpc = RPC()
    monkeypatch.setattr(helper, "proxy", lambda: rpc)
    monkeypatch.setattr(helper, "verify_new_owner", lambda pid: {"pid": pid, "start": "new"})
    reconciliation.start_named_target(helper, tmp_path, {"other_program_pids": others,
                                                       "cache_identity": "640-pinned"})
    assert calls == [(verb, helper.NAME) for verb in ("remove", "reload", "add")]
    result = helper.read(tmp_path / "completed.json")
    assert result["new_budget_opened"] is False
    assert result["new_owner"]["pid"] == 999
    assert sorted(p.name for p in tmp_path.iterdir()) == ["completed.json"]


def test_new_continuation_plan_and_intent_are_nonreplayable(tmp_path, monkeypatch):
    helper = load_helper(FROZEN)
    helper.ROOT, helper.RUNTIME = tmp_path / "data", tmp_path / "runtime"
    monkeypatch.setattr(reconciliation, "load_helper", lambda: helper)
    monkeypatch.setattr(helper, "lease", lambda _: nullcontext())
    monkeypatch.setattr(reconciliation.signal, "signal", lambda *a: None)
    monkeypatch.setattr(reconciliation.signal, "alarm", lambda *a: None, raising=False)
    calls = []
    monkeypatch.setattr(reconciliation, "check_committed_stage", lambda _: {"fixture": "pins"})
    monkeypatch.setattr(reconciliation, "start_named_target", lambda *a: calls.append(a))
    evidence = helper.ROOT / "owner-reconciliation/new-once"
    args = ["--evidence-root", str(evidence)]
    assert reconciliation.main(args) == 0
    assert calls == []
    execute = args + ["--execute", "--plan-sha256", helper.sha(evidence / "plan.json")]
    assert reconciliation.main(execute) == 0
    assert len(calls) == 1
    with pytest.raises(ValueError, match="CONTINUATION_ALREADY_CONSUMED"):
        reconciliation.main(execute)
    assert len(calls) == 1
