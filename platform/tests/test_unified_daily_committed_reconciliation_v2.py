from __future__ import annotations

import pytest as _archive_pytest
_archive_pytest.skip("Historical operator source and instance pins live outside this snapshot", allow_module_level=True)

import pytest

from scripts import reconcile_unified_daily_committed_v2 as reconciliation
from scripts.recover_unified_daily_owner_v2 import load_helper
from tests.test_unified_daily_committed_reconciliation import exited
from tests.test_unified_daily_recovery_v2 import FROZEN


@pytest.mark.parametrize("autostart", [False, True])
def test_go_reload_autostart_never_duplicates_add(tmp_path, monkeypatch, autostart):
    helper = load_helper(FROZEN)
    calls, verified = [], []
    others = {"code-server": 79, "jupyterlab": 80, "tensorboard": 78}

    class RPC:
        def __init__(self):
            self.supervisor, self.visible, self.started = self, True, False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def getProcessInfo(self, name):
            assert name == helper.NAME
            return {"pid": 999, "statename": "Running"} if self.started else exited()

        def getAllProcessInfo(self):
            values = [{"name": name, "pid": pid} for name, pid in others.items()]
            return values + ([{"name": helper.NAME, "pid": 999}] if self.visible else [])

        def removeProcessGroup(self, name):
            calls.append(("remove", name))
            self.visible = False

        def reloadConfig(self):
            calls.append(("reload", helper.NAME))
            self.visible = self.started = autostart
            return [[[helper.NAME], [], []]]

        def addProcessGroup(self, name):
            assert not self.visible
            calls.append(("add", name))
            self.visible = self.started = True

    rpc = RPC()
    monkeypatch.setattr(helper, "proxy", lambda: rpc)
    monkeypatch.setattr(helper, "process", lambda _: None)
    monkeypatch.setattr(helper, "verify_new_owner", lambda pid: verified.append(pid) or {
        "pid": pid, "start": "new-source4"})
    reconciliation.start_named_target(helper, tmp_path, {"other_program_pids": others,
                                                       "cache_identity": "640-pinned"})
    expected = ["remove", "reload"] + ([] if autostart else ["add"])
    assert [action for action, _ in calls] == expected
    assert verified and set(verified) == {999}
    assert helper.read(tmp_path / "completed.json")["new_budget_opened"] is False
