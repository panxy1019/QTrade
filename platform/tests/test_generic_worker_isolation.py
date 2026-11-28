"""Supervisor control tests; real native two-job acceptance is separate evidence."""

from __future__ import annotations

import json
import signal
import sys

import pytest

from scripts import run_general_research


@pytest.mark.parametrize("first_exit", [0, 1])
def test_serial_supervisor_uses_new_once_child_and_never_replays_a_claim(
    tmp_path, monkeypatch, capsys, first_exit
):
    profile = tmp_path / "profile.json"
    spool = tmp_path / "spool"
    spool.mkdir()
    for identity in ("0" * 32, "1" * 32):
        (spool / identity).mkdir()
        (spool / identity / "request.json").write_text("unit scheduling hint, not a signed request")
    profile.write_text(json.dumps({"spool_root": str(spool)}))
    monkeypatch.setenv(
        "QTRADE_GENERAL_RESEARCH_SECRET", "unit-test-secret-not-an-account-credential"
    )
    monkeypatch.setattr(sys, "argv", ["worker", "--profile", str(profile), "--poll-seconds", "1"])
    monkeypatch.setattr(run_general_research, "configure_numeric_startup", lambda: None)
    handlers, children = {}, []
    monkeypatch.setattr(run_general_research.signal, "signal", handlers.__setitem__)
    monkeypatch.setattr(run_general_research.time, "sleep", lambda _: None)

    class Child:
        def __init__(self, command):
            self.command, self.pid, self.signals = command, 2000 + len(children), []
            children.append(self)

        def poll(self):
            return None

        def send_signal(self, signum):
            self.signals.append(signum)

        def wait(self):
            (spool / ("0" * 32 if len(children) == 1 else "1" * 32) / "claim.json").touch()
            if len(children) == 2:
                handlers[signal.SIGTERM](signal.SIGTERM, None)
                return 0
            return first_exit

    monkeypatch.setattr(run_general_research.subprocess, "Popen", Child)
    run_general_research.main()
    assert len(children) == 2 and children[0].pid != children[1].pid
    for child in children:
        assert child.command[:4] == [sys.executable, "-B", "-m", "scripts.run_general_research"]
        assert child.command.count("--once") == 1
        assert child.command[child.command.index("--profile") + 1] == str(profile.resolve())
    assert children[1].signals == [signal.SIGTERM]
    output = capsys.readouterr().out.strip()
    if first_exit:
        assert json.loads(output)["automatic_replay"] is False
    else:
        assert output == ""


@pytest.mark.parametrize("marker", ["empty", "claim.json", "terminal.json"])
def test_idle_or_claimed_queue_does_not_spawn_numerical_children(tmp_path, monkeypatch, marker):
    spool = tmp_path / "spool"
    spool.mkdir()
    if marker != "empty":
        request = spool / ("0" * 32)
        request.mkdir()
        (request / "request.json").touch()
        (request / marker).touch()
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"spool_root": str(spool)}))
    monkeypatch.setenv("QTRADE_GENERAL_RESEARCH_SECRET", "unit-test-only-key" * 3)
    monkeypatch.setattr(sys, "argv", ["worker", "--profile", str(profile)])
    monkeypatch.setattr(run_general_research, "configure_numeric_startup", lambda: None)
    handlers = {}
    monkeypatch.setattr(run_general_research.signal, "signal", handlers.__setitem__)
    monkeypatch.setattr(
        run_general_research.time, "sleep", lambda _: handlers[signal.SIGTERM](signal.SIGTERM, None)
    )

    def forbidden_spawn(*args, **kwargs):
        raise AssertionError("idle metadata hint must not load a numerical child")

    monkeypatch.setattr(run_general_research.subprocess, "Popen", forbidden_spawn)
    run_general_research.main()
