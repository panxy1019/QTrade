"""Real independent CPython startup checks; no native simulation doubles."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from qtrade.research import execution_context as context
from qtrade.research import signal_portfolio as signal
from qtrade.research.experiment_comparison import _net_contract
from qtrade.research.workflow import digest

ROOT = Path(__file__).resolve().parents[1]


def environment(seed):
    result = {key: os.environ[key] for key in (
        "PATH", "HOME", "LANG", "LC_ALL", "SYSTEMROOT", "APPDATA", "LOCALAPPDATA", "USERPROFILE")
              if key in os.environ}
    return {**result, "PYTHONHASHSEED": seed,
            "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT),
                                           str(Path(pytest.__file__).resolve().parent.parent))),
            "LIVE_TRADING_ENABLED": "false", "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def child(program, seed="0"):
    result = subprocess.run([sys.executable, "-B", "-c", program], cwd=ROOT,
                            env=environment(seed), text=True, capture_output=True, timeout=45)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_actual_startup_zero_is_recorded_and_readonly_validation_needs_no_new_process():
    value = child("import json; from qtrade.research.execution_context import capture;"
                  " print(json.dumps(capture()))")
    assert context.validate(value) == value
    assert value["hash_randomization"] == 0 and value["environment"] == {"PYTHONHASHSEED": "0"}
    assert len(value["interpreter"]["executable_sha256"]) == 64
    assert all(isinstance(number, str) for number in value["hash_probes"].values())
    assert set(value["environment"]) == {"PYTHONHASHSEED"}


def test_runtime_environment_assignment_cannot_pretend_to_control_startup_seed():
    value = child(
        "import json,os; from qtrade.research.execution_context import capture;"
        " os.environ['PYTHONHASHSEED']='0'\n"
        "try: capture()\n"
        "except ValueError as error: print(json.dumps({'error':str(error)}))\n", seed="1")
    assert value["error"] == "EXECUTION_CONTEXT_REQUIRES_CPYTHON_STARTED_WITH_PYTHONHASHSEED_0"


def test_independent_seed_zero_contexts_have_same_identity_without_paths_or_clocks():
    program = ("import json; from qtrade.research.execution_context import capture;"
               " print(json.dumps(capture()))")
    first, second = child(program), child(program)
    assert first == second
    assert set(first) == {"schema_version", "policy", "environment", "hash_randomization",
                          "interpreter", "hash_probes", "hash_probes_sha256", "evidence_sha256"}
    assert str(ROOT) not in json.dumps(context.net_policy(first))


def test_cli_requires_startup_control_by_default_and_legacy_is_explicit(tmp_path):
    output = tmp_path / "output"
    command = [sys.executable, "-B", "-m", "scripts.run_signal_portfolio", "run"]
    for name in ("version-root", "data-database", "parent-root", "reference-definition",
                 "specification"):
        command.extend(["--" + name, str(tmp_path / "missing")])
    command.extend(["--output-root", str(output), "--parent-specification-sha256", "a" * 64,
                    "--source-revision", "b" * 40])
    default = subprocess.run(command, cwd=ROOT, env=environment("1"), text=True,
                             capture_output=True, timeout=45)
    assert default.returncode != 0
    assert "REQUIRES_CPYTHON_STARTED_WITH_PYTHONHASHSEED_0" in default.stderr
    legacy = subprocess.run([*command, "--legacy"], cwd=ROOT, env=environment("1"), text=True,
                            capture_output=True, timeout=45)
    assert legacy.returncode != 0 and "FileNotFoundError" in legacy.stderr
    assert "EXECUTION_CONTEXT_" not in legacy.stderr and not output.exists()


def test_v1_policy_and_source_names_remain_legacy_and_v2_net_group_is_separate():
    value = child("import json; from qtrade.research.execution_context import capture;"
                  " print(json.dumps(capture()))")
    assert context.SOURCE not in signal.SOURCES
    assert context.SOURCE not in signal._source_names("FACTOR_PARENT")
    assert context.SOURCE in signal._execution_source_names("FACTOR_PARENT", True)
    assert "execution_context_policy" not in signal.POLICIES
    original, _ = _net_contract({}, {}, provider="a", instruments=[])
    controlled, _ = _net_contract({}, {"execution_context_policy": context.POLICY,
                                       "execution_context": value}, provider="a", instruments=[])
    assert "execution_context" not in original
    assert controlled["execution_context"] == context.net_policy(value)
    assert digest(original) != digest(controlled)


@pytest.mark.parametrize("tamper", ["env", "flag", "probe", "secret"])
def test_context_cannot_add_credentials_or_misstate_startup(tamper):
    value = child("import json; from qtrade.research.execution_context import capture;"
                  " print(json.dumps(capture()))")
    if tamper == "env":
        value["environment"]["PYTHONHASHSEED"] = "1"
    elif tamper == "flag":
        value["hash_randomization"] = 1
    elif tamper == "probe":
        value["hash_probes"]["cash"] = "12"
    else:
        value["environment"]["AWS_SECRET_ACCESS_KEY"] = "TEST_ONLY_FORBIDDEN_FIELD"
    with pytest.raises(ValueError):
        context.validate(value)


def test_workbench_marker_cannot_be_downgraded_to_legacy(monkeypatch):
    monkeypatch.setenv(context.MARKER, context.POLICY)
    with pytest.raises(ValueError, match="WORKER_CANNOT_DOWNGRADE"):
        context.controlled("legacy")


def test_unknown_worker_marker_never_selects_a_policy(monkeypatch):
    monkeypatch.setenv(context.MARKER, "UNKNOWN_POLICY")
    for mode in (None, "legacy", "controlled"):
        with pytest.raises(ValueError, match="UNKNOWN_WORKER_POLICY"):
            context.controlled(mode)


def test_missing_startup_control_is_rejected_before_any_portfolio_input_is_read():
    value = child(
        "import json; from qtrade.research.execution_context import capture\n"
        "try: capture()\n"
        "except ValueError as error: print(json.dumps({'error':str(error)}))\n", seed="123")
    assert value["error"].endswith("REQUIRES_CPYTHON_STARTED_WITH_PYTHONHASHSEED_0")


@pytest.mark.skipif(importlib.util.find_spec("qlib") is None,
                    reason="Actual Qlib tie decisions require audited native runtime")
def test_two_different_parent_seeds_produce_identical_real_native_tie_decisions(tmp_path):
    # The child imports the existing real Exchange/Calendar parity helper. It
    # creates only a tiny disposable provider and calls native TopkDropout once.
    native_program = r'''
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
import qlib
from qtrade.research.execution_context import capture
sys.path.insert(0,str(Path.cwd()/'tests'))
from test_topk_forward import SYMBOLS,market,target,real_native
from decimal import Decimal as D
p=Path(sys.argv[1]);(p/'calendars').mkdir(parents=True);(p/'instruments').mkdir()
days=['2026-10-23','2026-10-26','2026-10-27','2026-10-28','2026-10-29']
for name in ['day.txt','day_future.txt']:(p/'calendars'/name).write_text('\n'.join(days)+'\n')
(p/'instruments/all.txt').write_text(''.join(f'{s}\t{days[0]}\t{days[-1]}\n' for s in SYMBOLS))
for s in SYMBOLS:
 folder=p/'features'/s.lower();folder.mkdir(parents=True)
 fields={'open':10,'close':11,'factor':1,'volume':1000000,
         'buy_block':0,'sell_block':0,'capacity':100000}
 for f,v in fields.items():
  np.array([0.,*[float(v)]*len(days)],dtype='<f4').tofile(folder/(f+'.day.bin'))
qlib.init(provider_uri=str(p),region='cn',expression_cache=None,dataset_cache=None,kernels=1)
holding={s:200 for s in SYMBOLS[:3]};counts={s:3 for s in holding}
t=target(scores=[(s,D(1)) for s in SYMBOLS]);m=market()
orders,exchange,position=real_native(t,m,holding,counts,D('10000'))
print(json.dumps({'context':capture(),'native_holding_order':position.get_stock_list(),'orders':orders}))
'''
    parent_program = (
        "import json,os,subprocess,sys; env=dict(os.environ);env['PYTHONHASHSEED']='0';"
        " r=subprocess.run([sys.executable,'-B','-c',sys.argv[1],sys.argv[2]],env=env,"
        "capture_output=True,text=True,timeout=40);"
        " print(json.dumps({'parent_seed':os.environ['PYTHONHASHSEED'],'rc':r.returncode,"
        "'stdout':r.stdout,'stderr':r.stderr}))")
    observed = []
    for number, parent_seed in enumerate(["1", "987654"]):
        result = subprocess.run([sys.executable, "-B", "-c", parent_program, native_program,
                                 str(tmp_path / str(number))], cwd=ROOT,
                                env=environment(parent_seed), capture_output=True, text=True,
                                timeout=45)
        assert result.returncode == 0, result.stderr
        envelope = json.loads(result.stdout)
        assert envelope["parent_seed"] == parent_seed and envelope["rc"] == 0, envelope
        observed.append(json.loads(envelope["stdout"].splitlines()[-1]))
    assert observed[0] == observed[1]
    assert observed[0]["orders"] and observed[0]["context"]["hash_randomization"] == 0
