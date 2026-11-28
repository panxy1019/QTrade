"""Normal CLI entry checks isolate dependencies before importing research modules."""

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

ENTRY_CASES = (
    (
        "run_personal_cost_comparison.py",
        "qtrade.personal-cost-comparison-scope.v1",
        "PERSONAL_COST_INPUT_PIN",
    ),
    (
        "run_personal_etf_benchmark.py",
        "qtrade.personal-etf-benchmark-scope.v1",
        "PERSONAL_ETF_DOCUMENT_PIN",
    ),
    (
        "compare_personal_native_paths.py",
        "qtrade.personal-path-comparison-scope.v1",
        "PERSONAL_PATH_COMPARISON_INPUT_PIN",
    ),
)

CHILD_PROBE = r"""
import json
import os
import runpy
import sys
from pathlib import Path

payload = json.loads(sys.argv[1])
source = Path(payload['source'])
sys.dont_write_bytecode = True
sys.path[:0] = [str(source / 'src'), str(source)]
from scripts import run_personal_worker

original_isolate = run_personal_worker.isolate_environment
calls = []
blocked_roots = ('qtrade', 'numpy', 'pyarrow', 'qlib', 'mlflow')

def checked_isolate(descriptor, source_root):
    loaded = sorted(name for name in sys.modules if any(
        name == root or name.startswith(root + '.') for root in blocked_roots
    ))
    assert not loaded, 'ENTRY_ISOLATION_PREIMPORT ' + repr(loaded)
    assert os.environ['QTRADE_ENTRY_ISOLATION_SENTINEL'] == 'inherited-test-value'
    assert os.environ['OMP_NUM_THREADS'] == os.environ['OPENBLAS_NUM_THREADS'] == '1'
    original_isolate(descriptor, source_root)
    assert os.environ['OMP_NUM_THREADS'] == os.environ['OPENBLAS_NUM_THREADS'] == '2'
    assert 'QTRADE_ENTRY_ISOLATION_SENTINEL' not in os.environ
    assert os.environ['LIVE_TRADING_ENABLED'] == 'false'
    calls.append(str(source_root))
    print(json.dumps({'phase': 'ISOLATED', 'loaded_before': loaded}), flush=True)

run_personal_worker.isolate_environment = checked_isolate
entry = source / 'scripts' / payload['entry']
sys.argv = [str(entry), *payload['arguments']]
try:
    runpy.run_path(str(entry), run_name='__main__')
except ValueError as error:
    assert str(error) == payload['expected_error'], repr(error)
    assert calls == [str(source)]
    assert not Path(payload['output']).exists()
    print(json.dumps({'phase': 'INPUT_PIN_REJECTED', 'error': str(error)}), flush=True)
else:
    raise AssertionError('ENTRY_EXPECTED_INPUT_PIN_REJECTION')
"""


def probe_cli(source: Path, case: tuple[str, str, str], root: Path) -> subprocess.CompletedProcess:
    entry, schema, expected_error = case
    runtime = root / "runtime"
    inputs = root / "inputs"
    protected = root / "protected"
    for path in (runtime, inputs, protected):
        path.mkdir(parents=True)
    documents = {
        name: inputs / name
        for name in ("reference.json", "request.json", "policy.json", "contract.json", "pins.json")
    }
    for path in documents.values():
        path.write_text("{}", encoding="utf-8")
    source_file = inputs / "source.parquet"
    source_file.write_bytes(b"input-pin-boundary-fixture")
    descriptor = dict(
        schema_version=schema,
        runtime_root=str(runtime),
        read_only_roots=[str(source), str(inputs)],
        protected_roots=[str(protected)],
    )
    scope = inputs / "scope.json"
    scope.write_text(json.dumps(descriptor), encoding="utf-8")
    output = runtime / "output"
    arguments = [
        "--scope", str(scope), "--scope-sha256", sha256(scope.read_bytes()).hexdigest(),
        "--output", str(output),
    ]
    if entry == "run_personal_cost_comparison.py":
        arguments.extend([
            "--reference", str(documents["reference.json"]), "--reference-sha256", "0" * 64,
            "--request", str(documents["request.json"]),
            "--request-sha256", sha256(documents["request.json"].read_bytes()).hexdigest(),
        ])
    elif entry == "run_personal_etf_benchmark.py":
        arguments.extend([
            "--source", str(source_file), "--official-source-root", str(inputs),
            "--policy", str(documents["policy.json"]), "--policy-sha256", "0" * 64,
            "--contract", str(documents["contract.json"]),
            "--contract-sha256", sha256(documents["contract.json"].read_bytes()).hexdigest(),
        ])
    else:
        arguments.extend([
            "--pins", str(documents["pins.json"]), "--pins-sha256", "0" * 64,
            "--parent", str(inputs), "--zero", str(inputs), "--benchmark", str(inputs),
        ])
    payload = dict(
        source=str(source), entry=entry, arguments=arguments,
        expected_error=expected_error, output=str(output),
    )
    environment = dict(os.environ)
    environment.update(
        LIVE_TRADING_ENABLED="false",
        QTRADE_ENTRY_ISOLATION_SENTINEL="inherited-test-value",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    return subprocess.run(
        [sys.executable, "-B", "-c", CHILD_PROBE, json.dumps(payload)],
        cwd=root, env=environment, text=True, capture_output=True, timeout=60, check=False,
    )


@pytest.mark.parametrize("case", ENTRY_CASES, ids=[case[0] for case in ENTRY_CASES])
def test_normal_cli_isolates_before_research_import_and_rejects_bad_input_pin(tmp_path, case):
    source = Path(__file__).resolve().parents[1]
    result = probe_cli(source, case, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    phases = [json.loads(line) for line in result.stdout.splitlines()]
    assert phases == [
        {"phase": "ISOLATED", "loaded_before": []},
        {"phase": "INPUT_PIN_REJECTED", "error": case[2]},
    ]
