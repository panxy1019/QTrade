"""Run the declared profit study through existing preparation and Qlib task CLIs."""
from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def main():
    plan_path = Path(sys.argv[1]).resolve()
    plan = read(plan_path)
    root, source = Path(plan['root']), Path(plan['source'])
    prepared, outputs = root/'prepared-native9-v1', root/'runs'
    outputs.mkdir()
    environment = {**os.environ, 'PYTHONPATH': os.pathsep.join((str(source/'src'), str(source))),
        'LIVE_TRADING_ENABLED': 'false', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONHASHSEED': '0',
        'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
        'QTRADE_RESEARCH_DEPENDENCY_ROOT': plan['dependency_overlay']['root'],
        'QTRADE_RESEARCH_DEPENDENCY_MANIFEST_SHA256': plan['dependency_overlay']['manifest_sha256']}
    write(root/'started.json', {'started_at': datetime.now(UTC).isoformat(), 'pid': os.getpid(),
        'plan_sha256': hashlib.sha256(plan_path.read_bytes()).hexdigest(), 'maximum_fit_runs': 12,
        'live_trading_enabled': False})

    def invoke(name, command):
        began = datetime.now(UTC).isoformat()
        with (root/(name+'.stdout.log')).open('xb') as output, (root/(name+'.stderr.log')).open('xb') as error:
            process = subprocess.run(command, cwd=source, env=environment, stdin=subprocess.DEVNULL,
                stdout=output, stderr=error, start_new_session=True)
        outcome = {'started_at': began, 'ended_at': datetime.now(UTC).isoformat(),
                   'returncode': process.returncode, 'command': command}
        write(root/(name+'.execution.json'), outcome)
        return process.returncode

    prepare_spec = root/'preparation-spec.json'
    write(prepare_spec, plan['preparation_spec'])
    command = [sys.executable, '-B', '-P', '-m', 'scripts.prepare_qlib_core', 'prepare',
        '--dataset-root', plan['dataset_root'], '--output', str(prepared), '--spec', str(prepare_spec),
        '--source-revision', plan['source_revision'], '--scope', 'full', '--feature-set', 'native9']
    if invoke('preparation', command) != 0:
        write(root/'batch-result.json', {'state': 'PREPARATION_FAILED', 'FIT': 0,
            'ended_at': datetime.now(UTC).isoformat(), 'live_trading_enabled': False})
        return
    preparation = read(prepared/'preparation.json')
    preparation_pin = hashlib.sha256((prepared/'preparation.json').read_bytes()).hexdigest()
    specs, tasks = {}, {}
    from qtrade.research.qlib_core.runner import compile_task

    spec_root = root/'specs'
    spec_root.mkdir()
    for case in plan['cases']:
        spec = {**plan['common_spec'], **case['selection'], 'preparation_root': str(prepared),
            'preparation_sha256': preparation_pin,
            'factor_ids': preparation['feature_sets']['native9']['factor_ids']}
        specs[case['id']] = spec
        tasks[case['id']] = compile_task(Path(plan['dataset_root']), prepared, spec,
                                       outputs/case['id'], plan['source_revision'])
        write(spec_root/(case['id']+'.json'), spec)
    write(root/'frozen-case-specs.json', {'frozen_at': datetime.now(UTC).isoformat(),
        'preparation_sha256': preparation_pin, 'specs': specs, 'compiled_tasks': tasks,
        'model_parameters': plan['model_parameters'], 'maximum_fit_runs': 12})
    outcomes = []
    for case in plan['cases']:
        case_id = case['id']
        command = [sys.executable, '-B', '-P', '-m', 'scripts.run_qlib_core', 'run',
            '--dataset-root', plan['dataset_root'], '--spec', str(spec_root/(case_id+'.json')),
            '--output-root', str(outputs/case_id), '--source-revision', plan['source_revision']]
        code = invoke(case_id, command)
        result_path = outputs/case_id/'result.json'
        result = read(result_path) if result_path.exists() else {}
        row = {'case_id': case_id, 'returncode': code, 'run_id': result.get('run_id'),
            'state': result.get('state', 'FAILED'), 'result_path': str(result_path),
            'automatic_retry': False}
        outcomes.append(row)
        write(root/(case_id+'.outcome.json'), row)
    write(root/'batch-result.json', {'state': 'ALL_DECLARED_CASES_TERMINAL', 'outcomes': outcomes,
        'fit_attempts': len(outcomes), 'history_classification': plan['history_classification'],
        'paper_admission': False, 'live_trading_enabled': False,
        'ended_at': datetime.now(UTC).isoformat()})


if __name__ == '__main__':
    main()
