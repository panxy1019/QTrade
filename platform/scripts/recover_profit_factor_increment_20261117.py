"""Recover one completed prediction and finish only the three unused MODEL FIT slots."""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys


REMAINING = ('f2-compact-ridge-h5', 'f3-native9-ridge-h5', 'f3-compact-ridge-h5')


def require(value, code):
    if not value:
        raise ValueError('P08_RECOVERY_' + code)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def once(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def memory_snapshot(base=Path('/sys/fs/cgroup/memory')):
    stats = dict(line.split() for line in (base / 'memory.stat').read_text().splitlines())
    fields = {name: int(stats.get('total_' + name, stats.get(name, 0)))
              for name in ('rss', 'cache', 'dirty', 'writeback', 'shmem', 'mapped_file', 'swap')}
    limit = int((base / 'memory.limit_in_bytes').read_text())
    usage = int((base / 'memory.usage_in_bytes').read_text())
    clean_file = max(0, fields['cache'] - fields['dirty'] - fields['writeback'] - fields['shmem'])
    return {**fields, 'limit_bytes': limit, 'usage_bytes': usage,
            'clean_file_cache_estimate_bytes': clean_file,
            'estimated_headroom_with_clean_file_cache_bytes': min(limit, max(0, limit - usage + clean_file)),
            'estimator': 'CGROUP_LIMIT_MINUS_USAGE_PLUS_CLEAN_FILE_CACHE_ESTIMATE',
            'system_limits_changed': False, 'cache_cleared': False}


def environment(plan):
    source = Path(plan['source'])
    overlay = plan['dependency_overlay']
    return {**os.environ, 'PYTHONPATH': str(source / 'src') + os.pathsep + str(source),
            'LIVE_TRADING_ENABLED': 'false', 'PYTHONHASHSEED': '0',
            'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '2',
            'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
            'QTRADE_COMBINATORIAL_MAX_RSS_BYTES': str(10 * 1024**3),
            'QTRADE_RESEARCH_DEPENDENCY_ROOT': overlay['root'],
            'QTRADE_RESEARCH_DEPENDENCY_MANIFEST_SHA256': overlay['manifest_sha256']}


def validate(plan):
    require(plan['state'] == 'FROZEN', 'PLAN_FROZEN')
    require(plan['original_model_fits_consumed'] == 3
            and plan['maximum_new_model_fit_attempts'] == 3
            and plan['maximum_global_model_fits'] == 6, 'GLOBAL_SIX_FIT_BUDGET')
    require(plan['remaining_case_ids'] == list(REMAINING), 'ONLY_ORIGINAL_UNUSED_CASES')
    require(plan['live_trading_enabled'] is False and plan['paper_admission'] is False,
            'RESEARCH_ONLY')
    require(plan['resources']['soft_peak_rss_bytes'] == 10 * 1024**3, 'RSS_CORRECTION')


def forbidden(*args, **kwargs):
    raise ValueError('P08_RECOVERY_MODEL_FIT_FORBIDDEN')


def parity(plan):
    import numpy as np
    import pandas as pd
    from qtrade.research import library_models
    from qtrade.research.qlib_core import components, processor_registry, runner
    from qtrade.research.qlib_core.models import TrainOnlyModel
    from qtrade.research.qlib_core.task import PreparedResearchDataset
    from qtrade.research.workflow import digest

    original = Path(plan['failed_case_root'])
    output = Path(plan['case_roots']['f1-compact-ridge-h5'])
    output.mkdir(parents=True)
    pins = plan['failed_case_input_pins']
    require(all(sha(original / name) == pin for name, pin in pins.items()), 'FAILED_INPUT_PINS')
    spec = read(original / 'spec.json')
    require(read(original / 'failure.json')['error_code'] == 'COMBINATORIAL_RSS_BUDGET',
            'ORIGINAL_RSS_FAILURE')
    components.fit_model = forbidden
    library_models._fit = forbidden
    TrainOnlyModel.fit = forbidden
    runner._initialize(Path(spec['preparation_root']) / 'inputs/provider', output / 'parity-tracking')
    # Rebuild only the deterministic processors from the identical pre-purged train panel.
    dataset = PreparedResearchDataset(plan['dataset_root'], spec['preparation_root'], spec,
                    str(output), plan['source_revision'], processor_root=None)
    require(dataset.identity['source_sha256'] == read(original / 'attempt.json')['sources'],
            'NUMERICAL_SOURCES_UNCHANGED')
    params = original / plan['failed_params_relative_path']
    with params.open('rb') as stream:
        model = pickle.load(stream)
    require(type(model) is TrainOnlyModel and model.algorithm == 'ridge' and model.fit_called,
            'ORIGINAL_TRAINED_MODEL')
    model.native.fit = forbidden
    require(type(model) is TrainOnlyModel and model.algorithm == 'ridge' and model.fit_called,
            'ORIGINAL_TRAINED_MODEL')
    model.native.fit = forbidden
    scores = library_models._predict(model, dataset)
    expected = pd.read_parquet(original / 'scores.parquet')['score']
    require(scores.index.equals(expected.index)
            and np.array_equal(scores.to_numpy(), expected.to_numpy()), 'NO_MODEL_FIT_SCORE_PARITY')
    model_root = output / 'model'
    model_root.mkdir()
    structure = components.model('ridge').adapter.export(model.native, dataset.norm, model_root)
    processor_registry.write_state_receipt(dataset.norm, model_root, dataset.feature_spec,
                                           dataset.views['fit_index_sha256'])
    once(model_root / 'processor.json', {'feature_order': dataset.feature_spec['factor_ids'],
         'fit_rows': len(dataset.views['fit_frame']), 'fit_index_sha256': dataset.views['fit_index_sha256'],
         'validation_in_fit': False})
    body = {'schema_version': runner.MODEL_SCHEMA, 'identity': dataset.identity,
            'structure': structure, 'files': runner.inventory(model_root, {'frozen.json'})}
    frozen = {**body, 'model_id': digest(body)}
    once(model_root / 'frozen.json', frozen)
    runner.verify_frozen(model_root, dataset.identity, frozen['model_id'])
    shutil.copyfile(original / 'spec.json', output / 'spec.json')
    shutil.copyfile(original / 'scores.parquet', output / 'scores.parquet')
    (output / 'inputs').mkdir()
    shutil.copyfile(original / 'inputs/eligibility-labels.parquet', output / 'inputs/eligibility-labels.parquet')
    once(output / 'recovery-proof.json', {'state': 'ORIGINAL_MODEL_NO_MODEL_FIT_PARITY_PASSED',
         'new_model_fit_calls': 0, 'processor_rebuilds_from_original_purged_train': 1,
         'new_predict_calls': 1, 'max_difference': 0, 'score_rows': len(scores),
         'original_recorder_state': 'FAILED', 'original_failure_preserved': True,
         'original_run_id': read(original / 'attempt.json')['run_id'],
         'original_input_pins': pins, 'recovered_model_id': frozen['model_id'],
         'fit_index_sha256': dataset.views['fit_index_sha256'],
         'live_trading_enabled': False})
    require(all(sha(original / name) == pin for name, pin in pins.items()), 'FAILED_INPUTS_CHANGED')


def replay(plan):
    import pandas as pd
    from qtrade.research.qlib_core import data, portfolio
    from qtrade.research.workflow import digest

    output = Path(plan['case_roots']['f1-compact-ridge-h5'])
    proof = read(output / 'recovery-proof.json')
    require(proof['max_difference'] == 0 and proof['new_model_fit_calls'] == 0, 'RECOVERY_PROOF')
    original = Path(plan['failed_case_root'])
    require(sha(original / 'scores.parquet') == plan['failed_case_input_pins']['scores.parquet'],
            'SCORE_PIN')
    spec = read(output / 'spec.json')
    bundle = data.load_bundle(Path(plan['dataset_root']), Path(spec['preparation_root']), spec)
    scores = pd.read_parquet(output / 'scores.parquet')['score']
    reference = Path(plan['reference_case_root']) / 'result.json'
    require(sha(reference) == plan['reference_result_sha256'], 'BENCHMARK_REFERENCE_PIN')
    reference_spec = read(reference.parent / 'spec.json')
    require(all(reference_spec[key] == spec[key] for key in ('costs', 'segments',
        'portfolio_segments', 'policy_ids', 'preparation_root', 'preparation_sha256', 'label_id')),
        'BENCHMARK_ECONOMIC_CONTRACT')
    benchmarks = read(reference)['market_benchmarks']
    slots = []
    for segment in spec['portfolio_segments']:
        for policy in spec['policy_ids']:
            slot = portfolio.run_portfolio_attempt(bundle, spec, scores, segment, policy,
                        output / 'portfolios' / (segment + '-' + policy))
            benchmark = benchmarks[segment]
            if slot['state'] == benchmark['state'] == 'COMPLETE_RESEARCH_ONLY':
                require(slot['sessions'] == benchmark['sessions']
                        and slot['last_execution_session'] == benchmark['last_execution_session'],
                        'BENCHMARK_EXECUTION_CLOCK')
            slot.update(market_benchmark_state=benchmark['state'],
                market_benchmark_sha256=digest(benchmark), alpha=None,
                market_excess_total_return_net=slot['metrics']['total_return_net'] - benchmark['metrics']['total_return_net']
                    if slot['state'] == benchmark['state'] == 'COMPLETE_RESEARCH_ONLY' else None)
            slots.append(slot)
    result = {'schema_version': 'qtrade.p08-recovered-native-score-replay.v1',
        'state': 'COMPLETE_RESEARCH_ONLY' if all(x['state'] == 'COMPLETE_RESEARCH_ONLY' for x in slots)
                 else 'COMPLETE_WITH_REJECTIONS',
        'run_id': 'p08-native-replay-f1-compact-20261117-v1', 'execution_backend': 'qlib_core',
        'spec_sha256': digest(spec), 'portfolio_runs': slots, 'market_benchmarks': benchmarks,
        'original_training_root': str(original), 'original_recorder_state': 'FAILED',
        'original_failure_preserved': True, 'recovery_method': 'PINNED_SCORES_AND_RECORDER_PARAMS_WITH_NO_MODEL_FIT_PARITY',
        'new_model_fit_calls': 0, 'new_predict_calls_in_replay': 0,
        'recovery_predict_calls': 1, 'native_portfolio_calls': len(slots),
        'live_trading_enabled': False, 'paper_admission': False}
    from qtrade.research.qlib_core import runner
    result['files'] = runner.inventory(output, {'result.json'})
    once(output / 'result.json', {**result, 'result_sha256': digest(result)})


def invoke(plan, name, command):
    root = Path(plan['root'])
    memory = memory_snapshot()
    require(memory['estimated_headroom_with_clean_file_cache_bytes'] >=
            plan['resources']['minimum_estimated_headroom_bytes'], 'MEMORY_ADMISSION')
    started = datetime.now(UTC).isoformat()
    with (root / (name + '.stdout.log')).open('xb') as out, (root / (name + '.stderr.log')).open('xb') as err:
        child = subprocess.Popen(command, cwd=plan['source'], env=environment(plan),
                                 stdin=subprocess.DEVNULL, stdout=out, stderr=err)
        stat = (Path('/proc') / str(child.pid) / 'stat').read_text().split()
        once(root / (name + '.launch.json'), {'pid': child.pid, 'start': stat[21],
             'command': command, 'started_at': started, 'memory_before': memory})
        code = child.wait()
    once(root / (name + '.execution.json'), {'started_at': started,
         'ended_at': datetime.now(UTC).isoformat(), 'returncode': code,
         'memory_after': memory_snapshot(), 'automatic_retry': False})
    return code


def run_all(plan, plan_path):
    root = Path(plan['root'])
    once(root / 'started.json', {'pid': os.getpid(), 'started_at': datetime.now(UTC).isoformat(),
         'maximum_new_model_fit_attempts': 3, 'maximum_global_model_fits': 6,
         'original_model_fits_consumed': 3, 'live_trading_enabled': False})
    for action in ('parity', 'replay'):
        code = invoke(plan, 'case2-' + action, [sys.executable, '-B', '-P', '-m',
            'scripts.recover_profit_factor_increment_20261117', action, str(plan_path),
            '--plan-sha256', sha(plan_path)])
        require(code == 0, 'CASE2_' + action.upper() + '_FAILED')
    outcomes = []
    for case_id in plan['remaining_case_ids']:
        spec = Path(plan['original_root']) / 'specs' / (case_id + '.json')
        require(sha(spec) == plan['original_spec_pins'][case_id], 'ORIGINAL_SPEC_PIN')
        output = Path(plan['case_roots'][case_id])
        code = invoke(plan, case_id, [sys.executable, '-B', '-P', '-m', 'scripts.run_qlib_core',
            'run', '--dataset-root', plan['dataset_root'], '--spec', str(spec),
            '--output-root', str(output), '--source-revision', plan['source_revision']])
        result = read(output / 'result.json') if (output / 'result.json').exists() else {}
        row = {'case_id': case_id, 'returncode': code, 'state': result.get('state', 'FAILED'),
               'run_id': result.get('run_id'), 'automatic_retry': False}
        once(root / (case_id + '.outcome.json'), row)
        outcomes.append(row)
    once(root / 'batch-result.json', {'state': 'ALL_DECLARED_CASES_TERMINAL',
         'original_driver_retired_unfinished': True, 'outcomes': outcomes,
         'case_roots': plan['case_roots'], 'new_model_fit_attempts': len(outcomes),
         'maximum_global_model_fits': 6, 'original_model_fits_consumed': 3,
         'case2_new_model_fit_calls': 0, 'live_trading_enabled': False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['all', 'parity', 'replay'])
    parser.add_argument('plan', type=Path)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    require(sha(args.plan) == args.plan_sha256, 'PLAN_PIN')
    plan = read(args.plan)
    validate(plan)
    require(os.environ.get('LIVE_TRADING_ENABLED', 'false').lower() == 'false', 'LIVE_DISABLED')
    require(bool(plan['source_files']), 'SOURCE_MANIFEST')
    for name, pin in plan['source_files'].items():
        require(sha(Path(plan['source']) / name) == pin, 'SOURCE_BYTES')
    if args.action == 'all':
        run_all(plan, args.plan)
    elif args.action == 'parity':
        parity(plan)
    else:
        replay(plan)


if __name__ == '__main__':
    main()
