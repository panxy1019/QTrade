"""Prepare, run and report the frozen six-attempt P08 factor increment study.

Reuse audit lives in docs/P08_FACTOR_INCREMENT_IMPLEMENTATION_20261116.md.
Numerical work stays in Qlib's existing preparation, registry, TrainerR,
Recorder, portfolio and head-analysis components. This script owns orchestration
and a physically separate, explicitly mainboard-only preparation identity.
"""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


NATIVE9 = (
    'momentum20', 'reversal5', 'lowvol20', 'momentum60', 'reversal1', 'lowvol10',
    'price_volume_corr20', 'liquidity_amount20', 'rsv20',
)
ALPHA_COLUMNS = (
    'ROC5', 'ROC20', 'ROC60', 'BETA20', 'RSQR20', 'RESI20',
    'STD20', 'STD60', 'WVMA20', 'RANK20', 'RANK60', 'IMXD20',
    'CORD20', 'VMA20', 'VSTD20', 'VSUMP20', 'VSUMN20', 'VSUMD20',
)
POLICY = 'open_aligned_top20_drop2_5session'


def require(condition, code):
    if not condition:
        raise ValueError('P08_FACTOR_' + code)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def once(path, body):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(body, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def validate_plan(plan):
    require(plan['state'] == 'FROZEN', 'PLAN_FROZEN')
    require(plan['maximum_new_fits'] == 6 and len(plan['cases']) == 6, 'SIX_ATTEMPT_BUDGET')
    require(plan['live_trading_enabled'] is False and plan['paper_admission'] is False,
            'RESEARCH_AUTHORITY')
    require(len({case['id'] for case in plan['cases']}) == 6, 'CASE_IDENTITIES')
    require(plan['features']['native9'] == list(NATIVE9)
            and plan['features']['alpha158_increment'] == list(ALPHA_COLUMNS), 'FEATURE_FREEZE')
    for fold in range(1, 4):
        cases = [case for case in plan['cases'] if case['fold'] == fold]
        require(len(cases) == 2 and {case['group'] for case in cases} == {'native9', 'compact'},
                'PAIRED_FOLDS')
        require(cases[0]['segments'] == cases[1]['segments'], 'PAIRED_WINDOWS')
    require(plan['common_spec']['costs'] == {'buy_cost_bps': 8, 'sell_cost_bps': 13, 'min_cost': 5}
            and plan['common_spec']['policy_ids'] == [POLICY]
            and plan['common_spec']['model_id'] == 'ridge'
            and plan['common_spec']['label_id'] == 'hfq_next_open_5session_v1'
            and plan['common_spec']['processor_recipe_id'] == 'zscore_train_cs_rank_label_v1',
            'COMMON_CONTRACT')


def memory_snapshot():
    """Record cgroup v1 limits and reclaimable inactive file cache separately."""
    base = Path('/sys/fs/cgroup/memory')
    if not base.is_dir():
        return {'state': 'CGROUP_V1_UNAVAILABLE'}
    limit = int((base / 'memory.limit_in_bytes').read_text())
    usage = int((base / 'memory.usage_in_bytes').read_text())
    stats = dict(line.split() for line in (base / 'memory.stat').read_text().splitlines())
    inactive = int(stats.get('total_inactive_file', stats.get('inactive_file', 0)))
    return {'state': 'OBSERVED', 'limit_bytes': limit, 'usage_bytes': usage,
            'inactive_file_bytes': inactive, 'immediate_headroom_bytes': max(0, limit - usage),
            'headroom_including_inactive_file_bytes': max(0, limit - usage + inactive)}


def environment(plan):
    source = Path(plan['source'])
    return {**os.environ, 'PYTHONPATH': os.pathsep.join((str(source / 'src'), str(source))),
            'LIVE_TRADING_ENABLED': 'false', 'PYTHONDONTWRITEBYTECODE': '1',
            'PYTHONHASHSEED': '0', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
            'MKL_NUM_THREADS': '2',
            'QTRADE_COMBINATORIAL_MAX_RSS_BYTES':
                str(plan['resources']['native_stage_peak_rss_bytes']),
            'QTRADE_RESEARCH_DEPENDENCY_ROOT': plan['dependency_overlay']['root'],
            'QTRADE_RESEARCH_DEPENDENCY_MANIFEST_SHA256':
                plan['dependency_overlay']['manifest_sha256']}


def invoke(plan, name, arguments):
    root = Path(plan['root'])
    started = datetime.now(UTC).isoformat()
    memory = memory_snapshot()
    if memory['state'] == 'OBSERVED':
        require(memory['headroom_including_inactive_file_bytes'] >=
                plan['resources']['minimum_reclaimable_headroom_bytes'], 'MEMORY_ADMISSION')
    command = [sys.executable, '-B', '-P', *arguments]
    with (root / (name + '.stdout.log')).open('xb') as output:
        with (root / (name + '.stderr.log')).open('xb') as error:
            process = subprocess.run(command, cwd=plan['source'], env=environment(plan),
                                     stdin=subprocess.DEVNULL, stdout=output, stderr=error)
    result = {'started_at': started, 'ended_at': datetime.now(UTC).isoformat(),
              'returncode': process.returncode, 'command': command, 'memory_before': memory,
              'memory_after': memory_snapshot(), 'automatic_retry': False}
    once(root / (name + '.execution.json'), result)
    return process.returncode


def joined_panel(parents, name, symbols, days):
    """Read bounded exact-value projections, checking every overlapping source row."""
    import pandas as pd

    pieces = []
    for parent in parents:
        path = parent / name
        frame = pd.read_parquet(path, filters=[('instrument', 'in', symbols),
                              ('datetime', '>=', pd.Timestamp(days[0])),
                              ('datetime', '<=', pd.Timestamp(days[-1]))])
        pieces.append(frame)
    result = pieces[0]
    for frame in pieces[1:]:
        overlap = result.index.intersection(frame.index)
        require(result.loc[overlap].equals(frame.loc[overlap]), 'PARENT_OVERLAP_VALUES')
        result = pd.concat([result, frame.loc[~frame.index.isin(result.index)]]).sort_index()
    require(result.index.is_unique, 'DERIVED_GRID_UNIQUE')
    expected = pd.MultiIndex.from_product([pd.to_datetime(days), symbols],
                                         names=['datetime', 'instrument'])
    require(result.index.equals(expected), 'DERIVED_COMPLETE_GRID')
    return result


def write_panel(path, parents, name, symbols, days, chunk_sessions=64):
    import pyarrow as pa
    import pyarrow.parquet as pq

    writer = None
    rows = 0
    try:
        for offset in range(0, len(days), chunk_sessions):
            block = days[offset:offset + chunk_sessions]
            frame = joined_panel(parents, name, symbols, block)
            table = pa.Table.from_pandas(frame, preserve_index=True)
            if writer is None:
                writer = pq.ParquetWriter(path, table.schema)
            writer.write_table(table)
            rows += len(frame)
    finally:
        if writer is not None:
            writer.close()
    return rows


def alpha_chunk(plan, start, end, output):
    import pandas as pd
    from qtrade.research.qlib_core import features
    from qtrade.research import library_factors
    from importlib import import_module
    import inspect

    prepared = Path(plan['root']) / 'prepared-mainboard-v1'
    state = read(prepared / 'derivation-contract.json')
    days = [day for day in state['decision_sessions'] if start <= day <= end]
    index = pd.MultiIndex.from_product([pd.to_datetime(days), state['instruments']],
                                       names=['datetime', 'instrument'])
    for name, pin in library_factors.NATIVE_SOURCES.items():
        require(sha(Path(inspect.getfile(import_module(name)))) == pin, 'NATIVE_SOURCE_PIN')
    import_module('qlib').init(provider_uri=str(prepared / 'inputs/provider'), region='cn',
                              kernels=1, expression_cache=None, dataset_cache=None)
    frame = features.evaluate(prepared / 'inputs/provider', state['instruments'], index,
                              features.descriptor('alpha158'))
    frame.to_parquet(output)
    native = features.evaluate(prepared / 'inputs/provider', state['instruments'], index,
                               features.descriptor('native9'))
    native.to_parquet(output.with_name(output.stem + '-native9.parquet'))
    once(Path(str(output) + '.json'), {'rows': len(frame), 'nonfinite_to_missing':
         frame.attrs.get('nonfinite_to_missing', 0), 'native9_nonfinite_to_missing':
         native.attrs.get('nonfinite_to_missing', 0)})


def prepare(plan, plan_path):
    """Derive frozen mainboard panels and Provider copies without fitting a model."""
    import pandas as pd
    import pyarrow.parquet as pq
    from qtrade.research.qlib_core import contract, features
    from qtrade.research import dynamic_pool
    from qtrade.research.workflow import digest

    root, dataset = Path(plan['root']), Path(plan['dataset_root'])
    prepared = root / 'prepared-mainboard-v1'
    require(not prepared.exists(), 'CREATE_ONLY_PREPARATION')
    for name, pin in plan['data_pins'].items():
        require(sha(dataset / name) == pin, 'ACCEPTED_DATA_PIN')
    account = Path(plan['universe']['account_config_path'])
    require(sha(account) == plan['universe']['account_config_sha256'], 'ACCOUNT_UNIVERSE_PIN')
    members = read(account)['universe']
    require(len(members) == len(set(members)) == 2759, 'MAINBOARD2759')
    symbols = sorted(code.replace('.', '').upper() for code in members)
    require(digest(symbols) == plan['universe']['instruments_sha256'], 'UNIVERSE_IDENTITY')
    parents, receipts = [], []
    for entry in plan['preparation_parents']:
        parent = Path(entry['root'])
        require(sha(parent / 'preparation.json') == entry['sha256'], 'PARENT_RECEIPT_PIN')
        receipt = read(parent / 'preparation.json')
        require(receipt['preparation_id'] == digest({k: v for k, v in receipt.items()
                if k != 'preparation_id'}), 'PARENT_RECEIPT_IDENTITY')
        require(receipt['dataset'] == plan['dataset_identity'], 'PARENT_DATA_IDENTITY')
        require(set(symbols) <= set(receipt['instruments']), 'PARENT_UNIVERSE_COVERAGE')
        parents.append(parent)
        receipts.append(receipt)
    calendar = receipts[-1]['calendar']
    require(all(item['calendar'] == calendar for item in receipts), 'PARENT_CALENDAR')
    earliest = min(case['segments']['train'][0] for case in plan['cases'])
    latest = max(case['segments']['test'][1] for case in plan['cases'])
    days = [day for day in calendar if earliest <= day <= latest]
    quote_days = calendar[max(0, calendar.index(days[0]) - 61):calendar.index(days[-1]) + 2]
    require(set(days) <= set().union(*(set(item['scope']['decision_sessions'])
            for item in receipts)), 'PARENT_DECISION_COVERAGE')
    prepared.mkdir()
    (prepared / 'inputs').mkdir()
    (prepared / 'features').mkdir()
    derivation = {'schema_version': 'qtrade.p08-mainboard-derivation.v1',
        'dataset': plan['dataset_identity'], 'parent_preparations': plan['preparation_parents'],
        'account_config_sha256': sha(account), 'instruments': symbols,
        'instruments_sha256': digest(symbols), 'decision_sessions': days,
        'history_classification': 'ALREADY_OBSERVED_DEVELOPMENT_HISTORY',
        'selection': 'EXACT_ACTIVE_P07_PAPER_UNIVERSE_BEFORE_ANY_MODEL_OR_RETURN_CALCULATION',
        'overlap_policy': 'EXACT_ELIGIBILITY_EXECUTION_QUOTES_VALUES_DTYPES_AND_NAN_MASKS',
        'native9_values': 'NATIVE_REEVALUATION_ON_SINGLE_PROVIDER_AND_P08_64_SESSION_GRID',
        'parent_native9_values_reused': False,
        'source_rebinding': 'NEW_DERIVED_PREPARATION_WITH_CURRENT_RECORDED_SOURCE_PINS',
        'training_and_inference_universe': 'SAME_2759_WITH_ORIGINAL_DAY_LOCAL_ELIGIBILITY',
        'live_trading_enabled': False, 'paper_admission': False}
    once(prepared / 'derivation-contract.json', derivation)
    # All reused parent files are byte-authenticated before filtered parquet reads.
    names = ['inputs/eligibility-labels.parquet',
             'inputs/execution-status.parquet', 'quotes.parquet', 'benchmark-quotes.parquet']
    for parent, receipt in zip(parents, receipts, strict=True):
        for name in names:
            require(sha(parent / name) == receipt['files'][name]['sha256'], 'PARENT_TABLE_BYTES')
    for name, members_, dates in [
        ('inputs/eligibility-labels.parquet', symbols, days),
        ('inputs/execution-status.parquet', symbols, quote_days),
        ('quotes.parquet', symbols, quote_days),
        ('benchmark-quotes.parquet', ['SH510300'], quote_days),
    ]:
        write_panel(prepared / name, parents, name, members_, dates)
    source_provider = parents[-1] / 'inputs/provider'
    provider = prepared / 'inputs/provider'
    (provider / 'calendars').mkdir(parents=True)
    for path in (source_provider / 'calendars').iterdir():
        name = path.relative_to(parents[-1]).as_posix()
        require(path.is_file() and sha(path) == receipts[-1]['files'][name]['sha256'],
                'PARENT_PROVIDER_CALENDAR_BYTES')
        shutil.copyfile(path, provider / 'calendars' / path.name)
    (provider / 'instruments').mkdir()
    (provider / 'instruments/all.txt').write_text('\n'.join(
        f'{symbol}\t{calendar[0]}\t{calendar[-1]}' for symbol in [*symbols, 'SH510300']) + '\n',
        encoding='ascii')
    for symbol in [*symbols, 'SH510300']:
        original = source_provider / 'features' / symbol.lower()
        destination = provider / 'features' / symbol.lower()
        destination.mkdir(parents=True)
        for path in original.iterdir():
            name = path.relative_to(parents[-1]).as_posix()
            require(path.is_file() and sha(path) == receipts[-1]['files'][name]['sha256'],
                    'PARENT_PROVIDER_BYTES')
            shutil.copyfile(path, destination / path.name)
    # Complete default Alpha158 requires its audited VWAP field, including unused VWAP0.
    manifest = read(dataset / 'manifest.json')['files']
    vwap_checks = []
    for code in members:
        name = 'daily/' + code + '.parquet'
        require(sha(dataset / name) == manifest[name]['sha256'], 'RAW_VWAP_SOURCE_PIN')
        rows = dynamic_pool.load_daily(dataset, [code]).sort_values('date')
        vwap_checks.append(features.write_alpha_vwap(provider, code.replace('.', '').upper(),
                                                    rows, calendar))
    # Worker exit after each 64 sessions bounds Qlib expression-memory cache lifetime.
    alpha_path = prepared / 'features/alpha158.parquet'
    native_path = prepared / 'features/native9.parquet'
    writer = None
    native_writer = None
    nonfinite = 0
    native_nonfinite = 0
    try:
        for offset in range(0, len(days), 64):
            block = days[offset:offset + 64]
            temporary = prepared / ('alpha-chunk-' + str(offset) + '.parquet')
            code = invoke(plan, 'alpha-' + str(offset), ['-m',
                'scripts.run_profit_factor_increment_20261116', 'alpha-chunk', str(plan_path),
                '--plan-sha256', sha(plan_path), '--start', block[0], '--end', block[-1],
                '--output', str(temporary)])
            require(code == 0, 'ALPHA_CHUNK_FAILED')
            table = pq.read_table(temporary)
            if writer is None:
                writer = pq.ParquetWriter(alpha_path, table.schema)
            writer.write_table(table)
            native_temporary = temporary.with_name(temporary.stem + '-native9.parquet')
            native_table = pq.read_table(native_temporary)
            if native_writer is None:
                native_writer = pq.ParquetWriter(native_path, native_table.schema)
            native_writer.write_table(native_table)
            chunk_receipt = read(Path(str(temporary) + '.json'))
            nonfinite += chunk_receipt['nonfinite_to_missing']
            native_nonfinite += chunk_receipt['native9_nonfinite_to_missing']
            temporary.unlink()
            native_temporary.unlink()
            Path(str(temporary) + '.json').unlink()
    finally:
        if writer is not None:
            writer.close()
        if native_writer is not None:
            native_writer.close()
    definitions = {}
    for name in ['native9', 'alpha158']:
        definition = features.descriptor(name)
        definitions[name] = {**definition, 'path': 'features/' + name + '.parquet',
            'rows': len(days) * len(symbols),
            'nonfinite_to_missing': nonfinite if name == 'alpha158' else native_nonfinite,
            'feature_nan_counts': None,
            'nan_count_policy': 'UNCHANGED_VALUES_FROM_PINNED_PARENTS_OR_NATIVE_ALPHA_CHUNKS'}
    body = {'schema_version': contract.SCHEMA, 'state': 'PREPARED_RESEARCH_ONLY',
        'prepared_at': datetime.now(UTC).isoformat(), 'dataset': plan['dataset_identity'],
        'dataset_root': str(dataset), 'segments': plan['cases'][0]['segments'],
        'source_revision': plan['source_revision'], 'sources': contract.source_pins(),
        'runtime': receipts[-1]['runtime'], 'reference_reuse': derivation,
        'compute_parallelism': {'kernels': 1, 'alpha_chunk_sessions': 64,
                                'worker_lifetime': 'ONE_CHUNK'},
        'scope': {'id': 'P08_MAINBOARD2759_DERIVED', 'instruments': symbols,
            'instrument_count': len(symbols), 'parent_instrument_count': 4422,
            'selection_rule': derivation['selection'], 'history_completeness_filter': False,
            'qualification': 'ORIGINAL_EXPLICIT_DYNAMIC_DAILY_MASKS', 'decision_sessions': days},
        'calendar': calendar, 'instruments': symbols, 'provider_path': 'inputs/provider',
        'input_path': 'inputs', 'feature_sets': definitions, 'feature_set_failures': {},
        'strategy_close_units': receipts[-1]['strategy_close_units'],
        'market_benchmark': receipts[-1]['market_benchmark'], 'vwap_source_checks': vwap_checks,
        'label_basis': receipts[-1]['label_basis'],
        'future_label_validity_used_for_score_mask': False,
        'historical_point_in_time_certified': False, 'live_trading_enabled': False,
        'paper_admission': False, 'limitations': plan['limitations'],
        'files': contract.inventory(prepared)}
    contract.write_once(prepared / 'preparation.json', {**body, 'preparation_id': digest(body)})
    freeze_specs(plan)


def case_spec(plan, case, preparation_pin):
    prepared = Path(plan['root']) / 'prepared-mainboard-v1'
    spec = {**plan['common_spec'], 'segments': case['segments'],
            'preparation_root': str(prepared), 'preparation_sha256': preparation_pin}
    if case['group'] == 'native9':
        return {**spec, 'feature_set_id': 'native9', 'factor_ids': list(NATIVE9)}
    recipe = [*({'set': 'native9', 'name': name} for name in NATIVE9),
              *({'set': 'alpha158', 'name': name} for name in ALPHA_COLUMNS)]
    return {**spec, 'feature_set_id': 'composed_v1', 'feature_recipe': recipe,
            'factor_ids': [row['set'] + '.' + row['name'] for row in recipe]}


def freeze_specs(plan):
    from qtrade.research.qlib_core import data, feature_registry, runner

    root = Path(plan['root'])
    prepared = root / 'prepared-mainboard-v1'
    receipt = data.verify_preparation(prepared, dataset_root=Path(plan['dataset_root']))
    pin = sha(prepared / 'preparation.json')
    (root / 'specs').mkdir()
    tasks = {}
    for case in plan['cases']:
        spec = case_spec(plan, case, pin)
        data.validate_prepared_segments(spec['segments'], receipt)
        if case['group'] == 'compact':
            feature_registry.resolve(spec, receipt['feature_sets'])
        tasks[case['id']] = runner.compile_task(Path(plan['dataset_root']), prepared, spec,
                             root / 'runs' / case['id'], plan['source_revision'])
        once(root / 'specs' / (case['id'] + '.json'), spec)
    once(root / 'frozen-case-specs.json', {'compiled_at': datetime.now(UTC).isoformat(),
         'maximum_new_fits': 6, 'preparation_sha256': pin, 'tasks': tasks,
         'spec_files': {case['id']: sha(root / 'specs' / (case['id'] + '.json'))
                        for case in plan['cases']}, 'new_fit_calls_so_far': 0})


def run(plan, plan_path):
    root = Path(plan['root'])
    frozen = read(root / 'frozen-case-specs.json')
    require(len(frozen['tasks']) == 6, 'ALL_TASKS_FROZEN_BEFORE_FIT')
    for case in plan['cases']:
        require(sha(root / 'specs' / (case['id'] + '.json')) ==
                frozen['spec_files'][case['id']], 'CASE_SPEC_PIN')
        require(read(root / 'specs' / (case['id'] + '.json')) ==
                case_spec(plan, case, frozen['preparation_sha256']), 'PLAN_SPEC_BINDING')
    once(root / 'fit-batch-started.json', {'pid': os.getpid(), 'started_at': datetime.now(UTC).isoformat(),
         'plan_sha256': sha(plan_path), 'maximum_new_fits': 6, 'fit_parallelism': 1,
         'automatic_retry': False, 'live_trading_enabled': False})
    (root / 'runs').mkdir()
    outcomes = []
    for case in plan['cases']:
        name = case['id']
        code = invoke(plan, name, ['-m', 'scripts.run_qlib_core', 'run', '--dataset-root',
            plan['dataset_root'], '--spec', str(root / 'specs' / (name + '.json')),
            '--output-root', str(root / 'runs' / name), '--source-revision', plan['source_revision']])
        result_path = root / 'runs' / name / 'result.json'
        result = read(result_path) if result_path.exists() else {}
        outcome = {'case_id': name, 'returncode': code, 'state': result.get('state', 'FAILED'),
                   'run_id': result.get('run_id'), 'automatic_retry': False}
        outcomes.append(outcome)
        once(root / (name + '.outcome.json'), outcome)
    once(root / 'batch-result.json', {'state': 'ALL_DECLARED_CASES_TERMINAL', 'outcomes': outcomes,
         'fit_attempts': len(outcomes), 'maximum_new_fits': 6, 'live_trading_enabled': False})


def net_month_blocks(run_root, result, slot):
    """Compound the existing native daily net returns by actual execution month."""
    import math
    import pandas as pd

    if slot.get('state') != 'COMPLETE_RESEARCH_ONLY':
        return {'state': slot.get('state', 'NO_ACCEPTED_RESULT'), 'blocks': []}
    relative = 'portfolios/' + slot['segment'] + '-' + slot['policy_id'] + '/report.parquet'
    path = run_root / relative
    identity = result['files'][relative]
    require(sha(path) == identity['sha256'] and path.stat().st_size == identity['bytes'],
            'REPORT_ARTIFACT_PIN')
    frame = pd.read_parquet(path)
    net = frame['return'] - frame['cost']
    require(math.isclose(float((1 + net).prod() - 1), slot['metrics']['total_return_net'],
                         rel_tol=1e-9, abs_tol=1e-12), 'REPORT_NET_RETURN_BASIS')
    blocks = [{'month': str(month),
               'execution_sessions': [str(day.date()) for day in values.index],
               'net_return': float((1 + values).prod() - 1)}
              for month, values in net.groupby(net.index.to_period('M'))]
    return {'state': 'COMPLETE_RESEARCH_ONLY', 'report_sha256': identity['sha256'],
            'basis': 'PRODUCT_OF_ONE_PLUS_NATIVE_RETURN_MINUS_NATIVE_COST', 'blocks': blocks}


def report(plan, output=None, case_roots=None):
    from scripts.audit_minimal_heads_20261114 import audit_run

    root = Path(plan['root'])
    case_roots = case_roots or {}
    require(set(case_roots) <= {case['id'] for case in plan['cases']}, 'REPORT_CASE_ROOT_SCOPE')
    output = Path(output) if output is not None else root / 'factor-report-v1'
    output.mkdir()
    rows = []
    for case in plan['cases']:
        run_root = Path(case_roots.get(case['id'], root / 'runs' / case['id']))
        result_path = run_root / 'result.json'
        result = read(result_path) if result_path.exists() else {}
        recovery = result.get('recovery_provenance') or {
            key: result[key] for key in ('original_training_root', 'original_recorder_state',
                'original_failure_preserved', 'recovery_method', 'new_model_fit_calls',
                'new_predict_calls_in_replay', 'recovery_predict_calls', 'native_portfolio_calls')
            if key in result}
        if result and case['id'] in case_roots:
            expected_spec = read(root / 'specs' / (case['id'] + '.json'))
            actual_spec = read(run_root / 'spec.json')
            require(all(actual_spec.get(key) == value for key, value in expected_spec.items()),
                    'REPORT_CASE_SPEC_BINDING')
        heads = audit_run(run_root, sha(result_path)) if result else {}
        once(output / (case['id'] + '-heads.json'), heads)
        slots = {(row['segment'], row['policy_id']): row for row in result.get('portfolio_runs', [])}
        for segment in ['valid', 'test']:
            slot = slots.get((segment, POLICY), {})
            metrics = slot.get('metrics') or {}
            execution = slot.get('execution_diagnostics') or {}
            benchmark = result.get('market_benchmarks', {}).get(segment, {})
            rows.append({'case_id': case['id'], 'fold': case['fold'], 'group': case['group'],
                'segment': segment, 'run_id': result.get('run_id'),
                'source_root': str(run_root), 'result_state': result.get('state'),
                'result_file_sha256': sha(result_path) if result else None,
                'recovery_provenance': recovery or None,
                'state': slot.get('state', 'NO_ACCEPTED_RESULT'),
                'net_return': metrics.get('total_return_net'),
                'net_excess_etf': slot.get('market_excess_total_return_net'),
                'benchmark_net_return': (benchmark.get('metrics') or {}).get('total_return_net'),
                'max_drawdown': metrics.get('max_drawdown'),
                'fees_cny': execution.get('total_fees_cny'),
                'mean_daily_turnover': metrics.get('mean_daily_turnover'),
                'net_time_blocks': net_month_blocks(run_root, result, slot),
                'execution_diagnostics': execution, 'head_diagnostics_file': case['id'] + '-heads.json'})
    pairs = []
    time_block_pairs = []
    for fold in range(1, 4):
        for segment in ['valid', 'test']:
            pair = {row['group']: row for row in rows if row['fold'] == fold and row['segment'] == segment}
            left, right = pair['native9'], pair['compact']
            pairs.append({'fold': fold, 'segment': segment,
                'control_state': left['state'], 'increment_state': right['state'],
                'increment_minus_control_net_return': right['net_return'] - left['net_return']
                    if right['net_return'] is not None and left['net_return'] is not None else None})
            control_blocks = {row['month']: row for row in left['net_time_blocks']['blocks']}
            increment_blocks = {row['month']: row for row in right['net_time_blocks']['blocks']}
            for month in sorted(control_blocks.keys() | increment_blocks.keys()):
                control, increment = control_blocks.get(month), increment_blocks.get(month)
                comparable = control is not None and increment is not None
                if comparable:
                    require(control['execution_sessions'] == increment['execution_sessions'],
                            'PAIRED_TIME_BLOCK_SESSIONS')
                time_block_pairs.append({'fold': fold, 'segment': segment, 'month': month,
                    'state': 'COMPLETE_PAIRED_BLOCK' if comparable else 'NO_COMPLETE_PAIRED_BLOCK',
                    'execution_sessions': (control or increment)['execution_sessions'],
                    'control_net_return': control['net_return'] if control else None,
                    'increment_net_return': increment['net_return'] if increment else None,
                    'increment_minus_control_net_return': increment['net_return'] - control['net_return']
                        if comparable else None})
    test_pairs = [pair for pair in pairs if pair['segment'] == 'test']
    positive_increment_folds = [pair['fold'] for pair in test_pairs
        if pair['increment_minus_control_net_return'] is not None
        and pair['increment_minus_control_net_return'] > 0]
    candidate_evaluation = []
    for group in ['native9', 'compact']:
        selected = [row for row in rows if row['group'] == group and row['segment'] == 'test']
        passing = [row['fold'] for row in selected if row['net_return'] is not None
                   and row['net_excess_etf'] is not None and row['net_return'] > 0
                   and row['net_excess_etf'] > 0]
        candidate_evaluation.append({'group': group, 'positive_net_and_reference_excess_folds':
            passing, 'meets_declared_historical_return_screen': len(passing) >= 2,
            'positive_increment_folds': positive_increment_folds if group == 'compact' else None,
            'paper_admission': False})
    once(output / 'factor-comparison.json', {'state': 'COMPLETE_WITH_ALL_DECLARED_SLOTS',
         'rows': rows, 'pairs': pairs, 'net_time_block_pairs': time_block_pairs,
         'case_roots': {case['id']: str(case_roots.get(case['id'], root / 'runs' / case['id']))
                        for case in plan['cases']},
         'time_block_definition': 'CALENDAR_MONTH_OF_ACTUAL_EXECUTION_INCLUDING_PARTIAL_EDGE_MONTHS',
         'accounting_contract': plan['accounting_contract'],
         'candidate_evaluation': candidate_evaluation,
         'historical_pit_certified': False, 'paper_admission': False, 'live_trading_enabled': False,
         'new_fit_predict_portfolio_calls': 0, 'limitations': plan['limitations']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'alpha-chunk', 'run', 'report'])
    parser.add_argument('plan', type=Path)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--start')
    parser.add_argument('--end')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--case-root-map', type=Path)
    args = parser.parse_args()
    require(sha(args.plan) == args.plan_sha256, 'PLAN_BYTES')
    plan = read(args.plan)
    validate_plan(plan)
    require(bool(plan['source_files']), 'SOURCE_MANIFEST_REQUIRED')
    require(os.environ.get('LIVE_TRADING_ENABLED', 'false').lower() == 'false', 'LIVE_DISABLED')
    for name, pin in plan['source_files'].items():
        require(sha(Path(plan['source']) / name) == pin, 'SOURCE_FILE_PIN')
    if args.action == 'alpha-chunk':
        alpha_chunk(plan, args.start, args.end, args.output)
    elif args.action == 'prepare':
        prepare(plan, args.plan)
    elif args.action == 'run':
        run(plan, args.plan)
    else:
        report(plan, args.output, read(args.case_root_map) if args.case_root_map else None)


if __name__ == '__main__':
    main()
