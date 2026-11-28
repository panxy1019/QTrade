"""Replay an operator-pinned regulatory C0 parent, without any model call.

Source/gap audit: adapt the v1 frozen-prediction checks to a v2 parent and reuse
the native portfolio, economic_path, regulatory reader and Qlib Recorder. This
adapter lives outside personal/ to preserve the sealed numerical source closure.
The service selects a fixed trusted reference; HTTP callers cannot supply paths,
predictions, policies, segments, source pins or admission flags.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
import os
from pathlib import Path
import shutil
from typing import Any, Callable

from qtrade.research.data_versions import file_hash
from qtrade.research.qlib_core.contract import inventory, read_json, write_once
from qtrade.research.personal.account_scope import flat_account_view
from qtrade.research.personal.contract import PersonalContract, digest
from qtrade.research.personal.corporate_actions import ActionEvidence
from qtrade.research.personal.data_audit import _relative
from qtrade.research.personal.exchange import native_source_fingerprint
from qtrade.research.personal.fees import require
from qtrade.research.personal.holdings import HoldingPolicy, valuation_source_pin
from qtrade.research.personal.identity import disjoint
from qtrade.research.personal.market_preparation import PURPOSE
from qtrade.research.personal.market_task import (
    FIELDS as PARENT_TASK_FIELDS, REGULATORY_NAMESPACE, REGULATORY_SCHEMA,
    MarketContract, _record, economic_path, source_pins as engine_source_pins,
)
from qtrade.research.personal.observed_sources import MODE
from qtrade.research.personal.portfolio import run_personal_portfolio
from qtrade.research.personal.prepared_storage import StorageScope
from qtrade.research.personal.regulatory_risk import RegulatoryEvidence
from qtrade.research.personal.source_controls import FixedSourceControls
from qtrade.research.personal.study import economic_contract
from qtrade.research.personal.tasks import model_runtime
from qtrade.research.personal_market_jobs import PersonalMarketQueue

SCHEMA = 'qtrade.personal-regulatory-parent-exact-replay.v1'
REFERENCE_SCHEMA = 'qtrade.personal-regulatory-frozen-parent-reference.v1'
RESULT_SCHEMA = 'qtrade.personal-regulatory-parent-exact-replay-result.v1'
NAMESPACE = 'personal-30k-regulatory-parent-exact-replay-v1'
TEMPLATE_ID = 'C0_REGULATORY_RIDGE_H5_EXACT_PARENT'
FIELDS = {'schema_version', 'purpose', 'namespace', 'template_id', 'parent_reference_id',
          'source_sha256', 'model_runtime'}
REFERENCE_FIELDS = {'schema_version', 'purpose', 'namespace', 'template_id', 'output_root', 'file_pins',
                    'preparation_sha256', 'source_root', 'source_sha256', 'reference_id'}


def source_pins() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    names = ['src/qtrade/research/personal_regulatory_replay.py',
             'src/qtrade/research/personal_market_jobs.py', 'scripts/replay_personal_regulatory_predictions.py']
    return {**engine_source_pins(), **{name: file_hash(root / name) for name in names}}


def freeze_parent_reference(output: Path, source_root: Path, scope: StorageScope) -> dict[str, Any]:
    """Operator-only capture; full validation is still required before execution.

    The caller must pin this document in the private service profile after its
    own trusted-parent review. A self-hash alone does not establish provenance.
    """
    output = scope.input_path(output)
    source_root = scope.input_path(source_root)
    task = read_json(output / 'task.json')
    prep = scope.input_path(Path(task['preparation_root']))
    body = dict(schema_version=REFERENCE_SCHEMA, purpose=PURPOSE, namespace=NAMESPACE,
                template_id=TEMPLATE_ID, output_root=str(output), file_pins=inventory(output),
                preparation_sha256=file_hash(prep / 'market-preparation.json'),
                source_root=str(source_root), source_sha256=deepcopy(task['source_sha256']))
    return {**body, 'reference_id': digest(body)}


def request_for(reference: dict[str, Any]) -> dict[str, Any]:
    """Create the sole internal template request; not an HTTP body parser."""
    return dict(schema_version=SCHEMA, purpose=PURPOSE, namespace=NAMESPACE, template_id=TEMPLATE_ID,
                parent_reference_id=reference['reference_id'], source_sha256=source_pins(), model_runtime=model_runtime())


def _unchanged(checked: dict[str, Any], scope: StorageScope) -> None:
    ref = checked['reference']
    require(inventory(checked['parent_output']) == ref['file_pins'], 'REGULATORY_REPLAY_PARENT_FILES_CHANGED')
    prep = checked['preparation_root']
    require(file_hash(scope.input_path(prep / 'market-preparation.json')) == ref['preparation_sha256'] and
            inventory(prep, excluded=('market-preparation.json',)) == checked['manifest']['files'],
            'REGULATORY_REPLAY_PREPARATION_CHANGED')
    for name, pin in ref['source_sha256'].items():
        _relative(name)
        require(file_hash(scope.input_path(checked['source_root'] / name)) == pin,
                'REGULATORY_REPLAY_PARENT_SOURCE_CHANGED')


def _sessions(checked: dict[str, Any], segment: str) -> list[str]:
    source = checked['source']
    a, z = source.proposal['segments'][segment]
    return [day for day in source.calendar if a <= day <= z]


def validate_regulatory_replay(value: dict[str, Any], reference: dict[str, Any], scope: StorageScope) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    require(os.environ.get('LIVE_TRADING_ENABLED', 'false').lower() == 'false', 'REGULATORY_REPLAY_LIVE_ENV_FALSE')
    require(type(value) is dict and set(value) == FIELDS and value['schema_version'] == SCHEMA and
            value['purpose'] == PURPOSE and value['namespace'] == NAMESPACE and value['template_id'] == TEMPLATE_ID,
            'REGULATORY_REPLAY_CLOSED_REQUEST')
    require(value['source_sha256'] == source_pins() and value['model_runtime'] == model_runtime(),
            'REGULATORY_REPLAY_CODE_OR_RUNTIME_CHANGED')
    require(type(reference) is dict and set(reference) == REFERENCE_FIELDS and
            reference['schema_version'] == REFERENCE_SCHEMA and reference['purpose'] == PURPOSE and
            reference['namespace'] == NAMESPACE and reference['template_id'] == TEMPLATE_ID and
            reference['reference_id'] == value['parent_reference_id'] ==
            digest({k: v for k, v in reference.items() if k != 'reference_id'}), 'REGULATORY_REPLAY_REFERENCE_BINDING')
    output = scope.input_path(Path(reference['output_root']))
    task = read_json(output / 'task.json')
    require(set(task) == PARENT_TASK_FIELDS | {'regulatory_risk'} and task['schema_version'] == REGULATORY_SCHEMA and
            task['namespace'] == REGULATORY_NAMESPACE and task['purpose'] == PURPOSE and task['comparison_id'] == 'C0' and
            task['model_id'] == 'ridge' and task['feature_set_id'] == 'native9' and
            task['processor_recipe_id'] == 'zscore_train_cs_rank_label_v1' and task['execution_segments'] == ['valid', 'test'] and
            task['source_sha256'] == reference['source_sha256'] == engine_source_pins() and
            task['model_runtime'] == value['model_runtime'], 'REGULATORY_REPLAY_PARENT_TASK_BINDING')
    accepted = read_json(output / 'acceptance.json')
    PersonalMarketQueue._check_report(accepted, task)
    require(read_json(output / 'result.json') == {k: v for k, v in accepted.items() if k not in {'result_id', 'recorder'}} and
            accepted.get('safe_model_restore_predictions_match') is True,
            'REGULATORY_REPLAY_PARENT_ACCEPTANCE_BINDING')
    prep = scope.input_path(Path(task['preparation_root']))
    manifest = read_json(prep / 'market-preparation.json')
    require(manifest.get('schema_version') == 'qtrade.personal-market-preparation.v1' and manifest.get('purpose') == PURPOSE and
            manifest.get('market_preparation_id') == task['preparation_id'] == accepted['preparation_id'] ==
            digest({k: v for k, v in manifest.items() if k != 'market_preparation_id'}) and
            manifest.get('source_controls_id') == accepted.get('source_controls_id'),
            'REGULATORY_REPLAY_PARENT_PREPARATION_BINDING')
    checked = dict(reference=reference, parent_output=output, parent_task=task, parent_accepted=accepted,
                   preparation_root=prep, manifest=manifest, source_root=scope.input_path(Path(reference['source_root'])))
    require(type(reference['file_pins']) is dict and bool(reference['file_pins']), 'REGULATORY_REPLAY_PARENT_INVENTORY')
    for name, pin in manifest['source_sha256'].items():
        require(reference['source_sha256'].get(name) == pin, 'REGULATORY_REPLAY_PARENT_SOURCE_CLOSURE')
    _unchanged(checked, scope)
    recorder = accepted['recorder']
    require(bool(recorder['artifact_sha256']), 'REGULATORY_REPLAY_PARENT_RECORDER')
    for name, pin in recorder['artifact_sha256'].items():
        _relative(name)
        for path in [output / name, output / 'readback' / name,
                     output / 'artifacts' / recorder['recorder_id'] / 'artifacts' / name]:
            require(file_hash(scope.input_path(path)) == pin, 'REGULATORY_REPLAY_PARENT_RECORDER_BYTES')
    source = FixedSourceControls(manifest['proposal'], scope)
    require(source.pins == manifest['source_original_pins'] and source.calendar == manifest['calendar'] and
            source.instruments == manifest['mainboard_instruments'] and source.parent_instruments == manifest['parent_instruments'] and
            str(source.root) == manifest['source_root'] and source.readiness['dataset_id'] == accepted['dataset_id'] and
            source.identity == manifest['source_controls_id'] and source.proposal['comparison_id'] == 'C0' and
            source.proposal['theme_budget_mode'] == 'C0_UNKNOWN_ALL_NAMES_CORRELATED', 'REGULATORY_REPLAY_ORIGINAL_LINEAGE')
    base = economic_contract(source.proposal['economics'])
    contract = MarketContract(**{**{f.name: getattr(base, f.name) for f in fields(PersonalContract)}, 'purpose': PURPOSE})
    require(contract.topk == 5 and contract.native_source_sha256 == native_source_fingerprint(),
            'REGULATORY_REPLAY_NATIVE_EXECUTION_PIN')
    actions = None
    if task['corporate_actions'] is not None:
        action = task['corporate_actions']
        require(type(action) is dict and set(action) == {'root', 'sha256'}, 'REGULATORY_REPLAY_PARENT_ACTION_REFERENCE')
        actions = ActionEvidence(scope.input_path(Path(action['root'])), action['sha256'], source.calendar)
        require(actions.information_mode == MODE, 'REGULATORY_REPLAY_PARENT_ACTION_MODE')
    policy = task['holding_policy']
    if policy is not None:
        require(type(policy) is dict and set(policy) == {f.name for f in fields(HoldingPolicy)},
                'REGULATORY_REPLAY_PARENT_HOLDING_POLICY')
        policy = HoldingPolicy(**policy)
        require(policy.native_valuation_source_sha256 == valuation_source_pin(), 'REGULATORY_REPLAY_VALUATION_PIN')
    risk = task['regulatory_risk']
    require(type(risk) is dict and set(risk) == {'root', 'sha256'}, 'REGULATORY_REPLAY_PARENT_REGULATORY_REFERENCE')
    regulatory = RegulatoryEvidence(scope.input_path(Path(risk['root'])), risk['sha256'])
    require(accepted['regulatory_evidence_id'] == regulatory.identity and
            accepted['regulatory_material_kind'] == regulatory.material_kind, 'REGULATORY_REPLAY_PARENT_REGULATORY_BINDING')
    scores = pd.read_parquet(output / 'predictions.parquet')
    grid = pd.read_parquet(prep / 'component-preparation/frame.parquet', columns=[]).index
    require(list(scores.columns) == ['score'] and scores.index.names == ['datetime', 'instrument'] and
            not scores.index.has_duplicates and scores.index.is_monotonic_increasing and scores.index.equals(grid) and
            np.isfinite(scores.to_numpy()).all() and len(scores) == accepted['prediction_rows'],
            'REGULATORY_REPLAY_FIXED_PREDICTION_GRID')
    checked.update(source=source, contract=contract, actions=actions, holding_policy=policy, regulatory=regulatory,
                   scores=scores['score'], prediction_sha256=file_hash(output / 'predictions.parquet'), replay_id=digest(value))
    # Recompute both sealed parent paths; an editable acceptance flag is never authority.
    for segment in task['execution_segments']:
        sessions = _sessions(checked, segment)
        require(sessions and sessions[0] > source.calendar[0], 'REGULATORY_REPLAY_EXECUTION_RANGE')
        for day in sessions:
            contract.fees.calculate('0', 1, day)
        root = output / segment
        component = read_json(root / ('summary.json' if (root / 'summary.json').exists() else 'rejection.json'))
        path = economic_path(root, component, sessions, contract, source_controls=source,
                             actions=flat_account_view(actions, source.calendar, sessions),
                             holding_policy=policy, regulatory_evidence=regulatory)
        require(path == accepted['segments'][segment], 'REGULATORY_REPLAY_PARENT_ECONOMIC_RECOMPUTATION')
    return checked


def run_regulatory_replay(value: dict[str, Any], reference: dict[str, Any], output: Path, scope: StorageScope,
                          *, on_validated: Callable[[], None] | None = None) -> dict[str, Any]:
    import pandas as pd

    value, reference = deepcopy(value), deepcopy(reference)
    checked = validate_regulatory_replay(value, reference, scope)
    source, prep = checked['source'], checked['preparation_root']
    output = scope.destination(output, fresh=True)
    retained = [checked['parent_output'], prep, checked['source_root'], source.root, checked['regulatory'].root]
    if checked['actions'] is not None:
        retained.append(checked['actions'].root)
    require(all(disjoint(output, path) for path in retained), 'REGULATORY_REPLAY_OUTPUT_OVERLAP')
    if on_validated is not None:
        on_validated()
    output.mkdir()
    write_once(output / 'replay.json', value)
    write_once(output / 'parent-reference.json', reference)
    shutil.copyfile(checked['parent_output'] / 'predictions.parquet', output / 'predictions.parquet')
    require(file_hash(output / 'predictions.parquet') == checked['prediction_sha256'], 'REGULATORY_REPLAY_COPIED_PREDICTIONS_CHANGED')
    quotes = pd.concat({code: pd.read_parquet(prep / 'raw-quotes' / f'{code}.parquet') for code in source.instruments},
                       names=['instrument']).sort_index()
    eligibility = {}
    for code in source.instruments:
        rows = source.read_symbol(code)
        eligibility.update({(day, code): source.eligibility_at(rows, code, day) for day in source.calendar})
    results, exact = {}, {}
    for segment in checked['parent_task']['execution_segments']:
        sessions = _sessions(checked, segment)
        actions = flat_account_view(checked['actions'], source.calendar, sessions)
        result = run_personal_portfolio(provider_root=prep / 'raw-provider', calendar=source.calendar,
            execution_sessions=sessions, instruments=source.instruments, quotes=quotes, scores=checked['scores'],
            eligibility=eligibility, themes={}, contract=checked['contract'], output=output / segment,
            theme_budget_mode='C0_UNKNOWN_ALL_NAMES_CORRELATED', action_evidence=actions,
            holding_policy=checked['holding_policy'], source_controls=source, regulatory_evidence=checked['regulatory'])
        results[segment] = economic_path(output / segment, result, sessions, checked['contract'], source_controls=source,
            actions=actions, holding_policy=checked['holding_policy'], regulatory_evidence=checked['regulatory'])
        write_once(output / segment / 'market-path.json', results[segment])
        require(results[segment] == checked['parent_accepted']['segments'][segment], 'REGULATORY_REPLAY_EXACT_PARENT_PATH')
        # These native files carry economic facts, never a new Recorder run ID.
        exact[segment] = {}
        for name in ['positions.json', 'execution-orders.json', 'fifo.json', 'risk.json', 'accounting.json',
                     'contract.json', 'completed-close-prefix.json', 'regulatory-risk-reconciliation.json', 'market-path.json']:
            old, new = checked['parent_output'] / segment / name, output / segment / name
            require(old.exists() == new.exists(), 'REGULATORY_REPLAY_EXACT_PARENT_FILE_PRESENCE')
            if new.exists():
                require(file_hash(old) == file_hash(new), 'REGULATORY_REPLAY_EXACT_PARENT_ECONOMIC_BYTES')
                exact[segment][name] = file_hash(new)
    source.verify_unchanged()
    _unchanged(checked, scope)
    checked['regulatory'].verify_unchanged()
    if checked['actions'] is not None:
        checked['actions'].verify_unchanged()
    require(value['source_sha256'] == source_pins() and value['model_runtime'] == model_runtime(),
            'REGULATORY_REPLAY_INPUT_CHANGED_DURING_EXECUTION')
    accepted = checked['parent_accepted']
    report = dict(schema_version=RESULT_SCHEMA, purpose=PURPOSE, namespace=NAMESPACE, template_id=TEMPLATE_ID,
        replay_id=checked['replay_id'], parent_reference_id=reference['reference_id'], parent_task_id=accepted['task_id'],
        parent_result_id=accepted['result_id'], parent_preparation_id=accepted['preparation_id'],
        dataset_id=accepted['dataset_id'], source_controls_id=source.identity,
        regulatory_evidence_id=checked['regulatory'].identity, regulatory_risk=checked['parent_task']['regulatory_risk'],
        regulatory_research_spec_sha256=accepted['regulatory_research_spec_sha256'],
        regulatory_material_kind=checked['regulatory'].material_kind, execution_segments=['valid', 'test'],
        source_sha256=value['source_sha256'], model_runtime=value['model_runtime'], prediction_rows=len(checked['scores']),
        prediction_sha256=checked['prediction_sha256'], model_fit_count=0, parent_model_fit_count=1,
        model_refitted_or_restored=False, market_model_fitted_or_predicted=False, market_portfolio_run=True,
        capital_cny='30000', max_positive_positions=5, segments=results, exact_parent_economic_file_sha256=exact,
        component_path_economic_validation_passed=all(path['personal_economic_admission'] for path in results.values()),
        diagnostic_only=True, personal_economic_admission=False, historical_pit_certified=False,
        complete_corporate_action_coverage_certified=False, profit_or_alpha_certified=False,
        fee_status='RESEARCH_SCENARIO_NOT_VERIFIED_PERSONAL', risk_status='RESEARCH_SCENARIO_NOT_USER_APPROVED',
        scenario_only=True, paper_admission=False, live_trading_enabled=False,
        limitations=['PARENT_FORECAST_BYTES_REUSED_NO_MODEL_CALL', 'BOTH_PARENT_WINDOWS_AND_ECONOMICS_UNCHANGED',
                     'ALL_2026_IS_PREVIOUSLY_OBSERVED_HISTORY', 'KNOWN_NOTICE_SCOPE_INCOMPLETE_NO_PIT_OR_STUDY_ADMISSION',
                     'NO_AUTOMATIC_HUMAN_RECOVERY_OR_UNKNOWN_HELD_PRICE_FILL'])
    write_once(output / 'result.json', report)
    recording = _record(output, [p for p in sorted(output.rglob('*')) if p.is_file()], namespace=NAMESPACE)
    result = {**report, 'recorder': recording}
    result['result_id'] = digest(result)
    write_once(output / 'acceptance.json', result)
    return result
