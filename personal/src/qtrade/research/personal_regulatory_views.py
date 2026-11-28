"""Read verified small projections from signed completed diagnostic runs.

Full queue.result() remains the independent execution/archive acceptance path.
HTTP views authenticate completion and acceptance, then hash every selected
artifact actually displayed/downloaded. They never rescan unrelated large
candidate traces, execute a model/portfolio, or grant account admission.
"""
from __future__ import annotations

from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any

from qtrade.research.data_versions import file_hash
from qtrade.research.personal.fees import require
from qtrade.research.personal_regulatory_replay_jobs import PersonalRegulatoryReplayQueue

DOWNLOADS = {'predictions.parquet', 'result.json', 'acceptance.json'} | {
    segment + '/' + name for segment in ['valid', 'test'] for name in
    ['positions.json', 'completed-close-prefix.json', 'execution-orders.json', 'fifo.json', 'risk.json',
     'accounting.json', 'contract.json', 'market-path.json', 'regulatory-risk-reconciliation.json']}


def _number(value: Any) -> str:
    require(type(value) in {str, int, float} and math.isfinite(float(value)), 'PERSONAL_VIEW_FINITE_NUMBER')
    return str(value)


class PersonalRegulatoryView:
    def __init__(self, queue: PersonalRegulatoryReplayQueue):
        self.queue = queue

    def _parent(self) -> dict[str, Any]:
        queue = self.queue
        path = queue.scope.input_path(Path(queue.reference['output_root']) / 'acceptance.json')
        expected = queue.reference['file_pins']['acceptance.json']
        require(path.stat().st_size == expected['bytes'] and file_hash(path) == expected['sha256'],
                'PERSONAL_VIEW_PARENT_ACCEPTANCE_CHANGED')
        return queue.parent

    def _parent_artifact(self, name: str) -> bytes:
        queue = self.queue
        require(name in queue.reference['file_pins'], 'PERSONAL_VIEW_PARENT_ARTIFACT_NAME')
        path = queue.scope.input_path(Path(queue.reference['output_root']) / name)
        raw = path.read_bytes()
        require(path.stat().st_nlink == 1 and dict(bytes=len(raw), sha256=sha256(raw).hexdigest()) ==
                queue.reference['file_pins'][name], 'PERSONAL_VIEW_PARENT_ARTIFACT_CHANGED')
        return raw

    def _artifact(self, job_id: str, completion: dict[str, Any], name: str) -> bytes:
        require(type(name) is str and name in completion['artifacts'], 'PERSONAL_VIEW_ARTIFACT_NAME')
        path = self.queue.scope.input_path(self.queue.runs / job_id / name)
        require(path.stat().st_nlink == 1, 'PERSONAL_VIEW_ARTIFACT_HARDLINK')
        raw = path.read_bytes()
        require(dict(bytes=len(raw), sha256=sha256(raw).hexdigest()) == completion['artifacts'][name],
                'PERSONAL_VIEW_ARTIFACT_BYTES_CHANGED')
        return raw

    def _completion(self, job_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        queue = self.queue
        require(queue.status(job_id)['state'] == 'COMPLETED', 'PERSONAL_VIEW_RESULT_NOT_COMPLETE')
        completed = queue._read(queue._root(job_id) / 'completion.json')
        accepted = json.loads(self._artifact(job_id, completed, 'acceptance.json'))
        self._parent()
        queue._check_report(accepted)
        require(accepted['result_id'] == completed['result_id'] and
                sha256(self._artifact(job_id, completed, 'acceptance.json')).hexdigest() == completed['acceptance_sha256'],
                'PERSONAL_VIEW_RESULT_BINDING')
        return completed, accepted

    def artifact(self, job_id: str, name: str) -> tuple[bytes, str]:
        require(type(name) is str and name in DOWNLOADS, 'PERSONAL_VIEW_DOWNLOAD_ALLOWLIST')
        completion, _ = self._completion(job_id)
        raw = self._artifact(job_id, completion, name)
        return raw, sha256(raw).hexdigest()

    def detail(self, job_id: str) -> dict[str, Any]:
        completed, accepted = self._completion(job_id)
        segments = {}
        for segment, path in accepted['segments'].items():
            names = completed['artifacts']
            position_name = segment + '/positions.json'
            prefix_only = position_name not in names
            if prefix_only: position_name = segment + '/completed-close-prefix.json'
            positions = json.loads(self._artifact(job_id, completed, position_name))['positions']
            risks = json.loads(self._artifact(job_id, completed, segment + '/risk.json'))['observations']
            orders = json.loads(self._artifact(job_id, completed, segment + '/execution-orders.json'))['orders']
            require(len(positions) == len(risks), 'PERSONAL_VIEW_RISK_GRID')
            points, peak, cash_sum = [], Decimal('30000'), Decimal(0)
            for row, risk in zip(positions, risks, strict=True):
                require(row['session'] == risk['session'] and len(row['holdings']) <= 5, 'PERSONAL_VIEW_POSITION_GRID')
                nav, cash = Decimal(_number(row['net_asset_value'])), Decimal(_number(row['cash']))
                require(nav > 0 and cash >= 0, 'PERSONAL_VIEW_NAV')
                peak = max(peak, nav); cash_sum += cash / nav
                points.append(dict(session=row['session'], nav_cny=str(nav), cash_cny=str(cash),
                    cash_fraction=str(cash / nav), drawdown=str(1 - nav / peak), holdings_count=len(row['holdings']),
                    holdings=dict(row['holdings']), close_prices={code: _number(price) for code, price in row['close_prices'].items()},
                    stop_new=risk['stop_new'], halted=risk['halted']))
            first_stop = next((row for row in risks if row['stop_new']), None)
            filled = [row for row in orders if row['raw_shares'] > 0]
            fifo_name = segment + '/fifo.json'
            fifo = json.loads(self._artifact(job_id, completed, fifo_name)) if fifo_name in names else None
            full_metrics = path.get('metrics')
            require(not prefix_only or full_metrics is None and path.get('accepted_nav') is None,
                    'PERSONAL_VIEW_PREFIX_CANNOT_MINT_FULL_METRICS')
            segments[segment] = dict(state=path['state'], reason=path.get('reason'),
                full_period_metrics=None if full_metrics is None else {key: _number(value) for key, value in full_metrics.items()},
                completed_prefix_only=prefix_only, completed_closes=len(points), initial_cash_cny='30000', points=points,
                mean_cash_fraction=None if not points else str(cash_sum / len(points)),
                empty_closes=sum(not row['holdings'] for row in positions), filled_orders=len(filled),
                filled_fees_cny=str(sum((Decimal(_number(row['fee'])) for row in filled), Decimal(0))),
                fees_may_include_incomplete_session=prefix_only,
                first_stop_new_session=None if first_stop is None else first_stop['session'],
                first_stop_new_reason=None if first_stop is None else first_stop.get('reason'),
                last_completed_holdings={} if not positions else positions[-1]['holdings'],
                holding_audit=None if fifo is None else dict(closed=fifo['closed'], right_censored=fifo['right_censored'],
                    source_sha256=names[fifo_name]['sha256']),
                source_artifact_sha256={name: names[name]['sha256'] for name in
                    [position_name, segment + '/risk.json', segment + '/execution-orders.json']})
        return dict(schema_version='qtrade.personal-regulatory-diagnostic-view.v1', job_id=job_id,
            result_id=accepted['result_id'], parent_result_id=accepted['parent_result_id'],
            parent_reference_id=accepted['parent_reference_id'], prediction_sha256=accepted['prediction_sha256'],
            model_fit_count=0, parent_model_fit_count=1, capital_cny='30000', max_positive_positions=5,
            segments=segments, fee_status=accepted['fee_status'], risk_status=accepted['risk_status'],
            diagnostic_only=True, all_2026_observed=True, cash_reference_interest_modeled=False,
            executable_broad_equity_benchmark_admitted=False, personal_economic_admission=False,
            historical_pit_certified=False, profit_or_alpha_certified=False, paper_admission=False,
            external_order_transmission=False, live_trading_enabled=False)

    def comparison(self, job_id: str) -> dict[str, Any]:
        completed, accepted = self._completion(job_id)
        parent = self._parent()
        for segment, names in accepted['exact_parent_economic_file_sha256'].items():
            for name, expected in names.items():
                artifact = segment + '/' + name
                require(sha256(self._artifact(job_id, completed, artifact)).hexdigest() ==
                        sha256(self._parent_artifact(artifact)).hexdigest() == expected,
                        'PERSONAL_VIEW_COMPARISON_ECONOMIC_BYTES_CHANGED')
        return dict(schema_version='qtrade.personal-regulatory-exact-parent-comparison.v1', job_id=job_id,
            state='EXACT_PARENT_REPLAY_DESCRIPTIVE_NOT_ALPHA', parent_result_id=parent['result_id'],
            replay_result_id=accepted['result_id'], prediction_sha256=accepted['prediction_sha256'],
            parent_prediction_bytes_equal=True, execution_windows_and_economics_equal=True,
            economic_file_sha256=accepted['exact_parent_economic_file_sha256'],
            segments={name: dict(parent_metrics=value['metrics'], replay_metrics=accepted['segments'][name]['metrics'],
                full_metric_comparison_available=value['metrics'] is not None) for name, value in parent['segments'].items()},
            diagnostic_only=True, profit_or_alpha_certified=False, personal_economic_admission=False,
            paper_admission=False, external_order_transmission=False, live_trading_enabled=False)
