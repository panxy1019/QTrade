import { completedView, preparedView, seal } from './observedPaper.fixture'

export { seal }
export async function paperAccountFixture(kind: 'FIXED_FACTOR' | 'FACTOR_RIDGE' = 'FIXED_FACTOR', completed = false, now = Date.now()) {
  const original = await (completed ? completedView() : preparedView())
  const account = original.account as Record<string, unknown>
  const refs = ['momentum20', 'reversal5', 'lowvol20'].map((name, i) => ({
    factor_id: `qtrade.price.${name}`, factor_version: String(i + 6).repeat(64), definition_sha256: (i + 11).toString(16).repeat(64),
  }))
  return seal({ ...original, schema_version: 'qtrade.paper-account-view.v2', observed_at: new Date(now).toISOString(),
    account: { ...account, candidate_id: (kind === 'FIXED_FACTOR' ? 'a' : '8').repeat(64), signal_kind: kind,
      factor_ref: kind === 'FIXED_FACTOR' ? account.factor_ref : null,
      model_ref: kind === 'FIXED_FACTOR' ? null : { experiment_id: 'factor-model-' + '7'.repeat(32),
        specification_sha256: '6'.repeat(64), manifest_sha256: '5'.repeat(64), ordered_factor_refs: refs } },
    lifecycle: { state: 'REPORTED', last_report_state: 'TARGET_FROZEN_AWAIT_OPEN',
      last_report_at: '2026-10-29T18:00:00+08:00', process_state: 'UNKNOWN', terminal_reason: null, reconciliation_required: false },
    target: { target_id: (kind === 'FIXED_FACTOR' ? '1' : '2').repeat(64), session: '2026-10-30',
      version_binding: kind === 'FIXED_FACTOR' ? null : { data_version_id: '3'.repeat(64), actual_end: '2026-10-29',
        generated_at: '2026-10-29T17:00:00+08:00', execution_at: '2026-10-30T09:30:00+08:00',
        frozen_at: '2026-10-29T17:01:00+08:00', commit_checked_at: '2026-10-29T17:02:00+08:00', packet_sha256: '4'.repeat(64) } } })
}
export async function paperAccountsFixture(completed = false, now = Date.now()) {
  const lowvol = await paperAccountFixture('FIXED_FACTOR', completed, now)
  const ridge = await paperAccountFixture('FACTOR_RIDGE', false, now)
  const { account: _account, lifecycle: _lifecycle, target: _target, latest_completed: _completed, ...header } = lowvol
  void _account; void _lifecycle; void _target; void _completed
  return seal({ ...header, schema_version: 'qtrade.paper-accounts-view.v1', accounts: [
    { id: 'lowvol', label: '低波内部 Paper', view: lowvol }, { id: 'ridge', label: '冻结 Ridge 内部 Paper', view: ridge },
  ] })
}
