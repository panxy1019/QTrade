import { describe, expect, it } from 'vitest'
import { checkedGeneralComparison } from './generalResearch'
import { generalAuthority, signGeneral } from './generalResearch.fixture'
import { canonicalJson, sha256Hex } from './strategyIdentity'

// Deliberately synthetic software contracts, never native execution evidence.
async function report() {
  const contract = { schema_version: 'qtrade.general-research-comparison-contract.v1',
    observation_class: 'OBSERVED_HISTORY_DEVELOPMENT_VALIDATION', evaluation_segment: 'test',
    costs: { buy_cost_bps: 8, sell_cost_bps: 13, min_cost: 5 } }
  const row = { job_id: '0'.repeat(32), run_id: 'general-' + '0'.repeat(32),
    algorithm_run_id: 'synthetic-native', model_ref: 'a'.repeat(64), factor_ids: ['lowvol20'],
    model_id: 'ridge', model_mode: 'FIT_NEW', segment: 'test', policy_id: 'topk_dropout',
    metrics: { total_return_net: -.1, sharpe_net: null }, rank: null }
  return { ...generalAuthority, schema_version: 'qtrade.general-research-comparison.v1',
    ranking: 'NONE', verification_mode: 'SEALED_COMPLETION_PROJECTION',
    model_activation: false, paper_admission: false,
    groups: [{ group_id: await sha256Hex(canonicalJson(contract)), contract, rows: [row] }],
    excluded: [{ job_id: '1'.repeat(32), run_id: 'general-' + '1'.repeat(32),
      state: 'FAILED', status: { error_code: 'NATIVE_FAILED' }, metrics: null, rank: null }] }
}

describe('general compatible comparison proof', () => {
  it('preserves negative returns, null metrics and original failed identities', async () => {
    const value = await checkedGeneralComparison(await signGeneral(await report()))
    expect(value.groups[0].rows[0].metrics.total_return_net).toBe(-.1)
    expect(value.groups[0].rows[0].metrics.sharpe_net).toBeNull()
    expect(value.excluded[0].metrics).toBeNull()
  })
  it('rejects a resealed display with a mismatched cost contract', async () => {
    const value = await report()
    value.groups[0].contract.costs.min_cost = 0
    await expect(checkedGeneralComparison(await signGeneral(value))).rejects.toThrow()
  })
  it('rejects fake ranks, duplicate portfolio identities and replacing missing with success', async () => {
    const value = await report()
    const duplicate = structuredClone(value)
    duplicate.groups[0].rows.push(duplicate.groups[0].rows[0])
    await expect(checkedGeneralComparison(await signGeneral(duplicate))).rejects.toThrow()
    await expect(checkedGeneralComparison(await signGeneral({ ...value, ranking: 'RANK_ALL' }))).rejects.toThrow()
    await expect(checkedGeneralComparison(await signGeneral({ ...value,
      excluded: [{ ...value.excluded[0], metrics: { total_return_net: 0 } }] }))).rejects.toThrow()
  })
  it('accepts optional read-only archive scope without changing the excluded state or nulls', async () => {
    const value = await report()
    const archive_context = { read_only: true, eligible_for_current_worker: false,
      source_profile_sha256: 'c'.repeat(64) }
    const archived = { ...value, excluded: [{ ...value.excluded[0], state: 'QUEUED', status: null, archive_context }] }
    const checked = await checkedGeneralComparison(await signGeneral(archived))
    expect(checked.excluded[0].state).toBe('QUEUED')
    expect(checked.excluded[0].metrics).toBeNull()
    expect(checked.excluded[0].archive_context).toEqual(archive_context)
    archived.excluded[0].archive_context.read_only = false
    await expect(checkedGeneralComparison(await signGeneral(archived))).rejects.toThrow()
    archived.excluded[0].archive_context.read_only = true
    archived.excluded[0].archive_context.source_profile_sha256 = '/private/source'
    await expect(checkedGeneralComparison(await signGeneral(archived))).rejects.toThrow()
  })
})
