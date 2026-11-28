import { describe, expect, it } from 'vitest'
import fixture from '../test/fixtures/platform-experiments.json'
import { checkedPlatformExperiments, constantPredictionWarning, metricText, signalName } from './platformExperiments'
import type { ExperimentRow } from './platformExperiments'
import { canonicalJson, sha256Hex } from './strategyIdentity'

async function seal(value: Record<string, unknown>) {
  const body = Object.fromEntries(Object.entries(value).filter(([key]) => key !== 'evidence_sha256'))
  return { ...body, evidence_sha256: await sha256Hex(canonicalJson(body)) }
}
describe('read-only experiment comparison browser contract', () => {
  it('verifies Python-produced projection of sealed synthetic archives and keeps nulls', async () => {
    const value = await checkedPlatformExperiments(fixture)
    const failed = value.comparison!.rows.find(row => row.state === 'FAILED_NO_ACCEPTED_BACKTEST_RESULT')!
    expect(failed.metrics).toBeNull()
    expect(failed.performance_rank).toBeNull()
    expect(failed.rejected_execution_context?.unpriced_holdings).toEqual(['SH605258'])
    expect(value.comparison!.groups.filter(group => group.kind === 'NET_PORTFOLIO')).toHaveLength(1)
    expect(metricText(null, true)).toBe('未提供')
    expect(metricText('0', true)).toBe('0.00%')
  })
  it('accepts explicit unavailability without fabricating a comparison', async () => {
    const value = await seal({ ...fixture, state: 'UNAVAILABLE', reason: 'NOT_CONFIGURED', comparison: null })
    expect((await checkedPlatformExperiments(value)).comparison).toBeNull()
  })
  it('verifies an indexed selection independently and accepts an unavailable listed archive', async () => {
    const metadata = { archives: [{ id: 'short', label: '短窗口', available: true },
      { id: 'long', label: '长窗口', available: false }], selected_archive_id: 'short', index_sha256: 'a'.repeat(64) }
    const selected = await checkedPlatformExperiments(await seal({ ...fixture, ...metadata }), 'short')
    expect(selected.archives).toEqual(metadata.archives)
    expect(selected.comparison).toEqual(fixture.comparison)
    const absent = await seal({ ...fixture, ...metadata, selected_archive_id: 'long',
      state: 'UNAVAILABLE', reason: 'INVALID_SOURCE', comparison: null })
    expect((await checkedPlatformExperiments(absent, 'long')).comparison).toBeNull()
    await expect(checkedPlatformExperiments(selected, 'long')).rejects.toThrow('校验')
    await expect(checkedPlatformExperiments(fixture, 'short')).rejects.toThrow('校验')
  })
  it.each(['duplicate', 'unknown', 'availability', 'path', 'partial', 'oversized', 'bad-label'])(
    'rejects invalid index metadata: %s', async kind => {
      const metadata: Record<string, unknown> = { archives: [{ id: 'short', label: '短窗口', available: true }],
        selected_archive_id: 'short', index_sha256: 'a'.repeat(64) }
      if (kind === 'duplicate') metadata.archives = [
        { id: 'short', label: '短窗口', available: true }, { id: 'short', label: '重复', available: true }]
      if (kind === 'unknown') metadata.selected_archive_id = 'unknown'
      if (kind === 'availability') metadata.archives = [{ id: 'short', label: '短窗口', available: false }]
      if (kind === 'path') metadata.archives = [{ id: 'short', label: '短窗口', available: true, path: '/private/comparison.json' }]
      if (kind === 'partial') delete metadata.index_sha256
      if (kind === 'oversized') metadata.archives = Array.from({ length: 17 }, (_, i) => ({ id: `a-${i}`, label: '窗口', available: true }))
      if (kind === 'bad-label') metadata.archives = [{ id: 'short', label: '坏\n标签', available: true }]
      await expect(checkedPlatformExperiments(await seal({ ...fixture, ...metadata }))).rejects.toThrow('校验')
    })
  it('rejects changed content, authority escalation and a zero-valued failed result', async () => {
    const changed = structuredClone(fixture)
    changed.comparison.rows[0].run_id = 'tampered'
    await expect(checkedPlatformExperiments(changed)).rejects.toThrow('摘要')
    await expect(checkedPlatformExperiments(await seal({ ...fixture, paper_admission: true }))).rejects.toThrow('校验')
    const failed = structuredClone(fixture)
    failed.comparison.rows.find(row => row.state === 'FAILED_NO_ACCEPTED_BACKTEST_RESULT')!.fees_cny = '0'
    await expect(checkedPlatformExperiments(await seal(failed))).rejects.toThrow('校验')
  })
  it('rejects cross-group or missing group ranks even with an intact envelope seal', async () => {
    const changed = structuredClone(fixture)
    changed.comparison.rows.find(row => row.state === 'ACCEPTED_RESEARCH_RESULT')!.net_group_id = 'net-' + '0'.repeat(64)
    await expect(checkedPlatformExperiments(await seal(changed))).rejects.toThrow('分组')
    const other = structuredClone(fixture)
    other.comparison.groups.find(group => group.kind === 'NET_PORTFOLIO')!.ranked = false
    await expect(checkedPlatformExperiments(await seal(other))).rejects.toThrow('校验')
  })
  it('keeps controlled-v2 identity and rejects a mismatched startup seed in a synthetic display row', async () => {
    const value = structuredClone(fixture)
    const row = value.comparison.rows[0] as unknown as ExperimentRow
    row.source.archive_kind = 'qtrade.signal-portfolio-archive.v2'
    row.execution_context_policy = 'CPYTHON_STARTUP_HASHSEED_0_NATIVE_QLIB_TIE_V1'
    row.execution_context = { schema_version: 'qtrade.research-execution-context.v1',
      policy: row.execution_context_policy, environment: { PYTHONHASHSEED: '0' }, hash_randomization: 0,
      evidence_scope: 'SYNTHETIC_DISPLAY_TEST_ONLY' }
    const accepted = await checkedPlatformExperiments(await seal(value))
    expect(accepted.comparison!.rows[0].source.archive_kind).toBe('qtrade.signal-portfolio-archive.v2')
    row.execution_context.environment = { PYTHONHASHSEED: '1' }
    await expect(checkedPlatformExperiments(await seal(value))).rejects.toThrow('校验')
  })
  it('names synthetic Alpha158 rows by signal kind or model reference without enabling a submission mode', () => {
    const base = structuredClone(fixture.comparison.rows[0]) as unknown as ExperimentRow
    const model = { ...base, signal_kind: 'QLIB_ALPHA158_LGBM', model_ref: {
      kind: 'QLIB_ALPHA158_LGBM', evidence_scope: 'SYNTHETIC_DISPLAY_TEST_ONLY' } }
    expect(signalName(model)).toBe('Alpha158 · LightGBM')
    expect(signalName({ ...model, signal_kind: null })).toBe('Alpha158 · LightGBM')
    expect(signalName({ ...base, signal_kind: 'FACTOR_RIDGE' })).toBe('Ridge 因子模型')
    expect(constantPredictionWarning(base)).toBeNull()
    expect(constantPredictionWarning({ ...model, limitations: [
      'NATIVE_TIE_RANKING_NO_CROSS_SECTIONAL_MODEL_ALPHA_CLAIM' ] })).toBe(
      '常数预测；无横截面区分，IC/RankIC未定义；净收益不能视为模型选股能力')
  })
})
