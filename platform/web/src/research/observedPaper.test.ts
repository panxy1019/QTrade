import { describe, expect, it } from 'vitest'
import { checkedObservedPaper } from './observedPaper'
import { completedView, preparedView, seal } from './observedPaper.fixture'

describe('observed internal Paper evidence', () => {
  it('keeps prepared accounts unstarted and accepts a complete dated accounting receipt', async () => {
    expect((await checkedObservedPaper(await preparedView())).latest_completed).toBeNull()
    const value = await checkedObservedPaper(await completedView())
    expect(value.lifecycle.process_state).toBe('UNKNOWN')
    expect(value.latest_completed?.fees).toBe('1')
  })
  it('rejects a forged online state, private field, tampered seal and contradictory prepared balance', async () => {
    const prepared = await preparedView(), lifecycle = prepared.lifecycle as Record<string, unknown>
    for (const bad of [
      await seal({ ...prepared, lifecycle: { ...lifecycle, process_state: 'RUNNING' } }),
      await seal({ ...prepared, server_path: '/private/input' }),
      { ...prepared, evidence_sha256: '0'.repeat(64) },
      await seal({ ...prepared, latest_completed: (await completedView()).latest_completed }),
    ]) await expect(checkedObservedPaper(bad)).rejects.toThrow('无法核验')
  })
  it('rejects expired views and inconsistent truncation without converting unknown NAV to zero', async () => {
    const complete = await completedView(), c = complete.latest_completed as Record<string, unknown>
    await expect(checkedObservedPaper(await seal({ ...complete, observed_at: new Date(Date.now() - 40_000).toISOString() }))).rejects.toThrow()
    await expect(checkedObservedPaper(await seal({ ...complete, latest_completed: { ...c, fill_count: 2 } }))).rejects.toThrow()
    const missing = await checkedObservedPaper(await seal({ ...complete, latest_completed: { ...c, net_asset_value: null, forward_return: null } }))
    expect(missing.latest_completed?.net_asset_value).toBeNull()
  })
})
