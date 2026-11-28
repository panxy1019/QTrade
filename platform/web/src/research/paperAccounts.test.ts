import { afterEach, describe, expect, it, vi } from 'vitest'
import { checkedPaperAccount, checkedPaperAccounts, paperAccounts } from './paperAccounts'
import { paperAccountFixture, paperAccountsFixture, seal } from './paperAccounts.fixture'
import backendFixture from './paperAccounts.backend.fixture.json'

type Doc = Record<string, unknown>
const doc = (value: unknown) => value as Doc
const now = Date.parse('2026-10-29T21:00:00+08:00')
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers() })

describe('separately signed internal Paper accounts', () => {
  it('consumes the original backend DTO from both synthetic owners without rewriting accounting timestamps or seals', async () => {
    const value = await checkedPaperAccounts(backendFixture, Date.parse(backendFixture.observed_at))
    expect(value.accounts.map(row => row.error)).toEqual([null, null])
    const [factor, ridge] = value.accounts.map(row => row.view!)
    expect(factor.latest_completed?.observed_at).toBe('2026-11-03 09:30:00+00:00')
    expect(factor.latest_completed?.fills).toHaveLength(2)
    expect(ridge.account?.model_ref?.experiment_id).toMatch(/^factor-model-[a-f0-9]{32}$/)
    expect(ridge.target?.version_binding?.execution_at).toBe('2026-11-03T09:30:00+08:00')
    expect(ridge.latest_completed?.cash).toBe('100000')
    expect(ridge.evidence_sha256).toBe(backendFixture.accounts[1].view.evidence_sha256)
  })
  it('keeps the fixed factor and frozen Ridge identities, ordered inputs and targets separate', async () => {
    const value = await checkedPaperAccounts(await paperAccountsFixture(true, now), now)
    const [lowvol, ridge] = value.accounts.map(row => row.view!)
    expect(lowvol.account?.model_ref).toBeNull()
    expect(lowvol.account?.signal_kind).toBe('FIXED_FACTOR')
    expect(ridge.account?.factor_ref).toBeNull()
    expect(ridge.account?.model_ref?.experiment_id).toBe('factor-model-' + '7'.repeat(32))
    expect(ridge.account?.model_ref?.ordered_factor_refs.map(ref => ref.factor_id)).toEqual([
      'qtrade.price.momentum20', 'qtrade.price.reversal5', 'qtrade.price.lowvol20',
    ])
    expect(lowvol.target?.version_binding).toBeNull()
    expect(ridge.target?.version_binding?.execution_at).toBe('2026-10-30T09:30:00+08:00')
    expect(lowvol.latest_completed?.fees).toBe('1')
    expect(ridge.latest_completed).toBeNull()
    expect(ridge.lifecycle.process_state).toBe('UNKNOWN')
  })

  it('isolates a bad per-account seal while rejecting a bad outer seal or authority', async () => {
    const reply = await paperAccountsFixture(true, now), rows = reply.accounts as Doc[]
    const bad = await seal({ ...reply, accounts: [rows[0], { ...rows[1], view: { ...doc(rows[1].view), evidence_sha256: '0'.repeat(64) } }] })
    const value = await checkedPaperAccounts(bad, now)
    expect(value.accounts[0].view?.latest_completed?.cash).toBe('99899')
    expect(value.accounts[1].view).toBeNull()
    expect(value.accounts[1].error).toContain('未知')
    await expect(checkedPaperAccounts({ ...reply, evidence_sha256: '0'.repeat(64) }, now)).rejects.toThrow('无法核验')
    await expect(checkedPaperAccounts(await seal({ ...reply, live_trading_enabled: true }), now)).rejects.toThrow()
    await expect(checkedPaperAccounts(await seal({ ...reply, private_path: 'private' }), now)).rejects.toThrow()
  })

  it('rejects contradictory signal families and duplicate or incomplete model refs', async () => {
    const original = await paperAccountFixture('FACTOR_RIDGE', false, now), a = doc(original.account), m = doc(a.model_ref)
    for (const account of [
      { ...a, factor_ref: doc((await paperAccountFixture('FIXED_FACTOR', false, now)).account).factor_ref },
      { ...a, signal_kind: 'FIXED_FACTOR' },
      { ...a, model_ref: { ...m, experiment_id: '7'.repeat(64) } },
      { ...a, model_ref: { ...m, ordered_factor_refs: [(m.ordered_factor_refs as unknown[])[0]] } },
      { ...a, model_ref: { ...m, ordered_factor_refs: Array(3).fill((m.ordered_factor_refs as unknown[])[0]) } },
    ]) await expect(checkedPaperAccount(await seal({ ...original, account }), now)).rejects.toThrow()
  })

  it('rejects future report or accounting clocks, stale projections and fabricated live process state', async () => {
    const original = await paperAccountFixture('FIXED_FACTOR', true, now)
    const s = doc(original.lifecycle), c = doc(original.latest_completed)
    for (const mutation of [
      { observed_at: new Date(now + 5_001).toISOString() }, { observed_at: new Date(now - 30_000).toISOString() },
      { lifecycle: { ...s, process_state: 'RUNNING' } },
      { lifecycle: { ...s, last_report_at: new Date(now + 1).toISOString() } },
      { latest_completed: { ...c, observed_at: new Date(now + 1).toISOString() } },
      { latest_completed: { ...c, fills: [{ ...doc((c.fills as unknown[])[0]), timestamp: new Date(now + 1).toISOString() }] } },
    ]) await expect(checkedPaperAccount(await seal({ ...original, ...mutation }), now)).rejects.toThrow()
  })

  it('verifies target version clocks and refuses fixed-factor target bindings', async () => {
    const original = await paperAccountFixture('FACTOR_RIDGE', false, now), target = doc(original.target), b = doc(target.version_binding)
    for (const binding of [
      { ...b, generated_at: '2026-10-30T09:30:00+08:00' }, { ...b, frozen_at: '2026-10-29T17:03:00+08:00' },
      { ...b, commit_checked_at: '2026-10-30T09:30:00+08:00' }, { ...b, actual_end: '2026-10-30' },
      { ...b, execution_at: '2026-10-31T09:30:00+08:00' }, { ...b, data_version_id: 'bad' },
    ]) await expect(checkedPaperAccount(await seal({ ...original, target: { ...target, version_binding: binding } }), now)).rejects.toThrow()
    const fixed = await paperAccountFixture('FIXED_FACTOR', false, now)
    await expect(checkedPaperAccount(await seal({ ...fixed, target }), now)).rejects.toThrow()
  })

  it('enforces original five-name scope, bounded rows, counts and plain decimal amounts', async () => {
    const original = await paperAccountFixture('FIXED_FACTOR', true, now), a = doc(original.account), c = doc(original.latest_completed)
    for (const mutation of [
      { account: { ...a, instruments: ['SH600000'] } },
      { latest_completed: { ...c, cash: '1e5' } }, { latest_completed: { ...c, fees: '-1' } },
      { latest_completed: { ...c, fill_count: 2 } },
      { latest_completed: { ...c, holdings: [{ instrument: 'SZ000001', quantity: 100 }] } },
      { latest_completed: { ...c, orders: Array(51).fill((c.orders as unknown[])[0]), order_count: 51 } },
      { latest_completed: { ...c, orders: [{ ...doc((c.orders as unknown[])[0]), gateway: 'private' }] } },
    ]) await expect(checkedPaperAccount(await seal({ ...original, ...mutation }), now)).rejects.toThrow()
    const unknown = await checkedPaperAccount(await seal({ ...original, latest_completed: { ...c, net_asset_value: null, forward_return: null, turnover: null } }), now)
    expect(unknown.latest_completed?.net_asset_value).toBeNull()
    const truncated = await checkedPaperAccount(await seal({ ...original, latest_completed: { ...c, fills: [], fill_count: 51, fills_truncated: true, fees: '123' } }), now)
    expect(truncated.latest_completed?.fees).toBe('123')
  })

  it('preserves prepared balances as unknown and bounds the account index without ambiguous identities', async () => {
    const original = await paperAccountFixture('FIXED_FACTOR', false, now)
    const prepared = await seal({ ...original, target: null, lifecycle: { ...doc(original.lifecycle), state: 'PREPARED', process_state: 'NOT_STARTED' } })
    expect((await checkedPaperAccount(prepared, now)).latest_completed).toBeNull()
    await expect(checkedPaperAccount(await seal({ ...prepared, latest_completed: (await paperAccountFixture('FIXED_FACTOR', true, now)).latest_completed }), now)).rejects.toThrow()
    const reply = await paperAccountsFixture(false, now), rows = reply.accounts as Doc[]
    for (const accounts of [Array(11).fill(rows[0]), [rows[0], rows[0]], [{ ...rows[0], id: '../secret' }], [{ ...rows[0], label: '/private/path' }]]) {
      await expect(checkedPaperAccounts(await seal({ ...reply, accounts }), now)).rejects.toThrow()
    }
    expect((await checkedPaperAccounts(await seal({ ...reply, accounts: [] }), now)).accounts).toEqual([])
  })
})

describe('bounded read-only account transport', () => {
  it('uses an authenticated no-store GET with no selectors', async () => {
    const body = await paperAccountsFixture(), fetcher = vi.fn(async () => new Response(JSON.stringify(body)))
    vi.stubGlobal('fetch', fetcher)
    expect((await paperAccounts(new AbortController().signal)).accounts).toHaveLength(2)
    expect(fetcher).toHaveBeenCalledWith('/api/research/paper-accounts', expect.objectContaining({ method: 'GET', cache: 'no-store', credentials: 'same-origin' }))
  })
  it('fails closed on authentication, oversized responses, and a five-second stalled request', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('{}', { status: 401 })))
    await expect(paperAccounts(new AbortController().signal)).rejects.toThrow('登录')
    vi.stubGlobal('fetch', vi.fn(async () => new Response(' '.repeat(1_048_577))))
    await expect(paperAccounts(new AbortController().signal)).rejects.toThrow('无法核验')
    vi.useFakeTimers()
    const stalled = vi.fn((input: unknown, options: unknown) => { void input; void options; return new Promise<Response>(() => {}) })
    vi.stubGlobal('fetch', stalled)
    const pending = expect(paperAccounts(new AbortController().signal)).rejects.toThrow('超时')
    await vi.advanceTimersByTimeAsync(5000)
    await pending
    expect((stalled.mock.calls[0][1] as RequestInit).signal?.aborted).toBe(true)
  })
})
