import { afterEach, expect, it, vi } from 'vitest'
import { checkedPaperFeedback, checkedPaperFeedbackSnapshot, paperFeedback } from './paperFeedback'
import { feedbackFixture, feedbackSnapshot } from './paperFeedback.fixture'
import { seal } from './paperAccounts.fixture'
import { loadPaperResearchNotes, savePaperResearchNote } from './paperResearchNotes'
import type { PaperResearchNote } from './paperResearchNotes'

afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals(); localStorage.clear() })
it('checks separate signed original contracts and preserves null metrics with no session', async () => {
  const now = Date.now(), value = await checkedPaperFeedback(await feedbackFixture(false, now), now)
  expect(value.completed_sessions).toBe(0)
  expect(value.performance).toBeNull()
  expect(value.contract_comparison?.source.reference_id).toBe('original-frozen-run')
  expect(value.contract_comparison?.rows.find(row => row.dimension === 'EXECUTION_DATES')?.backtest).toBeNull()
  expect(value.contract_comparison?.performance_ranking_allowed).toBe(false)
  const completed = await checkedPaperFeedback(await feedbackFixture(true, now), now)
  expect(completed.performance?.total_fees).toBe('5')
})
it.each(['hash', 'stale', 'zero', 'failure', 'foreign-family', 'rank', 'daily-count', 'future-receipt', 'negative-fees', 'nav'])('rejects %s feedback without an old financial fallback', async fault => {
  const now = Date.now(), value = await feedbackFixture(true, now), contract = value.contract_comparison as Record<string, unknown>
  const performance = value.performance as Record<string, unknown>
  if (fault === 'hash') value.evidence_sha256 = '0'.repeat(64)
  if (fault === 'stale') value.observed_at = new Date(now - 30_000).toISOString()
  if (fault === 'zero') { value.state = 'NO_COMPLETED_SESSIONS'; value.completed_sessions = 0 }
  if (fault === 'failure') value.state = 'EVIDENCE_UNAVAILABLE'
  if (fault === 'foreign-family') (contract.source as Record<string, unknown>).kind = 'EMBEDDED_SIGNED_PORTFOLIO_CONTRACT'
  if (fault === 'rank') contract.performance_ranking_allowed = true
  if (fault === 'daily-count') value.completed_sessions = 2
  if (fault === 'future-receipt') (value.sessions as Array<Record<string, unknown>>)[0].observed_at = new Date(now + 1000).toISOString()
  if (fault === 'negative-fees') performance.total_fees = '-1'
  if (fault === 'nav') performance.net_asset_value = '1'
  await expect(checkedPaperFeedback(fault === 'hash' ? value : await seal(value), now)).rejects.toThrow('无法核验')
})
it('isolates a bad account and binds the fresh outer seal', async () => {
  const now = Date.now(), value = await feedbackSnapshot(false, now)
  const accounts = value.accounts as Array<Record<string, unknown>>
  const reply = await seal({ ...value, accounts: [...accounts, { id: 'bad', label: 'bad', feedback: {} }] })
  const snapshot = await checkedPaperFeedbackSnapshot(reply, now)
  expect(snapshot.accounts[0].feedback?.completed_sessions).toBe(0)
  expect(snapshot.accounts[1].feedback).toBeNull()
})
it('fetches only the additive GET route with no-store and no write', async () => {
  const body = await feedbackSnapshot(), fetcher = vi.fn(async () => new Response(JSON.stringify(body)))
  vi.stubGlobal('fetch', fetcher)
  expect((await paperFeedback(new AbortController().signal)).accounts).toHaveLength(1)
  expect(fetcher).toHaveBeenCalledWith('/api/research/paper-feedback', expect.objectContaining({ method: 'GET', cache: 'no-store', credentials: 'same-origin' }))
})
it('keeps dated candidate and receipt bound research notes local, never account authority', () => {
  const note: PaperResearchNote = { schema_version: 'qtrade.paper-research-note.v1', candidate_id: 'a'.repeat(64), candidate_sha256: 'b'.repeat(64),
    recorded_at: '2026-10-29T10:00:00Z', decision: 'NEW_EXPERIMENT', rationale: 'No completed forward session; test costs independently',
    observed_at: '2026-10-29T09:59:00Z', feedback_evidence_sha256: 'c'.repeat(64), latest_report_sha256: null,
    account_action: false, admission_action: false, model_activation: false }
  expect(savePaperResearchNote(note)).toEqual([note])
  expect(loadPaperResearchNotes(note.candidate_id, note.candidate_sha256)).toEqual([note])
  expect(loadPaperResearchNotes('d'.repeat(64), note.candidate_sha256)).toEqual([])
  expect(() => loadPaperResearchNotes(note.candidate_id, 'd'.repeat(64))).toThrow('无法核验')
  localStorage.setItem(`qtrade.paper-research-notes.v1.${note.candidate_id}`, JSON.stringify([{ ...note, account_action: true }]))
  expect(() => loadPaperResearchNotes(note.candidate_id, note.candidate_sha256)).toThrow('无法核验')
})
