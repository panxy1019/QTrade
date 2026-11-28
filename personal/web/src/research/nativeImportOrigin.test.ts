import { describe, expect, it } from 'vitest'
import { checkedGeneralJob } from './generalResearch'
import { signGeneral, syntheticGeneralJob } from './generalResearch.fixture'

async function imported() {
  const { evidence_sha256: evidence, ...job } = await syntheticGeneralJob('COMPLETE')
  void evidence
  const run = 'qlib-core-' + '1'.repeat(32)
  return { ...job, status: { ...job.status, algorithm_run_id: run }, origin: {
    kind: 'VERIFIED_OFFLINE_NATIVE_IMPORT', imported_at: job.submitted_at,
    native_started_at: '2026-01-01T00:00:00Z', native_elapsed_seconds: '321.25',
    native_run_id: run, native_result_file_sha256: '2'.repeat(64),
  } }
}

describe('honest offline native origin metadata', () => {
  it('keeps the actual native duration separate from import registration time', async () => {
    const job = await checkedGeneralJob(await signGeneral(await imported()))
    expect(job.origin?.native_elapsed_seconds).toBe('321.25')
    expect(job.origin?.imported_at).toBe(job.submitted_at)
  })
  it.each(['run', 'clock', 'duration', 'state'])('rejects an inconsistent signed origin: %s', async key => {
    const job = await imported()
    if (key === 'run') job.origin.native_run_id = 'qlib-core-' + '3'.repeat(32)
    else if (key === 'clock') job.origin.native_started_at = '2099-01-01T00:00:00Z'
    else if (key === 'duration') job.origin.native_elapsed_seconds = 'NaN'
    else job.state = 'QUEUED'
    await expect(checkedGeneralJob(await signGeneral(job))).rejects.toThrow()
  })
})
