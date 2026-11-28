import { useCallback } from 'react'
import { useReadOnlySnapshot } from './useReadOnlySnapshot'
import { useResearchWorkflow } from '../components/ResearchWorkflowProvider'
import { loadCurrentPaper, loadCurrentResearchCatalog, loadCurrentResearchHealth, loadCurrentResearchJobs, loadDailyDataStatus } from '../api/currentPlatform'

export function useCurrentPlatform(refresh: number) {
  const { session } = useResearchWorkflow()
  const jobsLoader = useCallback((signal: AbortSignal) => session.authenticated ? loadCurrentResearchJobs(signal) : Promise.resolve(null), [session.authenticated])
  const paperLoader = useCallback((signal: AbortSignal) => session.authenticated ? loadCurrentPaper(signal) : Promise.resolve(null), [session.authenticated])
  const data = useReadOnlySnapshot(loadDailyDataStatus, 15_000, refresh)
  const catalog = useReadOnlySnapshot(loadCurrentResearchCatalog, 30_000, refresh)
  const health = useReadOnlySnapshot(loadCurrentResearchHealth, 15_000, refresh)
  const jobs = useReadOnlySnapshot(jobsLoader, 15_000, refresh)
  const paper = useReadOnlySnapshot(paperLoader, 15_000, refresh)
  return { session, data, catalog, health, jobs, paper }
}
