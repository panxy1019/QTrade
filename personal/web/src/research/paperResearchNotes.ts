export type ResearchDisposition = 'KEEP' | 'RETIRE' | 'NEW_EXPERIMENT'
export interface PaperResearchNote {
  schema_version: 'qtrade.paper-research-note.v1'; candidate_id: string; candidate_sha256: string
  recorded_at: string; decision: ResearchDisposition; rationale: string; observed_at: string
  feedback_evidence_sha256: string; latest_report_sha256: string | null
  account_action: false; admission_action: false; model_activation: false
}
const key = (candidate: string) => `qtrade.paper-research-notes.v1.${candidate}`
const hash = (value: unknown) => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value)
export function loadPaperResearchNotes(candidate: string, identity: string): PaperResearchNote[] {
  const raw = localStorage.getItem(key(candidate))
  if (!raw) return []
  if (raw.length > 400_000) throw new Error('本机研究记录无法核验')
  const rows: unknown = JSON.parse(raw)
  if (!Array.isArray(rows) || rows.length > 100 || !rows.every(row => row && typeof row === 'object'
    && Object.keys(row).sort().join() === ['schema_version', 'candidate_id', 'candidate_sha256', 'recorded_at', 'decision', 'rationale', 'observed_at', 'feedback_evidence_sha256', 'latest_report_sha256', 'account_action', 'admission_action', 'model_activation'].sort().join()
    && row.schema_version === 'qtrade.paper-research-note.v1' && row.candidate_id === candidate && row.candidate_sha256 === identity
    && hash(row.candidate_id) && hash(row.candidate_sha256) && hash(row.feedback_evidence_sha256)
    && (row.latest_report_sha256 === null || hash(row.latest_report_sha256))
    && ['KEEP', 'RETIRE', 'NEW_EXPERIMENT'].includes(row.decision)
    && typeof row.rationale === 'string' && row.rationale.trim().length > 0 && row.rationale.length <= 500
    && typeof row.recorded_at === 'string' && Number.isFinite(Date.parse(row.recorded_at))
    && typeof row.observed_at === 'string' && Number.isFinite(Date.parse(row.observed_at))
    && row.account_action === false && row.admission_action === false && row.model_activation === false)) throw new Error('本机研究记录无法核验')
  return rows as PaperResearchNote[]
}
export function savePaperResearchNote(note: PaperResearchNote): PaperResearchNote[] {
  const rows = loadPaperResearchNotes(note.candidate_id, note.candidate_sha256)
  if (rows.length >= 100) throw new Error('本机已有100条研究记录，请先导出保留')
  const next = [...rows, note]
  localStorage.setItem(key(note.candidate_id), JSON.stringify(next))
  return next
}
