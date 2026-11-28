import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { generalAuthority, signGeneral } from '../research/generalResearch.fixture'
import type { GeneralResult } from '../research/generalResearch'
import { checkedGeneralCurve } from '../research/generalResearch'
import { GeneralResearchCurve } from './GeneralResearchCurve'

vi.mock('../charts/ChartRenderer', () => ({ default: ({ option }: { option: unknown }) => <div data-testid="curve-chart">{JSON.stringify(option)}</div> }))
vi.mock('antd', async importOriginal => {
  const original = await importOriginal<typeof import('antd')>()
  return { ...original, Select: (props: { 'aria-label': string; value: string; options: {value: string; label: string}[]; onChange: (value: string) => void }) =>
    <select aria-label={props['aria-label']} value={props.value} onChange={event => props.onChange(event.target.value)}>
      {props.options.map(row => <option key={row.value} value={row.value}>{row.label}</option>)}
    </select> }
})
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks() })
const id = '0'.repeat(32)
const result = { job_id: id, run_id: 'general-' + id, profile_sha256: 'a'.repeat(64), result: {
  portfolio_runs: [{ segment: 'test', policy_id: 'equal_daily', state: 'COMPLETE_RESEARCH_ONLY' },
    { segment: 'valid', policy_id: 'topk_dropout', state: 'REJECTED' }] } } as GeneralResult
async function curve(state: 'AVAILABLE' | 'REJECTED') {
  return signGeneral({ ...generalAuthority, schema_version: 'qtrade.general-research-curve.v1', job_id: id,
    run_id: result.run_id, profile_sha256: result.profile_sha256,
    segment: state === 'AVAILABLE' ? 'test' : 'valid', policy_id: state === 'AVAILABLE' ? 'equal_daily' : 'topk_dropout',
    state, reason: state === 'REJECTED' ? 'MISSING_MARK' : null, initial_cash: '1000000', benchmark_reason: null,
    points: state === 'AVAILABLE' ? [{ date: '2026-01-02', equity: '980000', drawdown: '-0.02', market_benchmark: null },
      { date: '2026-01-05', equity: '990000', drawdown: '-0.01', market_benchmark: '1001000' }] : [] })
}
it('plots verified values and leaves a missing benchmark as a gap; rejected portfolios have no chart', async () => {
  vi.stubGlobal('fetch', vi.fn(async (url: RequestInfo | URL) => ({ ok: true, json: async () => curve(String(url).includes('valid') ? 'REJECTED' : 'AVAILABLE') })))
  render(<GeneralResearchCurve result={result} />)
  await waitFor(() => expect(screen.getAllByTestId('curve-chart')).toHaveLength(2))
  expect(screen.getByText('部分市场基准净值不可核验，图中保留缺口')).toBeInTheDocument()
  expect(screen.getAllByTestId('curve-chart')[0]).toHaveTextContent('980000')
  expect(screen.getAllByTestId('curve-chart')[0]).toHaveTextContent('null')
  fireEvent.change(screen.getByLabelText('净值组合'), { target: { value: 'valid/topk_dropout' } })
  expect(await screen.findByText('该组合被拒绝，没有有效净值曲线')).toBeInTheDocument()
  expect(screen.queryByTestId('curve-chart')).not.toBeInTheDocument()
})
it('rejects altered identity or non-monotonic curve dates', async () => {
  const signed = await curve('AVAILABLE')
  await expect(checkedGeneralCurve(signed, result, 'valid', 'equal_daily')).rejects.toThrow()
  const { evidence_sha256: _ignored, ...body } = signed
  void _ignored
  const bad = await signGeneral({ ...body, points: [...body.points].reverse() })
  await expect(checkedGeneralCurve(bad, result, 'test', 'equal_daily')).rejects.toThrow()
})
