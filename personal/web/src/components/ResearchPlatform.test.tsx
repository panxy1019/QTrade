import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import fixture from '../test/fixtures/research-platform.json'
import { ResearchPlatform } from './ResearchPlatform'

const session = vi.hoisted(() => ({ authenticated: true }))
vi.mock('./ResearchWorkflowProvider', () => ({ useResearchWorkflow: () => ({ session }) }))
vi.mock('./NativeWorkbench', () => ({ NativeWorkbench: () => <div data-testid="native-workbench">可执行研究工作台</div> }))
vi.mock('antd', async importOriginal => {
  const original = await importOriginal<typeof import('antd')>()
  return { ...original, Select: (props: { 'aria-label': string; value?: string; disabled?: boolean;
    options: Array<{ value: string; label: string; disabled?: boolean }>; onChange: (value: string) => void }) =>
    <select aria-label={props['aria-label']} value={props.value ?? ''} disabled={props.disabled} onChange={event => props.onChange(event.target.value)}>
      <option value="">选择</option>{props.options.map(row => <option key={row.value} value={row.value} disabled={row.disabled}>{row.label}</option>)}
    </select> }
})
afterEach(() => { vi.unstubAllGlobals(); session.authenticated = true })

function mount({ unavailable = false, mismatched = false, mode = 'plan' }: {
  unavailable?: boolean; mismatched?: boolean; mode?: 'plan' | 'libraries'
} = {}) {
  const onModelPlan = vi.fn(), onFactorPlan = vi.fn()
  const fetcher = vi.fn(async (url: RequestInfo | URL, options?: RequestInit) => {
    if (String(url).endsWith('/platform')) return { ok: true, json: async () => unavailable ? {} : fixture.platform }
    if (String(url).endsWith('/platform/experiments')) return { ok: true, json: async () => ({}) }
    const body = JSON.parse(String(options?.body))
    const reply = fixture.previews.find(row => row.plan.spec.name === body.spec.name)!
    return { ok: true, json: async () => mismatched ? { ...reply, catalog_sha256: '0'.repeat(64) } : reply }
  })
  vi.stubGlobal('fetch', fetcher)
  render(<ResearchPlatform mode={mode} onModelPlan={onModelPlan} onFactorPlan={onFactorPlan} />)
  return { fetcher, onModelPlan, onFactorPlan }
}

async function choose(kind: 'MODEL' | 'FACTOR') {
  const index = fixture.platform.catalog.plan_defaults.findIndex(row => row.signal.kind === kind)
  fireEvent.change(await screen.findByLabelText('研究计划起点'), { target: { value: String(index) } })
  return fixture.platform.catalog.plan_defaults[index]
}

describe('research platform controls', () => {
  it('shows unavailable without fabricated component choices or fallback results', async () => {
    const { fetcher } = mount({ unavailable: true })
    await screen.findByText('研究平台目录不可用；不使用示例组件或旧成功状态代替')
    expect(screen.queryByLabelText('研究计划起点')).not.toBeInTheDocument()
    expect(fetcher.mock.calls.some(([, options]) => options?.method === 'POST')).toBe(false)
    expect(screen.getByTestId('native-workbench')).toBeInTheDocument()
  })

  it('lists real catalog capability states and links to the existing result comparison', async () => {
    mount({ mode: 'libraries' })
    await screen.findByRole('tab', { name: /策略模板/ })
    fireEvent.click(screen.getByRole('tab', { name: /策略模板/ }))
    expect(await screen.findByText('仅本地适配 · 未接队列')).toBeInTheDocument()
    expect(screen.getByText('未实现')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: '查看真实历史策略对照' })).toHaveAttribute('href', '#/backtest')
  })

  it('keeps anonymous freeze closed and preserves the chosen version and exact decimal strings', async () => {
    session.authenticated = false
    const { fetcher } = mount()
    const selected = await choose('MODEL')
    expect(screen.getByLabelText('统一计划数据版本')).toHaveValue(selected.data_version_id)
    expect(screen.getByLabelText('统一计划buy_cost_bps')).toHaveValue(selected.execution.buy_cost_bps)
    expect(screen.getByRole('button', { name: '校验并冻结统一计划' })).toBeDisabled()
    expect(fetcher.mock.calls.some(([, options]) => options?.method === 'POST')).toBe(false)
  })

  it('imports a verified model plan into the existing form without submitting a job and clears preview on edits', async () => {
    const { fetcher, onModelPlan } = mount()
    const selected = await choose('MODEL')
    fireEvent.click(screen.getByRole('button', { name: '校验并冻结统一计划' }))
    const load = await screen.findByRole('button', { name: '将冻结计划载入下方模型表单' })
    expect(screen.getByText('统一计划预算尚未由原模型工作流执行')).toBeInTheDocument()
    fireEvent.click(load)
    expect(onModelPlan).toHaveBeenCalledWith(expect.objectContaining({ name: selected.name,
      data_binding: expect.objectContaining({ data_version_id: selected.data_version_id }), segments: selected.segments }))
    const requests = fetcher.mock.calls.filter(([, options]) => options?.method === 'POST')
    expect(requests).toHaveLength(1)
    expect(requests[0][0]).toBe('/api/research/platform/plan-preview')
    expect(JSON.parse(String(requests[0][1]?.body))).toEqual({ catalog_sha256: fixture.platform.catalog.catalog_sha256, spec: selected })
    fireEvent.change(screen.getByLabelText('统一计划名称'), { target: { value: 'edited-plan' } })
    expect(screen.queryByRole('button', { name: '将冻结计划载入下方模型表单' })).not.toBeInTheDocument()
  })

  it('routes a factor plan only to registration and rejects an unrelated catalog preview', async () => {
    const { onModelPlan, onFactorPlan } = mount()
    await choose('FACTOR')
    fireEvent.click(screen.getByRole('button', { name: '校验并冻结统一计划' }))
    fireEvent.click(await screen.findByRole('button', { name: '将冻结计划载入下方因子登记表单' }))
    expect(onFactorPlan).toHaveBeenCalledTimes(1)
    expect(onModelPlan).not.toHaveBeenCalled()
    expect(screen.getByText('仅研究登记可用')).toBeInTheDocument()
  })

  it('refuses to expose an import action after a stale preview response', async () => {
    mount({ mismatched: true })
    await choose('MODEL')
    fireEvent.click(screen.getByRole('button', { name: '校验并冻结统一计划' }))
    await waitFor(() => expect(screen.getByText('计划预览与当前组件目录不一致，请刷新后重试')).toBeInTheDocument())
    expect(screen.queryByRole('button', { name: '将冻结计划载入下方模型表单' })).not.toBeInTheDocument()
  })
})
