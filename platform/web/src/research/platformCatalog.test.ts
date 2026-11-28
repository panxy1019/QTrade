import { describe, expect, it } from 'vitest'
import fixture from '../test/fixtures/research-platform.json'
import { checkedExperimentPlan, checkedPlatformCatalog, factorRegistrationFromPlan, modelWorkflowFromPlan, supportLabel } from './platformCatalog'
import type { ExperimentPlan, ExperimentPlanSpec } from './platformCatalog'
import { canonicalJson, sha256Hex } from './strategyIdentity'

async function seal(value: Record<string, unknown>, hashField: string) {
  const body = Object.fromEntries(Object.entries(value).filter(([key]) => key !== 'evidence_sha256' && key !== hashField))
  const signed = { ...body, [hashField]: await sha256Hex(canonicalJson(body)) }
  return { ...signed, evidence_sha256: await sha256Hex(canonicalJson(signed)) }
}

describe('research platform browser contract', () => {
  it('verifies actual Python-built catalogs and every plan without inventing browser defaults', async () => {
    const catalog = await checkedPlatformCatalog(fixture.platform)
    expect(catalog.plan_defaults.length).toBeGreaterThan(1)
    expect(catalog.datasets.some(row => row.calendar === null)).toBe(true)
    for (const reply of fixture.previews) {
      const plan = await checkedExperimentPlan(reply, reply.plan.spec as ExperimentPlanSpec, catalog)
      if (plan.spec.signal.kind === 'MODEL') {
        const spec = modelWorkflowFromPlan(plan)!
        expect(spec.data_binding?.data_version_id).toBe(plan.spec.data_version_id)
        expect(spec.segments).toEqual(plan.spec.segments)
      } else {
        expect(factorRegistrationFromPlan(plan)?.factor_ref).toEqual(plan.spec.signal.factor_ref)
        expect(modelWorkflowFromPlan(plan)).toBeNull()
      }
    }
  })

  it('fails closed on changed catalog content and separately signed authority escalation', async () => {
    const changed = structuredClone(fixture.platform)
    changed.catalog.models[0].name = 'tampered'
    await expect(checkedPlatformCatalog(changed)).rejects.toThrow('摘要')
    const elevated = await seal({ ...fixture.platform.catalog, model_activation: true }, 'catalog_sha256')
    await expect(checkedPlatformCatalog({ ...fixture.platform, catalog: elevated })).rejects.toThrow('校验')
  })

  it('rejects a validly signed preview for a different spec or catalog', async () => {
    const catalog = await checkedPlatformCatalog(fixture.platform)
    const reply = fixture.previews[0]
    const expected = reply.plan.spec as ExperimentPlanSpec
    await expect(checkedExperimentPlan(reply, { ...expected, name: 'another-plan' }, catalog)).rejects.toThrow('本次编辑')
    await expect(checkedExperimentPlan({ ...reply, catalog_sha256: '0'.repeat(64) }, expected, catalog)).rejects.toThrow('当前组件目录')
    const elevated = await seal({ ...reply.plan, paper_admission: true }, 'plan_sha256')
    await expect(checkedExperimentPlan({ ...reply, plan: elevated }, expected, catalog)).rejects.toThrow('研究权限')
  })

  it('keeps registration, local execution and pending composition distinct', () => {
    expect(supportLabel({ status: 'SUPPORTED', modes: ['FACTOR_REGISTRATION'], reason: '' })).toBe('仅研究登记可用')
    expect(supportLabel({ status: 'LOCAL_ADAPTER_ONLY', modes: ['FACTOR_BACKTEST_LOCAL'], reason: '' })).toContain('未接队列')
    expect(supportLabel({ status: 'PENDING', modes: [], reason: '' })).toBe('未实现')
    const pending = { ...fixture.previews[0].plan, support: { status: 'PENDING', modes: [], reason: '' }, adapter: { kind: 'UNSUPPORTED' } } as unknown as ExperimentPlan
    expect(factorRegistrationFromPlan(pending)).toBeNull()
    expect(modelWorkflowFromPlan(pending)).toBeNull()
  })

  it('refuses to load a model adapter whose data or costs differ from the selected plan', async () => {
    const catalog = await checkedPlatformCatalog(fixture.platform)
    const reply = fixture.previews.find(row => row.plan.spec.signal.kind === 'MODEL')!
    const plan = await checkedExperimentPlan(reply, reply.plan.spec as ExperimentPlanSpec, catalog)
    const changed = structuredClone(plan)
    const spec = changed.adapter.workflow_spec as Record<string, unknown>
    spec.buy_cost_bps = 99
    expect(() => modelWorkflowFromPlan(changed)).toThrow('适配合同')
  })
})
