// Serialized software contracts only; no label computation or native-run acceptance.
import { describe, expect, it } from 'vitest'
import { checkedGeneralCatalog, checkedGeneralJob, clearIncompatibleGeneralFrozenModel, compatibleGeneralFrozenModels,
  compatibleGeneralSpec, defaultGeneralSpec, validSpec } from './generalResearch'
import { generalSpec, signGeneral, syntheticGeneralJob, syntheticNativeReuseCatalog } from './generalResearch.fixture'
import { canonicalJson, sha256Hex } from './strategyIdentity'

const parameters = { topk: 20, n_drop: 2, hold_thresh: 2, risk_degree: .8 }
const labelOptions = [
  { id: 'hfq_next_close_v1' as const, label: '下一会话收盘收益', horizon_sessions: 1, selectable: true, state: 'AVAILABLE' },
  { id: 'hfq_close_5session_v1' as const, label: '5会话收盘收益', horizon_sessions: 5, selectable: true, state: 'AVAILABLE' },
]
async function catalogBody() {
  const { evidence_sha256: evidence, catalog_sha256: pin, ...body } = await syntheticNativeReuseCatalog()
  void evidence; void pin
  return { ...body, algorithms: { ...body.algorithms, label_options: structuredClone(labelOptions),
    policy_parameter_schema: { schema_version: 'qtrade.qlib-core-policy-parameters.v1', policy_id: 'topk_dropout', parameters: {
      topk: { type: 'integer', default: 20, minimum: 1, maximum: 100 },
      n_drop: { type: 'integer', default: 2, minimum: 1, maximum: 'topk' },
      hold_thresh: { type: 'integer', default: 2, minimum: 1, maximum: 60 },
      risk_degree: { type: 'number', default: '0.8', exclusiveMinimum: 0, maximum: '0.8' },
    } } } }
}
async function signCatalog(body: Awaited<ReturnType<typeof catalogBody>>) {
  return signGeneral({ ...body, catalog_sha256: await sha256Hex(canonicalJson(body)) })
}

describe('controlled label and Topk parameter contracts', () => {
  it('preserves omitted original defaults and validates both reviewed labels', async () => {
    const catalog = (await checkedGeneralCatalog(await signCatalog(await catalogBody())))!
    const original = defaultGeneralSpec(catalog.datasets[0], catalog)!
    expect(original).not.toHaveProperty('label_id')
    expect(original).not.toHaveProperty('policy_parameters')
    expect(compatibleGeneralSpec(original, catalog)).toBe(true)
    for (const label of labelOptions) {
      const spec = { ...original, label_id: label.id, policy_parameters: { topk_dropout: parameters } }
      expect(validSpec(spec)).toBe(true)
      expect(compatibleGeneralSpec(spec, catalog)).toBe(true)
    }
    expect(validSpec({ ...generalSpec, label_id: true })).toBe(false)
    expect(validSpec({ ...generalSpec, label_id: 'custom_label' })).toBe(false)
    expect(validSpec({ ...generalSpec, label_id: null })).toBe(false)
  })
  it('blocks nonselectable labels and new labels without advertised capability', async () => {
    const body = await catalogBody()
    body.algorithms.label_options[1].selectable = false
    const catalog = (await checkedGeneralCatalog(await signCatalog(body)))!
    const spec = defaultGeneralSpec(catalog.datasets[0], catalog)!
    expect(compatibleGeneralSpec({ ...spec, label_id: 'hfq_close_5session_v1' }, catalog)).toBe(false)
    expect(compatibleGeneralSpec({ ...spec, label_id: 'hfq_next_close_v1' }, catalog)).toBe(true)
    const legacy = { ...catalog, algorithms: { ...catalog.algorithms, label_options: undefined } }
    expect(compatibleGeneralSpec(spec, legacy)).toBe(true)
    expect(compatibleGeneralSpec({ ...spec, label_id: 'hfq_close_5session_v1' }, legacy)).toBe(false)
  })
  it.each([
    { topk: true }, { topk: '20' }, { topk: 0 }, { topk: 101 }, { topk: 1.5 },
    { n_drop: false }, { n_drop: 0 }, { n_drop: 21 }, { n_drop: 1.5 },
    { hold_thresh: true }, { hold_thresh: 0 }, { hold_thresh: 61 }, { hold_thresh: 2.5 },
    { risk_degree: true }, { risk_degree: 0 }, { risk_degree: -.1 }, { risk_degree: .80001 },
    { risk_degree: '0.8' }, { risk_degree: null }, { risk_degree: Number.NaN },
    { risk_degree: Number.POSITIVE_INFINITY }, { risk_degree: Number.NEGATIVE_INFINITY }, { unknown: 1 },
  ])('rejects invalid explicit values %j', invalid => {
    expect(validSpec({ ...generalSpec, policy_parameters: { topk_dropout: { ...parameters, ...invalid } } })).toBe(false)
  })
  it('keeps policy and key whitelists while defaulting reviewed partial values', () => {
    for (const policy_parameters of [null, true, [], { equal_daily: parameters },
      { topk_dropout: parameters, equal_daily: {} }, { topk_dropout: null }]) {
      expect(validSpec({ ...generalSpec, policy_parameters })).toBe(false)
    }
    expect(validSpec({ ...generalSpec, policy_ids: ['equal_daily'], policy_parameters: { topk_dropout: parameters } })).toBe(false)
    expect(validSpec({ ...generalSpec, policy_parameters: { topk_dropout: { topk: 1, n_drop: 1, hold_thresh: 1, risk_degree: .01 } } })).toBe(true)
    expect(validSpec({ ...generalSpec, policy_parameters: { topk_dropout: { topk: 100, n_drop: 100, hold_thresh: 60, risk_degree: .8 } } })).toBe(true)
    expect(validSpec({ ...generalSpec, policy_parameters: {} })).toBe(true)
    expect(validSpec({ ...generalSpec, policy_parameters: { topk_dropout: {} } })).toBe(true)
    expect(validSpec({ ...generalSpec, policy_parameters: { topk_dropout: { topk: 20 } } })).toBe(true)
    expect(validSpec({ ...generalSpec, policy_parameters: { topk_dropout: { topk: 1 } } })).toBe(false)
    expect(validSpec({ ...generalSpec, policy_parameters: { topk_dropout: { n_drop: 21 } } })).toBe(false)
  })
  it('requires advertised policy capability only for explicit parameters', async () => {
    const catalog = (await checkedGeneralCatalog(await signCatalog(await catalogBody())))!
    const spec = defaultGeneralSpec(catalog.datasets[0], catalog)!
    expect(compatibleGeneralSpec({ ...spec, policy_parameters: { topk_dropout: parameters } }, catalog)).toBe(true)
    const legacy = { ...catalog, algorithms: { ...catalog.algorithms, policy_parameter_schema: undefined } }
    expect(compatibleGeneralSpec(spec, legacy)).toBe(true)
    expect(compatibleGeneralSpec({ ...spec, policy_parameters: {} }, legacy)).toBe(true)
    expect(compatibleGeneralSpec({ ...spec, policy_parameters: { topk_dropout: parameters } }, legacy)).toBe(false)
  })
  it.each([
    { risk: .8, projected: '0.8' },
    { risk: 1e-5, projected: '1e-05' },
    { risk: Number.MIN_VALUE, projected: '5e-324' },
  ])('reads numeric POST risk $risk as signed $projected without mutation or accepting string POST values', async ({ risk, projected }) => {
    const spec = { ...generalSpec, label_id: 'hfq_close_5session_v1' as const,
      policy_parameters: { topk_dropout: { ...parameters, risk_degree: risk } } }
    expect(validSpec(spec)).toBe(true)
    const displayed = { ...spec, policy_parameters: { topk_dropout: { ...parameters, risk_degree: projected } } }
    const reply = await syntheticGeneralJob('QUEUED', displayed)
    const before = canonicalJson(reply)
    const checked = await checkedGeneralJob(reply, reply.job_id)
    expect(checked.spec.policy_parameters?.topk_dropout?.risk_degree).toBe(projected)
    expect(canonicalJson(reply)).toBe(before)
    expect(validSpec(checked.spec)).toBe(false)
    expect(validSpec(spec)).toBe(true)
  })
  it.each(['.8', '0.80', '00.8', '8e-1', 'Infinity', 'NaN', '0', '0.81', true])('rejects malformed or unbounded signed risk projection %s', async risk_degree => {
    const spec = { ...generalSpec, policy_parameters: { topk_dropout: { ...parameters, risk_degree } } }
    const reply = await syntheticGeneralJob('QUEUED', spec as typeof generalSpec)
    await expect(checkedGeneralJob(reply, reply.job_id)).rejects.toThrow()
  })
  it('includes labels in model identity while keeping policy parameters independent', async () => {
    const body = await catalogBody()
    const model = body.frozen_models[0]
    const binding = model.reuse_binding!
    if (binding.state !== 'CHECKABLE') throw new Error('synthetic binding required')
    body.frozen_models.push({ ...model, id: 'f'.repeat(64), frozen_sha256: 'f'.repeat(64),
      reuse_binding: { ...binding, label_id: 'hfq_close_5session_v1' } })
    const catalog = (await checkedGeneralCatalog(await signCatalog(body)))!
    const spec = { ...generalSpec, feature_set_id: binding.feature_set_id, factor_ids: binding.factor_ids,
      model_mode: 'REUSE_FROZEN' as const, frozen_model_id: model.id }
    expect(compatibleGeneralFrozenModels(spec, catalog).map(row => row.id)).toEqual([model.id])
    expect(compatibleGeneralFrozenModels({ ...spec, label_id: 'hfq_next_close_v1' }, catalog).map(row => row.id)).toEqual([model.id])
    const changed = { ...spec, label_id: 'hfq_close_5session_v1' as const }
    expect(clearIncompatibleGeneralFrozenModel(changed, catalog).frozen_model_id).toBeNull()
    expect(compatibleGeneralSpec(changed, catalog)).toBe(false)
    expect(compatibleGeneralFrozenModels(changed, catalog).map(row => row.id)).toEqual(['f'.repeat(64)])
    const matched = { ...changed, frozen_model_id: 'f'.repeat(64), policy_parameters: { topk_dropout: parameters } }
    expect(compatibleGeneralSpec(matched, catalog)).toBe(true)
    expect(clearIncompatibleGeneralFrozenModel(matched, catalog)).toBe(matched)
    expect(compatibleGeneralFrozenModels({ ...matched, policy_parameters: { topk_dropout: { ...parameters, risk_degree: .5 } } }, catalog).map(row => row.id)).toEqual(['f'.repeat(64)])
  })
  it.each(['unknown_id', 'horizon', 'boolean', 'label', 'duplicate', 'binding', 'policy_schema'])('rejects invalid signed label metadata %s', async kind => {
    const body = await catalogBody()
    if (kind === 'unknown_id') Object.assign(body.algorithms.label_options[1], { id: 'arbitrary' })
    if (kind === 'horizon') body.algorithms.label_options[1].horizon_sessions = 1
    if (kind === 'boolean') Object.assign(body.algorithms.label_options[1], { selectable: 'true' })
    if (kind === 'label') body.algorithms.label_options[1].label = ''
    if (kind === 'duplicate') body.algorithms.label_options.push(body.algorithms.label_options[0])
    if (kind === 'binding') Object.assign(body.frozen_models[0].reuse_binding!, { label_id: 'arbitrary' })
    if (kind === 'policy_schema') body.algorithms.policy_parameter_schema.schema_version = 'unreviewed'
    await expect(checkedGeneralCatalog(await signCatalog(body))).rejects.toThrow()
  })
})
