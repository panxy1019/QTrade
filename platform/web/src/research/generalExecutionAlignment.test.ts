import { describe, expect, it } from 'vitest'
import { checkedGeneralCatalog, checkedGeneralJob, generalLabelDescription, openAlignedPolicies, validSpec } from './generalResearch'
import { generalSpec, signGeneral, syntheticGeneralJob, syntheticNativeReuseCatalog } from './generalResearch.fixture'
import { canonicalJson, sha256Hex } from './strategyIdentity'

describe('execution-window selection contracts', () => {
  it.each([1, 5] as const)('requires matching %s-session open label and policy without extra parameters', horizon => {
    const label_id = `hfq_next_open_${horizon}session_v1` as const
    const policy = openAlignedPolicies[label_id]!
    const spec = { ...generalSpec, label_id, policy_ids: [policy] }
    expect(validSpec(spec)).toBe(true)
    expect(validSpec({ ...spec, processor_recipe_id: 'zscore_train_cs_rank_label_v1' })).toBe(true)
    expect(validSpec({ ...spec, policy_ids: ['topk_dropout'] })).toBe(false)
    expect(validSpec({ ...spec, policy_ids: [openAlignedPolicies[horizon === 1 ? 'hfq_next_open_5session_v1' : 'hfq_next_open_1session_v1']!] })).toBe(false)
    expect(validSpec({ ...spec, policy_ids: [policy, 'equal_daily'] })).toBe(false)
    expect(validSpec({ ...spec, policy_parameters: { topk_dropout: { hold_thresh: horizon } } })).toBe(false)
    expect(validSpec({ ...spec, label_id: 'hfq_close_5session_v1' })).toBe(false)
    expect(generalLabelDescription(spec)).toContain('次日开盘')
    expect(generalLabelDescription(spec)).toContain(`${horizon}个完整持有会话`)
  })
  it('keeps old omitted/default and five-close descriptions distinct', () => {
    expect(validSpec(generalSpec)).toBe(true)
    expect(generalLabelDescription(generalSpec)).toContain('原默认')
    expect(generalLabelDescription({ label_id: 'hfq_close_5session_v1' })).toContain('收盘至第5会话收盘')
  })
  it('reads a signed new task and rejects a signed mismatched horizon', async () => {
    const spec = { ...generalSpec, label_id: 'hfq_next_open_5session_v1' as const,
      policy_ids: ['open_aligned_top20_5session'], processor_recipe_id: 'zscore_train_cs_rank_label_v1' }
    const accepted = await syntheticGeneralJob('QUEUED', spec)
    expect((await checkedGeneralJob(accepted, accepted.job_id)).spec).toEqual(spec)
    const rejected = await syntheticGeneralJob('QUEUED', { ...spec, policy_ids: ['open_aligned_top20_1session'] })
    await expect(checkedGeneralJob(rejected, rejected.job_id)).rejects.toThrow()
  })
  it('accepts the exact three controlled processors while retaining older two-recipe catalogs', async () => {
    const original = await syntheticNativeReuseCatalog()
    const { evidence_sha256: evidence, catalog_sha256: oldPin, ...base } = original
    void evidence; void oldPin
    const ids = ['zscore_train_v1', 'robust_zscore_train_clip3_v1', 'zscore_train_cs_rank_label_v1']
    const recipes = ids.map((id, index) => ({ id, normalizer: index === 1 ? 'RobustZScoreNorm' : 'ZScoreNorm',
      recipe_version: String(index + 1).repeat(64), validation_in_fit: false, test_in_fit: false, price_fill_performed: false }))
    for (const count of [2, 3]) {
      const body = { ...base, algorithms: { ...base.algorithms,
        processor_registry: { default_recipe_id: 'zscore_train_v1', recipes: recipes.slice(0, count) } } }
      const signed = await signGeneral({ ...body, catalog_sha256: await sha256Hex(canonicalJson(body)) })
      expect((await checkedGeneralCatalog(signed))!.algorithms.processor_registry!.recipes).toHaveLength(count)
    }
    recipes[2].id = 'unreviewed_processor'
    const body = { ...base, algorithms: { ...base.algorithms,
      processor_registry: { default_recipe_id: 'zscore_train_v1', recipes } } }
    await expect(checkedGeneralCatalog(await signGeneral({ ...body, catalog_sha256: await sha256Hex(canonicalJson(body)) }))).rejects.toThrow()
  })
})
