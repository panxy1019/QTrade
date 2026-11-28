// Serialized software contracts only; no feature computation or market evidence.
import { describe, expect, it } from 'vitest'
import { checkedGeneralCatalog, compatibleGeneralSpec, defaultFeatureRecipe, generalFeatureSets, validSpec, compatibleGeneralFrozenModels } from './generalResearch'
import { syntheticNativeReuseCatalog, generalSpec, signGeneral } from './generalResearch.fixture'
import { canonicalJson, sha256Hex } from './strategyIdentity'

async function recipeCatalog() {
  const original = await syntheticNativeReuseCatalog()
  const { evidence_sha256: evidence, catalog_sha256: pin, ...base } = original
  void evidence; void pin
  const names = ['KMID', 'KLEN', 'KMID2', 'KUP', 'KUP2', 'KLOW', 'KLOW2', 'KSFT', 'KSFT2', 'OPEN0', 'HIGH0', 'LOW0', 'VWAP0',
    ...['ROC', 'MA', 'STD', 'BETA', 'RSQR', 'RESI', 'MAX', 'MIN', 'QTLU', 'QTLD', 'RANK', 'RSV', 'IMAX', 'IMIN', 'IMXD', 'CORR', 'CORD', 'CNTP', 'CNTN', 'CNTD', 'SUMP', 'SUMN', 'SUMD', 'VMA', 'VSTD', 'WVMA', 'VSUMP', 'VSUMN', 'VSUMD'].flatMap(prefix => [5, 10, 20, 30, 60].map(window => prefix + window))]
  const allowed_sets = { native9: base.algorithms.feature_sets[0].factor_ids, alpha158: names }
  const qualified = Object.entries(allowed_sets).flatMap(([set, fields]) => fields.map(name => `${set}.${name}`))
  const definition = { id: 'composed_v1', allowed_sets, arbitrary_expressions_allowed: false,
    themes: Array.from({ length: 8 }, (_, i) => ({ id: `theme${i}`, feature_recipe: [{ set: 'alpha158', name: names[i] }] })),
    alpha158_fields: names.map(name => ({ set: 'alpha158', name, qualified_id: `alpha158.${name}`, theme: 'theme0', description: 'Synthetic metadata', minimum_history_sessions: 1 })) }
  const feature_registry = { ...definition, registry_version: await sha256Hex(canonicalJson(definition)) }
  const processors = ['zscore_train_v1', 'robust_zscore_train_clip3_v1'].map((id, i) => ({ id,
    normalizer: ['ZScoreNorm', 'RobustZScoreNorm'][i], recipe_version: String(i + 1).repeat(64),
    validation_in_fit: false, test_in_fit: false, price_fill_performed: false }))
  const body = { ...base, algorithms: { ...base.algorithms, factor_ids: [...base.algorithms.factor_ids, ...qualified],
    feature_registry, processor_registry: { default_recipe_id: 'zscore_train_v1', recipes: processors },
    feature_sets: [...base.algorithms.feature_sets, { id: 'composed_v1', label: 'Controlled composition', factor_ids: qualified,
      compatible_model_ids: base.algorithms.model_ids, selection_mode: 'ORDERED_COMPOSITION' }] },
    datasets: base.datasets.map(data => ({ ...data, feature_set_ids: [...data.feature_set_ids, 'composed_v1'], feature_recipe_availability: {
      ready_sets: ['native9', 'alpha158'], composed_table_exists: false, selected_mixed_grid_checked_at_submission: true,
      dependencies: Object.entries(allowed_sets).map(([set, columns]) => ({ set, state: 'PHYSICAL_PARENT_VERIFIED', columns,
        column_count: columns.length, dependency_version: '1'.repeat(64), table_sha256: '2'.repeat(64) })) } })) }
  return checkedGeneralCatalog(await signGeneral({ ...body, catalog_sha256: await sha256Hex(canonicalJson(body)) }))
}

describe('controlled ordered feature and processor selections', () => {
  it('accepts verified parents without pretending the composed table exists', async () => {
    const catalog = (await recipeCatalog())!
    const recipe = defaultFeatureRecipe(catalog, catalog.datasets[0])
    expect(recipe.map(row => `${row.set}.${row.name}`)).toEqual(['native9.momentum20', 'native9.lowvol20', 'alpha158.ROC20', 'alpha158.RSV20', 'alpha158.CORR20', 'alpha158.VMA20'])
    const spec = { ...generalSpec, feature_set_id: 'composed_v1', feature_recipe: recipe,
      factor_ids: recipe.map(row => `${row.set}.${row.name}`), processor_recipe_id: 'robust_zscore_train_clip3_v1' }
    expect(compatibleGeneralSpec(spec, catalog, catalog.datasets[0])).toBe(true)
    expect(generalFeatureSets(catalog, catalog.datasets[0]).find(row => row.id === 'composed_v1')?.factor_ids).toHaveLength(167)
    expect(compatibleGeneralSpec({ ...spec, factor_ids: [...spec.factor_ids].reverse() }, catalog)).toBe(false)
    expect(compatibleGeneralSpec({ ...spec, processor_recipe_id: 'arbitrary' }, catalog)).toBe(false)
    expect(validSpec({ ...spec, feature_recipe: [{ set: 'alpha158', name: 'KMID', expression: '$close' }] })).toBe(false)
  })
  it('never reuses a default frozen model with a robust recipe or reordered columns', async () => {
    const catalog = (await recipeCatalog())!
    const binding = catalog.frozen_models[0].reuse_binding!
    if (binding.state !== 'CHECKABLE') throw new Error('fixture')
    const spec = { ...generalSpec, feature_set_id: binding.feature_set_id, factor_ids: binding.factor_ids, model_mode: 'REUSE_FROZEN' as const,
      frozen_model_id: catalog.frozen_models[0].id }
    expect(compatibleGeneralFrozenModels(spec, catalog)).toHaveLength(1)
    expect(compatibleGeneralFrozenModels({ ...spec, processor_recipe_id: 'robust_zscore_train_clip3_v1' }, catalog)).toHaveLength(0)
    expect(compatibleGeneralFrozenModels({ ...spec, factor_ids: [...spec.factor_ids].reverse() }, catalog)).toHaveLength(0)
  })
  it('only exposes physically ready parent fields', async () => {
    const catalog = (await recipeCatalog())!
    const data = { ...catalog.datasets[0], feature_recipe_availability: { ...catalog.datasets[0].feature_recipe_availability!, ready_sets: ['native9'] } }
    const composed = generalFeatureSets(catalog, data).find(row => row.id === 'composed_v1')!
    expect(composed.factor_ids).toHaveLength(9)
    expect(composed.factor_ids.every(id => id.startsWith('native9.'))).toBe(true)
  })
})
