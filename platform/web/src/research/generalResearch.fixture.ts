// Synthetic serialized contracts for software tests only; no market/native claim.
import type { GeneralFrozenModel, GeneralSpec } from './generalResearch'
import { canonicalJson, sha256Hex } from './strategyIdentity'

export const generalAuthority = { classification: 'PUBLIC_SOURCE_RESEARCH_OBSERVATION_ONLY', point_in_time: false,
  realtime_readiness: false, real_data_paper_readiness: false, external_order_transmission: false,
  live_trading_enabled: false, promotion: 'NOT_ELIGIBLE' }
export const generalSpec: GeneralSpec = {
  dataset_id: 'pool', factor_ids: ['momentum20', 'lowvol20'], model_id: 'ridge', policy_ids: ['topk_dropout'],
  segments: [{ name: 'train', start: '2024-01-02', end: '2024-12-31' },
    { name: 'valid', start: '2025-01-02', end: '2025-12-31' }, { name: 'test', start: '2026-01-05', end: '2026-10-29' }],
  portfolio_segments: ['valid', 'test'], costs: { buy_cost_bps: '8', sell_cost_bps: '13', min_cost: '5' },
  model_mode: 'FIT_NEW', frozen_model_id: null,
}
export async function signGeneral<T extends object>(body: T) {
  return { ...body, evidence_sha256: await sha256Hex(canonicalJson(body)) }
}
export async function syntheticGeneralCatalog(submittable = true) {
  const body = { ...generalAuthority, schema_version: 'qtrade.general-research-catalog.v1', enabled: true,
    profile_sha256: 'a'.repeat(64), model_activation: false, paper_admission: false,
    algorithms: { factor_ids: ['momentum20', 'reversal5', 'lowvol20', 'momentum60', 'reversal1', 'lowvol10', 'price_volume_corr20', 'liquidity_amount20', 'rsv20'],
      model_ids: ['ridge', 'lightgbm', 'elasticnet', 'xgboost', 'catboost'], policy_ids: ['topk_dropout', 'equal_daily', 'score_daily', 'inverse_vol_daily', 'score_capped_daily', 'equal_5session', 'equal_20session'],
      engine: 'NATIVE_QLIB', qlib_version: '0.9.7' },
    datasets: [{ id: 'pool', label: '软件契约合成样本', dataset_id: 'b'.repeat(64), sessions: generalSpec.segments.flatMap(row => [row.start, row.end]),
      instrument_count: 4000, submittable, wiring_only: false, dataset_contract_sha256: 'c'.repeat(64), manifest_sha256: 'd'.repeat(64), acceptance_sha256: 'e'.repeat(64),
      default_segments: structuredClone(generalSpec.segments), quality: { state: submittable ? 'PHYSICAL_COMPLETE_PENDING_INDEPENDENT_ACCEPTANCE' : 'COLLECTING', large_run_allowed: submittable,
        reasons: submittable ? [] : ['INCOMPLETE_RAW_OR_HFQ'], acceptance_state: submittable ? 'PASSED' : 'BLOCKED', formal_experiments_allowed: submittable } }],
    frozen_models: [{ id: 'f'.repeat(64), frozen_sha256: '1'.repeat(64) }],
  }
  return signGeneral({ ...body, catalog_sha256: await sha256Hex(canonicalJson(body)) })
}
export async function syntheticGeneralJob(state = 'QUEUED', spec = generalSpec, id = '0'.repeat(32)) {
  return signGeneral({ ...generalAuthority, schema_version: 'qtrade.general-research-job.v1', job_id: id,
    run_id: 'general-' + id, state, spec, submitted_at: '2026-10-30T00:00:00+00:00',
    profile_sha256: 'a'.repeat(64), catalog_sha256: 'b'.repeat(64), model_activation: false, paper_admission: false,
    status: state === 'FAILED' ? { state, error_class: 'ValueError', error_code: 'COMBINATORIAL_INPUT_CHANGED' }
      : state === 'COMPLETE' ? { state, algorithm_run_id: 'synthetic-native-run' } : null })
}
export async function syntheticGeneralHealth(running = true) {
  return signGeneral({ ...generalAuthority, scope: 'ISOLATED_GENERAL_RESEARCH', observed_at: new Date().toISOString(),
    worker_process_running: running, no_automatic_claim_replay: true, model_activation: false, paper_admission: false })
}

export async function syntheticNativeGeneralCatalog() {
  const { evidence_sha256: evidence, catalog_sha256: catalog, algorithms: old, ...base } = await syntheticGeneralCatalog()
  void evidence; void catalog
  const factor_ids = ['momentum20', 'lowvol20', 'Alpha158'], model_ids = ['ridge'], policy_ids = ['topk_dropout']
  const body = { ...base, execution_backend: 'qlib_core' as const, submission_allowed: true, read_only: false,
    algorithms: { ...old, factor_ids, model_ids, policy_ids,
      schema_version: 'qtrade.qlib-core-capabilities.v1' as const, execution_backend: 'qlib_core' as const,
      feature_sets: [
        { id: 'legacy9', label: '原定义', factor_ids: ['momentum20', 'lowvol20'], compatible_model_ids: model_ids, selection_mode: 'SUBSET' as const },
        { id: 'native9', label: 'Qlib表达式', factor_ids: ['momentum20', 'lowvol20'], compatible_model_ids: model_ids, selection_mode: 'SUBSET' as const },
        { id: 'alpha158', label: 'Qlib Alpha158', factor_ids: ['Alpha158'], compatible_model_ids: model_ids, selection_mode: 'COMPLETE' as const },
      ] },
    datasets: base.datasets.map(row => ({ ...row, feature_set_ids: ['legacy9', 'native9', 'alpha158'] })),
  }
  return signGeneral({ ...body, catalog_sha256: await sha256Hex(canonicalJson(body)) })
}

// Ten serialized native identities exercise selection only, not ten actual fits.
export async function syntheticNativeReuseCatalog() {
  const original = await syntheticNativeGeneralCatalog()
  const { evidence_sha256: evidence, catalog_sha256: pin, ...base } = original
  void evidence; void pin
  const models = ['ridge', 'lightgbm', 'elasticnet', 'xgboost', 'catboost']
  const legacy = await syntheticGeneralCatalog()
  const factors = legacy.algorithms.factor_ids
  const datasets = base.datasets.map(row => ({ ...row, preparation_sha256: '7'.repeat(64) }))
  const frozen_models: GeneralFrozenModel[] = ['native9', 'alpha158'].flatMap((feature, i) => models.map((model, j) => ({
    id: (i * 5 + j).toString(16).repeat(64), frozen_sha256: (i * 5 + j).toString(16).repeat(64),
    model_id: model, train_start: generalSpec.segments[0].start, train_end: generalSpec.segments[0].end,
    reuse_binding: { state: 'CHECKABLE', engine: 'QLIB_TRAINER_R', dataset_id: datasets[0].dataset_id,
      feature_set_id: feature, factor_ids: feature === 'alpha158' ? ['Alpha158'] : [...factors],
      model_id: model, preparation_sha256: datasets[0].preparation_sha256,
      segments: { train: [generalSpec.segments[0].start, generalSpec.segments[0].end],
        valid: [generalSpec.segments[1].start, generalSpec.segments[1].end],
        test: [generalSpec.segments[2].start, generalSpec.segments[2].end] } },
  })))
  const body = { ...base, datasets, frozen_models, algorithms: { ...base.algorithms,
    model_ids: models, factor_ids: [...factors, 'Alpha158'], policy_ids: legacy.algorithms.policy_ids,
    feature_sets: base.algorithms.feature_sets.map(row => ({ ...row, compatible_model_ids: models,
      factor_ids: row.id === 'alpha158' ? ['Alpha158'] : [...factors] })) } }
  return signGeneral({ ...body, catalog_sha256: await sha256Hex(canonicalJson(body)) })
}
