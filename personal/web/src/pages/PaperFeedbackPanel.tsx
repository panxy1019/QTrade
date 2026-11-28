import { useEffect, useState } from 'react'
import { Alert, Button, Card, Descriptions, Input, Radio, Space, Table, Typography } from 'antd'
import { JsonExportButton } from '../components/JsonExportButton'
import { paperFeedback } from '../research/paperFeedback'
import type { PaperFeedback } from '../research/paperFeedback'
import type { PaperAccountView } from '../research/paperAccounts'
import { loadPaperResearchNotes, savePaperResearchNote } from '../research/paperResearchNotes'
import type { PaperResearchNote, ResearchDisposition } from '../research/paperResearchNotes'

const dimensions: Record<string, string> = { UNIVERSE: '证券范围', RESEARCH_DATA_VERSION: '数据版本', EXECUTION_DATES: '原回放执行日期',
  REFERENCE_TEST_SEGMENT: '原参考策略 test 段（非实际回放范围）', SIGNAL_TIMING: '信号时点', PRICE_AND_EXECUTION: '价格与执行', FEES: '费用口径', PORTFOLIO: '组合规则', INITIAL_CASH: '配置初始资金', CONSTRAINTS: '交易约束' }
const decisions = { KEEP: '保留候选', RETIRE: '淘汰候选', NEW_EXPERIMENT: '新实验' }
function metric(value: string, percent = false) { return percent ? `${(Number(value) * 100).toFixed(3)}%` : Number(value).toLocaleString('zh-CN', { maximumFractionDigits: 4 }) }
export function PaperFeedbackPanel({ accountId, accountView }: { accountId: string; accountView: PaperAccountView }) {
  const account = accountView.account!
  const [value, setValue] = useState<PaperFeedback | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [initialNotes] = useState(() => {
    try { return { rows: loadPaperResearchNotes(account.candidate_id, account.candidate_sha256), error: null } }
    catch { return { rows: [] as PaperResearchNote[], error: '本机研究记录无法核验；未使用较旧记录' } }
  })
  const [notes, setNotes] = useState<PaperResearchNote[]>(initialNotes.rows)
  const [noteError, setNoteError] = useState<string | null>(initialNotes.error)
  const [decision, setDecision] = useState<ResearchDisposition>('KEEP')
  const [rationale, setRationale] = useState('')
  useEffect(() => {
    let active = true, pending: AbortController | null = null
    const load = async () => {
      if (pending) return
      pending = new AbortController(); setValue(null); setError(null)
      try {
        const snapshot = await paperFeedback(pending.signal)
        const feedback = snapshot.accounts.find(row => row.id === accountId)?.feedback
        const observed = feedback?.account_view.account
        if (!feedback || observed?.candidate_id !== account.candidate_id || observed.candidate_sha256 !== account.candidate_sha256) throw new Error('前向反馈与当前冻结候选不一致，累计指标未知')
        if (active) setValue(feedback)
      } catch (reason) { if (active) { setValue(null); setError(reason instanceof Error ? reason.message : '前向反馈不可核验，累计指标未知') } }
      finally { pending = null }
    }
    void load()
    const timer = setInterval(() => void load(), 15_000)
    return () => { active = false; pending?.abort(); clearInterval(timer) }
  }, [accountId, account.candidate_id, account.candidate_sha256])
  useEffect(() => {
    if (!value) return
    const deadline = Math.min(Date.parse(value.observed_at), Date.parse(value.account_view.observed_at)) + 30_000
    const timer = setTimeout(() => { setValue(null); setError('前向反馈已过期，累计指标未知') }, Math.max(0, deadline - Date.now()))
    return () => clearTimeout(timer)
  }, [value])
  const parentFailed = ['EVIDENCE_UNAVAILABLE', 'NOT_CONFIGURED'].includes(accountView.lifecycle.state)
    || accountView.lifecycle.terminal_reason !== null && accountView.lifecycle.terminal_reason !== 'OPERATOR_STOP_OR_PROCESS_EXIT'
  const verified = !parentFailed && value?.state !== 'EVIDENCE_UNAVAILABLE' ? value : null
  const p = verified?.performance
  const record = () => {
    if (!verified || !rationale.trim()) return
    const note: PaperResearchNote = { schema_version: 'qtrade.paper-research-note.v1', candidate_id: account.candidate_id,
      candidate_sha256: account.candidate_sha256, recorded_at: new Date().toISOString(), decision, rationale: rationale.trim(),
      observed_at: verified.observed_at, feedback_evidence_sha256: verified.evidence_sha256,
      latest_report_sha256: verified.sessions.at(-1)?.report_sha256 ?? null,
      account_action: false, admission_action: false, model_activation: false }
    try { setNotes(savePaperResearchNote(note)); setRationale(''); setNoteError(null) }
    catch (reason) { setNoteError(reason instanceof Error ? reason.message : '本机研究记录保存失败') }
  }
  return <>
    <Card title="原回测与实际模拟反馈">
      <Typography.Paragraph>仅累计该候选原始收据中已经完成的未来会话。不同日期、数据、信号、价格、费用与执行口径分别披露，不能合并排名；算术收益差不能解释为策略 alpha。</Typography.Paragraph>
      {error && <Alert type="warning" showIcon title={error} />}
      {(parentFailed || value?.state === 'EVIDENCE_UNAVAILABLE') && <Alert type="warning" showIcon title="当前账户反馈需要人工核对；全部累计指标未知" />}
      {!value && !error && !parentFailed && <Typography.Text>正在核对完整前向收据…</Typography.Text>}
      {verified?.contract_comparison && <details><summary>查看原回测与模拟合同差异</summary>
        <Descriptions column={1} items={[
          { key: 'ref', label: '原研究 run', children: verified.contract_comparison.source.reference_id },
          { key: 'source', label: '原合同来源', children: verified.contract_comparison.source.kind === 'EMBEDDED_SIGNED_PORTFOLIO_CONTRACT' ? '候选内已核验的组合合同' : '候选内已核验的参考策略定义；完整回放日程未嵌入' },
        ]} />
        <Table rowKey="dimension" pagination={false} dataSource={verified.contract_comparison.rows} columns={[
          { title: '口径', dataIndex: 'dimension', render: (dimension: string) => dimensions[dimension] },
          { title: '原回测合同', dataIndex: 'backtest', render: value => value == null ? '未知（原证据未包含）' : /^[a-f0-9]{64}$/.test(value) ? '原冻结版本（完整身份见导出）' : value },
          { title: '实际模拟合同', dataIndex: 'forward', render: value => value == null ? '未知' : value === 'PER_SESSION_ORIGINAL_READY' ? '逐会话原始合格输入' : value === 'ACTUAL_FUTURE_COMPLETED_SESSIONS_ONLY' ? '实际完成的未来会话' : value },
          { title: '核对', dataIndex: 'comparison', render: value => value === 'SAME' ? '相同' : value === 'DIFFERENT' ? '存在差异' : '未知' },
        ]} scroll={{ x: true }} />
      </details>}
      {verified && !p && <Alert type="info" title="已完成实际会话 0；累计净值、收益、回撤、换手、费用、拒单与缺价保持未知" />}
      {p && <>
        <Descriptions title={`实际累计 ${verified!.completed_sessions} 个完成会话`} column={{ xs: 1, sm: 2 }} items={[
          { key: 'dates', label: '有日期的累计区间', children: `${p.first_session} 至 ${p.last_session}` },
          { key: 'nav', label: '末次实际净值', children: metric(p.net_asset_value) },
          { key: 'return', label: '累计净收益', children: metric(p.cumulative_return, true) },
          { key: 'dd', label: '最大回撤（含初始资金基准）', children: metric(p.max_drawdown, true) },
          { key: 'turn', label: '每日换手之和', children: metric(p.sum_daily_turnover, true) },
          { key: 'fees', label: '全部成交累计费用（元）', children: metric(p.total_fees) },
          { key: 'orders', label: '累计委托 / 成交笔数', children: `${p.order_count} / ${p.fill_count}` },
          { key: 'reject', label: '累计拒单', children: p.rejected_order_count },
          { key: 'blocked', label: '累计证券会话阻断 / 明确缺价', children: `${p.blocked_count} / ${p.missing_price_count}` },
        ]} />
        <Typography.Paragraph>缺价仅计原收据明确 MISSING_MARKET。持仓缺价导致失败时累计值全部未知；不将未知当作零。全部收据参与计算，下表最多展示最近50个会话。</Typography.Paragraph>
        <Table rowKey="session" pagination={false} dataSource={verified!.sessions} columns={[
          { title: '实际会话', dataIndex: 'session' }, { title: '净值', dataIndex: 'net_asset_value' },
          { title: '当日收益', dataIndex: 'forward_return', render: value => metric(value, true) },
          { title: '全部费用', dataIndex: 'fees' }, { title: '拒单', dataIndex: 'rejected_order_count' }, { title: '明确缺价', dataIndex: 'missing_price_count' },
        ]} scroll={{ x: true }} />
      </>}
      {verified && <JsonExportButton filename={`paper-feedback-${accountId}.json`} value={verified} label="导出前向反馈证据" />}
    </Card>
    <Card title="候选研究记录">
      <Typography.Paragraph>记录保留、淘汰或新实验的研究理由，仅保存在当前浏览器并可导出；不会更换运行候选、改变准入、模型或账户。无完成会话时，记录不构成收益结论。</Typography.Paragraph>
      <Space orientation="vertical" style={{ width: '100%' }}>
        <Radio.Group aria-label="研究决定" value={decision} onChange={event => setDecision(event.target.value)} options={Object.entries(decisions).map(([value, label]) => ({ value, label }))} />
        <Input.TextArea aria-label="研究记录理由" value={rationale} onChange={event => setRationale(event.target.value)} maxLength={500} rows={2} placeholder="写明证据、局限和后续检验；不因短窗口收益直接更换候选" />
        <Space><Button onClick={record} disabled={!verified || !rationale.trim() || !!noteError}>保存本机研究记录</Button>
          <JsonExportButton filename={`paper-research-notes-${accountId}.json`} value={notes.length ? { schema_version: 'qtrade.paper-research-notes.v1', candidate_id: account.candidate_id, candidate_sha256: account.candidate_sha256, records: notes } : null} label="导出研究记录" /></Space>
        {noteError && <Alert type="warning" title={noteError} />}
        <Table rowKey={row => row.recorded_at + row.feedback_evidence_sha256} pagination={false} dataSource={notes} columns={[
          { title: '记录时间', dataIndex: 'recorded_at' }, { title: '研究决定', dataIndex: 'decision', render: (value: ResearchDisposition) => decisions[value] },
          { title: '理由', dataIndex: 'rationale' },
        ]} scroll={{ x: true }} />
      </Space>
    </Card>
  </>
}
