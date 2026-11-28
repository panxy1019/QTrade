import { useState } from 'react'
import { Alert, Button, Card, Col, Empty, Row, Space, Statistic, Table, Tag, Typography } from 'antd'
import { Link } from 'react-router-dom'
import { useCurrentPlatform } from '../hooks/useCurrentPlatform'
import { generalStateLabel } from '../research/generalResearch'
import { chinaTime } from '../research/unifiedMarket'

export function PlatformOverviewPage() {
  const [revision, setRevision] = useState(0)
  const { session, data, catalog, health, jobs, paper } = useCurrentPlatform(revision)
  const current = data.value?.current
  const complete = jobs.value?.filter(row => ['COMPLETE', 'COMPLETE_WITH_REJECTIONS'].includes(row.state))
  const currentJobs = jobs.value?.filter(row => row.archive_context?.read_only !== true && row.archive_context?.eligible_for_current_worker !== false)
  const active = currentJobs?.filter(row => ['QUEUED', 'CLAIMED_REQUIRES_RECONCILIATION_IF_WORKER_EXITED'].includes(row.state))
  const archivedQueued = jobs.value?.filter(row => (row.archive_context?.read_only === true || row.archive_context?.eligible_for_current_worker === false) && row.state === 'QUEUED')
  const failed = jobs.value?.filter(row => row.state === 'FAILED')
  const errors = [data.error, catalog.error, health.error, jobs.error, paper.error].filter(Boolean)
  return <Space orientation="vertical" size={20} className="platform-page">
    <div className="page-title-row"><div><Typography.Title level={2}>总览</Typography.Title>
      <Typography.Text type="secondary">统一股票池、研究任务与内部模拟账户</Typography.Text></div>
      <Button onClick={() => setRevision(n => n + 1)}>刷新业务状态</Button></div>
    {errors.length > 0 && <Alert type="warning" showIcon title="部分状态暂不可读" description="下方对应分区显示未知；已完成的历史实验不会因此改写。" />}
    <Row gutter={[16, 16]}>
      <Col xs={24} sm={12} xl={6}><Card><Statistic title="统一A股股票池" value={current?.universe_count ?? '未知'} suffix={current ? '只' : undefined} />
        <Typography.Text type="secondary">{current ? `数据截至 ${current.data_end}` : data.error ?? '正在核验数据'}</Typography.Text></Card></Col>
      <Col xs={24} sm={12} xl={6}><Card><Statistic title="当日可评分资格" value={current?.daily_counts.score_eligible ?? '未知'} suffix={current ? '只' : undefined} />
        <Typography.Text type="secondary">逐日排除上市、停牌、缺失和预热不足</Typography.Text></Card></Col>
      <Col xs={24} sm={12} xl={6}><Card><Statistic title="已完成研究任务" value={complete?.length ?? (session.authenticated ? '未知' : '登录后查看')} />
        <Typography.Text type="secondary">{active ? `当前进行中 ${active.length} · 归档未执行 ${archivedQueued?.length ?? '未知'} · 历史失败 ${failed?.length ?? '未知'}` : '任务状态独立核验'}</Typography.Text></Card></Col>
      <Col xs={24} sm={12} xl={6}><Card><Statistic title="原冻结模拟账户" value={paper.value?.accounts.length ?? (session.authenticated ? '未知' : '登录后查看')} />
        <Typography.Text type="secondary">只读观察，账户原授权范围保留</Typography.Text></Card></Col>
    </Row>
    <Row gutter={[16, 16]}>
      <Col xs={24} xl={14}><Card title="开始研究" extra={<Link to="/research">新建实验 →</Link>}>
        <Space wrap size={12}>
          <Link className="platform-action" to="/data">查看统一数据</Link>
          <Link className="platform-action" to="/library">选择研究组件</Link>
          <Link className="platform-action" to="/research">配置真实研究</Link>
          <Link className="platform-action" to="/experiments">比较实验结果</Link>
        </Space>
        <Typography.Paragraph className="platform-note">{catalog.value
          ? `已接入 ${catalog.value.algorithms.factor_ids.length} 项因子、${catalog.value.algorithms.model_ids.length} 种模型、${catalog.value.algorithms.policy_ids.length} 种组合政策。`
          : catalog.error ?? '正在读取研究组件。'} 已观察历史与未来模拟结果分别展示。</Typography.Paragraph>
      </Card></Col>
      <Col xs={24} xl={10}><Card title="运行状态" extra={<Link to="/monitor">查看详情</Link>}>
        <Space wrap>
          <Tag color={data.value?.data_state === 'CURRENT' ? 'green' : 'orange'}>数据：{data.value ? data.value.data_state === 'CURRENT' ? '已验收' : '待就绪' : '未知'}</Tag>
          <Tag color={health.value?.worker_process_running ? 'blue' : 'orange'}>研究执行器：{health.value ? health.value.worker_process_running ? '运行中' : '已停止' : '未知'}</Tag>
          <Tag>实盘关闭</Tag>
        </Space>
        <Typography.Paragraph className="platform-note">数据、研究和账户分别核对。模拟账户的当前进程、现金或净值无可靠记录时显示未知。</Typography.Paragraph>
      </Card></Col>
    </Row>
    <Card title="最近研究任务" extra={<Link to="/experiments">查看任务与回测 →</Link>}>
      {!session.authenticated ? <Empty description="登录研究账户后查看任务" /> : jobs.error ? <Alert type="warning" title="任务读取失败，当前状态未知" /> :
        <Table rowKey="job_id" size="small" dataSource={jobs.value?.slice(0, 6) ?? []} pagination={false} scroll={{ x: 640 }} columns={[
          { title: '实验', render: (_, row) => <Link to={'/experiments?job=' + row.job_id}>研究 {row.job_id.slice(0, 8)}</Link> },
          { title: '模型', render: (_, row) => row.spec.model_id },
          { title: '状态', render: (_, row) => generalStateLabel(row) },
          { title: '提交时间（上海）', render: (_, row) => chinaTime(row.submitted_at) },
        ]} locale={{ emptyText: jobs.value ? '尚无任务记录' : '正在读取任务' }} />}
    </Card>
  </Space>
}
