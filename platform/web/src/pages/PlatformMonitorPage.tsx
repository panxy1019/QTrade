import { useState } from 'react'
import { Alert, Button, Card, Descriptions, Space, Table, Tag, Typography } from 'antd'
import { useCurrentPlatform } from '../hooks/useCurrentPlatform'
import { chinaTime } from '../research/unifiedMarket'

export function PlatformMonitorPage() {
  const [revision, setRevision] = useState(0)
  const { session, data, health, jobs, paper } = useCurrentPlatform(revision)
  const currentJobs = jobs.value?.filter(row => row.archive_context?.read_only !== true && row.archive_context?.eligible_for_current_worker !== false)
  const archivedQueued = jobs.value?.filter(row => (row.archive_context?.read_only === true || row.archive_context?.eligible_for_current_worker === false) && row.state === 'QUEUED')
  const rows = [
    { key: 'data', name: '日线采集', state: data.value?.heartbeat.state === 'FRESH' ? '状态可读' : data.value?.heartbeat.state === 'STALE' ? '心跳过期' : '未知',
      at: data.value?.health?.heartbeat_at, reason: data.error ?? (data.value?.health?.state === 'WAITING' ? '等待下一已完成交易日' : data.value?.health?.state ?? '尚无当前观察') },
    { key: 'research', name: '研究执行器', state: health.value ? health.value.worker_process_running ? '运行中' : '已停止' : '未知',
      at: health.value?.observed_at, reason: health.error ?? '已领取任务中断后需核对，不自动重跑' },
    { key: 'queue', name: '研究任务', state: jobs.value ? '状态可读' : session.authenticated ? '未知' : '需要登录',
      at: undefined, reason: jobs.error ?? (jobs.value ? `当前已领取 ${currentJobs?.filter(row => row.state === 'CLAIMED_REQUIRES_RECONCILIATION_IF_WORKER_EXITED').length ?? '未知'} · 当前等待 ${currentJobs?.filter(row => row.state === 'QUEUED').length ?? '未知'} · 归档未执行 ${archivedQueued?.length ?? '未知'} · 历史完成 ${jobs.value.filter(row => ['COMPLETE', 'COMPLETE_WITH_REJECTIONS'].includes(row.state)).length} · 历史失败 ${jobs.value.filter(row => row.state === 'FAILED').length}` : '登录后核对受保护任务') },
    { key: 'paper', name: '模拟账户只读观察', state: paper.value ? paper.value.accounts.every(row => row.view !== null) ? '记录可读' : '部分未知' : session.authenticated ? '未知' : '需要登录',
      at: paper.value?.observed_at, reason: paper.error ?? '不据历史报告推断账户进程当前存活' },
  ]
  return <Space orientation="vertical" size={20} className="platform-page">
    <div className="page-title-row"><div><Typography.Title level={2}>系统状态</Typography.Title>
      <Typography.Text type="secondary">当前采集、研究执行和模拟账户读取状态</Typography.Text></div><Button onClick={() => setRevision(n => n + 1)}>刷新系统状态</Button></div>
    <Alert type="info" showIcon title="运行状态与数据就绪分别核对" description="读取失败显示未知；历史错误保留发生时间，未取得的订单、告警或风险指标不显示为零。" />
    <Card title="服务与任务"><Table rowKey="key" pagination={false} dataSource={rows} scroll={{ x: 650 }} columns={[
      { title: '服务', dataIndex: 'name', width: 185 },
      { title: '状态', render: (_, row) => <Tag color={row.state === '未知' || row.state === '心跳过期' || row.state === '已停止' ? 'orange' : 'blue'}>{row.state}</Tag>, width: 120 },
      { title: '观察时间（上海）', render: (_, row) => row.at ? chinaTime(row.at) : '未取得', width: 190 },
      { title: '说明', dataIndex: 'reason' },
    ]} /></Card>
    <Card title="数据更新"><Descriptions column={{ xs: 1, sm: 2 }} items={[
      { key: 'end', label: '最近合格数据', children: data.value?.current?.data_end ?? '未知' },
      { key: 'expected', label: '当前应完成日', children: data.value?.health?.expected_complete_day ?? '未知' },
      { key: 'last', label: '最近历史错误', children: data.value ? data.value.health?.last_error ? `历史查询未成功 · ${chinaTime(data.value.health.last_error.at)}` : '未报告' : '未知' },
      { key: 'live', label: '外部实盘交易', children: '关闭' },
    ]} /></Card>
    <Typography.Text type="secondary">账户风险与对账请在模拟交易查看。此页不提供服务重启、模型激活或账户恢复操作。</Typography.Text>
  </Space>
}
