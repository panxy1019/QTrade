import { Space, Typography } from 'antd'
import { GeneralResearchWorkbench } from '../components/GeneralResearchWorkbench'

export function ResearchWorkspacePage() {
  return <Space orientation="vertical" size="large" style={{ width: '100%' }}>
    <Typography.Title level={2}>研究工作台</Typography.Title>
    <GeneralResearchWorkbench mode="create" />
  </Space>
}

export function ResearchResultsPage() {
  return <Space orientation="vertical" size="large" style={{ width: '100%' }}>
    <Typography.Title level={2}>实验与回测</Typography.Title>
    <GeneralResearchWorkbench mode="results" />
  </Space>
}
