import { lazy, Suspense, useEffect, useMemo, useState } from 'react'
import { ConfigProvider, Layout, Menu, Space, Switch, Tag, theme, Typography } from 'antd'
import {
  AreaChartOutlined, DatabaseOutlined, ExperimentOutlined, FundOutlined,
  HistoryOutlined, MonitorOutlined, PieChartOutlined,
} from '@ant-design/icons'
import { HashRouter, Link, Navigate, Route, Routes, useLocation, useNavigate } from 'react-router-dom'
import { PageErrorBoundary } from './components/PageErrorBoundary'
import { ResearchWorkflowProvider, useResearchWorkflow } from './components/ResearchWorkflowProvider'
import { ResearchSessionControl } from './components/ResearchSessionControl'
import './styles.css'

const Overview = lazy(() => import('./pages/PlatformOverviewPage').then(m => ({ default: m.PlatformOverviewPage })))
const Data = lazy(() => import('./pages/PlatformDataPage').then(m => ({ default: m.PlatformDataPage })))
const Library = lazy(() => import('./pages/ResearchLibraryPage').then(m => ({ default: m.ResearchLibraryPage })))
const Research = lazy(() => import('./pages/ResearchResultsPage').then(m => ({ default: m.ResearchWorkspacePage })))
const Results = lazy(() => import('./pages/ResearchResultsPage').then(m => ({ default: m.ResearchResultsPage })))
const Paper = lazy(() => import('./pages/PlatformPaperPage').then(m => ({ default: m.PlatformPaperPage })))
const Monitor = lazy(() => import('./pages/PlatformMonitorPage').then(m => ({ default: m.PlatformMonitorPage })))

const menu = [
  ['/', '总览', <AreaChartOutlined />], ['/data', '数据中心', <DatabaseOutlined />],
  ['/library', '研究库', <FundOutlined />], ['/research', '研究工作台', <ExperimentOutlined />],
  ['/experiments', '实验与回测', <AreaChartOutlined />], ['/paper', '模拟交易', <PieChartOutlined />],
  ['/monitor', '系统状态', <MonitorOutlined />],
] as const

function LegacyRedirect({ to, defaults = {} }: { to: string; defaults?: Record<string, string> }) {
  const location = useLocation()
  const params = new URLSearchParams(location.search)
  for (const [key, value] of Object.entries(defaults)) if (!params.has(key)) params.set(key, value)
  const search = params.toString()
  return <Navigate replace to={to + (search ? '?' + search : '')} />
}

function Shell() {
  const [dark, setDark] = useState(true)
  const [collapsed, setCollapsed] = useState(false)
  const location = useLocation()
  const navigate = useNavigate()
  const { catalog, error } = useResearchWorkflow()
  const currentMode = catalog?.worker.state === 'ISOLATED_GENERAL_RESEARCH'
    || catalog?.worker.state === 'INDEPENDENT_LOCAL_WORKBENCH'
  const items = useMemo(() => menu.map(([key, label, icon]) => ({ key, label, icon })), [])
  useEffect(() => {
    const media = window.matchMedia('(max-width: 720px)')
    const update = () => setCollapsed(media.matches)
    update(); media.addEventListener('change', update)
    return () => media.removeEventListener('change', update)
  }, [])
  return <ConfigProvider theme={{ algorithm: dark ? theme.darkAlgorithm : theme.defaultAlgorithm,
    token: { colorPrimary: '#3b91f7', borderRadius: 10, fontFamily: 'Inter, "PingFang SC", "Microsoft YaHei", sans-serif' } }}>
    <Layout className={dark ? 'app dark' : 'app light'}>
      <Layout.Sider collapsible collapsed={collapsed} onCollapse={setCollapsed} width={220} theme="dark">
        <div className="brand"><div className="brand-mark">Q</div>{!collapsed && <div><b>QTrade</b><span>量化研究平台</span></div>}</div>
        <Menu theme="dark" mode="inline" selectedKeys={[location.pathname]} items={items} onClick={({ key }) => navigate(key)} />
        <Link className="archive-link" to="/archive" title="历史档案"><HistoryOutlined />{!collapsed && <span>历史档案</span>}</Link>
        {!collapsed && <div className="live-boundary">实盘关闭<br/><small>研究与内部模拟交易</small></div>}
      </Layout.Sider>
      <Layout>
        <Layout.Header className="topbar">
          <Space size={10} wrap>
            <Tag color={currentMode ? 'blue' : 'orange'}>{currentMode ? 'Qlib 研究' : '研究状态未知'}</Tag>
            <Typography.Text type="secondary">{error ? '研究服务暂不可核验' : currentMode ? '统一A股 · 真实任务与结果' : '正在连接研究服务'}</Typography.Text>
          </Space>
          <Space size={16} wrap><ResearchSessionControl />
            <Switch aria-label="深色模式" checkedChildren="深色" unCheckedChildren="浅色" checked={dark} onChange={setDark} />
          </Space>
        </Layout.Header>
        <Layout.Content className="content">
          <PageErrorBoundary key={location.pathname}>
            <Suspense fallback={<Typography.Text type="secondary">页面加载中…</Typography.Text>}>
              <Routes>
                <Route path="/" element={<Overview />} />
                <Route path="/data" element={<Data />} />
                <Route path="/library" element={<Library />} />
                <Route path="/research" element={<Research />} />
                <Route path="/experiments" element={<Results />} />
                <Route path="/paper" element={<Paper />} />
                <Route path="/monitor" element={<Monitor />} />
                <Route path="/market" element={<LegacyRedirect to="/data" />} />
                <Route path="/strategies" element={<LegacyRedirect to="/library" defaults={{ tab: 'policies' }} />} />
                <Route path="/models" element={<LegacyRedirect to="/library" defaults={{ tab: 'models' }} />} />
                <Route path="/backtest" element={<LegacyRedirect to="/experiments" />} />
                <Route path="/archive" element={<LegacyRedirect to="/experiments" defaults={{ scope: 'history' }} />} />
                <Route path="/signals" element={<LegacyRedirect to="/paper" defaults={{ tab: 'signals' }} />} />
                <Route path="/positions" element={<LegacyRedirect to="/paper" defaults={{ tab: 'holdings' }} />} />
                <Route path="/orders" element={<LegacyRedirect to="/paper" defaults={{ tab: 'fills' }} />} />
                <Route path="/risk" element={<LegacyRedirect to="/paper" defaults={{ tab: 'risk' }} />} />
                <Route path="*" element={<Navigate to="/" replace />} />
              </Routes>
            </Suspense>
          </PageErrorBoundary>
        </Layout.Content>
      </Layout>
    </Layout>
  </ConfigProvider>
}

export default function App() { return <ResearchWorkflowProvider><HashRouter><Shell /></HashRouter></ResearchWorkflowProvider> }