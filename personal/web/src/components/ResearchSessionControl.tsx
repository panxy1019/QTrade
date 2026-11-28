import { useState } from 'react'
import { Alert, Button, Form, Input, Modal, Space, Tag } from 'antd'
import { useResearchWorkflow } from './ResearchWorkflowProvider'
import { workflowPost } from '../research/qlibWorkflow'

export function ResearchSessionControl() {
  const { session, refresh } = useResearchWorkflow()
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [form] = Form.useForm<{ user: string; password: string }>()
  const login = async (values: { user: string; password: string }) => {
    setBusy(true); setError(null)
    try {
      await workflowPost('/login', values)
      form.resetFields(['password'])
      await refresh(); setOpen(false)
    } catch {
      form.resetFields(['password']); setError('登录未成功，请核对研究账户或服务连接。')
    } finally { setBusy(false) }
  }
  const logout = async () => {
    setBusy(true); setError(null)
    try { await workflowPost('/logout', {}); await refresh() }
    catch { setError('退出未完成，请重试。'); setOpen(true) }
    finally { setBusy(false) }
  }
  return <>
    {session.authenticated ? <Space size={8}>
      <Tag color="blue">{session.user} · 研究账户</Tag>
      <Button size="small" loading={busy} onClick={() => void logout()}>退出</Button>
    </Space> : <Button onClick={() => { setOpen(true); setError(null) }}>研究登录</Button>}
    <Modal title="登录研究账户" open={open} footer={null} destroyOnHidden
      onCancel={() => { if (!busy) { form.resetFields(['password']); setOpen(false) } }}>
      {error && <Alert type="error" showIcon title={error} />}
      {!session.configured && <Alert type="warning" showIcon title="研究登录服务尚未就绪，请先检查系统状态。" />}
      <Form form={form} layout="vertical" onFinish={values => void login(values)}>
        <Form.Item name="user" label="研究账户" rules={[{ required: true, message: '请输入研究账户' }]}>
          <Input autoComplete="username" />
        </Form.Item>
        <Form.Item name="password" label="研究密码" rules={[{ required: true, message: '请输入研究密码' }]}>
          <Input.Password autoComplete="current-password" />
        </Form.Item>
        <Button type="primary" htmlType="submit" loading={busy} disabled={!session.configured} block>登录</Button>
      </Form>
    </Modal>
  </>
}
