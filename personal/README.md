# 个人研究与 P4

个人线包含小资金研究规则、P3/C0 和 P4 模拟工作流、独立身份与账本合同、只读 API 及个人前端。与通用线分别安装和运行。

## 本机复现

使用 Python 3.11 或更高版本及 Node.js 22.12 或更高版本。从本目录运行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:LIVE_TRADING_ENABLED = 'false'
python -m pip install -e ".[dev]"
python -m pytest tests/test_personal_contract.py tests/test_personal_identity.py tests/test_personal_session_isolation.py tests/test_personal_p3_strategy.py tests/test_personal_p4_paper.py tests/test_personal_p4_daily.py
npm --prefix web ci
npm --prefix web run build
```

构建独立个人看板时，在 `web/` 执行以下命令。

```powershell
$env:QTRADE_PERSONAL_WEB_DEPENDENCIES = (Resolve-Path node_modules).Path
npm exec -- vite build --config vite.personal.config.mjs
```

入口为 `web/dist-personal/personal.html`。它需要相应的个人 API 才能读取研究、账本和数据状态。纯前端测试使用合成响应。

## 运行合同

- `scripts/serve_personal_p3.py --help` 显示服务规格、规格摘要、独立身份文件与 P3/P4 运行目录参数。个人服务规格包含各自的本机浏览器入口和 API 端口，并记录 Python 3.14 服务环境、Python 3.11 Qlib 环境的身份。
- `scripts/run_personal_p3_daily.py --help` 和 `scripts/run_personal_p4_daily.py --help` 显示独立配置参数。P4 写入进程运行于 Linux，使用独占文件锁，且要求用 `--protected-root` 提供须保持隔离的原运行目录。
- `scripts/run_personal_worker.py --help` 显示独立工作队列入口。每个个人实例使用自己的运行根目录、锁、身份、会话和签名。
- 如需运行原生研究流程，使用独立的 Python 3.11 环境与 `requirements-qlib.txt`。为相应研究策略提供可验证的模型、行情、费用和日历合同。

研究代码检查模型、数据截止时点和账本身份。个人线从头搭建实例需要新建并审核这些输入。公开快照的验证范围见[验证状态](../CURRENT_STATE.md)。
