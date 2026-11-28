# 通用研究与 Top20

本目录包含通用市场数据和 Qlib 研究流程、FastAPI PAPER 控制面、React 工作台与 Top20 模拟账户代码。

## 本机复现

使用 Python 3.11 或更高版本，在本目录创建独立环境。前端使用 Node.js 22.12 或更高版本。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:LIVE_TRADING_ENABLED = 'false'
python -m pip install -e ".[dev]"
python -m pytest tests/test_architecture.py tests/test_safety_kernel.py tests/test_backtest.py tests/test_reconciliation_recovery.py tests/test_daily_top20_paper.py
```

在 Linux 检出本仓并安装上述 Python 依赖后运行 `python scripts/run_baseline_workflow.py`，验证 Parquet 和 SQLite 持久化链路。合成回测从当前 Git 提交取得复现标识，输出写入 `runtime/sample/`。

启动本机 PAPER 控制台时，在本目录运行 `python scripts/run_control_plane.py`。服务监听 `127.0.0.1:8000`，使用当前目录下的 `runtime/control-plane.db`。通过 `/health` 查看状态。

```powershell
npm --prefix web ci
npm --prefix web run build
npm --prefix web run dev
```

在 Vite 输出的本机地址下访问 `/web/`。开发服务器将 `/api` 转发至本机控制面。

## 需要本地输入的入口

- `scripts/run_daily_top20_paper.py --help` 显示模拟账户创建、状态、运行和服务参数。账户目录由操作者通过 `--root` 指定。
- `scripts/reconcile_top20_late_mark.py --help` 显示人工核对及晚到估值处理参数。
- `scripts/run_unified_daily_service.py --help` 显示共享行情的运行入口。行情来源、预算、租约和状态需要独立配置。
- `scripts/serve_qtrade_portal.py --help` 显示本地入口和上游绑定参数。显式提供各个上游端口与 Origin 即可转发对应的服务。
- Qlib 0.9.7 与其配套库使用 Python 3.11 独立环境及 `requirements-qlib.txt`。该文件的 PyArrow 版本按 Qlib/MLflow 运行约束固定。原生运行需要获准使用的行情、检查过的模型和完整的研究规格。

`src/qtrade/research/publication_settings.py` 接受操作者显式设置的 GitHub 数据源和研究 Origin。样例环境文件中这些设置为空，远程读写默认不可用。研究写队列还需要配置独立的目的仓、凭据、签名和主机密钥。发布与备份须使用独立运行目录。

部分发布、原生 Qlib 和历史验收检查依赖 Linux 锁语义、可验证的数据包或历史档案。公开快照的验证范围见[验证状态](../CURRENT_STATE.md)。
