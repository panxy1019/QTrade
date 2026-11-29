# QTrade 看板网关

公开门户将 Top20、个人 P4 和个人 P3/C0 放在同一张可切换账户的收益看板。访客可以免登录查看已结算数据、持仓和运行个人模拟研究。默认受邀模式仍可用于私有部署。

## 配置

需要 Python 3 和 Caddy 2.11。准备一个位于 Git 工作树外、仅运行账户可读的配置目录。以下示例在有终端密码输入能力的主机上执行，替换私有目录、Caddy 路径、源站端口和实际外部域名。

```sh
python manage_accounts.py --accounts /private/viewers.json set owner --caddy /usr/local/bin/caddy
python render_gateway.py --accounts /private/viewers.json --output /private/Caddyfile --public-host view.example.com --listen-port 18141 --upstream-port 8140
caddy validate --adapter caddyfile --config /private/Caddyfile
caddy run --adapter caddyfile --config /private/Caddyfile
```

配置中的网关只监听回环地址。外层 HTTPS 提供方连接该回环监听，应保留已核准的外部 Host、正确设置 HTTPS 协议头并禁止客户端伪造转发信息。只有受信的 HTTPS 入口可发布在外部网络。

## 统一门户

在网关目录运行投影服务，再生成公开模式的 Caddy 配置。参数中的个人来源凭据为原个人服务已有的用户和密码 JSON 文件，仅位于运行主机的私有目录。浏览器使用公开接口，服务端通过原生会话读取相应账本。

```sh
python -B public_reads.py --listen-port 18142 --upstream-port 8140 --personal-credentials /private/personal-reader.json --personal-evidence-port 8134
```

```sh
python render_gateway.py --accounts /private/viewers.json --output /private/Caddyfile --public-host view.example.com --listen-port 18141 --upstream-port 8140 --public-readonly --public-json-port 18142
caddy validate --adapter caddyfile --config /private/Caddyfile
caddy run --adapter caddyfile --config /private/Caddyfile
```

打开站点根地址或 `/dashboards/`，选择 Top20、个人 P4 或 P3/C0。原两个看板链接进入相应账户页。账户页使用各自最近确认的交易日，尚未结算的会话保留缺值。

顶栏「行情」进入 `/dashboards/#market`。正式全池的验收日期和采集状态通过 `/api/data-service` 实时读取，原行情查询与更新记录仍在 `/#/data`。主板共享收盘价按其实际市场日期和观测时间展示，可按代码或简称搜索。

部署共享收盘快照时，先在能读取原件的主机生成公开字段，再将其渲染进运行目录的 `dashboard.html`。证据 JSON 包含 `session`、`bundle_path`、`bundle_sha256`、`manifest_path` 和 `manifest_sha256`。使用独立物理核对记录。新共享包验收后，使用新证据重新生成。网关每次读取运行目录中的页面，生成的页面和行情快照放在 Git 工作树之外。

```sh
python shared_market.py snapshot /private/verified-close.json > /private/market-quotes.json
python shared_market.py render /private/market-quotes.json dashboard.html /private/gateway/dashboard.html
```

从看板进入 `/research/personal/` 可直接提交持仓价格压力测试，结果由该账户已结算净值、股票市值及选定涨跌幅计算。原生冻结策略重放由原执行器和队列接单。访客可查看及取消同一浏览器提交的任务，会话有效期为 8 小时，投影服务重启会结束访客任务会话。

个人研究页集中展示模型和因子、P1／P2 封存研究、P3／P4 历史评估、共同会话对照、C0 重放、盘前消息以及个人账本与日更状态。页面打开时从 `/research/personal/api/workbench` 读取，并在前台每分钟刷新。报告比较 2025 验证窗口及 2026 已观察窗口。封存 CSV 通过 `--personal-evidence-port` 读取原回环服务，原文件大小和 SHA-256 通过清单核验后再发送。原始研究文件和账户 CSV 使用统一网关中的 `owner` 登录。常用页面及历史汇总可直接打开。

部署时可通过重复的 `--archive-job <原生终态任务ID>` 绑定已核验的历史记录。按参数顺序采用首个已完成任务作为 C0 原件下载的来源，其他终态任务用于显示历史状态。新发布成果更新原服务记录后，页面会自动读取。可选的档案副本用于来源中断时查验，页面保留原观察时间。生成的 HTML 与实际任务 ID 放在工作树外。

```sh
python -B personal_research_snapshot.py --upstream-port 8140 --personal-credentials /private/personal-reader.json --personal-evidence-port 8134 personal_research.html /private/gateway/personal_research.html
```

## 查看者管理与验收

使用 `manage_accounts.py` 的 `set` 新建查看者或轮换密码，`remove` 撤销查看者。更新注册表后重新生成 Caddyfile 并重启网关，使新配置生效。账户文件只包含 bcrypt 摘要。浏览器退出入口为 `/_qtrade/logout`。

受邀模式检查匿名请求返回 401、有效查看者可以浏览原站、个人数据仍需原生会话、未授权写操作被拒绝。使用临时隧道时，公开地址的有效期取决于运行该隧道的进程。长期部署应使用托管方分配的持久主机名或已绑定域名。

默认模式和公开模式的独立复现命令在本目录执行。`QTRADE_CADDY` 可指向已核验的 Caddy 可执行文件。

```sh
python -B -m unittest discover -v
node --test dashboard.test.mjs
```
