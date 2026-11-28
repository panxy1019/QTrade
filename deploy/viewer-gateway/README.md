# QTrade 看板网关

此网关为现有 QTrade 主站和模拟账户提供 HTTPS 入口。默认所有内容需要受邀账户登录。公开浏览模式可开放主站与 Top20，个人看板和受限研究资料仍使用邀请凭据与原生会话。网关对外提供只读操作和受限的登录、退出请求。

## 配置

需要 Python 3 和 Caddy 2.11。准备一个位于 Git 工作树外、仅运行账户可读的配置目录。以下示例在有终端密码输入能力的主机上执行，替换私有目录、Caddy 路径、源站端口和实际外部域名。

```sh
python manage_accounts.py --accounts /private/viewers.json set owner --caddy /usr/local/bin/caddy
python render_gateway.py --accounts /private/viewers.json --output /private/Caddyfile --public-host view.example.com --listen-port 18141 --upstream-port 8140
caddy validate --adapter caddyfile --config /private/Caddyfile
caddy run --adapter caddyfile --config /private/Caddyfile
```

配置中的网关只监听回环地址。外层 HTTPS 提供方连接该回环监听，应保留已核准的外部 Host、正确设置 HTTPS 协议头并禁止客户端伪造转发信息。只有受信的 HTTPS 入口可发布在外部网络。

## 公开浏览模式

使用 `--public-readonly` 显式开放已核对的主页、生产静态资源、数据查询、研究目录及 Top20 看板。`public_reads.py` 在单独的回环端口处理公开 JSON。它从源站读取内容，省去 DATA 的文件元数据和 Top20 的内部账本及行情文件位置。经过校验的研究目录保持原始字节，任务、结果档案、个人数据和非 Top20 的账户仍依原授权访问。

将投影服务保持运行后，用已经分配的 HTTPS 域名渲染并启动网关。

```sh
python -B public_reads.py --listen-port 18142 --upstream-port 8140
```

```sh
python -B render_gateway.py --accounts /private/viewers.json --output /private/Caddyfile --public-host view.example.com --listen-port 18141 --upstream-port 8140 --public-readonly --public-json-port 18142
caddy validate --adapter caddyfile --config /private/Caddyfile
caddy run --adapter caddyfile --config /private/Caddyfile
```

普通浏览使用 `/`、`/#/data` 和 `/dashboards/top20/`。进入 `/dashboards/personal/` 会引导到 `/?access=invited`，登录后回到个人看板。入口登录有效时，研究与个人会话继续按原先的要求验证。

以匿名浏览器验证主页、数据状态和 Top20 可以打开。匿名请求个人接口、研究任务、历史模型结果或私有模拟账户时收到 401。网关拒绝研究提交、账户控制和订单修改。源站当前无法提供的部分数据查询沿用其可用状态。

## 查看者管理与验收

使用 `manage_accounts.py` 的 `set` 新建查看者或轮换密码，`remove` 撤销查看者。更新注册表后重新生成 Caddyfile 并重启网关，使新配置生效。账户文件只包含 bcrypt 摘要。浏览器退出入口为 `/_qtrade/logout`。

受邀模式检查匿名请求返回 401、有效查看者可以浏览原站、个人数据仍需原生会话、未授权写操作被拒绝。使用临时隧道时，公开地址的有效期取决于运行该隧道的进程。长期部署应使用托管方分配的持久主机名或已绑定域名。

默认模式和公开模式的独立复现命令在本目录执行。`QTRADE_CADDY` 可指向已核验的 Caddy 可执行文件。

```sh
python -B -m unittest -v test_gateway test_public_reads
```

2026 年 11 月 28 日使用 Caddy 2.11.9 完成 19 项独立回归。通过隔离 HTTPS 访问实际源站时，Chrome 渲染了主站、数据页和 Top20，三者均未弹出登录框。浏览器进入个人看板时只收到一次邀请登录挑战，随后读取原生个人会话。实际源站的证券与行情查询当前返回 503，DATA 状态和合格数据尾日仍可查看。
