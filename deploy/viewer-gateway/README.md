# 受邀用户看板网关

此网关将已有 QTrade 门户的主页面、数据页、Top20 和个人看板放在同一登录入口后。每个查看者使用独立用户名和密码。原生个人与研究服务继续验证自身的会话。除受限的登录、退出请求外，网关对外提供只读访问。

## 配置

需要 Python 3 和 Caddy 2.11。准备一个位于 Git 工作树外、仅运行账户可读的配置目录。以下示例在有终端密码输入能力的主机上执行，替换私有目录、Caddy 路径、源站端口和实际外部域名。

```sh
python manage_accounts.py --accounts /private/viewers.json set owner --caddy /usr/local/bin/caddy
python render_gateway.py --accounts /private/viewers.json --output /private/Caddyfile --public-host view.example.com --listen-port 18141 --upstream-port 8140
caddy validate --adapter caddyfile --config /private/Caddyfile
caddy run --adapter caddyfile --config /private/Caddyfile
```

配置中的网关只监听回环地址。外层 HTTPS 提供方连接该回环监听，应保留已核准的外部 Host、正确设置 HTTPS 协议头并禁止客户端伪造转发信息。只有受信的 HTTPS 入口可发布在外部网络。

## 查看者管理与验收

使用 `manage_accounts.py` 的 `set` 新建查看者或轮换密码，`remove` 撤销查看者。更新注册表后重新生成 Caddyfile 并重启网关，使新配置生效。账户文件只包含 bcrypt 摘要。浏览器退出入口为 `/_qtrade/logout`。

在外部 HTTPS 地址检查匿名请求返回 401、有效查看者可以浏览原站、个人数据仍需原生会话、未授权写操作被拒绝。使用临时隧道时，公开地址的有效期取决于运行该隧道的进程。长期部署应使用托管方分配的持久主机名或已绑定域名。
