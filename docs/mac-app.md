# 通过 Spotlight 启动 SkyDuplex

在 Mac 上安装 Xcode 命令行工具，进入仓库根目录并准备好 Python 虚拟环境。运行以下命令安装应用。

```sh
.venv/bin/python -m pip install -e '.[mac,voice]'
./scripts/mac/install-app.sh
```

按 ⌘Space 搜索 SkyDuplex，或从 `~/Applications` 打开。应用依赖本地仓库和 `.venv`。更新 Python 代码或配置后，退出并重新打开应用即可。重复安装会复用签名有效且兼容的启动器。

移动仓库、更换签名或更新原生启动器后，请退出应用并运行 `./scripts/mac/install-app.sh --rebuild`。重建可能需要重新授权。若“辅助功能”中开关已打开但应用仍显示未授权，先退出 SkyDuplex，在“系统设置 → 隐私与安全性 → 辅助功能”中选中旧条目，点减号移除，再点加号添加 `~/Applications/SkyDuplex.app`，打开开关后重新启动应用。

首次打开时按需授予屏幕录制、辅助功能和麦克风权限。默认使用中文浮层和 Dry Run。按 ⌥Space 输入任务，按住 ⌃⌥Space 说话。Dry Run 仍会把任务和画面发送给推理服务，只有切到执行模式后才会实际操作桌面。

## 选择推理服务

应用使用独立的 `~/.config/skyduplex/app/` 目录存储设置和输入历史。语音沿用上级目录的 `dashscope.env`。在 `app/launcher.conf` 中设置连接方式，重开应用后生效。

- 默认连接本机的 SkyDuplex WebSocket 服务。使用已有的本地端口转发时，将 `endpoint` 指向对应的回环地址，保留空的 `ssh_host=`。
- 如需自动建立 SSH 转发，将 `ssh_host` 设为可免交互登录的 SSH 别名，`endpoint` 设为 `ws://127.0.0.1:端口/ws`。应用检查服务健康状态，必要时建立到远端标准推理端口的隧道。退出时只关闭自己创建的隧道。
- 如需加密备用线路，可在配置 SSH 后额外设置 `fallback_endpoint=wss://inference.example.com/ws`，请替换为受信任的地址。只有启动时 SSH 不可用才切到备用线路。任务中途断线需要重新打开应用。
- 如需只走 WSS，将 `endpoint` 改为受信任的 WSS 地址，清空 `ssh_host` 并删除备用行。

使用 WSS 时，请把服务的单行 Bearer 密钥保存到 `~/.config/skyduplex/app/api-key`。文件须为当前用户所有，权限为 600。启动器通过 `SKYDUPLEX_API_KEY` 传给客户端。请勿把密钥写进 URL、启动参数或仓库。
