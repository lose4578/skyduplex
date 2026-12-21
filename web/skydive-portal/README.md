# Skydive Research Demo Portal (`web/skydive-portal`)

面向 **Qwen-Skydive** 的交互式全双工遥测演示门户，由 **Cloudflare Worker + 阿里云 OSS（HTTP 206 Range 流式传输与 Edge 缓存）+ 零外链单文件 SPA** 组成，支持纯净原画视频播放、实时 Canvas 叠加（Dual-Key 脏块网格、聚光灯、点击靶心与 Guard `[ack]`）、多轨时间轴、KV 曲线、双视频同步对比与量化基准表展示。

---

## 文件结构

| 文件 | 说明 |
|---|---|
| `worker.js` | Cloudflare Worker（ES Module）：基于 Web Crypto HMAC-SHA1 生成 OSS 预签名 URL，零缓冲代理流式 MP4（HTTP 206 Range）与边缘缓存 HTML/JSON/PNG。凭证仅从 Worker Secrets 读取，绝不硬编码密钥。 |
| `index.html` | 自包含暗色主题单文件控制台 SPA（零外部 CDN 依赖），启动时拉取 `/api/manifest` 并按需加载 `/media/*` 下的纯净 MP4 与遥测 JSON。 |
| `manifest.json` | 演示视频目录、核心 KPI、量化基准表与双模型前后对比元数据。 |
| `wrangler.toml.example` | Cloudflare Wrangler 部署配置模板（复制到 `wrangler.toml` 后填写非敏感环境变量）。 |

---

## 路由与健康检查

| 路由 | 上游 OSS 路径 / 响应 | 缓存策略 |
|---|---|---|
| `GET /` 或 `/index.html` | `<OSS_PREFIX>index.html` | Edge 缓存 60s |
| `GET /api/manifest` | `<OSS_PREFIX>manifest.json` | Edge 缓存 30s |
| `GET /media/<relPath>` | `<OSS_PREFIX><relPath>`（支持 `Range` 与 `HEAD`） | JSON 300s / MP4 & PNG 3600s |
| `GET /health` | 返回 `{"ok": true, "service": "skydive-demos", "domain": ...}` | `no-store` |

> `worker.js` 通过白名单正则严格限制 `/media/` 可访问的相对路径，仅允许根目录 `*.mp4|json|html` 以及 `previews/*.png`、`traces/*.json`，并拦截 `..` 路径穿越。

---

## OSS `demos/` 目录布局

在阿里云 OSS 对应存储桶的 `OSS_PREFIX`（默认 `demos/`）下按以下结构上传静态与渲染产物：

```text
oss://<OSS_BUCKET>/<OSS_PREFIX>
├── index.html                        # 来自 web/skydive-portal/index.html
├── manifest.json                     # 来自 web/skydive-portal/manifest.json
├── demo1_clean.mp4                   # scripts/render_demo_videos.py render --clean-video 产出
├── demo2_clean.mp4
├── demo3_clean.mp4
├── demo4_tier_a_clean.mp4            # scripts/render_long_realtime_demos.py render --clean-video 产出
├── demo4_batch0_clean.mp4
├── demo5_tier_a_clean.mp4
├── demo5_batch0_clean.mp4
├── previews/
│   └── <demo_id>_poster.png          # 首帧/封面图
└── traces/
    └── <demo_id>_clean_trace.json    # 与视频逐 Tick 对齐的实时遥测 JSON
```

---

## Cloudflare Workers 部署步骤

确保本地已安装 Node.js（支持 `npx wrangler`）：

```bash
cd web/skydive-portal

# 1) 复制 Wrangler 配置模板，填写非敏感变量（OSS_BUCKET / OSS_ENDPOINT / OSS_PREFIX）
cp wrangler.toml.example wrangler.toml

# 2) 通过 Cloudflare Secrets 注入只读 OSS AccessKey（严禁写入源码或 wrangler.toml）
npx wrangler secret put OSS_ACCESS_KEY_ID
npx wrangler secret put OSS_ACCESS_KEY_SECRET

# 3) 本地调试（本地秘密请写入 .dev.vars，已由仓库根目录 .gitignore 忽略）
npx wrangler dev

# 4) 部署到 Cloudflare Workers
npx wrangler deploy
```

部署完成后，使用健康检查与清单接口验证连通性：

```bash
curl -sS https://<your-worker-domain>/health
curl -sS https://<your-worker-domain>/api/manifest | head -c 300
```
