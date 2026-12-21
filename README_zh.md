<div align="center">

# SkyDuplex

*面向 Qwen 的开源 Skydive 级原生全双工视觉流与实时桌面操控模型——端到端训练出的模型原生能力，而非 Agent Harness*

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Backbone: Qwen3.5 / Qwen4](https://img.shields.io/badge/Backbone-Qwen3.5%20%2F%20Qwen4-5B5FC7?style=flat-square)
![Architecture: Full-Duplex Streaming](https://img.shields.io/badge/Architecture-Full--Duplex%20Streaming-0F766E?style=flat-square)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-OpenSkydive--Qwen3.5--4B-FFD21E?style=flat-square)](https://huggingface.co/Traly/OpenSkydive-Qwen3.5-4B)
[![GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-Q4__K__M%20%2F%20Q8__0-F97316?style=flat-square)](https://huggingface.co/Traly/OpenSkydive-Qwen3.5-4B-GGUF)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB?style=flat-square)](LICENSE)

[English](README.md) · **简体中文**

[开源权重](#开源权重) · [实时演示](#实时演示) · [核心能力](#核心能力) · [系统架构](#系统架构) · [快速开始](#快速开始) · [模块与工作流](#模块与工作流)

</div>

**SkyDuplex** 是一款面向 Qwen3.5 与 Qwen4 多模态基座的开源 **Open Skydive** 级（`open-skydive`）全双工模型与训练引擎——**将原生全双工视觉流与实时桌面操控直接训练进模型权重，而非借助 Agent Harness、截屏轮询脚本或外挂规划调度器拼装实现**。连续视觉增量感知、自适应静默（`<|wait|>` / `<|sleep|>`）、极速 0-CoT 条件反射与 `<think>` 深度思考切换、思考中实时视觉打断以及原子级 `<|act|>` / `<|say|>` 输出，均由单个未改动的 `lm_head` 原生涌现，零主干手术、零词表扩充。

---

## 开源权重

| 版本 | 权重格式 | OpenSkydive HF | SkyDuplex HF（同权重镜像） | 适用场景 |
| --- | --- | --- | --- | --- |
| **Qwen3.5-4B** | 独立 BF16 Safetensors（已合并冻结 ViT） | [`Traly/OpenSkydive-Qwen3.5-4B`](https://huggingface.co/Traly/OpenSkydive-Qwen3.5-4B) | [`Traly/SkyDuplex-Qwen3.5-4B`](https://huggingface.co/Traly/SkyDuplex-Qwen3.5-4B) | 原生满血 `1×4` 稀疏 3D M-RoPE 流式推理、`StatefulSessionRunner`、`skyduplex serve` 与 SGLang |
| **Qwen3.5-4B-GGUF** | `Q4_K_M` / `Q8_0` + `mmproj-F16.gguf` + `Modelfile` | [`Traly/OpenSkydive-Qwen3.5-4B-GGUF`](https://huggingface.co/Traly/OpenSkydive-Qwen3.5-4B-GGUF) | [`Traly/SkyDuplex-Qwen3.5-4B-GGUF`](https://huggingface.co/Traly/SkyDuplex-Qwen3.5-4B-GGUF) | Apple Silicon Mac 本地 `llama.cpp`（Metal `llama-server`）或 Ollama 桌面操控 |

> **主分支动态更新 + 不可变 Tag**：Hugging Face `main` 分支持续原地更新至最新验收权重，同时每次发版均打不可变 Git Tag（如 `v0.1`），支持通过 `revision="v0.1"` 精确复现。  
> **严格原生模板说明**：`OpenSkydive-Qwen3.5-4B` 严格保持 Qwen3.5 原生 `chat_template.jinja`（仅原生 `enable_thinking`，不含非原生 `reasoning_effort` 头）。完整全双工稀疏流式推理（`1×4` 稀疏 3D M-RoPE + Dual-Key Gate + `+16.7ms` Fresh-Frame Guard）由 `StatefulSessionRunner` / `skyduplex serve` 提供；标准 GGUF / `llama.cpp` 运行在兼容单轮/非稀疏流式模式。

---

## 实时演示

### 跨应用连续实时操控（`Workspace` + `Commerce Docs`）

<a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_workspace_commerce_zh">
  <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_workspace_commerce_zh.gif" width="100%" alt="SkyDuplex 跨应用连续实时操控演示（Workspace 与 Commerce Docs）" />
</a>

**[▶ 在网页中直接播放原始 1.0× 实时 1080p 视频](https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_workspace_commerce_zh)** · *上方为 2.0× 预览，点击链接即可在网页中直接播放完整 1.0× 实时 1080p 视频。*

跨 Workspace 与 Commerce Docs 的连续多目标执行：任务中途推理解除突发未见合规拦截弹窗，在实时 `+72px` 促销横幅导致界面下移时借助 Fresh-Frame Guard 无缝自纠偏，并通过主动式 KV 压缩保持上下文边界可控。

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>零样本未见应用：代码评审 IDE</strong><br /><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_code_review_zh">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_code_review_zh.gif" width="100%" alt="SkyDuplex 零样本未见应用：代码评审 IDE 演示" />
      </a><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_code_review_zh"><strong>▶ 在网页中直接播放原始 1.0× 实时 1080p 视频</strong></a><br /><br />
      在未见桌面代码评审 IDE 上完成端到端 PR 评审：由极速 0-CoT 条件反射驱动操作，结合执行前 Guard 自恢复、稀疏视觉门控与主动式 KV 压缩。<em>（2.0× 预览）</em>
    </td>
    <td width="50%" valign="top">
      <strong>思考中实时打断 vs. 良性干扰过滤</strong><br /><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_s3_interrupt_zh">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_s3_interrupt_zh.gif" width="100%" alt="SkyDuplex 思考中实时打断与良性干扰过滤演示" />
      </a><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_s3_interrupt_zh"><strong>▶ 在网页中直接播放原始 1.0× 实时 1080p 视频</strong></a><br /><br />
      在未见文件管理器中于 <code>&lt;think&gt;</code> 推理中途实时注入视觉变化：遇双重突发阻断弹窗时瞬时转向解除，面对角落良性同步通知则保持专注、零误打断。<em>（2.0× 预览）</em>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>动态布局偏移下的 <code>+16.7 ms</code> 执行前 Guard</strong><br /><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_guard_shift_zh">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_guard_shift_zh.gif" width="100%" alt="SkyDuplex 动态布局偏移下的 +16.7 ms 执行前 Guard 演示" />
      </a><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_guard_shift_zh"><strong>▶ 在网页中直接播放原始 1.0× 实时 1080p 视频</strong></a><br /><br />
      在企业级 CRM 多次实时界面偏移（<code>+72px</code> / <code>+96px</code> / <code>+64px</code>）下，点击前即时拦截过期目标并配合稀疏视觉压缩自动重新定位。<em>（2.0× 预览）</em>
    </td>
    <td width="50%" valign="top">
      <strong>长时程多任务看板与主动式 KV 压缩</strong><br /><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_kanban_zh">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_kanban_zh.gif" width="100%" alt="SkyDuplex 长时程多任务看板与主动式 KV 压缩演示" />
      </a><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_kanban_zh"><strong>▶ 在网页中直接播放原始 1.0× 实时 1080p 视频</strong></a><br /><br />
      连续多任务议题看板流式执行，中途稳健解除超时阻断弹窗，并通过多次单步无损 KV 压缩在超长流式时程中持续控制上下文边界。<em>（2.0× 预览）</em>
    </td>
  </tr>
</table>

---

## 核心能力

### 端到端训练的模型原生能力 vs. 传统 Agent Harness

SkyDuplex 并非用提示词循环或多智能体胶水代码“模拟”实时交互，而是通过完整训练管线将全双工交互直接内化进模型权重。

| 对比维度 | 常见 Open-Skydive 类 Harness / 封装框架 | SkyDuplex（训练出的模型原生权重） |
| :--- | :--- | :--- |
| **能力来源** | 无状态截屏轮询循环、冻结模型提示词拼接、外挂规划器与执行器胶水层。 | 经由 30-FPS 确定性回放、离线 `1×4` 稀疏 ViT 缓存、`32+32` CoT/0-CoT 对称校准与 `S1–S5` 打断切片，端到端直接训入 Qwen3.5 / Qwen4 权重。 |
| **视觉并发模式** | 回合制 API 调用，模型思考或点击期间必须暂停视觉感知。 | 单 `lm_head` 原生并发：基于稀疏 3D M-RoPE 同步流式处理视觉增量、`<think>`、`<|say|>` 与 `<|act|>`，永不阻塞画面输入。 |
| **静默、快慢思考与打断** | 依赖外部定时器与脆弱规则，无法在思考中途因画面突变即时转向，也缺乏抗干扰判别。 | 模型权重自主决定 `<|wait|>` / `<|sleep|>` 静默、0-CoT 快反射 vs. `<think>` 慢思考，并在 `<think>` 中途瞬时响应阻断弹窗同时忽略良性通知。 |
| **运行时层定位** | 承担全部控制流、状态机容错与重试提示词编排。 | 仅作轻量级协议承载与安全护栏：Dual-Key `1×4` 门控、`+16.7 ms` Fresh-Frame Guard `[ack]` 回执与无损 `16K` KV 压缩直接服务于模型原生协议。 |

### 关键技术特性

- **真正原生全双工并发** — 在单个未改动的 `lm_head` 上同步流式处理连续视觉感知、`<think>` 推理、`<|say|>` 回复与原子级 `<|act|>` 操作，在软子句边界无缝交织新帧而绝不阻塞视觉流。
- **零词表扩充流式协议** — 将 8 个协议控制 Token（`<|say|>`、`<|/say|>`、`<|act|>`、`<|/act|>`、`<note>`、`</note>`、`<|wait|>`、`<|sleep|>`）绑定至现有 Embedding 表的尾部空闲槽位，配合 Mod-4 对齐的全画幅稀疏 3D M-RoPE（`[4, B, L]`）。
- **Dual-Key 稀疏 `1×4` 视觉信念门控** — 以保持长宽比的 `128×32` 全帧静态对 `[I_t, I_t]` 通过冻结预训练 ViT，仅在相对持久信念图出现语义新变化时发射水平 `1×4` 视觉块，内置 3-flip 光标抖动抑制与加载动画限流。
- **原生思考中视觉打断与抗干扰过滤** — 在 `<think>` 推理中途将紧急视觉增量直接追加到活跃 KV 流；经 `S1–S5` 训练的权重在未见阻断弹窗出现时瞬时转向，面对角落良性通知则从容忽略。
- **`+16.7 ms` Fresh-Frame Guard 执行前校验** — 每次派发 GUI 动作前即时复核最新帧以捕获界面布局漂移或用户接管，拦截过期坐标并返回结构化 `[ack]` 回执驱动模型原地自纠偏。
- **单步无损 `16K` KV 压缩** — 稳态会话全程严格仅做尾部追加，触达水位阈值时执行单步同步压缩，无损保留原始用户目标栈、动作回执账本、过去时摘要与最新全帧锚点，支撑无界长时程任务。

---

## 系统架构

SkyDuplex 由轻量级全双工流式运行时与端到端离线 ViT 两阶段训练管线组成（`SFT-v1` 在线 Think-Drop → 无 VM `32+32` 对称 CoT/0-CoT 重标注 → 干净基座 `SFT-v2`）。

```mermaid
flowchart LR
  subgraph RT["在线全双工运行时"]
    direction LR
    V["30 FPS RGB 视频流"]
    P["冻结 ViT + Dual-Key 1x4 门控"]
    M["Mod-4 时间片 + 稀疏 3D M-RoPE"]
    LM["原生训练 Qwen 主干 (单 lm_head)"]
    G["+16.7 ms Guard 与 16K KV 压缩"]
    V --> P --> M --> LM --> G
    G -.->|"回执与下一帧"| P
  end

  subgraph TR["端到端原生模型训练与评测"]
    direction LR
    D["30-FPS 回放农场与数据集"]
    C["离线 1x4 ViT 特征缓存"]
    S1["SFT-v1 (4-Hook Think-Drop)"]
    R["无 VM 32+32 对称重标注"]
    S2["SFT-v2 与闭环评测"]
    D --> C --> S1 --> R --> S2
  end
```

完整协议不变量、M-RoPE 几何推导与系统设计蓝图请参阅 [`docs/skydive_full_duplex_conceptual_blueprint.md`](docs/skydive_full_duplex_conceptual_blueprint.md)。

---

## 快速开始

SkyDuplex 核心包保持**零 PyTorch 依赖**，按用户角色精准拆分安装：Mac 轻客户端 ~30 MB 秒装、开发者本地推理纯 pip 一行安装、完整训练按需加载。

### 1. 开发者本地 Python / CLI 推理

```bash
git clone https://github.com/lose4578/skyduplex.git
cd skyduplex

# 纯 pip 跨平台本地推理安装（Linux / macOS / Windows，无需 Conda）。
# 若使用 CUDA GPU，可先按本机 CUDA 驱动版本安装匹配的 PyTorch。
pip install -e ".[inference]"

# 可选（CUDA 计算节点）：安装线性注意力融合核（缺失时自动回退至 PyTorch SDPA 与纯 PyTorch DeltaNet）：
#   TORCH_CUDA_ARCH_LIST="8.9" pip install -r requirements-kernels.txt --no-build-isolation
```

**5 行 Python SDK**（同时支持 Hugging Face 仓库 ID、ModelScope 本地目录或单目录权重）：

```python
from skydive import SkyDuplex

agent = SkyDuplex.from_pretrained("Traly/OpenSkydive-Qwen3.5-4B")

# 1) 单张截图 GUI 动作预测
step = agent.step_image("screenshot.png", goal="Click Approve on PR-201")
print(step.think, step.action_text, step.action)

# 2) 全双工连续流式 GUI 会话（内置 1x4 稀疏 ViT、G3 门控、+16.7ms Guard 与 16K 主动压缩）
with agent.session(goal="Approve PR-201", mode="gui") as sess:
    turn = sess.step(frame_pil, timestamp_sec=0.0)
    if turn.action:
        guard = sess.verify_and_ack(turn.action, fresh_frame_pil, timestamp_sec=0.25)

# 3) 自然视频流主动监测
for ev in agent.watch_video("clip.mp4", prompt="Alert when the kettle boils", fps=2.0):
    if ev.mode == "say":
        print(f"[{ev.timestamp_s:.1f}s] {ev.text}")
```

**开箱即用的 `skyduplex` 命令行工具与 [`examples/`](examples/) 示例：**

```bash
skyduplex image   --model Traly/OpenSkydive-Qwen3.5-4B --image screen.png --goal "Click Approve" --save-overlay out.png
skyduplex video   --model Traly/OpenSkydive-Qwen3.5-4B --video clip.mp4 --prompt "Alert when done" --fps 2.0
skyduplex bench   --model Traly/OpenSkydive-Qwen3.5-4B --ticks 200          # 延迟 + 压缩 SLA + 增量 Logits 一致性自检
skyduplex sandbox --model Traly/OpenSkydive-Qwen3.5-4B --app code_review    # 需先安装: pip install -e ".[sandbox]" && playwright install chromium
```

### 2. 统一 macOS 桌面客户端（远端 GPU WebSocket / SGLang 或本地 GGUF / Ollama）

macOS 客户端（`skydive.mac`）**100% 零 PyTorch 依赖**（~30 MB 安装），原生适配 macOS 14/15 Sequoia `ScreenCaptureKit` 截屏、`Quartz` `CGEvent` Retina 逻辑点坐标控键鼠（支持中文 Unicode 原生输入），并内置类 Skydive 安全护栏（默认 `--dry-run`、全局 `Esc+Esc` 急停、物理鼠标移动即时接管）。

```bash
# 安装轻量级 macOS 客户端（零 PyTorch，无需 Conda）
pip install -e ".[mac]"

# 体检屏幕录制 / 辅助功能 TCC 权限与 Retina 显示器几何
skyduplex mac --doctor
```

**模式 A — 服务器 GPU WebSocket 服务端 + Mac 轻客户端** *(支持原生满血 `StatefulSessionRunner` 与 `SGLang` `MambaRadixCache`)*：

```bash
# GPU 服务器（原生满血 1x4 稀疏 M-RoPE）：
pip install -e ".[inference,server]"
skyduplex serve --engine transformers --model Traly/OpenSkydive-Qwen3.5-4B --host 0.0.0.0 --port 8765

# 或 GPU 服务器对接 SGLang（一键打印推荐启动命令，再启 WS 网关）：
skyduplex serve --print-sglang-cmd --model Traly/OpenSkydive-Qwen3.5-4B
skyduplex serve --engine sglang --sglang-url http://127.0.0.1:30000 --port 8765

# Mac 端（默认 --dry-run 安全预览，确认无误后加 --execute 派发真实键鼠操作）：
skyduplex mac --backend ws --ws-url ws://<gpu-host>:8765/ws --goal "打开备忘录并整理今天的待办事项"
```

**模式 B — Mac 本地 Apple Silicon GGUF（推荐 `llama.cpp` Metal）或 Ollama**：

```bash
brew install llama.cpp

# 方式一：通过 llama-server 直接从 Hugging Face 一键拉取并启动
llama-server -hf Traly/OpenSkydive-Qwen3.5-4B-GGUF:Q4_K_M --ctx-size 16384 -ngl -1 --flash-attn on --special --port 8080
skyduplex mac --backend gguf --llama-url http://127.0.0.1:8080 --goal "打开系统设置并查看显示器分辨率"

# 方式二：使用本地下载好的 GGUF + mmproj，由客户端自动拉起并托管 Metal llama-server
skyduplex mac --backend gguf \
  --gguf ./OpenSkydive-Qwen3.5-4B-Q4_K_M.gguf \
  --mmproj ./mmproj-F16.gguf \
  --goal "打开系统设置并查看显示器分辨率"

# 方式三：直连 Ollama（`Traly/OpenSkydive-Qwen3.5-4B-GGUF` 内已附带 Modelfile）：
skyduplex mac --backend ollama --ollama-model openskydive-qwen3.5-4b --goal "打开计算器计算 42 * 17"
```

### 3. 开源权重导出与验真（Standalone HF 与 GGUF）

训练期 Checkpoint 为节省显存会卸载冻结的 `model.visual`。对外发布至 Hugging Face / ModelScope 前，使用零 GPU 流式导出工具合并冻结 ViT 并自动执行 `--verify` 零缺失校验：

```bash
# 1) 导出独立 HF / ModelScope 权重（合并冻结 ViT + 修复 generation/tokenizer 配置 + 写入 skyduplex_config.json）
skyduplex export \
  --sft-checkpoint ./checkpoints/sft_v2/final \
  --base-model ./checkpoints/models/Qwen3.5-4B \
  --output-dir ./exports/OpenSkydive-Qwen3.5-4B

# 2) 可选：经 llama.cpp 导出主模型 GGUF + mmproj-F16.gguf + Ollama Modelfile（可先加 --dry-run 预览命令）
skyduplex export-gguf \
  --hf-dir ./exports/OpenSkydive-Qwen3.5-4B \
  --output-dir ./exports/OpenSkydive-Qwen3.5-4B-GGUF \
  --quantize Q4_K_M
```

### 4. 完整训练与集群环境安装

```bash
# 可选 Conda 环境（提供 ffmpeg、aria2 及 Linux 非 Root 无头 Chromium 所需的 6 个用户态共享库）
mamba env create -f environment.yml   # 或使用: conda env create -f environment.yml
conda activate skydive-sft
pip install -r requirements.txt
pip install -e ".[train,eval,dev]" --no-build-isolation --no-deps
playwright install chromium

cp .env.example .env.local && chmod 600 .env.local
pytest -q
```

**环境兼容性说明：**
- **`transformers>=5.26.0,<5.27`** — 基于 `transformers 5.26.0` 验证，`skydive.model_loader` 会自动设置 `use_kernels=False` 并关闭 `cudnn_sdp`。
- **算子自动回退** — [`requirements-kernels.txt`](requirements-kernels.txt)（`fla`、`causal-conv1d`）与 `flash-attn` 均为可选项；未安装时自动回退至 PyTorch 原生 `sdpa` 与纯 PyTorch DeltaNet 实现。
- **非 Root 无头 Chromium 支持** — 在 Linux/Slurm 无头节点运行沙盒或渲染前导出 `export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"`。

路径映射与集群作业配置模板参见 [`.env.example`](.env.example)、[`configs/paths.example.yaml`](configs/paths.example.yaml) 与 [`scripts/slurm_env.example.sh`](scripts/slurm_env.example.sh)。

---

## 模块与工作流

| 模块 (`src/skydive/`) | 核心职责 |
| :--- | :--- |
| `protocol` | 零词表扩充 8-Token 绑定、`reasoning_effort`（`off`/`low`/`high`/`xhigh`）、坐标无关动作 IR、Mod-4 对齐时间片与稀疏 `[4, B, L]` 3D M-RoPE（零急加载 `torch` 依赖）。 |
| `perception` | `128×32` 保纵横比缩放、冻结 `[I_t, I_t]` 静态对 ViT 封装，以及 G3 校准的 `DualKeyBeliefGate`（光标抑制、转圈限流与 `1×4` 四联块打包）。 |
| `runner` | 有状态在线运行时（`StatefulSessionRunner`）、`+16.7 ms` `FreshFrameGuard` 与 `[ack]` 账本、双态静默控制器及训推对齐的 `16K` `SyncCompactor`。 |
| `model_loader` / `session` / `cli` | 统一 HF / ModelScope / 本地 / LoRA / dropped-ViT 加载器、5 行 `SkyDuplex` & `StreamSession` 高层 SDK 与 `skyduplex` CLI（`image` / `video` / `sandbox` / `bench` / `serve` / `mac` / `export` / `export-gguf` / `live`）。 |
| `server` | WebSocket 全双工推理服务端（`skyduplex serve`），同时支持原生 `StatefulSessionRunner`（`--engine transformers`）与 `SGLang`（`--engine sglang` + `MambaRadixCache`）。 |
| `mac` | 零 PyTorch 统一 macOS 桌面客户端（`ScreenCaptureKit`、Retina 逻辑点 `Quartz` `CGEvent` 与中文输入、`Esc+Esc` 与物理鼠标接管护栏，统一支持 WS / `llama-server` GGUF / Ollama / MPS）。 |
| `export` / `export_gguf` | 零 GPU 流式 safetensors 导出与 `--verify` 上线门禁，以及 `llama.cpp` GGUF + `mmproj` + Ollama `Modelfile` 导出辅助工具。 |
| `teacher` | OpenAI 兼容同步/异步 Teacher 客户端，支持多 Key AIMD 负载均衡、SHA-256 SQLite WAL 缓存、密钥脱敏与 Token/费用统计。 |
| `farm` | 离线确定性 Web 应用回放农场（4 个训练应用 + 2 个留出评测应用、3 道防作弊校验）及“脚本 → 30 FPS 渲染 → 纯像素 CoT”三阶段管线。 |
| `datasets` | 评测防泄漏去重、`clean/` 与 `research_only/` 物理隔离守卫、多源数据清洗器（`agentnet`、`replay_vqa`、`onestreamer`、`showui_pi`）与混合配比构建器。 |
| `cache` | 分片式离线 `1×4` 稀疏 ViT `safetensors` 提取器、`16K` `cu_seqlens` 序列打包器、在线 Think-Drop 变换与混合批次采样器。 |
| `train` | 4-Hook SFT 集成（`swift_hooks.py`）、离线数据整理器、无 VM `32+32` 对称重标注器、DDP/ms-swift 训练入口及可移植 YAML 配置。 |
| `eval` | 架构上线前门禁校验（`G1`–`G5`）及基于 Playwright 的闭环桌面评测套件，覆盖未见应用泛化、思考中打断与主动响应时机。 |

### 核心命令行工作流

可移植训练配置位于 `src/skydive/train/configs/`（[`smoke_showui.yaml`](src/skydive/train/configs/smoke_showui.yaml)、[`sft_v1_4b.yaml`](src/skydive/train/configs/sft_v1_4b.yaml)、[`sft_v2_4b.yaml`](src/skydive/train/configs/sft_v2_4b.yaml)）。在 Slurm 集群上提交作业前，请按本机环境定制并加载 [`scripts/slurm_env.example.sh`](scripts/slurm_env.example.sh)。

```bash
# 1) 提取离线 1x4 稀疏 ViT 特征分片（clean/ 与 research_only/ 保持物理隔离）
python -m skydive.cache.extractor \
  --mode farm_bucket1 \
  --model-path ./checkpoints/models/Qwen3.5-4B \
  --jsonl-path ./data/clean/bucket1_farm/episodes.jsonl \
  --cache-root ./data/vit_cache \
  --vit-batch-size 32

# 2) 一阶段 SFT（含在线 Think-Drop；快速冒烟验证可切换为 smoke_showui.yaml）
torchrun --nproc_per_node=8 -m skydive.train.sft_runner \
  --config src/skydive/train/configs/sft_v1_4b.yaml \
  --override model_path=./checkpoints/models/Qwen3.5-4B \
  --override output_dir=./checkpoints/sft_v1

# 3) 无 VM 32+32 对称 CoT / 0-CoT 重标注，随后在干净基座上启动二阶段 SFT
python -m skydive.train.relabel_32x32 \
  --model-path ./checkpoints/sft_v1/final \
  --cache-dirs ./data/vit_cache/clean/bucket1_farm/<cache_hash> \
  --output-dir ./data/relabel_v2 \
  --n-empty 32 --n-cot 32 --dedup-script-step --skip-oversample

torchrun --nproc_per_node=8 -m skydive.train.sft_runner \
  --config src/skydive/train/configs/sft_v2_4b.yaml \
  --override model_path=./checkpoints/models/Qwen3.5-4B \
  --override output_dir=./checkpoints/sft_v2

# 4) 架构上线前门禁（G1-G5）与闭环桌面评测
python -m skydive.eval.gates.run_all_gates \
  --qwen35-4b ./checkpoints/models/Qwen3.5-4B \
  --output-dir outputs/preflight_gates

python -m skydive.eval.batch0_eval \
  --checkpoint ./checkpoints/sft_v2/final \
  --base-model ./checkpoints/models/Qwen3.5-4B \
  --output-dir outputs/eval_closed_loop
```

---

## 开源协议

SkyDuplex 基于 [MIT License](LICENSE) 开源发布。
