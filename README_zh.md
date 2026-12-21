<div align="center">

# SkyDuplex

*面向 Qwen 的开源 Skydive 级原生全双工视觉流与实时桌面操控模型——端到端训练出的模型原生能力，而非 Agent Harness*

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Backbone: Qwen3.5 / Qwen4](https://img.shields.io/badge/Backbone-Qwen3.5%20%2F%20Qwen4-5B5FC7?style=flat-square)
![Architecture: Full-Duplex Streaming](https://img.shields.io/badge/Architecture-Full--Duplex%20Streaming-0F766E?style=flat-square)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB?style=flat-square)](LICENSE)

[English](README.md) · **简体中文**

[实时演示](#实时演示) · [核心能力](#核心能力) · [系统架构](#系统架构) · [快速开始](#快速开始) · [模块与工作流](#模块与工作流)

</div>

**SkyDuplex** 是一款面向 Qwen3.5 与 Qwen4 多模态基座的开源 **Open Skydive** 级（`open-skydive`）全双工模型与训练引擎——**将原生全双工视觉流与实时桌面操控直接训练进模型权重，而非借助 Agent Harness、截屏轮询脚本或外挂规划调度器拼装实现**。连续视觉增量感知、自适应静默（`<|wait|>` / `<|sleep|>`）、极速 0-CoT 条件反射与 `<think>` 深度思考切换、思考中实时视觉打断以及原子级 `<|act|>` / `<|say|>` 输出，均由单个未改动的 `lm_head` 原生涌现，零主干手术、零词表扩充。

---

## 实时演示

### 跨应用连续实时操控（`Workspace` + `Commerce Docs`）

<a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_workspace_commerce_zh.mp4">
  <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_workspace_commerce_zh.gif" width="100%" alt="SkyDuplex 跨应用连续实时操控演示（Workspace 与 Commerce Docs）" />
</a>

**[▶ 观看原始 1.0× 实时 1080p 视频（MP4）](https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_workspace_commerce_zh.mp4)** · *上方为 1.75× 自动播放预览，点击链接观看完整 1.0× 实时原速视频。*

跨 Workspace 与 Commerce Docs 的连续多目标执行：任务中途推理解除突发未见合规拦截弹窗，在实时 `+72px` 促销横幅导致界面下移时借助 Fresh-Frame Guard 无缝自纠偏，并通过主动式 KV 压缩保持上下文边界可控。

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>零样本未见应用：代码评审 IDE</strong><br /><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_code_review_zh.mp4">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_code_review_zh.gif" width="100%" alt="SkyDuplex 零样本未见应用：代码评审 IDE 演示" />
      </a><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_code_review_zh.mp4"><strong>▶ 观看原始 1.0× 实时 1080p 视频（MP4）</strong></a><br /><br />
      在未见桌面代码评审 IDE 上完成端到端 PR 评审：由极速 0-CoT 条件反射驱动操作，结合执行前 Guard 自恢复、稀疏视觉门控与主动式 KV 压缩。<em>（1.25× 预览）</em>
    </td>
    <td width="50%" valign="top">
      <strong>思考中实时打断 vs. 良性干扰过滤</strong><br /><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_s3_interrupt_zh.mp4">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_s3_interrupt_zh.gif" width="100%" alt="SkyDuplex 思考中实时打断与良性干扰过滤演示" />
      </a><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_s3_interrupt_zh.mp4"><strong>▶ 观看原始 1.0× 实时 1080p 视频（MP4）</strong></a><br /><br />
      在未见文件管理器中于 <code>&lt;think&gt;</code> 推理中途实时注入视觉变化：遇双重突发阻断弹窗时瞬时转向解除，面对角落良性同步通知则保持专注、零误打断。<em>（1.75× 预览）</em>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>动态布局偏移下的 <code>+16.7 ms</code> 执行前 Guard</strong><br /><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_guard_shift_zh.mp4">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_guard_shift_zh.gif" width="100%" alt="SkyDuplex 动态布局偏移下的 +16.7 ms 执行前 Guard 演示" />
      </a><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_guard_shift_zh.mp4"><strong>▶ 观看原始 1.0× 实时 1080p 视频（MP4）</strong></a><br /><br />
      在企业级 CRM 多次实时界面偏移（<code>+72px</code> / <code>+96px</code> / <code>+64px</code>）下，点击前即时拦截过期目标并配合稀疏视觉压缩自动重新定位。<em>（1.75× 预览）</em>
    </td>
    <td width="50%" valign="top">
      <strong>长时程多任务看板与主动式 KV 压缩</strong><br /><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_kanban_zh.mp4">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_kanban_zh.gif" width="100%" alt="SkyDuplex 长时程多任务看板与主动式 KV 压缩演示" />
      </a><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_kanban_zh.mp4"><strong>▶ 观看原始 1.0× 实时 1080p 视频（MP4）</strong></a><br /><br />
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

### 1. 环境安装

```bash
git clone https://github.com/lose4578/skyduplex.git
cd skyduplex

# 1) 创建 Conda/Mamba 基础环境（Python 3.12、ffmpeg、aria2、无头 Chromium 依赖库）
mamba env create -f environment.yml   # 或使用: conda env create -f environment.yml
conda activate skydive-sft

# 2) 安装核心 ML / VLM / 训练依赖（请确保 PyTorch 版本匹配本机 CUDA 驱动）
pip install -r requirements.txt

# 3) 可选（GPU 计算节点）：安装线性注意力与融合 CUDA 算子
export TORCH_CUDA_ARCH_LIST="8.9"     # 按实际 GPU 算力架构调整
pip install -r requirements-kernels.txt --no-build-isolation

# 4) 以可编辑模式安装本项目并下载 Playwright Chromium 内核
pip install -e . --no-build-isolation --no-deps
playwright install chromium
```

**环境兼容性说明：**
- **`transformers>=5.26.0,<5.27`** — 模型加载器基于 `transformers 5.26.0`（`use_kernels=False`）完成验证，请保持在该次版本区间内（详见 [`requirements.txt`](requirements.txt)）。
- **`flash-attn` → `sdpa` 自动回退** — [`requirements-kernels.txt`](requirements-kernels.txt) 与 `flash-attn` 均为可选项；未安装时，特征提取、SFT 训练与重标注均会自动回退至 PyTorch 原生 `sdpa`。
- **非 Root 无头 Chromium 支持** — [`environment.yml`](environment.yml) 已内置 Playwright 无头 Chromium 在 Linux/Slurm 非 Root 节点所需的 6 个用户态 GTK/Mesa/X11 动态库，运行前导出 `export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"` 即可。

### 2. 本地配置与单元测试验证

```bash
cp .env.example .env.local
chmod 600 .env.local
# 编辑 .env.local，配置本地存储目录（SKY_OSS_CKPT、SKY_OSS_DATA）、HF_TOKEN 及可选 Teacher API 密钥
# 运行完整 CPU 单元测试套件（无需 GPU 或外部 API 密钥）
pytest -q
```

路径映射与集群作业配置模板参见 [`.env.example`](.env.example)、[`configs/paths.example.yaml`](configs/paths.example.yaml) 与 [`scripts/slurm_env.example.sh`](scripts/slurm_env.example.sh)。

---

## 模块与工作流

| 模块 (`src/skydive/`) | 核心职责 |
| :--- | :--- |
| `protocol` | 零词表扩充 8-Token 绑定、坐标无关动作 IR、Mod-4 对齐时间片构造与稀疏 `[4, B, L]` 3D M-RoPE（零 `torch` 导入依赖）。 |
| `perception` | `128×32` 保纵横比缩放、冻结 `[I_t, I_t]` 静态对 ViT 封装，以及支持光标抑制、加载动画限流与 `1×4` 视觉块打包的 `DualKeyBeliefGate`。 |
| `runner` | 有状态在线运行时（`StatefulSessionRunner`）、`+16.7 ms` `FreshFrameGuard` 与 `[ack]` 账本、双态静默控制器及 `16K` `SyncCompactor`。 |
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
