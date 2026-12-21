# Qwen-Skydive (`streaming-qwen`)

面向 Qwen3.5 / Qwen4 多模态基座的**实时全双工流式交互框架**（Stage 0 门控验证 + Batch-0 / Tier A 两阶段校准 SFT + 闭环评测与交互式遥测门户）。

- **核心工程设计**：零词表扩容绑定 8 个尾槽协议 Token、`128×32` 无黑边原生缩放 + 冻结 `[I_t, I_t]` 静态双帧 ViT + Dual-Key 稀疏 `1×4` 视觉门控、整画幅尺度稀疏 3D M-RoPE (`[4, B, L]`)、`+16.7ms` 鲜帧派发守卫与 `16K` 5 段同步压缩、两阶段（SFT-v1 在线 Think-Drop → 32+32 对称重标 → SFT-v2 干净基座重训）校准训练，以及严格的 `clean/` vs `research_only/` 物理数据隔离。
- **完整设计白皮书**：[`docs/skydive_full_duplex_conceptual_blueprint.md`](docs/skydive_full_duplex_conceptual_blueprint.md)

---

## 整体架构与端到端 Pipeline

```mermaid
flowchart LR
  DL["scripts/download/*\n模型与数据集拉取"] --> G0["eval/gates\nStage 0 门槛 G5->G1->G2->G3->G4"]
  DL --> DATA["datasets/* + farm/ & teacher/\n5 桶数据清洗与两阶段重放农场"]
  G0 --> CACHE["cache/extractor.py\n冻结 perception ViT + Dual-Key Gate\n离线 1x4 稀疏特征 safetensors"]
  DATA --> CACHE
  CACHE --> V1["train/sft_runner.py\nSFT-v1 (40% think-drop + 4 Hooks)"]
  V1 --> REL["train/relabel_32x32.py\nVM-free 32+32 CoT/0-CoT 对称重标"]
  REL --> V2["train/sft_runner.py\nSFT-v2 干净基座 + B2R 边界校准"]
  V2 --> EV["eval/batch0_eval.py\nrunner/ 有状态执行器闭环评测"]
  V2 --> DEMO["scripts/render_*demos.py\n实时遥测采集与纯净 MP4 渲染"]
  DEMO --> WEB["web/skydive-portal/\nCloudflare Worker + 交互控制台"]
```

---

## 目录结构速览

```text
streaming-qwen/
├── configs/
│   ├── paths.example.yaml              # 可移植路径配置模板（推荐参考）
│   └── paths.yaml                      # 集群参考路径（OSS / 镜像 / SLURM）
├── docs/
│   └── skydive_full_duplex_conceptual_blueprint.md  # 终版工程架构白皮书
├── scripts/
│   ├── setup_env.sh                    # GPU 节点一键创建 skydive-sft 环境脚本
│   ├── slurm_env.sh                    # SLURM 作业共享环境初始化脚本
│   ├── probe_muze_api.py               # Muze Teacher API 连通性与视觉探针
│   ├── render_demo_videos.py           # Demo 1-3 实时 GPU 采集与 1080p/纯净渲染
│   ├── render_long_realtime_demos.py   # Demo 4-5 1.0x 严格实时长程采集与渲染
│   └── download/                       # ModelScope / hf-mirror / 深圳 OSS 内网同步与 SLURM 提交
├── src/skydive/
│   ├── protocol/                       # 协议 Token、坐标无关 IR、Mod-4 Tick、稀疏 3D M-RoPE
│   ├── perception/                     # 128x32 缩放、冻结静态双帧 ViT、Dual-Key 稀疏门控
│   ├── runner/                         # +16.7ms 鲜帧守卫、双态静默机、16K 同步压缩、有状态执行器
│   ├── teacher/                        # 多 Key AIMD 异步/同步 Muze 客户端、SQLite WAL 缓存、费用统计
│   ├── farm/                           # Bucket 1 零外网确定性重放农场（4 训练 + 2 留出 App，100+16 模板）
│   ├── datasets/                       # 防泄漏去重与 Bucket 2R/3/4/5 清洗器、Batch-0 配比混洗器
│   ├── cache/                          # 物理隔离 safetensors 离线 ViT 缓存、提取器、16K 打包与混合采样器
│   ├── train/                          # ms-swift/DDP 4-Hook 集成、Collator、32+32 重标、SFT Runner 与 YAML 配置
│   └── eval/                           # Stage 0 G1-G5 门槛套件与 Phase 4 量化闭环评测 harness
├── tests/                              # 5 个轻量级 CPU 单元测试套件（共 92 个用例）
├── web/skydive-portal/                 # 交互式遥测控制台 SPA + Cloudflare Worker（含独立 README）
├── .env.example                        # 环境变量与密钥占位模板（安全可提交）
├── environment.yml                     # Conda/Mamba 可移植环境定义（含 Headless Chromium 依赖）
├── requirements.txt                    # 核心 Python 依赖清单
├── requirements-kernels.txt            # 可选 CUDA / 线性注意力融合核依赖
└── pyproject.toml                      # skydive 包元数据与 pytest 配置
```

---

## 环境配置与快速开始

### 1. 创建 Python / Conda 环境

**方式 A：可移植安装（推荐）**

```bash
# 1) 创建基础 Conda 环境（Python 3.12 + aria2 + ffmpeg + 6 个无头 Chromium 用户态依赖库）
mamba env create -f environment.yml   # 或 conda env create -f environment.yml
conda activate skydive-sft

# 2) 安装 PyTorch（请按宿主机 CUDA 版本选用对应 wheel，例如 CUDA 13.x / 12.x）及核心依赖
pip install -r requirements.txt

# 3) （可选，仅 GPU 节点）安装线性注意力与卷积内核（ninja + flash-linear-attention + causal-conv1d）
export TORCH_CUDA_ARCH_LIST="8.9"     # 按实际 GPU 算力调整（如 L20Y 为 8.9）
pip install -r requirements-kernels.txt --no-build-isolation

# 4) 以可编辑模式安装 skydive，并下载 Playwright Chromium
pip install -e . --no-build-isolation --no-deps
playwright install chromium
```

**方式 B：集群 SLURM GPU 节点一键脚本**

```bash
# 在 GPU 计算节点构建 skydive-sft 环境（内部使用阿里云/清华镜像）
srun -p <SLURM_PARTITION> --gres=gpu:1 -c 16 --mem=64G --time=01:30:00 bash scripts/setup_env.sh

# 在所有 SLURM 训练/评测/数据作业开头加载共享环境（自动关闭登录节点代理并载入 .env.local）
source scripts/slurm_env.sh
```

### 2. 配置本地环境变量与存储路径

```bash
cp .env.example .env.local
chmod 600 .env.local
# 按需填入以下变量（.env.local 已被 .gitignore 忽略，严禁提交）：
# - MUZE_PROVIDER / MUZE_BASE_URL / MUZE_API_KEY_1 / MUZE_API_KEY_2 / MUZE_API_KEYS / MUZE_MODEL / MUZE_REASONING_EFFORT
# - HF_TOKEN / HF_ENDPOINT
# - SKY_OSS_CKPT / SKY_OSS_DATA
# - 可选：PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH / MODELSCOPE_CACHE / HF_HOME / SLURM_DL_PARTITION
```

路径规划可参考 [`configs/paths.example.yaml`](configs/paths.example.yaml)（集群参考文件为 [`configs/paths.yaml`](configs/paths.yaml)）。使用 `scripts/download/sync_*.py` 同步阿里云 OSS 内网桶时，还需在用户目录配置 `~/.ossutilconfig`。

### 3. 关键兼容性与运行注意事项

- **`transformers==5.26.0` 版本约束**：训练与特征提取代码针对 `transformers 5.26.0` 显式启用了 `use_kernels=False`；请保持 `transformers>=5.26.0,<5.27`，避免直接升至 `5.27+` 引发接口变动。
- **`flash-attn` 自动回退**：`sft_runner.py`、`extractor.py` 与 `relabel_32x32.py` 在未安装 `flash-attn` 时会自动回退到 PyTorch 原生 `sdpa`（FlashAttention SDPA），不会阻断训练或推理。
- **无 Root 集群 Headless Chromium**：Playwright 闭环渲染/评测依赖 `conda-forge` 提供的 6 个用户态图形库（`atk-1.0`、`at-spi2-atk`、`at-spi2-core`、`mesa-libgallium`、`xorg-libxcomposite`、`xorg-libxdamage`，均已写入 `environment.yml`），运行时需确保 `LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"` 并设置 `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH`。
- **Demo 渲染中文字体**：`scripts/render_demo_videos.py` 与 `scripts/render_long_realtime_demos.py` 渲染中文 HUD 时会查找 Noto CJK TrueType 字体（如 `~/.local/share/fonts/NotoSansSC-Regular.ttf` 或 `/usr/share/fonts/noto-cjk`），缺失时会拒绝回退到位图字体。

---

## 各核心模块使用指南

### 1. `skydive.protocol` — 单流词表、IR、Tick 与稀疏 3D M-RoPE

- **职责**：纯 Python（零 `torch` 导入依赖）实现协议层核心不变量：8 个零扩容尾槽 Token 绑定（`tokens.py`）、坐标无关动作 `ActionStep`/`TrajectoryIR` 与多坐标系渲染（`ir.py`）、前置 Mod-4 对齐的事件 Tick 构建器（`ticks.py`），以及整画幅尺度稀疏 `[4, B, L]` M-RoPE 与 `ple_input_ids` 计算（`mrope.py`）。
- **主要入口（Python API）**：`bind_protocol_tokens`、`build_visual_tick`、`build_wait_heartbeat_tick`、`build_ack_tick`、`compute_sparse_mrope_positions`、`MRoPECursor`。
- **输入 / 输出**：输入为分词器、事件动作或脏块坐标 `quad_coords`；输出为对齐后的 `input_ids`、`TickSegment` 及 `[4, L]` 位置编码张量。

### 2. `skydive.perception` — 原生缩放、静态双帧 ViT 与 Dual-Key 门控

- **职责**：实现 `128×32` 无黑边对齐缩放与 `[0.5, 0.5, 0.5]` 双三次预处理（`resize.py`）、冻结原版 ViT 的 `[I_t, I_t]` 静态双帧整画幅编码器（`vit_wrapper.py`），以及结合语义余弦与像素残差的 `DualKeyBeliefGate`（含光标 3-flip 抑制、Spinner 节流、动作后免抑制与 `1×4` 水平 Quad 打包，`gate.py`）。
- **主要入口（Python API）**：`smart_resize_128x32`、`FrozenStaticPairViT.from_pretrained_model`、`DualKeyBeliefGate.step`。
- **输入 / 输出**：输入为 RGB 帧（PIL/ndarray）；输出为完整 ViT 网格特征与 `GateDecision`（关键帧/稀疏脏块坐标及选中视觉嵌入）。

### 3. `skydive.runner` — 实时全双工有状态执行器

- **职责**：面向在线推理的运行期引擎：`+16.7ms` 鲜帧派发守卫与动作回执账本 `FreshFrameGuard`、双态静默状态机 `DualSilenceController`（`guard.py`）、`16K` 上下文 75%–95% 水位 5 段同步压缩与 `s=0` M-RoPE 重置 `SyncCompactor`（`compaction.py`），以及 `transformers + fla` 有状态会话执行器 `StatefulSessionRunner`（`stateful_runner.py`）。
- **主要入口（Python API）**：`StatefulSessionRunner`（`start_session`、`ingest_frame_embeds`、`ingest_tick`、`ingest_wait_heartbeat`、`maybe_compact`）。
- **输入 / 输出**：输入为实时视觉帧/Tick 与用户指令；输出为 `MicroTurnOutput`（思考流、动作、`<|wait|>`、Guard `[ack]` 与逐阶段延迟遥测），供 `eval/` 与 `scripts/render_*demos.py` 调用。

### 4. `skydive.teacher` — Muze 外部教师 API 客户端

- **职责**：OpenAI 兼容同步/异步教师客户端，内置多 Key 轮询与 AIMD 自适应并发控制、429/5xx 指数退避、基于请求内容与图片 SHA256 的 SQLite WAL 本地缓存、全路径密钥脱敏（`client.py`）、实时 Token/费用追踪（`cost_tracker.py`）与各阶段 Prompt 模板（`prompts.py`）。
- **验证命令与入口**：
  ```bash
  # 使用 .env.local 探测端点、多 Key 鉴权与最小 PNG 视觉请求（绝不打印密钥）
  python scripts/probe_muze_api.py
  ```
- **输入 / 输出**：读取 `.env.local` 中的 `MUZE_*` 配置与对话/图像消息；输出结构化 `TeacherResponse`、SQLite 缓存条目与费用统计 `CostSummary`。

### 5. `skydive.farm` — Bucket 1 两阶段无伪影重放农场

- **职责**：自托管零外网确定性 Web App 集群（4 个训练 App：`crm` / `kanban` / `workspace` / `commerce_docs`；2 个严格留出评测 App：`file_manager` / `code_review`，`apps/`）、100 训练 + 16 评测任务模板与 3-Gate 防作弊验证器（`tasks/`）、6 类交互场景编排（`scenarios.py`）、`t_feasible` 重定时与退避 `<|wait|>` 调度（`t_feasible.py`），以及三阶段流水线：Phase 1 生成坐标无关 IR 脚本（`phase1_scripts.py`）→ Phase 2 `1×` 零暂停 30-FPS Playwright 连续渲染（`phase2_render.py`）→ Phase 3 纯像素防泄漏 CoT 重写与复现审计（`phase3_cot_rewrite.py`）。
- **常用 CLI 命令**：
  ```bash
  # 校验全部 100 训练 + 16 评测模板的 3-Gate 防作弊不变量
  python -m skydive.farm.tasks.validator --seed 42 --output-json outputs/validator_report.json

  # 生成 Phase 1 已校验的参考 IR 脚本
  python -m skydive.farm.phase1_scripts --out outputs/ref_scripts.jsonl --limit 100 --seed 42
  ```
- **输入 / 输出**：输入为内置模板与随机种子（及可选 `MuzeTeacherClient`）；输出为校验报告 JSON、IR 脚本 JSONL、30-FPS 无损渲染轨迹及纯像素 CoT 重写 JSONL。

### 6. `skydive.datasets` — 开源数据清洗、防泄漏去重与混洗

- **职责**：提供 OVO-Bench / StreamingBench / OSWorld 评测防泄漏去重与物理隔离检查（`dedup.py`），4 路开源数据清洗器（Bucket 4 `showui_pi.py`、Bucket 2R `onestreamer.py`、Bucket 3 `agentnet.py`、Bucket 5 `replay_vqa.py`），以及可审计 Batch-0 配比与消融清单生成器（`batch0_mixer.py`）。
- **常用 CLI 命令**：
  ```bash
  # Bucket 4 (research_only): ShowUI-pi LeRobot parquet -> IR
  python -m skydive.datasets.showui_pi --raw-dir "$SKY_OSS_DATA/raw/showui_pi" --out-dir "$SKY_OSS_DATA/research_only/bucket4_showui"

  # Bucket 2R (research_only): OneStreamer-1M 过滤、去重并输出最小 TAR 列表
  python -m skydive.datasets.onestreamer map-tars --jsonl-dir "$SKY_OSS_DATA/raw/onestreamer_1m" --manifests-dir "$SKY_OSS_DATA/raw/onestreamer_manifests" --out-dir "$SKY_OSS_DATA/research_only/bucket2_onestreamer"

  # Bucket 3 (clean): AgentNet Ubuntu 清洗 + OSWorld 去重 + G5 留出集
  python -m skydive.datasets.agentnet --jsonl "$SKY_OSS_DATA/raw/agentnet/agentnet_ubuntu_5k.jsonl" --out-dir "$SKY_OSS_DATA/clean/bucket3_agentnet" --target-steps 15000 --g5-holdout 500

  # Bucket 5 (clean): PixMo-Docs OCR/图表回放采样
  python -m skydive.datasets.replay_vqa --raw-dir "$SKY_OSS_DATA/raw/pixmo_docs" --out-dir "$SKY_OSS_DATA/clean/bucket5_replay" --target-samples 15000

  # 生成可审计 Batch-0 混洗与消融清单
  python -m skydive.datasets.batch0_mixer --dataset-root "$SKY_OSS_DATA" --out-dir "$SKY_OSS_DATA/manifests"
  ```

### 7. `skydive.cache` — 离线稀疏 `1×4` ViT 缓存与 16K 打包

- **职责**：定义带物理桶隔离与参数哈希校验的 `safetensors` 分片缓存格式（`schema.py`）、批量 GPU 离线 ViT 特征与门控提取器（`extractor.py`，支持多进程分片 `--shard-rank`/`--shard-world-size`），以及 `16,384` Token `cu_seqlens` 序列打包器、SFT-v1 `ThinkDropTransform`（S3 严格豁免）与禁止纯 S3 Batch 的 `MixedS3BatchSampler`（`packing.py`）。
- **常用 CLI 命令**：
  ```bash
  # --mode 可选: showui_smoke | static_jsonl | farm_bucket1 | onestreamer_bucket2r | verify_parity
  python -m skydive.cache.extractor \
    --mode farm_bucket1 \
    --model-path "$SKY_OSS_CKPT/models/Qwen3.5-4B" \
    --jsonl-path "$SKY_OSS_DATA/clean/bucket1_farm/episodes.jsonl" \
    --cache-root "$SKY_OSS_DATA/vit_cache" \
    --vit-batch-size 32 --shard-rank 0 --shard-world-size 1
  ```
- **输入 / 输出**：输入为各桶清洗后 JSONL/视频/图片与基座 ViT 权重；输出为按 `clean/` 或 `research_only/` 隔离存储的分片 `safetensors` + manifest JSON。

### 8. `skydive.train` — 4-Hook SFT 训练与 32+32 对称重标

- **职责**：实现白皮书 4 个最小侵入式训练 Hook（`swift_hooks.py`：裁剪在线视觉/MTP 并 scatter 离线特征、`[4,B,L]` M-RoPE 透传、分块 FP32 加权 CE 损失、8 协议 Token 梯度掩码 + MoE 路由熵监控 + CPU 锁页 PLE）、离线 Collator（`collator.py`）、无 VM 的 `32+32` 对称 CoT/0-CoT 重标器（`relabel_32x32.py`），以及支持 `torch_ddp` / `ms_swift` 的双阶段训练入口（`sft_runner.py`）。
- **内置训练配置（`src/skydive/train/configs/`）**：

| 配置文件 | 阶段 / 用途 | 关键特性 |
|---|---|---|
| `smoke_showui.yaml` | `smoke` 冒烟验证 | ShowUI-pi 30 steps，验证 4-Hook 与损失收敛 |
| `batch0_4b_v1.yaml` / `batch0_4b_v2.yaml` | Batch-0 (~0.10B) SFT-v1 / v2 | v1 开 40% think-drop；v2 从干净基座关 think-drop |
| `tier_a_4b_v1.yaml` / `tier_a_4b_v2.yaml` | Tier A (~0.62B–0.72B) SFT-v1 / v2 | 全 5 桶 + 恢复包 + 分桶损失权重 + 4096 对齐 |
| `tier_a_b2r_cal_{a,b,v3}.yaml` | Bucket 2R 决策边界校准 | 基于 Tier A SFT-v2 热启动，调节 `<|wait|>` / `<|say|>` 边界 |

- **常用 CLI 命令**：
  ```bash
  # 1) 两阶段 SFT 训练（8 卡 DDP，支持 --override 动态覆盖路径/超参）
  torchrun --nproc_per_node=8 -m skydive.train.sft_runner \
    --config src/skydive/train/configs/tier_a_4b_v1.yaml \
    --override model_path="$SKY_OSS_CKPT/models/Qwen3.5-4B" \
    --override output_dir="$SKY_OSS_CKPT/sft_v1/tier_a_full"

  # 2) 基于 SFT-v1 检查点执行 VM-free 32+32 对称重标，产出 flipped_steps.jsonl 供 SFT-v2 重抽特征
  python -m skydive.train.relabel_32x32 \
    --model-path "$SKY_OSS_CKPT/sft_v1/tier_a_full/final" \
    --cache-dirs "$SKY_OSS_DATA/vit_cache_tier_a/clean/bucket1_farm/<hash>" \
    --output-dir "$SKY_OSS_DATA/relabel_v2" \
    --n-empty 32 --n-cot 32 --dedup-script-step --skip-oversample
  ```

### 9. `skydive.eval` — Stage 0 门槛套件与 Phase 4 闭环评测

- **职责**：Stage 0 纯推理验证门控（`gates/`：`g5_coords` 坐标与选型、`g1_qsa_ple` QSA 召回与 PLE 校验、`g2_mrope` 稀疏 M-RoPE 消融、`g3_gate_calib` 双键门控校准与线性探针、`g4_latency` 延迟与压缩 SLA、`run_all_gates` 总编排）以及 Phase 4 定量评测框架（`batch0_eval.py`：S3 未见过弹窗打断净选择度、0-CoT 校准、2 个严格留出 App 的 Playwright 闭环成功率、Bucket 2R 主动触发时机评测）。
- **常用 CLI 命令**：
  ```bash
  # Stage 0 全部门槛（也可单独运行 skydive.eval.gates.g1_qsa_ple .. g5_coords）
  python -m skydive.eval.gates.run_all_gates \
    --qwen35-4b "$SKY_OSS_CKPT/models/Qwen3.5-4B" \
    --output-dir outputs/stage0_gates

  # Phase 4 闭环与主动时机评测
  python -m skydive.eval.batch0_eval \
    --checkpoint "$SKY_OSS_CKPT/sft_v2/tier_a_full/final" \
    --base-model "$SKY_OSS_CKPT/models/Qwen3.5-4B" \
    --output-dir outputs/eval_tier_a_v2 \
    --b2r-holdout-jsonl "$SKY_OSS_DATA/research_only/bucket2_onestreamer/holdout.jsonl"
  ```

### 10. `scripts/` 工具集与 `web/skydive-portal/`

- **模型/数据下载与内网同步（`scripts/download/`）**：
  - `download_models.py --targets {p1,p3,all,...} --source {modelscope,hf}`
  - `download_batch0_datasets.py --targets {showui,onestreamer_1m_core,pixmo_docs,agentnet,...} --source {modelscope,hf}`
  - `download_dedup_lists.py`、`download_onestreamer_tars.py --tar-list <file>`
  - `sync_from_shenzhen_oss.py --bucket <bucket> --targets ...`、`sync_delta_batched.py --bucket <bucket> --map src=dst`（通过 `~/.ossutilconfig` 走深圳 OSS 内网）
  - `submit_download_jobs.sh`（串行提交 0-GPU SLURM 下载依赖链）
- **真实 GPU Demo 采集与渲染**：
  ```bash
  # Demo 1-3（未见过 App / S3 思考打断 / 自然视频门控）与 Demo 4-5（1.0x 严格实时长程对比）
  python scripts/render_demo_videos.py capture --ckpt-5bucket <ckpt> --ckpt-nob3 <ckpt2> --base-model <base> --b2r-holdout-jsonl <jsonl> --traces-dir outputs/traces
  python scripts/render_demo_videos.py render --traces-dir outputs/traces --out-dir outputs/demos --clean-video

  python scripts/render_long_realtime_demos.py capture --ckpt-5bucket <ckpt> --ckpt-nob3 <ckpt2> --base-model <base> --b2r-holdout-jsonl <jsonl> --traces-dir outputs/traces_rt --tag tier_a
  python scripts/render_long_realtime_demos.py render --traces-dir outputs/traces_rt --out-dir outputs/demos_rt --tag tier_a --clean-video
  ```
- **交互式遥测门户（`web/skydive-portal/`）**：基于 Cloudflare Worker + 单文件零 CDN 暗色 SPA，实时叠加脏块网格、视野聚光灯、鼠标靶心、Guard `[ack]` 与 KV 曲线，支持前后对比与量化基准展示。部署与配置详见 [`web/skydive-portal/README.md`](web/skydive-portal/README.md)。

---

## 测试与验证

项目内置 **5 个轻量级 CPU 单元测试文件（共 92 个测试用例）**，全部使用 Mock 编码器/语言模型与本地回环 HTTP 服务，**无需 GPU 或外部 API 密钥**：

```bash
# 运行全部 CPU 单元测试
pytest -q

# 按模块单独运行
pytest tests/test_perception_protocol.py   # 32 用例：词表、IR、Tick、M-RoPE、门控、守卫与压缩
pytest tests/test_datasets_cleaners.py     # 21 用例：去重、物理隔离、4 桶清洗与 Batch-0 混洗
pytest tests/test_sft_hooks.py             # 21 用例：离线缓存、16K 打包、4-Hook、32+32 重标与 CPU 训练闭环
pytest tests/test_farm_smoke.py            # 10 用例：Muze 客户端缓存/脱敏、6 App 零外网、116 模板与 Phase 1-3
pytest tests/test_batch0_eval.py           #  8 用例：S3 打断、0-CoT 校准、留出防火墙与主动时机评测
```

> **测试提示**：`test_batch0_eval.py` 中含 1 个 live Playwright 冒烟用例，未设置 `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH` 时会自动跳过；在非原集群目录运行 `test_sft_hooks.py` 时，若尚未将其中 YAML 配置路径改为相对仓库根路径，请注意 `test_yaml_configs_and_end_to_end_cpu_sft_loop` 的路径引用。

---

## 仓库规范与数据隔离

- **物理合规隔离（`clean/` vs `research_only/`）**：
  - `clean/`：Bucket 1（自建农场）、Bucket 3（AgentNet MIT）、Bucket 5（PixMo-Docs）。
  - `research_only/`：Bucket 2R（OneStreamer-1M）、Bucket 4（ShowUI-pi），仅限科研验证，严禁混入商业训练目录；代码通过 `assert_isolated_path` / `validate_manifest_isolation` 与 `allow_research_only` 强制执行。
- **Git 提交与安全红线**：
  - **严禁提交** `.env.local`、私钥/凭证（`*.key`、`*.pem`、`.dev.vars`）、`logs/`、SLURM 日志（`slurm-*.out`/`.err`）、SQLite 缓存（`*.sqlite*`、`*.db*`）以及大型权重/媒体/分片文件（`*.safetensors`、`*.pt`、`*.mp4`、`*.tar*`、`*.parquet`）。
  - `.gitignore` 已屏蔽上述路径，并通过 `!.env.example` 显式保留占位模板文件。
