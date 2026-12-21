<div align="center">

# SkyDuplex

*An Open Skydive-Class Full-Duplex Visual Streaming & Real-Time Computer-Use Model for Qwen — Trained Native Capability, Not an Agent Harness*

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Backbone: Qwen3.5 / Qwen4](https://img.shields.io/badge/Backbone-Qwen3.5%20%2F%20Qwen4-5B5FC7?style=flat-square)
![Architecture: Full-Duplex Streaming](https://img.shields.io/badge/Architecture-Full--Duplex%20Streaming-0F766E?style=flat-square)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB?style=flat-square)](LICENSE)

**English** · [简体中文](README_zh.md)

[Demos](#demos) · [Capabilities](#capabilities) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Modules](#modules)

</div>

**SkyDuplex** is an open-source, **Open Skydive-class** (`open-skydive`) model and training engine that trains **true full-duplex visual streaming and real-time computer use directly into Qwen3.5 and Qwen4 weights**—**not** an agent harness, screenshot-polling loop, or external planner-orchestrator wrapper. Continuous visual perception, adaptive silence (`<|wait|>` / `<|sleep|>`), fast 0-CoT reflex vs. `<think>` deliberation, mid-thought visual interruption, and atomic `<|act|>` / `<|say|>` emission are all native capabilities of a single unmodified `lm_head`, with zero backbone surgery and zero vocabulary expansion.

---

## Demos

### Multi-App Continuous Control (`Workspace` + `Commerce Docs`)

<a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_workspace_commerce_en.mp4">
  <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_workspace_commerce_en.gif" width="100%" alt="SkyDuplex Multi-App Continuous Control across Workspace and Commerce Docs" />
</a>

**[▶ Watch Original 1.0× Real-Time 1080p Video (MP4)](https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_workspace_commerce_en.mp4)** · *1.75× auto-playing preview — open the MP4 for full 1.0× real-time pacing.*

Continuous multi-goal execution across Workspace and Commerce Docs — reasons through and dismisses a sudden unseen compliance hold modal mid-session, recovers cleanly from a live `+72px` promo banner layout shift via Fresh-Frame Guard, and keeps context bounded with proactive KV compaction.

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>Zero-Shot Unseen App: Code Review IDE</strong><br /><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_code_review_en.mp4">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_code_review_en.gif" width="100%" alt="SkyDuplex Zero-Shot Unseen App: Code Review IDE" />
      </a><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_code_review_en.mp4"><strong>▶ Watch Original 1.0× Real-Time 1080p Video (MP4)</strong></a><br /><br />
      End-to-end PR review on a held-out desktop IDE driven by fast 0-CoT reflex actions, pre-dispatch Guard self-recovery, sparse vision gating, and proactive KV compaction. <em>(1.25× preview)</em>
    </td>
    <td width="50%" valign="top">
      <strong>Mid-<code>&lt;think&gt;</code> Interruption vs. Benign Distraction</strong><br /><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_s3_interrupt_en.mp4">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_s3_interrupt_en.gif" width="100%" alt="SkyDuplex Mid-Thought Interruption vs. Benign Distraction on File Manager" />
      </a><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_s3_interrupt_en.mp4"><strong>▶ Watch Original 1.0× Real-Time 1080p Video (MP4)</strong></a><br /><br />
      Live visual injection mid-<code>&lt;think&gt;</code> on an unseen File Manager — immediately pivots to dismiss dual unexpected blocking modals while cleanly ignoring benign corner sync notifications without false interruption. <em>(1.75× preview)</em>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Pre-Dispatch <code>+16.7 ms</code> Guard Under Dynamic Layout Shifts</strong><br /><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_guard_shift_en.mp4">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_guard_shift_en.gif" width="100%" alt="SkyDuplex Pre-Dispatch +16.7 ms Guard Under Dynamic Layout Shifts in CRM" />
      </a><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_guard_shift_en.mp4"><strong>▶ Watch Original 1.0× Real-Time 1080p Video (MP4)</strong></a><br /><br />
      Handles repeated live UI layout shifts (<code>+72px</code> / <code>+96px</code> / <code>+64px</code>) inside an enterprise CRM by rejecting stale targets before clicking and re-grounding automatically with sparse vision compression. <em>(1.75× preview)</em>
    </td>
    <td width="50%" valign="top">
      <strong>Long-Horizon Multi-Task Kanban &amp; Proactive KV Compaction</strong><br /><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_kanban_en.mp4">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_kanban_en.gif" width="100%" alt="SkyDuplex Long-Horizon Multi-Task Kanban and Proactive KV Compaction" />
      </a><br />
      <a href="https://github.com/lose4578/skyduplex/releases/download/demos-v2/skyduplex_kanban_en.mp4"><strong>▶ Watch Original 1.0× Real-Time 1080p Video (MP4)</strong></a><br /><br />
      Continuous multi-task issue board workflows with mid-session timeout modal dismissal and repeated single-step lossless KV compaction keeping context bounded across long streaming horizons. <em>(2.0× preview)</em>
    </td>
  </tr>
</table>

---

## Capabilities

### Trained Native Model vs. Agent Harness

SkyDuplex does not simulate real-time interactivity with prompt loops or multi-agent wrappers—full-duplex behavior is trained end-to-end into the model's own weights.

| Dimension | Typical Open-Skydive Harness / Wrapper | SkyDuplex (Trained Native Weights) |
| :--- | :--- | :--- |
| **Capability Source** | Stateless screenshot-polling loops, frozen prompt hacks, and external planner + driver glue. | End-to-end trained into Qwen3.5 / Qwen4 weights via 30-FPS deterministic replay, offline `1×4` ViT cache, `32+32` CoT/0-CoT calibration, and `S1–S5` interruption slices. |
| **Visual Concurrency** | Turn-based API calls that pause visual perception while thinking or executing actions. | Native single-`lm_head` concurrency streaming live visual deltas, `<think>`, `<|say|>`, and `<|act|>` over sparse 3D M-RoPE without ever blocking vision. |
| **Silence & Interruption** | External timers, heuristic retries, and no mid-thought visual pivot or distraction filtering. | Model weights natively choose `<|wait|>` / `<|sleep|>`, fast 0-CoT reflex vs. `<think>`, and instant mid-`<think>` pivots while ignoring benign corner notifications. |
| **Runtime Layer Role** | Carries all control flow, state-machine recovery, and orchestration logic outside the model. | Lightweight protocol transport only: Dual-Key `1×4` gating, `+16.7 ms` Fresh-Frame Guard `[ack]` receipts, and lossless `16K` KV compaction serve the model directly. |

### Core Capabilities

- **True Full-Duplex Concurrency** — Streams continuous visual perception alongside `<think>`, `<|say|>`, and atomic `<|act|>` emission on a single unmodified `lm_head`, interleaving fresh frames at soft clause boundaries without blocking vision.
- **Zero-Vocabulary-Expansion Wire Protocol** — Binds 8 protocol control tokens (`<|say|>`, `<|/say|>`, `<|act|>`, `<|/act|>`, `<note>`, `</note>`, `<|wait|>`, `<|sleep|>`) into unused tail slots of the existing embedding table, paired with Mod-4 aligned, full-canvas sparse 3D M-RoPE (`[4, B, L]`).
- **Dual-Key Sparse `1×4` Visual Belief Gating** — Feeds aspect-preserving `128×32` full-frame static pairs `[I_t, I_t]` through the frozen pretrained ViT, emitting only semantically novel horizontal `1×4` visual quads against a persistent belief map with 3-flip cursor suppression and spinner throttling.
- **Native Mid-Thought Interruption & Distraction Filtering** — Appends urgent visual deltas into the live KV stream *mid-`<think>`*; trained `S1–S5` weights immediately pivot on sudden unseen blocking modals while calmly ignoring benign corner notifications.
- **`+16.7 ms` Fresh-Frame Guard** — Re-checks the freshest frame immediately before dispatching each GUI action to catch layout shifts or user interventions, rejecting stale targets and returning structured `[ack]` receipts for instant self-correction.
- **Single-Step Lossless `16K` KV Compaction** — Appends strictly tail-only tokens during steady-state sessions and performs synchronous single-step compaction at watermark thresholds—preserving the verbatim user goal stack, action receipt ledger, past-tense summary, and a fresh full-frame anchor.

---

## Architecture

SkyDuplex pairs a lightweight full-duplex streaming runtime with an end-to-end offline-ViT two-stage training pipeline (`SFT-v1` online think-drop → VM-free `32+32` symmetric CoT/0-CoT relabeling → clean-base `SFT-v2`).

```mermaid
flowchart LR
  subgraph RT["Online Full-Duplex Runtime"]
    direction LR
    V["30 FPS RGB Stream"]
    P["Frozen ViT + Dual-Key 1x4 Gate"]
    M["Mod-4 Ticks + Sparse 3D M-RoPE"]
    LM["Trained Qwen Backbone (Single lm_head)"]
    G["+16.7 ms Guard & 16K Compaction"]
    V --> P --> M --> LM --> G
    G -.->|"Ack & Next Frame"| P
  end

  subgraph TR["End-to-End Native Model Training"]
    direction LR
    D["30-FPS Replay Farm & Datasets"]
    C["Offline 1x4 ViT Cache"]
    S1["SFT-v1 (4-Hook Think-Drop)"]
    R["VM-Free 32+32 Relabel"]
    S2["SFT-v2 & Closed-Loop Eval"]
    D --> C --> S1 --> R --> S2
  end
```

For full protocol invariants, M-RoPE geometry, and systems design rationale, see [`docs/skydive_full_duplex_conceptual_blueprint.md`](docs/skydive_full_duplex_conceptual_blueprint.md).

---

## Quickstart

### 1. Environment Installation

```bash
git clone https://github.com/lose4578/skyduplex.git
cd skyduplex

# 1) Create Conda/Mamba base env (Python 3.12, ffmpeg, aria2, headless Chromium libs)
mamba env create -f environment.yml   # or: conda env create -f environment.yml
conda activate skydive-sft

# 2) Install core ML / VLM / training dependencies (match PyTorch wheel to your CUDA version)
pip install -r requirements.txt

# 3) Optional (GPU nodes): install linear-attention & fused CUDA kernels
export TORCH_CUDA_ARCH_LIST="8.9"     # adjust to your GPU compute capability
pip install -r requirements-kernels.txt --no-build-isolation

# 4) Editable package install & Playwright Chromium binary
pip install -e . --no-build-isolation --no-deps
playwright install chromium
```

**Compatibility notes:**
- **`transformers>=5.26.0,<5.27`** — Model loaders are validated against `transformers 5.26.0` (`use_kernels=False`); stay within this minor range (see [`requirements.txt`](requirements.txt)).
- **Automatic `flash-attn` → `sdpa` fallback** — [`requirements-kernels.txt`](requirements-kernels.txt) and `flash-attn` are optional; when absent, feature extraction, SFT training, and relabeling automatically fall back to PyTorch native `sdpa`.
- **Non-root headless Chromium** — [`environment.yml`](environment.yml) bundles the 6 user-space GTK/Mesa/X11 shared libraries required by Playwright Chromium on headless Linux/Slurm nodes. Expose them at runtime with `export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"`.

### 2. Local Configuration & Verification

```bash
cp .env.example .env.local
chmod 600 .env.local
# Edit .env.local to set storage roots (SKY_OSS_CKPT, SKY_OSS_DATA), HF_TOKEN, and optional teacher API keys.
# Run the full CPU unit test suite (no GPU or API keys required)
pytest -q
```

Configure paths and cluster jobs via [`.env.example`](.env.example), [`configs/paths.example.yaml`](configs/paths.example.yaml), and [`scripts/slurm_env.example.sh`](scripts/slurm_env.example.sh).

---

## Modules

| Module (`src/skydive/`) | Role |
| :--- | :--- |
| `protocol` | Zero-vocab-expansion 8-token binding, coordinate-agnostic action IR, Mod-4 aligned tick builders, and sparse `[4, B, L]` 3D M-RoPE (zero `torch` import dependency). |
| `perception` | `128×32` aspect-preserving resize, frozen `[I_t, I_t]` static-pair ViT wrapper, and `DualKeyBeliefGate` with cursor suppression, spinner throttling, and `1×4` quad packing. |
| `runner` | Stateful online runtime (`StatefulSessionRunner`), `+16.7 ms` `FreshFrameGuard` & `[ack]` ledger, dual-state silence controller, and `16K` `SyncCompactor`. |
| `teacher` | OpenAI-compatible sync/async teacher client with multi-key AIMD scheduling, SHA-256 SQLite WAL caching, secret redaction, and token/cost accounting. |
| `farm` | Offline deterministic web-app replay farm (4 training apps + 2 held-out eval apps, 3-gate anti-cheat validator) and 3-phase script → 30 FPS render → pixel-only CoT pipeline. |
| `datasets` | Evaluation-leakage deduplication, physical `clean/` vs `research_only/` isolation guards, dataset cleaners (`agentnet`, `replay_vqa`, `onestreamer`, `showui_pi`), and mixture builders. |
| `cache` | Sharded offline `1×4` sparse ViT `safetensors` extractor, `16K` `cu_seqlens` sequence packer, online think-drop transform, and mixed-batch sampler. |
| `train` | 4-hook SFT integration (`swift_hooks.py`), offline collator, VM-free `32+32` symmetric relabeler, DDP/ms-swift runner, and portable YAML configs. |
| `eval` | Preflight architectural validation gates (`G1`–`G5`) and closed-loop Playwright evaluation harness for held-out apps, mid-thought interruption, and proactive timing. |

### Core Workflows

Portable training configs live in `src/skydive/train/configs/` ([`smoke_showui.yaml`](src/skydive/train/configs/smoke_showui.yaml), [`sft_v1_4b.yaml`](src/skydive/train/configs/sft_v1_4b.yaml), [`sft_v2_4b.yaml`](src/skydive/train/configs/sft_v2_4b.yaml)). On Slurm clusters, source a customized copy of [`scripts/slurm_env.example.sh`](scripts/slurm_env.example.sh) before launching jobs.

```bash
# 1) Extract offline 1x4 sparse ViT feature shards (clean/ and research_only/ remain physically isolated)
python -m skydive.cache.extractor \
  --mode farm_bucket1 \
  --model-path ./checkpoints/models/Qwen3.5-4B \
  --jsonl-path ./data/clean/bucket1_farm/episodes.jsonl \
  --cache-root ./data/vit_cache \
  --vit-batch-size 32

# 2) Stage 1 SFT with online think-drop (use smoke_showui.yaml for a quick sanity check)
torchrun --nproc_per_node=8 -m skydive.train.sft_runner \
  --config src/skydive/train/configs/sft_v1_4b.yaml \
  --override model_path=./checkpoints/models/Qwen3.5-4B \
  --override output_dir=./checkpoints/sft_v1

# 3) VM-free 32+32 symmetric CoT / 0-CoT relabeling, then Stage 2 SFT on a clean base
python -m skydive.train.relabel_32x32 \
  --model-path ./checkpoints/sft_v1/final \
  --cache-dirs ./data/vit_cache/clean/bucket1_farm/<cache_hash> \
  --output-dir ./data/relabel_v2 \
  --n-empty 32 --n-cot 32 --dedup-script-step --skip-oversample

torchrun --nproc_per_node=8 -m skydive.train.sft_runner \
  --config src/skydive/train/configs/sft_v2_4b.yaml \
  --override model_path=./checkpoints/models/Qwen3.5-4B \
  --override output_dir=./checkpoints/sft_v2

# 4) Preflight architectural gates (G1-G5) & closed-loop desktop evaluation
python -m skydive.eval.gates.run_all_gates \
  --qwen35-4b ./checkpoints/models/Qwen3.5-4B \
  --output-dir outputs/preflight_gates

python -m skydive.eval.batch0_eval \
  --checkpoint ./checkpoints/sft_v2/final \
  --base-model ./checkpoints/models/Qwen3.5-4B \
  --output-dir outputs/eval_closed_loop
```

---

## License

SkyDuplex is released under the [MIT License](LICENSE).
