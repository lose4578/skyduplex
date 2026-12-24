<div align="center">

# SkyDuplex

*An Open Skydive-Class Full-Duplex Visual Streaming & Real-Time Computer-Use Model for Qwen — Trained Native Capability, Not an Agent Harness*

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Backbone: Qwen3.5 / Qwen4](https://img.shields.io/badge/Backbone-Qwen3.5%20%2F%20Qwen4-5B5FC7?style=flat-square)
![Architecture: Full-Duplex Streaming](https://img.shields.io/badge/Architecture-Full--Duplex%20Streaming-0F766E?style=flat-square)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-SkyDuplex--Qwen3.5--4B-FFD21E?style=flat-square)](https://huggingface.co/Traly/SkyDuplex-Qwen3.5-4B)
[![GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-Q4__K__M%20%2F%20Q8__0-F97316?style=flat-square)](https://huggingface.co/Traly/SkyDuplex-Qwen3.5-4B-GGUF)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB?style=flat-square)](LICENSE)

**English** · [简体中文](README_zh.md)

[Model Weights](#model-weights) · [Demos](#demos) · [Capabilities](#capabilities) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Modules](#modules)

</div>

**SkyDuplex** is an open-source, **Open Skydive-class** (`open-skydive`) model and training engine that trains **true full-duplex visual streaming and real-time computer use directly into Qwen3.5 and Qwen4 weights**—**not** an agent harness, screenshot-polling loop, or external planner-orchestrator wrapper. Continuous visual perception, adaptive silence (`<|wait|>` / `<|sleep|>`), fast 0-CoT reflex vs. `<think>` deliberation, mid-thought visual interruption, and atomic `<|act|>` / `<|say|>` emission are all native capabilities of a single unmodified `lm_head`, with zero backbone surgery and zero vocabulary expansion.

---

## Model Weights

| Release | Format | Hugging Face | Best For |
| --- | --- | --- | --- |
| **SkyDuplex-Qwen3.5-4B** | Standalone BF16 Safetensors (LM + frozen ViT merged) | [`Traly/SkyDuplex-Qwen3.5-4B`](https://huggingface.co/Traly/SkyDuplex-Qwen3.5-4B) | Full native `1×4` sparse 3D M-RoPE streaming, `StatefulSessionRunner`, `skyduplex serve`, & SGLang |
| **SkyDuplex-Qwen3.5-4B-GGUF** | `Q4_K_M` / `Q8_0` + `mmproj-F16.gguf` + `Modelfile` | [`Traly/SkyDuplex-Qwen3.5-4B-GGUF`](https://huggingface.co/Traly/SkyDuplex-Qwen3.5-4B-GGUF) | Local Apple Silicon macOS control via `llama.cpp` (`llama-server` Metal) or Ollama |

> **Rolling `main` + immutable tags**: `main` on Hugging Face always tracks the latest verified checkpoint; every release is also pinned as a Git tag (e.g., `v0.1`) so you can pin `revision="v0.1"` for strict reproducibility.  
> **Strict native template**: `SkyDuplex-Qwen3.5-4B` strictly preserves stock Qwen3.5 `chat_template.jinja` (`enable_thinking` only; no non-native `reasoning_effort` headers). Full streaming full-duplex (`1×4` sparse 3D M-RoPE + Dual-Key Gate + `+16.7ms` Fresh-Frame Guard) runs via `StatefulSessionRunner` / `skyduplex serve`; standard GGUF / `llama.cpp` runs compatible single-turn / non-sparse streaming mode.

---

## Demos

### Multi-App Continuous Control (`Workspace` + `Commerce Docs`)

<a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_workspace_commerce_en">
  <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_workspace_commerce_en.gif" width="100%" alt="SkyDuplex Multi-App Continuous Control across Workspace and Commerce Docs" />
</a>

**[▶ Play Full 1.0× Real-Time 1080p Video in Browser](https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_workspace_commerce_en)** · *2.0× preview — click to play full 1.0× real-time 1080p video inline in browser.*

Continuous multi-goal execution across Workspace and Commerce Docs — reasons through and dismisses a sudden unseen compliance hold modal mid-session, recovers cleanly from a live `+72px` promo banner layout shift via Fresh-Frame Guard, and keeps context bounded with proactive KV compaction.

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>Zero-Shot Unseen App: Code Review IDE</strong><br /><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_code_review_en">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_code_review_en.gif" width="100%" alt="SkyDuplex Zero-Shot Unseen App: Code Review IDE" />
      </a><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_code_review_en"><strong>▶ Play Full 1.0× Real-Time 1080p Video in Browser</strong></a><br /><br />
      End-to-end PR review on a held-out desktop IDE driven by fast 0-CoT reflex actions, pre-dispatch Guard self-recovery, sparse vision gating, and proactive KV compaction. <em>(2.0× preview)</em>
    </td>
    <td width="50%" valign="top">
      <strong>Mid-<code>&lt;think&gt;</code> Interruption vs. Benign Distraction</strong><br /><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_s3_interrupt_en">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_s3_interrupt_en.gif" width="100%" alt="SkyDuplex Mid-Thought Interruption vs. Benign Distraction on File Manager" />
      </a><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_s3_interrupt_en"><strong>▶ Play Full 1.0× Real-Time 1080p Video in Browser</strong></a><br /><br />
      Live visual injection mid-<code>&lt;think&gt;</code> on an unseen File Manager — immediately pivots to dismiss dual unexpected blocking modals while cleanly ignoring benign corner sync notifications without false interruption. <em>(2.0× preview)</em>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Pre-Dispatch <code>+16.7 ms</code> Guard Under Dynamic Layout Shifts</strong><br /><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_guard_shift_en">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_guard_shift_en.gif" width="100%" alt="SkyDuplex Pre-Dispatch +16.7 ms Guard Under Dynamic Layout Shifts in CRM" />
      </a><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_guard_shift_en"><strong>▶ Play Full 1.0× Real-Time 1080p Video in Browser</strong></a><br /><br />
      Handles repeated live UI layout shifts (<code>+72px</code> / <code>+96px</code> / <code>+64px</code>) inside an enterprise CRM by rejecting stale targets before clicking and re-grounding automatically with sparse vision compression. <em>(2.0× preview)</em>
    </td>
    <td width="50%" valign="top">
      <strong>Long-Horizon Multi-Task Kanban &amp; Proactive KV Compaction</strong><br /><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_kanban_en">
        <img src="https://raw.githubusercontent.com/lose4578/skyduplex/assets/demos-v2/skyduplex_kanban_en.gif" width="100%" alt="SkyDuplex Long-Horizon Multi-Task Kanban and Proactive KV Compaction" />
      </a><br />
      <a href="https://lose4578.github.io/skyduplex/watch.html?v=skyduplex_kanban_en"><strong>▶ Play Full 1.0× Real-Time 1080p Video in Browser</strong></a><br /><br />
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

SkyDuplex keeps its core package **zero-PyTorch** so lightweight Mac clients, SGLang gateways, and GPU inference developers each install only what they need.

### 1. Local Python / CLI Inference (Developers & Weight Users)

```bash
git clone https://github.com/lose4578/skyduplex.git
cd skyduplex

# Pure-pip cross-platform inference (Linux / macOS / Windows, no Conda required).
# On CUDA GPUs, install PyTorch matching your CUDA driver first if needed.
pip install -e ".[inference]"

# Optional GPU speedup on CUDA nodes (auto-falls back to PyTorch SDPA + pure-PyTorch DeltaNet when absent):
#   TORCH_CUDA_ARCH_LIST="8.9" pip install -r requirements-kernels.txt --no-build-isolation
```

**5-line Python SDK** (works with Hugging Face repo IDs, ModelScope local dirs, or standalone checkpoints):

```python
from skydive import SkyDuplex

agent = SkyDuplex.from_pretrained("Traly/SkyDuplex-Qwen3.5-4B")

# 1) Single screenshot GUI action
step = agent.step_image("screenshot.png", goal="Click Approve on PR-201")
print(step.think, step.action_text, step.action)

# 2) Real-time stateful GUI session (1x4 sparse ViT, G3 gate, +16.7ms Guard, 16K compaction)
with agent.session(goal="Approve PR-201", mode="gui") as sess:
    turn = sess.step(frame_pil, timestamp_sec=0.0)
    if turn.action:
        guard = sess.verify_and_ack(turn.action, fresh_frame_pil, timestamp_sec=0.25)

# 3) Proactive video stream monitoring
for ev in agent.watch_video("clip.mp4", prompt="Alert when the kettle boils", fps=2.0):
    if ev.mode == "say":
        print(f"[{ev.timestamp_s:.1f}s] {ev.text}")
```

**Built-in `skyduplex` CLI & runnable [`examples/`](examples/):**

```bash
skyduplex image   --model Traly/SkyDuplex-Qwen3.5-4B --image screen.png --goal "Click Approve" --save-overlay out.png
skyduplex video   --model Traly/SkyDuplex-Qwen3.5-4B --video clip.mp4 --prompt "Alert when done" --fps 2.0
skyduplex bench   --model Traly/SkyDuplex-Qwen3.5-4B --ticks 200          # latency + compaction SLA + logit parity check
skyduplex sandbox --model Traly/SkyDuplex-Qwen3.5-4B --app code_review    # requires: pip install -e ".[sandbox]" && playwright install chromium
```

### 2. Unified macOS Desktop Client (Remote GPU WebSocket / SGLang or Local GGUF / Ollama)

The macOS client (`skydive.mac`) has **zero PyTorch dependencies** (~30 MB install) and supports macOS 14/15 Sequoia (`ScreenCaptureKit`), Retina logical-point `Quartz` `CGEvent` control (with native CJK Unicode input), and Skydive-style safety overrides (`--dry-run` default, `Esc+Esc` kill switch, physical mouse takeover).

```bash
# Install lightweight macOS client (no PyTorch, no Conda)
pip install -e ".[mac]"

# Check Screen Recording / Accessibility permissions & Retina displays
skyduplex mac --doctor
```

**Mode A — Remote GPU WebSocket Server + Mac Thin Client** *(full native `1×4` sparse M-RoPE or SGLang `MambaRadixCache`)*:

```bash
# On GPU server (full native StatefulSessionRunner):
pip install -e ".[inference,server]"
skyduplex serve --engine transformers --model Traly/SkyDuplex-Qwen3.5-4B --host 0.0.0.0 --port 8765

# Or on GPU server via SGLang (print recommended launch command, then run WS gateway):
skyduplex serve --print-sglang-cmd --model Traly/SkyDuplex-Qwen3.5-4B
skyduplex serve --engine sglang --sglang-url http://127.0.0.1:30000 --port 8765

# On macOS (dry-run by default; add --execute to dispatch real clicks/typing):
skyduplex mac --backend ws --ws-url ws://<gpu-host>:8765/ws --goal "Open Notes and summarize today's tasks"
```

**Mode B — Local Apple Silicon GGUF (`llama.cpp` Metal, recommended) or Ollama**:

```bash
brew install llama.cpp

# Option 1: One-command download + launch directly from Hugging Face via llama-server
llama-server -hf Traly/SkyDuplex-Qwen3.5-4B-GGUF:Q4_K_M --ctx-size 16384 -ngl -1 --flash-attn on --special --port 8080
skyduplex mac --backend gguf --llama-url http://127.0.0.1:8080 --goal "Open System Settings and check Displays"

# Option 2: Auto-manage local Metal llama-server with downloaded GGUF + mmproj files
skyduplex mac --backend gguf \
  --gguf ./SkyDuplex-Qwen3.5-4B-Q4_K_M.gguf \
  --mmproj ./mmproj-F16.gguf \
  --goal "Open System Settings and check Displays"

# Option 3: Connect to Ollama (`Modelfile` is included in Traly/SkyDuplex-Qwen3.5-4B-GGUF):
skyduplex mac --backend ollama --ollama-model skyduplex-qwen3.5-4b --goal "Open Calculator and compute 42 * 17"
```

**Resident console.** `skyduplex console` (= `skyduplex mac --console`) keeps a console running to type goals and live hints, pause or stop, and switch between Dry-run and Execute. The first run opens a settings window. Settings are saved to `~/.config/skyduplex/console.json`; command-line flags override them.

For a Spotlight launcher with its own settings, run `./scripts/mac/install-app.sh` from a checkout with a Mac-ready `.venv`. See the [Mac app setup guide (Chinese)](docs/mac-app.md) for SSH forwarding and optional WSS fallback.

- **Backend.** The default is the in-process llama.cpp backend (`--backend llamacpp --gguf … --mmproj …`), which feeds the model the same input format it was trained on. `llama-server` is only a compatibility mode, because its input differs from training.
- **Layout.** `--ui split` puts a full timeline window on a second display. `--ui overlay` is single-screen: actions are drawn on the page, with a floating input bar and status/toasts in the top right.
- **Language.** Set it with `--lang auto|zh|en`. The menu bar can also switch it live.
- **Menu-bar icon.** Always shown, with the console's state as its colour. Its menu has:
  - pause / stop,
  - clear & new task,
  - recent task replays,
  - copy the timeline as Markdown,
  - settings and language,
  - quit.

  `--dock-icon` adds a Dock icon, at the cost of no longer appearing over full-screen apps.
- **Input box.** Up and Down step through earlier messages. The ✎ button, or `/clear`, clears the timeline; with text in the box, the ✎ button also starts that text as a new task with a fresh model session.
- **Sensitive actions (Execute only).**
  - The default, `countdown`, shows a 3 s ring at the target before Enter, send or delete-like actions; Esc or a click cancels. This is a keyword heuristic.
  - `each` waits for Enter or **Allow** before every real action.
  - `off` disables it.
- **Global hotkeys.** ⌥Space focuses the input bar and ⌃⌥P pauses or resumes; both can be changed in settings. Esc Esc still stops the task.
- **Voice input.** Hold ⌃⌥Space, speak, and release: the transcript is sent like a typed message (or starts a task when none is running). The agent is held from the moment you press the key until the text is sent, recognition fails, or you press Esc — there is no fixed wait. Partial text shows live while you speak; on release the whole recording is recognized again by a more accurate model, and that text is sent. Both steps use Alibaba Cloud Model Studio (`qwen-audio-3.1-asr-flash` for the final text), with Gemini Live (`gemini-transcribe-live-1`) as the fallback; a failed service hands the whole recording to the fallback. Install `pip install -e ".[mac,voice]"` and set `DASHSCOPE_API_KEY` + `DASHSCOPE_WORKSPACE` (the `ws-…` id of a workspace key) and/or `GEMINI_API_KEY` in the environment; keys are never saved to the settings file. Add names and terms it gets wrong under **Hot words**. The hotkey, hold or press-twice mode, services and models are under **Shortcuts & Alerts › Voice input**. The microphone is picked automatically at each press: the system default input, or another connected microphone when the default one is silent. The first use asks for microphone access for the app that launched SkyDuplex.
- **Settings window.** It also shows the Screen Recording, Accessibility and Input Monitoring grants, which belong to the app that launched SkyDuplex, plus the model files.

### 3. Exporting Open-Source Weights (Standalone HF & GGUF)

Training checkpoints drop frozen `model.visual` to save VRAM. Before publishing to Hugging Face / ModelScope, merge the frozen ViT into standalone shards and run the built-in `--verify` gate (zero GPU required):

```bash
# 1) Standalone Hugging Face / ModelScope checkpoint (merges frozen ViT + fixes generation/tokenizer configs + writes skyduplex_config.json)
skyduplex export \
  --sft-checkpoint ./checkpoints/sft_v2/final \
  --base-model ./checkpoints/models/Qwen3.5-4B \
  --output-dir ./exports/SkyDuplex-Qwen3.5-4B

# 2) Optional: Export GGUF + mmproj-F16.gguf + Ollama Modelfile via llama.cpp (use --dry-run to preview commands)
skyduplex export-gguf \
  --hf-dir ./exports/SkyDuplex-Qwen3.5-4B \
  --output-dir ./exports/SkyDuplex-Qwen3.5-4B-GGUF \
  --quantize Q4_K_M
```

### 4. Full Training & Cluster Environment

```bash
# Optional Conda env (supplies ffmpeg, aria2, and 6 user-space GTK/Mesa/X11 libs for non-root headless Chromium)
mamba env create -f environment.yml   # or: conda env create -f environment.yml
conda activate skydive-sft
pip install -r requirements.txt
pip install -e ".[train,eval,dev]" --no-build-isolation --no-deps
playwright install chromium

cp .env.example .env.local && chmod 600 .env.local
pytest -q
```

**Compatibility notes:**
- **`transformers>=5.26.0,<5.27`** — Verified against `transformers 5.26.0`; `skydive.model_loader` automatically enforces `use_kernels=False` and `enable_cudnn_sdp(False)`.
- **Automatic kernel fallbacks** — [`requirements-kernels.txt`](requirements-kernels.txt) (`fla`, `causal-conv1d`) and `flash-attn` are strictly optional; when absent, inference and training automatically fall back to PyTorch `sdpa` and pure-PyTorch DeltaNet kernels.
- **Non-root headless Chromium** — Expose Conda user-space libs on headless Linux/Slurm nodes via `export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"`.

Configure cluster paths and jobs via [`.env.example`](.env.example), [`configs/paths.example.yaml`](configs/paths.example.yaml), and [`scripts/slurm_env.example.sh`](scripts/slurm_env.example.sh).

---

## Modules

| Module (`src/skydive/`) | Role |
| :--- | :--- |
| `protocol` | Zero-vocab-expansion 8-token binding, `reasoning_effort` (`off`/`low`/`high`/`xhigh`), coordinate-agnostic action IR, Mod-4 aligned ticks, and sparse `[4, B, L]` 3D M-RoPE (zero eager `torch` dependency). |
| `perception` | `128×32` aspect-preserving resize, frozen `[I_t, I_t]` static-pair ViT wrapper, and G3-calibrated `DualKeyBeliefGate` with cursor suppression, spinner throttling, and `1×4` quad packing. |
| `runner` | Stateful online runtime (`StatefulSessionRunner`), `+16.7 ms` `FreshFrameGuard` & `[ack]` ledger, dual-state silence controller, and training-aligned `16K` `SyncCompactor`. |
| `model_loader` / `session` / `cli` | Unified HF / ModelScope / local / LoRA / dropped-ViT loader, 5-line `SkyDuplex` & `StreamSession` SDK, and `skyduplex` CLI (`image`, `video`, `sandbox`, `bench`, `serve`, `mac`, `export`, `export-gguf`, `live`). |
| `server` | WebSocket streaming inference server (`skyduplex serve`) supporting both native `StatefulSessionRunner` (`--engine transformers`) and `SGLang` (`--engine sglang` + `MambaRadixCache`). |
| `mac` | Zero-PyTorch unified macOS desktop client (`ScreenCaptureKit`, Retina logical-point `Quartz` `CGEvent` + CJK input, `Esc+Esc` & physical mouse safety override, WS / `llama-server` GGUF / Ollama / MPS backends). |
| `export` / `export_gguf` | Zero-GPU streaming safetensors export + `--verify` gate for standalone HF/ModelScope releases, plus `llama.cpp` GGUF + `mmproj` + Ollama `Modelfile` export helper. |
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
