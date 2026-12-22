"""End-to-end regression suite for Mac C2 compaction, gate, runner, and aspect-ratio alignment.

Covers every single alignment invariant across all 5 inference paths (`llamacpp`, `local`,
`gguf`, `ollama`, `ws`/`sglang`):
1. Zero-torch import of canonical `CompactionConfig`, `SyncCompactor`, `ActionLedgerEntry`,
   `DualSilenceController`, `render_compaction_prefix_text`, and `smart_resize_128x32`.
2. Canonical C2 compaction (`c2_watermark_rich_dialogue`, 75% soft / 95% hard watermark,
   `max_note_tokens=150`, `completed_goals`, live-prompt survival on user input, and ZERO
   trailing newline after `</note>`) shared across `StatefulSessionRunner`, `LocalGGUFBackend`,
   and `SGLangSessionEngine`.
3. `DualKeyGateConfig.force_corner_anchors` + `detect_checkpoint_corner_anchors()` +
   `P1-5` low-FPS (`dt >= 0.5s`) direct lossy confirmation + export/loader metadata propagation.
4. `P2` incremental multi-byte UTF-8 CJK decode (zero `\\ufffd` corruption in `dialogue_history`),
   `vit.reset_pregate()` in `start_session()`, and `complete_goal()`/`clear_goals()`/`update_post_action_frame()`.
5. Native arbitrary aspect ratio (`target_size=None`, `grid_hw=None`, 16:10 Retina `2880x1800` -> `1280x800`)
   and `ctx_size` plumbing into `CompactionConfig.context_window`.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

from skydive.mac.backends import LocalGGUFBackend, LocalPyTorchBackend
from skydive.mac.capture import GridPixelGate, MacScreenCapturer, resize_to_grid
from skydive.mac.client import MacClientConfig
from skydive.model_loader import SKYDUPLEX_CONFIG_FILENAME, SkyDuplexMetadata, _build_runtime_metadata
from skydive.perception.gate import (
    DualKeyBeliefGate,
    DualKeyGateConfig,
    detect_checkpoint_corner_anchors,
)
from skydive.protocol.rendering import render_compaction_prefix_text
from skydive.protocol.ticks import AckStatus
from skydive.protocol.tokens import (
    DEFAULT_QWEN_VOCAB_SIZE,
    SAY_END,
    SAY_START,
    bind_protocol_tokens,
)
from skydive.runner.compaction import CompactionConfig, SyncCompactor
from skydive.runner.guard import ActionLedgerEntry
from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner
from skydive.server.sglang_engine import SGLangConfig, SGLangSessionEngine


def test_canonical_compaction_guard_resize_are_torch_free() -> None:
    """Core C2 compaction policy, ledger, silence controller, and 128x32 resize never import torch."""
    code = (
        "import sys\n"
        "from skydive.runner.compaction import CompactionConfig, CompactionMetrics, SyncCompactor\n"
        "from skydive.runner.guard import ActionLedgerEntry, DualSilenceController, BACKOFF_SCHEDULE_SEC\n"
        "from skydive.perception.resize import smart_resize_128x32, merged_grid_hw\n"
        "from skydive.protocol.rendering import render_compaction_prefix_text\n"
        "from skydive.mac.backends import LocalGGUFBackend, LocalPyTorchBackend\n"
        "from skydive.server.sglang_engine import SGLangSessionEngine\n"
        "assert 'torch' not in sys.modules, f'torch eagerly imported!'\n"
        "assert CompactionConfig().compaction_mode == 'c2_watermark_rich_dialogue'\n"
        "assert smart_resize_128x32(2880, 1800) == (1280, 800)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_render_compaction_prefix_text_exact_s4_format_no_trailing_newline() -> None:
    entry = ActionLedgerEntry(
        ack_id=1,
        timestamp_sec=1.5,
        action_text="click(500,500)",
        status=AckStatus.DISPATCHED,
    )
    assert entry.format_line() == "[ack #1: dispatched] t=1500ms click(500,500)"

    prefix = render_compaction_prefix_text(
        system_prompt="You are Skydive, a real-time full-duplex GUI agent.",
        goal_stack=["Open Settings"],
        ledger_lines=[entry.format_line()],
        note_text="",
        completed_goals=["Close Welcome Dialog"],
        dialogue_lines=["<0.0 seconds> User: Open Settings"],
        max_note_tokens=150,
    )
    assert "[GOAL_STACK]\n- Open Settings\n[/GOAL_STACK]\n" in prefix
    assert "[DIALOGUE_HISTORY]\n<0.0 seconds> User: Open Settings\n[/DIALOGUE_HISTORY]\n" in prefix
    assert "[ACTION_LEDGER]\n[ack #1: dispatched] t=1500ms click(500,500)\n[/ACTION_LEDGER]\n" in prefix
    assert "Completed goals: Close Welcome Dialog." in prefix
    assert prefix.endswith("</note>")
    assert not prefix.endswith("</note>\n")


def test_sglang_and_gguf_share_canonical_c2_live_prompt_and_no_extra_newline() -> None:
    # 1. SGLangSessionEngine: hard watermark + live-prompt survival on push_user_input + no \n after </note>
    eng = SGLangSessionEngine(SGLangConfig(context_window=1000, soft_watermark_ratio=0.75, hard_watermark_ratio=0.95))
    assert eng.compactor.config.compaction_mode == "c2_watermark_rich_dialogue"
    eng.start_session(goal="Initial goal", timestamp_s=0.0)
    eng._latest_frame_b64 = "ZmFrZQ=="
    eng.has_active_keyframe = True
    eng.completed_goals.append("Finished step 0")
    eng.action_ledger.append(
        ActionLedgerEntry(ack_id=1, timestamp_sec=1.0, action_text="click(100,200)", status=AckStatus.DISPATCHED)
    )
    eng.kv_len = 800  # above 75% soft watermark
    eng.push_user_input("Switch to Billing", timestamp_s=2.0)
    assert eng.compaction_count == 1
    assert "</note><2.0 seconds>" in eng._prompt_text
    assert "</note>\n" not in eng._prompt_text
    # New live prompt MUST survive AFTER Section 5 anchor, NOT before it!
    sec5_idx = eng._prompt_text.find("<|vision_end|>")
    assert sec5_idx > 0
    assert "<2.0 seconds>Switch to Billing\n" in eng._prompt_text[sec5_idx:]
    assert "Completed goals: Finished step 0." in eng._prompt_text

    # 2. LocalGGUFBackend: live-prompt survival on send_user_input + no \n after </note>
    gguf = LocalGGUFBackend(llama_url="http://127.0.0.1:18080", ctx_size=1000)
    assert gguf.compactor.config.compaction_mode == "c2_watermark_rich_dialogue"
    gguf.goal_stack = ["Initial goal"]
    gguf.dialogue_history = ["<0.0 seconds> User: Initial goal"]
    gguf.completed_goals.append("Bootstrapped app")
    gguf._last_image = Image.new("RGB", (1280, 800), (40, 40, 40))
    gguf._estimated_tokens = 800
    gguf.send_user_input("Now click Save", timestamp_s=3.5)
    assert gguf.compaction_count == 1
    assert "</note><3.5 seconds>" in gguf._prompt_history
    assert "</note>\n" not in gguf._prompt_history
    assert gguf._prompt_history.endswith("<3.5 seconds>Now click Save\n")
    assert "Completed goals: Bootstrapped app." in gguf._prompt_history


def test_gate_force_corner_anchors_p1_5_low_fps_and_detector(tmp_path: Path) -> None:
    # 1. force_corner_anchors unions (0, 0) and (H-1, W-4) on non-empty sparse ticks
    cfg = DualKeyGateConfig(tau_sem_floor=0.04, force_corner_anchors=True)
    gate = DualKeyBeliefGate(cfg)
    base = torch.ones((6, 12, 8), dtype=torch.float32)
    d0 = gate.step(base, timestamp_sec=0.0)
    assert d0.is_keyframe is True

    changed = base.clone()
    changed[2, 5] = -1.0  # middle quad (2, 4)
    d1 = gate.step(changed, timestamp_sec=0.5)
    assert d1.is_keyframe is False
    assert (0, 0) in d1.quad_coords
    assert (2, 4) in d1.quad_coords
    assert (5, 8) in d1.quad_coords  # bottom-right (H-1, W-4)

    # 2. P1-5 low-FPS (dt >= 0.5s) confirms lossy cells immediately without 2-frame lag
    gate_low = DualKeyBeliefGate(DualKeyGateConfig(tau_sem_floor=0.04, fps=2.0, min_noise_samples=3))
    f0 = torch.ones((4, 8, 8), dtype=torch.float32)
    gate_low.step(f0, timestamp_sec=0.0)
    # Inject slight noise across 4 ticks so sigma > lossy_sigma_threshold
    for i in range(1, 5):
        noisy = f0.clone()
        noisy[:, :, 0] += 0.05 * ((-1) ** i)
        gate_low.step(noisy, timestamp_sec=0.5 * i)
    big = f0.clone()
    big[1, 2] = -1.0
    d_low = gate_low.step(big, timestamp_sec=3.0)  # dt = 1.0s >= 0.5s -> direct confirm!
    assert d_low.needs_confirm_frame is False
    assert (1, 0) in d_low.quad_coords

    # 3. detect_checkpoint_corner_anchors checks skyduplex_config.json, sft_config.json, and parent dir
    ckpt = tmp_path / "run_v2" / "final"
    ckpt.mkdir(parents=True)
    assert detect_checkpoint_corner_anchors(ckpt) is False
    (ckpt.parent / "sft_config.json").write_text(json.dumps({"force_corner_anchors": True}), encoding="utf-8")
    assert detect_checkpoint_corner_anchors(ckpt) is True

    ckpt_sd = tmp_path / "exported_hf"
    ckpt_sd.mkdir()
    (ckpt_sd / SKYDUPLEX_CONFIG_FILENAME).write_text(
        json.dumps(SkyDuplexMetadata(gate_config={"force_corner_anchors": True}).to_dict()),
        encoding="utf-8",
    )
    assert detect_checkpoint_corner_anchors(ckpt_sd) is True


def test_runner_utf8_cjk_incremental_decode_reset_pregate_and_goal_lifecycle() -> None:
    """Verify P2 multi-byte CJK decode, vit.reset_pregate(), and complete_goal/clear_goals."""
    # Fake byte-level tokenizer splitting '好' (0xE5 0xA5 0xBD) across 3 tokens!
    cjk_bytes = "好的".encode("utf-8")

    class _ByteSplitTokenizer:
        eos_token_id = 999
        additional_special_tokens: List[str] = []

        def __init__(self) -> None:
            self._vocab: dict[str, int] = {
                "<|say|>": 248077,
                "<|/say|>": 248078,
                "<|act|>": 248079,
                "<|/act|>": 248080,
                "<note>": 248081,
                "</note>": 248082,
                "<|wait|>": 248083,
                "<|sleep|>": 248084,
                "<|im_end|>": 999,
            }
            self._id_to_bytes: dict[int, bytes] = {v: k.encode("utf-8") for k, v in self._vocab.items()}
            for idx, b in enumerate(cjk_bytes):
                tid = 500 + idx
                self._id_to_bytes[tid] = bytes([b])

        def get_vocab(self) -> dict[str, int]:
            return dict(self._vocab)

        def __len__(self) -> int:
            return DEFAULT_QWEN_VOCAB_SIZE

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            return [10 + (ord(ch) % 200) for ch in text]

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
            raw = b"".join(self._id_to_bytes.get(int(i), b"") for i in ids)
            return raw.decode("utf-8", errors="replace")

        def convert_ids_to_tokens(self, tid: int) -> str:
            return self.decode([tid])

    seq = [248077] + [500 + i for i in range(len(cjk_bytes))] + [248078]

    class _ScriptedLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(DEFAULT_QWEN_VOCAB_SIZE, 8)
            self.step = 0

        def get_input_embeddings(self) -> nn.Module:
            return self.emb

        def forward(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.Tensor] = None,
            past_key_values: Any = None,
            use_cache: bool = True,
        ) -> Any:
            bsz, seq_len, _ = inputs_embeds.shape
            logits = torch.full((bsz, seq_len, DEFAULT_QWEN_VOCAB_SIZE), -10.0)
            nxt = seq[min(self.step, len(seq) - 1)]
            logits[:, -1, nxt] = 10.0
            if past_key_values is not None:
                self.step += 1
            return type("Out", (), {"logits": logits, "past_key_values": (past_key_values or 0) + 1})()

    class _CountingViT:
        def __init__(self) -> None:
            self.reset_calls = 0
            self.seen_pregate: List[Optional[int]] = []

        def reset_pregate(self) -> None:
            self.reset_calls += 1

        def encode_frame(
            self,
            frame: Any,
            preset: str = "default",
            target_size: Optional[Tuple[int, int]] = None,
            pixel_pregate_max_diff: Optional[int] = None,
        ) -> torch.Tensor:
            self.seen_pregate.append(pixel_pregate_max_diff)
            return torch.zeros((4, 8, 8), dtype=torch.float32)

    tok = _ByteSplitTokenizer()
    pt = bind_protocol_tokens(tok)
    vit = _CountingViT()
    runner = StatefulSessionRunner(
        _ScriptedLM(),
        tok,
        pt,
        vit=vit,  # type: ignore[arg-type]
        config=RunnerConfig(pixel_pregate_max_diff=2),
    )
    img = Image.new("RGB", (256, 128), (10, 20, 30))
    runner.start_session(initial_frame=img, timestamp_sec=0.0, user_goal="打开设置")
    assert vit.reset_calls == 1
    assert vit.seen_pregate == [2]

    out = runner.decode_micro_turn()
    assert out.stop_reason == "closed_block"
    assert out.generated_text == f"{SAY_START}好的{SAY_END}"
    assert "\ufffd" not in out.generated_text
    assert any("好的" in line and "\ufffd" not in line for line in runner.dialogue_history)

    # Goal lifecycle & post-action frame update
    assert runner.complete_goal() == "打开设置"
    assert runner.completed_goals == ["打开设置"]
    new_emb = torch.ones((4, 8, 8), dtype=torch.float32)
    runner.update_post_action_frame(new_emb, timestamp_sec=2.5)
    assert runner.last_timestamp_sec == pytest.approx(2.5)
    assert runner.last_seen_frame_embeds is not None and torch.allclose(runner.last_seen_frame_embeds, new_emb)


def test_mac_native_retina_aspect_ratio_and_ctx_size_plumbing() -> None:
    """MacBook 16:10 Retina (2880x1800) preserves 16:10 -> 1280x800 (25x40) instead of squishing to 1280x704."""
    cfg = MacClientConfig(backend="local", ctx_size=24576)
    assert cfg.target_size is None

    retina_16_10 = Image.new("RGB", (2880, 1800), (80, 90, 100))
    resized = resize_to_grid(retina_16_10, target_size=cfg.target_size)
    assert resized.size == (1280, 800)  # 25x40 native 16:10!

    gate = GridPixelGate(grid_hw=(22, 40))
    res = gate.update(resized)
    assert res.is_keyframe is True
    assert gate.grid_hw == (25, 40)

    capturer = MacScreenCapturer(backend="auto", target_size=cfg.target_size)
    capturer.capture_raw = lambda: retina_16_10  # type: ignore[method-assign]
    captured = capturer.capture_frame()
    assert captured.size == (1280, 800)

    # LocalPyTorchBackend passes grid_hw=None and plumbs ctx_size into session()
    captured_kwargs: dict[str, Any] = {}

    class _SpySession:
        def __enter__(self) -> "_SpySession":
            return self

        def __exit__(self, *a: Any) -> bool:
            return False

    class _SpyAgent:
        def session(self, **kw: Any) -> _SpySession:
            captured_kwargs.update(kw)
            return _SpySession()

    backend = LocalPyTorchBackend(agent=_SpyAgent(), target_size=cfg.target_size, ctx_size=cfg.ctx_size)
    backend.connect(goal="Test Retina", mode="gui")
    assert captured_kwargs["grid_hw"] is None
    assert captured_kwargs["context_window"] == 24576
    assert captured_kwargs["pixel_pregate_max_diff"] == 2
