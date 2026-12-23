"""Unit tests for #251 / #253 / #255:
- Autonomous `<|sleep|>` -> `completed_goals` move + `terminate()`/`refuse()` goal clearing
- 0-FPS / 0-LLM-call hibernation in Mac Client & Console + clean Task-2 wake without stale `[GOAL_STACK]`
- Zero-delay `<|/say|>` continuation (`just_said`) in `StreamSession`, `LocalGGUFBackend`, `SGLangSessionEngine`
- `ws_server.py` 0-decode sleep guard + wake on `user_input`
- `gui_sleep_weight_scale: 4.0` + `think_drop_buckets` isolation + canonical `[<think>, 271, </think>]` + fast weight stats
- Fast `<2s` `SIGTERM` exit handler in `sft_runner.py`
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

from skydive.cache.packing import PackedCacheDataset, THINK_END_ID, THINK_START_ID, ThinkDropTransform
from skydive.cache.schema import (
    CacheKeySpec,
    CacheSampleMeta,
    CacheShardReader,
    CacheShardWriter,
    CachedSample,
    ThinkSpan,
    VIDEO_TOKEN_ID,
    resolve_bucket_cache_dir,
)
from skydive.mac.backends import BackendGuardResult, BackendTurn, LocalGGUFBackend, MacAgentBackend
from skydive.mac.client import MacClientConfig, MacDesktopAgent, TickTelemetry
from skydive.mac.console import ConsoleCore
from skydive.mac.console_overlay import orb_state
from skydive.mac.console_ui import status_model
from skydive.mac.permissions import DisplayInfo, PermissionStatus
from skydive.protocol.tokens import (
    ACT_END,
    ACT_START,
    SAY_END,
    SAY_START,
    SLEEP_TOKEN,
    VISION_END_ID,
    VISION_START_ID,
    WAIT_TOKEN,
    bind_protocol_tokens,
)
from skydive.runner.guard import DualSilenceController
from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner
from skydive.server.protocol import FrameMessage, SessionStartMessage, UserInputMessage, decode_message, encode_message
from skydive.server.sglang_engine import SGLangConfig, SGLangSessionEngine
from skydive.server.ws_server import ServerConfig, SkyDuplexWSServer
from skydive.session import StreamSession
from skydive.train.sft_runner import SFTConfig, build_sft_dataset_and_dataloader


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _ToyTokenizer:
    eos_token_id = 151645

    def __init__(self) -> None:
        self._tok2id: dict[str, int] = {
            "<|im_start|>": 151644,
            "<|im_end|>": 151645,
            "<|vision_start|>": VISION_START_ID,
            "<|vision_end|>": VISION_END_ID,
            "<|video_pad|>": VIDEO_TOKEN_ID,
            "<|image_pad|>": 248056,
            "<think>": THINK_START_ID,
            "</think>": THINK_END_ID,
            "<|say|>": 248077,
            "<|/say|>": 248078,
            "<|act|>": 248079,
            "<|/act|>": 248080,
            "<note>": 248081,
            "</note>": 248082,
            "<|wait|>": 248083,
            "<|sleep|>": 248084,
            "\n": 198,
            "\n\n": 271,
        }
        self._id2tok: dict[int, str] = {v: k for k, v in self._tok2id.items()}
        self._next = 3000

    def __len__(self) -> int:
        return 248320

    def get_vocab(self) -> dict[str, int]:
        return dict(self._tok2id)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, -1)

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self._id2tok.get(int(tid), f"t{tid}")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        out: list[int] = []
        i = 0
        specials = sorted(self._tok2id.keys(), key=len, reverse=True)
        while i < len(text):
            matched = False
            for sp in specials:
                if text.startswith(sp, i):
                    out.append(self._tok2id[sp])
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                ch = text[i]
                if ch not in self._tok2id:
                    self._tok2id[ch] = self._next
                    self._id2tok[self._next] = ch
                    self._next += 1
                out.append(self._tok2id[ch])
                i += 1
        return out

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(self._id2tok.get(int(t), "") for t in ids)


class _ScriptedLM(nn.Module):
    """Deterministic toy causal LM emitting scripted token IDs across turns.

    Each script entry may be either an ``int`` (single top logit ``+10.0``) or a
    ``(primary_id, secondary_id)`` tuple (``+10.0`` on ``primary_id``, ``+5.0`` on
    ``secondary_id``) to test pre-sampling logit masking deterministically.
    """

    def __init__(
        self,
        script: Sequence[int | Tuple[int, int]],
        vocab_size: int = 248320,
        dim: int = 16,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self._script: list[int | Tuple[int, int]] = list(script)
        self._idx = 0
        self.vocab_size = vocab_size
        self.prefill_chunks: list[int] = []

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> Any:
        del attention_mask, position_ids, kwargs
        seq = int(inputs_embeds.shape[1])
        if seq > 1:
            self.prefill_chunks.append(seq)
        else:
            # A 1-token forward consumes the token just sampled from previous last_logits.
            self._idx += 1
        logits = torch.full((1, seq, self.vocab_size), -10.0, dtype=torch.float32)
        entry = self._script[min(self._idx, len(self._script) - 1)]
        if isinstance(entry, tuple):
            primary, secondary = entry
            logits[0, -1, int(primary)] = 10.0
            logits[0, -1, int(secondary)] = 5.0
        else:
            logits[0, -1, int(entry)] = 10.0
        cache = (past_key_values or 0) + seq if use_cache else None
        return SimpleNamespace(logits=logits, past_key_values=cache)


class _StubViT:
    def __init__(self, grid_hw: Tuple[int, int] = (2, 4), dim: int = 16) -> None:
        self.grid_hw = grid_hw
        self.dim = dim
        self.calls = 0

    def encode_frame(self, frame: Any, preset: str = "default", target_size: Any = None) -> torch.Tensor:
        del preset, target_size
        self.calls += 1
        arr = np.asarray(frame, dtype=np.float32)
        val = float(arr.mean()) / 255.0
        return torch.full((self.grid_hw[0], self.grid_hw[1], self.dim), val, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 1. Autonomous <|sleep|>, terminate/refuse goal clearing, & Task-2 clean stack
# ---------------------------------------------------------------------------


def test_autonomous_sleep_moves_goals_and_preserves_clean_task2_stack() -> None:
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    # Turn 0: LM prefers <|sleep|> (+10) over <|act|> (+5) -> sleep_id masked BEFORE sampling,
    #         so zero <|sleep|> enters KV and model immediately emits <|act|>click(500,500)<|/act|>!
    # Turn 1: <|sleep|> is now unmasked -> completes Task 1 cleanly!
    # Turn 2 (after Task 2 wakes): LM prefers <|sleep|> (+10) over <|wait|> (+5) -> sleep_id masked again!
    click_ids = tok.encode(f"{ACT_START}click(500,500){ACT_END}")
    script: list[int | Tuple[int, int]] = [
        (pt.sleep_id, click_ids[0]),
        *click_ids[1:],
        pt.sleep_id,
        (pt.sleep_id, pt.wait_id),
        pt.wait_id,
    ]
    lm = _ScriptedLM(script)
    runner = StatefulSessionRunner(
        lm, tok, pt, vit=_StubViT(), config=RunnerConfig(grid_hw=(2, 4))
    )

    img1 = Image.fromarray(np.full((64, 128, 3), 50, np.uint8))
    runner.start_session(timestamp_sec=0.0, user_goal="Task 1: Open Notes")
    runner.ingest_frame(img1, timestamp_sec=0.0, force_keyframe=True)
    assert runner.silence.goal_stack == ["Task 1: Open Notes"]
    assert runner.silence.acted_or_said_since_user_input is False
    assert runner.silence.forbids_initial_sleep is True

    # Turn 0 masks <|sleep|> before sampling -> takes next-best <|act|> immediately with ZERO <|sleep|> in KV!
    out_act = runner.decode_micro_turn()
    assert out_act.mode == "act"
    assert pt.sleep_id not in out_act.generated_ids
    assert runner.silence.acted_or_said_since_user_input is True
    assert runner.silence.forbids_initial_sleep is False

    # Turn 1 <|sleep|> -> cleanly completes Task 1 & hibernates!
    out1 = runner.decode_micro_turn()
    assert out1.mode == "sleep"
    assert out1.stop_reason == "sleep"
    assert out1.silence_transition is not None
    assert out1.silence_transition.overridden_sleep_to_wait is False
    assert out1.silence_transition.next_heartbeat_delay_sec is None
    assert out1.silence_transition.completed_goals == ("Task 1: Open Notes",)
    assert runner.silence.goal_stack == []
    assert runner.completed_goals == ["Task 1: Open Notes"]

    # Task 2 wakes cleanly -> active goal_stack has ONLY Task 2 and re-arms forbids_initial_sleep!
    runner.ingest_user_input(5.0, "Task 2: Close window")
    assert runner.silence.goal_stack == ["Task 2: Close window"]
    assert runner.completed_goals == ["Task 1: Open Notes"]
    assert runner.silence.acted_or_said_since_user_input is False
    assert runner.silence.forbids_initial_sleep is True

    # Turn 0 of Task 2 again masks <|sleep|> -> emits <|wait|> without polluting KV or swallowing Task 2!
    out_t2_guard = runner.decode_micro_turn()
    assert out_t2_guard.mode == "wait"
    assert out_t2_guard.generated_ids == [pt.wait_id]
    assert runner.silence.goal_stack == ["Task 2: Close window"]
    assert runner.completed_goals == ["Task 1: Open Notes"]

    # Compaction prefix must put ONLY Task 2 in [GOAL_STACK], and Task 1 in <note> completed goals
    pref = runner.compact_now(timestamp_sec=5.1, reason="test")
    assert pref is not None
    decoded_pref = tok.decode(pref.token_ids)
    assert "[GOAL_STACK]\n- Task 2: Close window\n[/GOAL_STACK]" in decoded_pref
    assert "Task 1: Open Notes" not in decoded_pref.split("[/GOAL_STACK]")[0]
    assert "Completed goals: Task 1: Open Notes." in decoded_pref

    # External-verifier harness mode (allow_autonomous_sleep=False) keeps raw sampling + 30s anti-deadlock override
    lm_ext = _ScriptedLM([pt.sleep_id, pt.wait_id])
    runner_ext = StatefulSessionRunner(
        lm_ext,
        tok,
        pt,
        vit=_StubViT(),
        config=RunnerConfig(grid_hw=(2, 4), allow_autonomous_sleep=False),
    )
    runner_ext.start_session(timestamp_sec=0.0, user_goal="External oracle task")
    runner_ext.ingest_frame(img1, timestamp_sec=0.0, force_keyframe=True)
    assert runner_ext.silence.forbids_initial_sleep is False
    out_ext = runner_ext.decode_micro_turn()
    assert out_ext.stop_reason == "sleep"
    assert out_ext.mode == "wait"
    assert out_ext.silence_transition is not None
    assert out_ext.silence_transition.overridden_sleep_to_wait is True
    assert out_ext.silence_transition.next_heartbeat_delay_sec == 30.0
    assert runner_ext.silence.goal_stack == ["External oracle task"]


def test_terminate_and_refuse_clear_active_goals() -> None:
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    for body, expected_type in (
        ('terminate("success")', "terminate"),
        ('refuse("unsafe_delete")', "refuse"),
    ):
        seq = tok.encode(f"{ACT_START}{body}{ACT_END}")
        lm = _ScriptedLM(seq)
        runner = StatefulSessionRunner(
            lm, tok, pt, vit=_StubViT(), config=RunnerConfig(grid_hw=(2, 4))
        )
        runner.start_session(timestamp_sec=0.0, user_goal=f"Goal for {expected_type}")
        out = runner.decode_micro_turn()
        assert out.parsed_action is not None
        assert out.parsed_action.action_type == expected_type
        assert runner.silence.goal_stack == []
        assert runner.completed_goals == [f"Goal for {expected_type}"]
        assert runner.silence.mode == "sleep"


# ---------------------------------------------------------------------------
# 2. Zero-delay `<|/say|>` continuation (`just_said`) across Session / GGUF / SGLang
# ---------------------------------------------------------------------------


def test_stream_session_just_said_zero_delay_say_then_sleep() -> None:
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    say_ids = tok.encode(f"{SAY_START}All done.{SAY_END}")
    # Turn 1 emits `<|say|>All done.<|/say|>`, Turn 2 emits `<|sleep|>` immediately with ZERO frame/timestamp injected!
    lm = _ScriptedLM([*say_ids, pt.sleep_id])
    vit = _StubViT()
    runner = StatefulSessionRunner(lm, tok, pt, vit=vit, config=RunnerConfig(grid_hw=(2, 4)))
    sess = StreamSession(runner, goal="Check weather")

    img1 = Image.fromarray(np.full((64, 128, 3), 40, np.uint8))
    img2 = Image.fromarray(np.full((64, 128, 3), 200, np.uint8))  # drastically different frame!

    res1 = sess.step(img1, timestamp_sec=0.0)
    assert res1.mode == "say"
    assert res1.stop_reason == "closed_block"
    assert res1.text == "All done."
    vit_calls_after_say = vit.calls
    kv_after_say = sess.kv_len
    prefill_chunks_after_say = len(lm.prefill_chunks)

    # Next step immediately after `<|/say|>` MUST skip frame/timestamp injection -> 0 ViT calls, +1 token (`<|sleep|>`)!
    res2 = sess.step(img2, timestamp_sec=0.2)
    assert res2.mode == "sleep"
    assert res2.stop_reason == "sleep"
    assert res2.gate_decision is None
    assert vit.calls == vit_calls_after_say
    assert len(lm.prefill_chunks) == prefill_chunks_after_say  # no multi-token timestamp/visual prefill!
    assert sess.kv_len == kv_after_say + 1
    assert runner.silence.goal_stack == []
    assert runner.completed_goals == ["Check weather"]


def test_local_gguf_and_sglang_just_said_and_autonomous_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    img1 = Image.fromarray(np.full((128, 256, 3), 30, np.uint8))
    img2 = Image.fromarray(np.full((128, 256, 3), 220, np.uint8))

    # --- LocalGGUFBackend ---
    be = LocalGGUFBackend(llama_url="http://127.0.0.1:18080", target_size=(256, 128))
    monkeypatch.setattr(be, "_wait_until_healthy", lambda: None)
    monkeypatch.setattr(be, "_discover_media_marker", lambda: "<__media__>")
    seen_prompts: list[str] = []
    responses = iter([
        (f"{SAY_START}Finished.", SAY_END, 200, 5.0),
        ("", SLEEP_TOKEN, 201, 1.0),
    ])

    def _fake_infer(prompt: str, *, b64_jpeg: Any, img_id: Any) -> Tuple[str, str, int, float]:
        del b64_jpeg, img_id
        seen_prompts.append(prompt)
        return next(responses)

    monkeypatch.setattr(be, "_infer_llama_completion", _fake_infer)
    be.connect(goal="Open Calculator")
    t1 = be.step_frame(img1, 0.0)
    assert t1.mode == "say" and t1.stop_reason == "closed_block"
    t2 = be.step_frame(img2, 0.1)
    assert t2.mode == "sleep" and t2.stop_reason == "sleep"
    assert t2.vis_tokens_fed == 0
    # Zero-delay: prompt for t2 must end directly with `<|/say|>` (NO `<0.1 seconds>` or `<__media__>`!)
    assert seen_prompts[1].endswith(SAY_END)
    assert be.goal_stack == []
    assert be.completed_goals == ["Open Calculator"]

    # --- SGLangSessionEngine ---
    eng = SGLangSessionEngine(SGLangConfig(base_url="http://127.0.0.1:30000", grid_hw=(4, 8)))
    eng.start_session(goal="Run tests", timestamp_s=0.0)
    sgl_prompts: list[str] = []
    sgl_resps = iter([
        (f"{SAY_START}Tests passed.", SAY_END, 150),
        ("", SLEEP_TOKEN, 151),
    ])

    def _fake_sgl(*, temperature: float, dirty_quads: Any, is_keyframe: bool) -> Tuple[str, Optional[str], Optional[int]]:
        del temperature, dirty_quads, is_keyframe
        sgl_prompts.append(eng._prompt_text)
        return next(sgl_resps)

    monkeypatch.setattr(eng, "_call_sglang_generate", _fake_sgl)
    st1 = eng.step(img1, 0.0)
    assert st1.mode == "say" and st1.stop_reason == "closed_block"
    st2 = eng.step(img2, 0.1)
    assert st2.mode == "sleep" and st2.stop_reason == "sleep"
    assert st2.vis_tokens_fed == 0
    assert sgl_prompts[1].endswith(SAY_END)
    assert eng.goal_stack == []
    assert eng.completed_goals == ["Run tests"]


# ---------------------------------------------------------------------------
# 3. Mac Client & Console 0-FPS / 0-LLM-call hibernation + clean Task-2 wake
# ---------------------------------------------------------------------------


TARGET = DisplayInfo(1, 0.0, 0.0, 1440.0, 900.0, 2880, 1800, 2.0, True)


class _CountingCapturer:
    def __init__(self) -> None:
        self.calls = 0

    def capture_frame(self, *, target_size: Optional[Tuple[int, int]] = None) -> Image.Image:
        self.calls += 1
        w, h = target_size or (256, 128)
        return Image.fromarray(np.full((h, w, 3), 80, np.uint8))

    def close(self) -> None:
        return


class _SleepThenWakeBackend(MacAgentBackend):
    """Turn 1: say, Turn 2: sleep, Turn 3 (after Task-2 wake): sleep again."""

    def __init__(self) -> None:
        self.step_calls = 0
        self.force_kf_flags: list[bool] = []
        self.inputs: list[str] = []
        self.goal_stack: list[str] = []
        self.completed_goals: list[str] = []
        self.slept_event = threading.Event()
        self.woke_step_event = threading.Event()

    def connect(self, goal: Optional[str], mode: str = "gui", screen_info: Any = None, reasoning_effort: Any = None) -> Dict[str, Any]:
        del mode, screen_info, reasoning_effort
        self.goal_stack = [goal] if goal else []
        self.completed_goals = []
        return {"engine": "stub_sleep"}

    def step_frame(self, image: Image.Image, timestamp_s: float, *, force_keyframe: bool = False, on_token: Any = None) -> BackendTurn:
        del image, on_token
        self.step_calls += 1
        self.force_kf_flags.append(bool(force_keyframe))
        if self.step_calls == 1:
            return BackendTurn(
                timestamp_s=timestamp_s, mode="say", stop_reason="closed_block", think="", text="Done 1",
                raw_text="<|say|>Done 1<|/say|>", action=None, action_text=None, action_seq=None,
                needs_fresh_frame=False, compacted=False, vis_tokens_fed=32, vis_tokens_dense=32,
                kv_len=120, decode_ms=1.0, next_wait_sec=0.25,
            )
        if self.step_calls == 2:
            self.completed_goals.extend(self.goal_stack)
            self.goal_stack.clear()
            self.slept_event.set()
            return BackendTurn(
                timestamp_s=timestamp_s, mode="sleep", stop_reason="sleep", think="", text="",
                raw_text="<|sleep|>", action=None, action_text=None, action_seq=None,
                needs_fresh_frame=False, compacted=False, vis_tokens_fed=0, vis_tokens_dense=32,
                kv_len=121, decode_ms=1.0, next_wait_sec=0.0,
            )
        self.woke_step_event.set()
        self.completed_goals.extend(self.goal_stack)
        self.goal_stack.clear()
        return BackendTurn(
            timestamp_s=timestamp_s, mode="sleep", stop_reason="sleep", think="", text="",
            raw_text="<|sleep|>", action=None, action_text=None, action_seq=None,
            needs_fresh_frame=False, compacted=False, vis_tokens_fed=32, vis_tokens_dense=32,
            kv_len=180, decode_ms=1.0, next_wait_sec=0.0,
        )

    def verify_action(self, *a: Any, **kw: Any) -> BackendGuardResult:
        return BackendGuardResult(1, "dispatched", True, 0.0)

    def send_user_input(self, text: str, timestamp_s: float) -> None:
        del timestamp_s
        self.inputs.append(text)
        self.goal_stack.append(text)

    def report_action_result(self, *a: Any, **kw: Any) -> None:
        return

    def compact(self) -> None:
        return

    def close(self) -> None:
        return


def _perm(**_: Any) -> PermissionStatus:
    return PermissionStatus(
        platform="test", screen_recording=True, accessibility=True, input_monitoring=True,
        displays=[TARGET], capture_backend="stub", input_backend="stub", warnings=[],
    )


def test_mac_client_compute_sleep_interval_and_single_shot_sleep_exit() -> None:
    be = _SleepThenWakeBackend()
    cap = _CountingCapturer()
    sleeps: list[float] = []
    end_reasons: list[str] = []

    class _Obs:
        def on_session_end(self, history: Any, reason: str) -> None:
            del history
            end_reasons.append(reason)

    agent = MacDesktopAgent(
        MacClientConfig(backend="ws", fps=2.0, max_wait_s=5.0, fresh_frame_delay_s=0.0),
        backend=be,
        capturer=cap,
        permission_checker=_perm,
        sleep_fn=sleeps.append,
        log_fn=lambda _: None,
        observers=[_Obs()],
    )

    def _tel(mode: str, stop_reason: str = "", next_wait: float = 0.0) -> TickTelemetry:
        return TickTelemetry(
            tick=0, timestamp_s=0.0, mode=mode, stop_reason=stop_reason, think="", text="",
            action_text=None, logical_point=None, guard_status=None, dispatched=False, dry_run=True,
            kv_len=100, decode_ms=1.0, compacted=False, next_wait_sec=next_wait,
        )

    assert math.isinf(agent.compute_sleep_interval(_tel("sleep", "sleep", 0.0)))
    assert agent.compute_sleep_interval(_tel("say", "closed_block", 0.25)) == 0.0
    assert agent.compute_sleep_interval(_tel("wait", "wait", 2.0)) == pytest.approx(2.0)
    assert agent.compute_sleep_interval(_tel("wait", "wait", 30.0)) == pytest.approx(5.0)

    # Single-shot CLI exits immediately upon <|sleep|> with ZERO post-sleep frames!
    hist = agent.run(goal="Task 1", max_ticks=10, interactive_stdin=False, hibernate_on_sleep=False)
    assert len(hist) == 2
    assert hist[0].mode == "say"
    assert hist[1].mode == "sleep"
    assert cap.calls == 2
    assert sleeps == []  # 0.0s after say, then clean break on sleep!
    assert end_reasons == ["sleep"]


def test_console_core_0fps_hibernation_and_clean_task2_wake(tmp_path: Path) -> None:
    be = _SleepThenWakeBackend()
    cap = _CountingCapturer()
    events: list[tuple[str, dict[str, Any]]] = []
    cfg = MacClientConfig(backend="ws", fps=20.0, fresh_frame_delay_s=0.0)
    core = ConsoleCore(
        cfg,
        be,
        runs_dir=tmp_path / "runs",
        capturer=cap,
        display=TARGET,
        max_ticks=0,
        permission_checker=_perm,
        log_fn=lambda _: None,
        on_event=lambda k, p: events.append((k, p)),
    )
    core.record = False
    core.start()

    t0 = time.monotonic()
    while core.state != "idle":
        assert time.monotonic() - t0 < 5.0
        time.sleep(0.01)

    assert core.submit("Task 1") == "task"
    assert be.slept_event.wait(timeout=5.0)
    # Wait until agent has entered sleeping state
    t_s = time.monotonic()
    while not core.agent.is_sleeping:
        assert time.monotonic() - t_s < 5.0
        time.sleep(0.01)

    # Verify UI status pill & orb state while hibernating
    pill, key, banner = status_model(core, compose_detail="", wait_text="", now=time.monotonic())
    assert pill == "Done · Sleeping"
    assert key == "ok"
    assert "0 FPS" in banner
    assert orb_state(core.state, pill, key) == "idle"

    # Hold 250ms and assert 0 FPS / 0 LLM calls during hibernation!
    caps_at_sleep = cap.calls
    steps_at_sleep = be.step_calls
    time.sleep(0.25)
    assert cap.calls == caps_at_sleep
    assert be.step_calls == steps_at_sleep
    assert be.goal_stack == []
    assert be.completed_goals == ["Task 1"]

    # Submit Task 2 -> wakes cleanly with force_keyframe=True and clean goal_stack!
    assert core.submit("Task 2") == "input"
    assert be.woke_step_event.wait(timeout=5.0)
    assert be.inputs == ["Task 2"]
    assert be.force_kf_flags[-1] is True
    assert be.completed_goals == ["Task 1", "Task 2"]

    core.quit()
    assert core.join(5.0)


# ---------------------------------------------------------------------------
# 4. ws_server.py 0-decode sleep guard + wake on user_input
# ---------------------------------------------------------------------------


def test_ws_server_skips_decode_while_sleeping_and_wakes_on_user_input() -> None:
    import base64
    import io

    img = Image.fromarray(np.full((64, 128, 3), 90, np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    class _FakeSession:
        def __init__(self) -> None:
            self.step_calls = 0
            self.user_inputs: list[str] = []
            self.kv_len = 100
            self.compaction_count = 0
            self.cum_vis_fed = 0
            self.cum_vis_dense = 0

        def push_user_input(self, text: str, ts: Optional[float] = None) -> None:
            del ts
            self.user_inputs.append(text)

        def step(self, image: Any, timestamp_sec: float = 0.0, **kw: Any) -> Any:
            del image, kw
            self.step_calls += 1
            mode = "sleep" if self.step_calls == 1 else "wait"
            return SimpleNamespace(
                timestamp_sec=timestamp_sec,
                action=None,
                action_text=None,
                mode=mode,
                stop_reason=mode,
                think="",
                text="",
                raw_text="<|sleep|>" if mode == "sleep" else "<|wait|>",
                compacted=False,
                kv_len=100 + self.step_calls,
                decode_ms=4.0,
                compaction_ms=0.0,
                next_wait_sec=0.0 if mode == "sleep" else 0.25,
            )

        def close(self) -> None:
            return

    fake_sess = _FakeSession()

    class _FakeWS:
        def __init__(self, payloads: list[str]) -> None:
            self._payloads = list(payloads)
            self.sent: list[dict[str, Any]] = []

        def __aiter__(self) -> "_FakeWS":
            return self

        async def __anext__(self) -> str:
            if not self._payloads:
                raise StopAsyncIteration
            return self._payloads.pop(0)

        async def send(self, payload: str) -> None:
            self.sent.append(json.loads(payload))

    srv = SkyDuplexWSServer(ServerConfig(engine="transformers", model_path="fake"))
    srv._create_session_sync = lambda msg: ("sid1", fake_sess, "qwen3_5", [2, 4])  # type: ignore[method-assign]

    ws = _FakeWS([
        encode_message(SessionStartMessage(goal="Task 1")),
        encode_message(FrameMessage(seq=1, timestamp_s=0.0, data_b64=b64, format="jpeg")),
        # Routine frame while sleeping -> MUST NOT invoke fake_sess.step()!
        encode_message(FrameMessage(seq=2, timestamp_s=1.0, data_b64=b64, format="jpeg")),
        # New user input wakes session -> next frame invokes fake_sess.step()!
        encode_message(UserInputMessage(text="Task 2", timestamp_s=2.0)),
        encode_message(FrameMessage(seq=3, timestamp_s=2.1, data_b64=b64, format="jpeg")),
    ])
    asyncio.run(srv._handle_connection(ws))

    turns = [m for m in ws.sent if m.get("type") == "turn"]
    assert len(turns) == 3
    assert turns[0]["mode"] == "sleep" and turns[0]["decode_ms"] == 4.0
    assert turns[1]["mode"] == "sleep" and turns[1]["decode_ms"] == 0.0 and turns[1]["vis_tokens_fed"] == 0
    assert turns[2]["mode"] == "wait" and turns[2]["decode_ms"] == 4.0
    assert fake_sess.step_calls == 2
    assert fake_sess.user_inputs == ["Task 2"]


# ---------------------------------------------------------------------------
# 5. gui_sleep_weight_scale + think_drop_buckets + canonical [248068, 271, 248069] + fast stats
# ---------------------------------------------------------------------------


def _build_think_sample(
    sample_id: str,
    bucket: str,
    *,
    extra: Optional[dict[str, Any]] = None,
    is_s3_fork: bool = False,
    s3_exempt: bool = False,
    with_sleep: bool = True,
) -> CachedSample:
    """Build a valid mod-4-aligned sample mimicking real Arm C `<think>\\n<body>\\n</think><|act|>...<|sleep|>`."""
    # Prefix: 7 tokens + VISION_START(idx 7) + 4 VIDEO_TOKEN(idx 8..11 -> 8 % 4 == 0!) + VISION_END(12)
    ids: list[int] = [100, 101, 102, 103, 104, 105, 106, VISION_START_ID]
    ids += [VIDEO_TOKEN_ID] * 4
    ids += [VISION_END_ID]
    lw: list[float] = [0.0] * len(ids)

    # `<think>\n<body>\n</think>` with content_start=start+2, content_end=end-2 (exact Arm C layout!)
    th_start = len(ids)
    body = [500, 501, 502, 503, 504, 505, 506]
    ids += [THINK_START_ID, 198, *body, 198, THINK_END_ID]
    th_end = len(ids)
    th_w = [0.2 if is_s3_fork else 1.0] * (th_end - th_start)
    lw += th_w

    # `<|act|>click<|/act|>`
    ids += [248079, 600, 248080]
    lw += [1.0, 1.0, 1.0]

    # Second visual tick padded to mod-4 alignment
    ids += [700]
    lw += [0.0]
    while (len(ids) + 1) % 4 != 0:
        ids.append(198)
        lw.append(0.0)
    ids += [VISION_START_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VISION_END_ID]
    lw += [0.0] * 6

    if with_sleep:
        ids += [248084]  # <|sleep|>
        lw += [1.0]

    L = len(ids)
    pos = torch.arange(L, dtype=torch.int64).unsqueeze(0).repeat(4, 1)
    vis = torch.zeros((8, 8), dtype=torch.bfloat16)
    quads = torch.tensor([[0, 0], [0, 4]], dtype=torch.int32)
    span = ThinkSpan(
        start=th_start,
        end=th_end,
        step_idx=0,
        is_s3_exempt=s3_exempt,
        content_start=th_start + 2,
        content_end=th_end - 2,
    )
    meta = CacheSampleMeta(
        sample_id=sample_id,
        bucket=bucket,
        scenario_type="s3_fork_pos" if is_s3_fork else "regular_s2",
        trust_tier="",
        seq_len=L,
        num_valid_tokens=sum(1 for w in lw if w > 0.0),
        sum_loss_weights=float(sum(lw)),
        is_s3_fork=is_s3_fork,
        s3_fork_token_indices=[th_start + 2] if is_s3_fork else [],
        think_spans=[span],
        extra=dict(extra or {}),
    )
    return CachedSample(
        visual_embeds=vis,
        quad_coords=quads,
        input_ids=torch.tensor(ids, dtype=torch.int64),
        position_ids=pos,
        loss_weights=torch.tensor(lw, dtype=torch.float32),
        ple_input_ids=torch.tensor(ids, dtype=torch.int64),
        meta=meta,
    )


def test_think_drop_buckets_armc_canonical_0cot_and_qwen4_guard(tmp_path: Path) -> None:
    td = ThinkDropTransform(
        drop_prob=1.0,
        empty_think_token_ids=(271,),
        pad_align_id=198,
        seed=7,
        target_buckets=["real_os_streaming_agentnet"],
    )

    # 1. Arm C 4B with extra["reasoning_effort"] == "binary_on": MUST drop to EXACT [248068, 271, 248069] (NO 4-newline!)
    armc = _build_think_sample(
        "armc_0", "real_os_streaming_agentnet", extra={"reasoning_effort": "binary_on"}
    )
    dropped = td(armc)
    sp = dropped.meta.think_spans[0]
    assert dropped.input_ids[sp.start : sp.end].tolist() == [THINK_START_ID, 271, THINK_END_ID]
    assert dropped.input_ids[sp.content_start : sp.content_end].tolist() == [271]
    # Verify second <|video_pad|> stayed strictly 0 (mod 4)!
    vid_positions = [i for i, t in enumerate(dropped.input_ids.tolist()) if t == VIDEO_TOKEN_ID]
    assert vid_positions[0] % 4 == 0 and vid_positions[4] % 4 == 0
    dropped.validate(strict_s3_weights=True)

    # 2. Non-target buckets (zoom / deep_think / FDC / farm) MUST stay 100% untouched!
    for other_bucket in ("zoom_foveation_pack_v1", "tier_b_deep_think_b1", "full_duplex_chat_pack_v1", "bucket1_farm"):
        other = _build_think_sample(f"other_{other_bucket}", other_bucket, extra={"reasoning_effort": "binary_on"})
        kept = td(other)
        assert torch.equal(kept.input_ids, other.input_ids)

    # 3. S3-exempt span inside Arm C MUST stay untouched!
    armc_s3 = _build_think_sample(
        "armc_s3", "real_os_streaming_agentnet", extra={"reasoning_effort": "binary_on"}, is_s3_fork=True, s3_exempt=True
    )
    assert torch.equal(td(armc_s3).input_ids, armc_s3.input_ids)

    # 4. Qwen4 native 4-tier efforts (off/low/high/xhigh) or model_family="qwen4" MUST NEVER be dropped even in target bucket!
    for q4_extra in (
        {"reasoning_effort": "low"},
        {"reasoning_effort": "high"},
        {"model_family": "qwen4"},
        {"disable_think_drop": True},
    ):
        q4_s = _build_think_sample("q4_armc", "real_os_streaming_agentnet", extra=q4_extra)
        assert torch.equal(td(q4_s).input_ids, q4_s.input_ids)

    # 5. SFTConfig.validate() enforces Qwen4 guard & requires think_drop_buckets under sft_v2!
    with pytest.raises(ValueError, match="think_drop_prob == 0.0"):
        SFTConfig(stage="sft_v2", think_drop_prob=0.65, cache_dirs=[str(tmp_path)]).validate()
    with pytest.raises(ValueError, match="FORBIDDEN on Qwen4"):
        SFTConfig(
            stage="sft_v2",
            model_path="/models/Qwen4-35B-A3B",
            think_drop_prob=0.65,
            think_drop_buckets=["real_os_streaming_agentnet"],
            cache_dirs=[str(tmp_path)],
        ).validate()
    SFTConfig(
        stage="sft_v2",
        model_path="/models/Qwen3.5-4B",
        think_drop_prob=0.65,
        think_drop_buckets=["real_os_streaming_agentnet"],
        gui_sleep_weight_scale=4.0,
        cache_dirs=[str(tmp_path)],
    ).validate()


def test_gui_sleep_weight_scale_and_fast_post_transform_stats_parity(tmp_path: Path) -> None:
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    spec = CacheKeySpec("Qwen/Qwen3.5-4B", (2, 4), "streaming_v2", "sleepdrop1234567")

    armc_dir = tmp_path / "armc"
    b2r_dir = tmp_path / "b2r"
    with CacheShardWriter(armc_dir, "real_os_streaming_agentnet", spec) as w:
        w.add(_build_think_sample("armc_0", "real_os_streaming_agentnet", extra={"reasoning_effort": "binary_on"}))
        w.add(_build_think_sample("armc_1", "real_os_streaming_agentnet", extra={"reasoning_effort": "binary_on"}))
        m_armc = w.close()
    with CacheShardWriter(b2r_dir, "bucket2_onestreamer", spec) as w:
        w.add(_build_think_sample("b2r_0", "bucket2_onestreamer"))
        m_b2r = w.close()

    c_armc = resolve_bucket_cache_dir(armc_dir, "real_os_streaming_agentnet", m_armc.cache_key.cache_key_hash())
    c_b2r = resolve_bucket_cache_dir(b2r_dir, "bucket2_onestreamer", m_b2r.cache_key.cache_key_hash())
    reader = CacheShardReader([c_armc, c_b2r], allow_research_only=True)

    # Validation guard: missing sleep_token_id raises when gui_sleep_weight_scale != 1.0
    with pytest.raises(ValueError, match="sleep_token_id"):
        PackedCacheDataset(reader, gui_sleep_weight_scale=4.0, sleep_token_id=None)

    cfg = SFTConfig(
        stage="sft_v2",
        model_path="/models/Qwen3.5-4B",
        cache_dirs=[str(c_armc), str(c_b2r)],
        allow_research_only=True,
        max_seq_len=256,
        gui_sleep_weight_scale=4.0,
        think_drop_prob=0.65,
        think_drop_buckets=["real_os_streaming_agentnet"],
        empty_think_token_ids=[271],
        seed=42,
    )
    ds, _, _, _ = build_sft_dataset_and_dataloader(
        cfg,
        wait_token_id=pt.wait_id,
        say_start_token_id=pt.say_start_id,
        say_end_token_id=pt.say_end_id,
        sleep_token_id=pt.sleep_id,
        act_start_token_id=pt.act_start_id,
    )
    shares = ds.effective_bucket_valid_token_shares()
    assert shares["real_os_streaming_agentnet"]["gui_sleep_weight_scale"] == pytest.approx(4.0)
    assert "gui_sleep_weight_scale" not in shares["bucket2_onestreamer"]

    # Check exact weights in packed item: Arm C <|sleep|> == 4.0, B2R <|sleep|> == 1.0!
    w_exact = 0.0
    n_exact = 0
    for b_idx in range(len(ds)):
        item = ds[b_idx]
        cu = item.cu_seqlens.tolist()
        for s_i, b_lbl in enumerate(item.buckets):
            st, en = int(cu[s_i]), int(cu[s_i + 1])
            seg_ids = item.input_ids[st:en]
            seg_lw = item.loss_weights[st:en]
            sleep_pos = (seg_ids == pt.sleep_id).nonzero(as_tuple=False).view(-1)
            assert sleep_pos.numel() == 1
            expected_sw = 4.0 if b_lbl == "real_os_streaming_agentnet" else 1.0
            assert float(seg_lw[sleep_pos[0]].item()) == pytest.approx(expected_sw)
            pos_m = seg_lw > 0.0
            w_exact += float(seg_lw[pos_m].sum().item())
            n_exact += int(pos_m.sum().item())

    # Fast zero-visual-I/O compute_post_transform_weight_stats() MUST match full __getitem__ bit-for-bit!
    w_fast, n_fast, _, _ = ds.compute_post_transform_weight_stats()
    assert n_fast == n_exact
    assert w_fast == pytest.approx(w_exact, rel=1e-6)


# ---------------------------------------------------------------------------
# 6. Fast <2s SIGTERM exit handler in sft_runner.py (#253)
# ---------------------------------------------------------------------------


def test_sft_runner_fast_sigterm_handler_exits_143_under_2s() -> None:
    code = (
        "import time, sys\n"
        "from skydive.train.sft_runner import _install_fast_sigterm_handler\n"
        "_install_fast_sigterm_handler()\n"
        "print('READY', flush=True)\n"
        "time.sleep(30)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        ready = proc.stdout.readline().strip()
        assert ready == "READY"
        t0 = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        ret = proc.wait(timeout=3.0)
        elapsed = time.monotonic() - t0
        assert ret == 143
        assert elapsed < 2.0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


# ---------------------------------------------------------------------------
# 7. #271 + #274 Polish: REJECTED_NO_ACTIVE_ZOOM, Qwen3.5 enable_thinking=False,
#    & question-aware awaiting_user_reply on `<|say|>...?<|/say|><|sleep|>`
# ---------------------------------------------------------------------------


def test_rejected_no_active_zoom_parity_across_runner_session_gguf_and_sglang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from skydive.protocol.ir import ActionStep, ActionType
    from skydive.protocol.ticks import AckStatus, format_ack_text

    assert AckStatus.REJECTED_NO_ACTIVE_ZOOM.value == "rejected: no_active_zoom"
    assert format_ack_text(1, AckStatus.REJECTED_NO_ACTIVE_ZOOM) == "[ack #1: rejected: no_active_zoom]"

    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    zclick_ids = tok.encode(f"{ACT_START}zoom_click(500,500){ACT_END}")
    lm = _ScriptedLM([*zclick_ids, pt.wait_id])
    vit = _StubViT()
    runner = StatefulSessionRunner(lm, tok, pt, vit=vit, config=RunnerConfig(grid_hw=(2, 4)))
    sess = StreamSession(runner, goal="Click tiny button")

    img = Image.fromarray(np.full((64, 128, 3), 60, np.uint8))
    res = sess.step(img, timestamp_sec=0.0)
    # Must NOT raise RuntimeError when active_zoom_bbox is None; keeps raw zoom_click for guard!
    assert res.action is not None
    assert res.action.action_type == ActionType.ZOOM_CLICK.value
    gdec = sess.verify_and_ack(res.action, img, timestamp_sec=0.05)
    assert gdec.dispatched is False
    assert gdec.status == AckStatus.REJECTED_NO_ACTIVE_ZOOM
    assert gdec.ack_text == "[ack #1: rejected: no_active_zoom]"

    # Direct runner helper also emits exact token parity and preserves FreshFrameGuard.recent_ledger_text
    rej2 = runner.reject_no_active_zoom(res.action, timestamp_sec=0.1)
    assert rej2.dispatched is False
    assert rej2.status == AckStatus.REJECTED_NO_ACTIVE_ZOOM
    assert rej2.ack_text == "[ack #2: rejected: no_active_zoom]"
    assert hasattr(runner.guard, "recent_ledger_text")
    assert "rejected: no_active_zoom" in runner.guard.recent_ledger_text()

    # LocalGGUFBackend & SGLangSessionEngine also emit rejected: no_active_zoom
    raw_z = ActionStep(action_type=ActionType.ZOOM_CLICK, width=256, height=128, x=0.5, y=0.5)
    be = LocalGGUFBackend(llama_url="http://127.0.0.1:18080", target_size=(256, 128))
    monkeypatch.setattr(be, "_wait_until_healthy", lambda: None)
    monkeypatch.setattr(be, "_discover_media_marker", lambda: "<__media__>")
    be.connect(goal="Click tiny button")
    gb = be.verify_action(raw_z, 1, img, img, 0.1)
    assert gb.dispatched is False
    assert gb.status == "rejected: no_active_zoom"
    assert "[ack #1: rejected: no_active_zoom]" in be._prompt_history

    eng = SGLangSessionEngine(SGLangConfig(base_url="http://127.0.0.1:30000", grid_hw=(4, 8)))
    eng.start_session(goal="Click tiny button", timestamp_s=0.0)
    gs = eng.verify_and_ack(raw_z, img, 0.1)
    assert gs.dispatched is False
    assert gs.status == AckStatus.REJECTED_NO_ACTIVE_ZOOM
    assert gs.ack_text == "[ack #1: rejected: no_active_zoom]"


def test_qwen35_native_enable_thinking_false_short_circuits_think_without_headers() -> None:
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)

    # Native Qwen3.5 enable_thinking=False is allowed with reasoning_effort=None (zero custom headers!)
    cfg = RunnerConfig(grid_hw=(2, 4), model_family="qwen3_5", enable_thinking=False)
    assert cfg.reasoning_effort is None
    assert cfg.enable_thinking is False

    # Model opens `<think>`, runner immediately short-circuits `\n\n</think>`, then model emits `<|act|>click(500,500)<|/act|>`!
    act_ids = tok.encode(f"{ACT_START}click(500,500){ACT_END}")
    # After `<think>`, runner inserts `[271, 248069]` as a 2-token chunk (`seq > 1` doesn't advance `_ScriptedLM._idx`),
    # so script = `[THINK_START_ID, *act_ids]`!
    lm = _ScriptedLM([THINK_START_ID, *act_ids])
    runner = StatefulSessionRunner(lm, tok, pt, vit=_StubViT(), config=cfg)
    runner.start_session(timestamp_sec=0.0, user_goal="Click OK")
    out = runner.decode_micro_turn()
    assert out.mode == "act"
    assert out.stop_reason == "act_closed"
    assert out.generated_text.startswith("<think>\n\n</think><|act|>click(500,500)<|/act|>")
    assert out.parsed_action is not None and out.parsed_action.action_type == "click"

    # `<|sleep|>` and `<|wait|>` are NEVER wrapped in `<think>` under enable_thinking=False!
    lm_sleep = _ScriptedLM([pt.sleep_id])
    runner_sleep = StatefulSessionRunner(lm_sleep, tok, pt, vit=_StubViT(), config=cfg)
    runner_sleep.start_session(timestamp_sec=0.0, user_goal=None)
    out_s = runner_sleep.decode_micro_turn()
    assert out_s.mode == "sleep"
    assert out_s.generated_text == SLEEP_TOKEN

    # Qwen4 guards: conflicting (enable_thinking=False, reasoning_effort="high") raises; (False, None) -> "off"
    cfg_q4 = RunnerConfig(grid_hw=(2, 4), model_family="qwen4", enable_thinking=False)
    assert cfg_q4.reasoning_effort == "off"
    with pytest.raises(ValueError, match="Conflicting"):
        RunnerConfig(grid_hw=(2, 4), model_family="qwen4", enable_thinking=False, reasoning_effort="high")
    with pytest.raises(ValueError, match="FORBIDDEN"):
        RunnerConfig(grid_hw=(2, 4), model_family="qwen3_5", reasoning_effort="off")


def test_question_say_then_sleep_hibernates_while_keeping_goal_stack_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from skydive.runner.guard import say_expects_user_reply

    assert say_expects_user_reply("请确认是否继续执行？") is True
    assert say_expects_user_reply("Should I proceed?") is True
    assert say_expects_user_reply("已完成。") is False
    assert say_expects_user_reply("All done.") is False

    # 1. StatefulSessionRunner + StreamSession
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    say_q_ids = tok.encode(f"{SAY_START}确认要清空吗？{SAY_END}")
    lm = _ScriptedLM([*say_q_ids, pt.sleep_id, pt.wait_id])
    runner = StatefulSessionRunner(lm, tok, pt, vit=_StubViT(), config=RunnerConfig(grid_hw=(2, 4)))
    sess = StreamSession(runner, goal="清理下载目录")
    img = Image.fromarray(np.full((64, 128, 3), 40, np.uint8))

    r1 = sess.step(img, timestamp_sec=0.0)
    assert r1.mode == "say" and r1.stop_reason == "closed_block"
    r2 = sess.step(img, timestamp_sec=0.1)
    assert r2.mode == "sleep" and r2.stop_reason == "sleep"
    assert r2.next_wait_sec == 0.0
    # Pending goal MUST stay active while hibernating because the assistant asked a question!
    assert runner.silence.mode == "sleep"
    assert runner.silence.goal_stack == ["清理下载目录"]
    assert runner.completed_goals == []

    # User replies "是" -> original goal is STILL in goal_stack alongside "是"!
    sess.push_user_input("是", timestamp_sec=2.0)
    assert runner.silence.goal_stack == ["清理下载目录", "是"]

    # 2. LocalGGUFBackend & SGLangSessionEngine match identically
    img_lg = Image.fromarray(np.full((128, 256, 3), 50, np.uint8))
    be = LocalGGUFBackend(llama_url="http://127.0.0.1:18080", target_size=(256, 128))
    monkeypatch.setattr(be, "_wait_until_healthy", lambda: None)
    monkeypatch.setattr(be, "_discover_media_marker", lambda: "<__media__>")
    resps = iter([(f"{SAY_START}Proceed?", SAY_END, 120, 2.0), ("", SLEEP_TOKEN, 121, 1.0)])
    monkeypatch.setattr(be, "_infer_llama_completion", lambda *a, **kw: next(resps))
    be.connect(goal="Delete drafts")
    assert be.step_frame(img_lg, 0.0).mode == "say"
    t_sl = be.step_frame(img_lg, 0.1)
    assert t_sl.mode == "sleep" and t_sl.next_wait_sec == 0.0
    assert be.goal_stack == ["Delete drafts"]
    assert be.completed_goals == []

    eng = SGLangSessionEngine(SGLangConfig(base_url="http://127.0.0.1:30000", grid_hw=(4, 8)))
    eng.start_session(goal="Delete drafts", timestamp_s=0.0)
    sresps = iter([(f"{SAY_START}确认吗？", SAY_END, 120), ("", SLEEP_TOKEN, 121)])
    monkeypatch.setattr(eng, "_call_sglang_generate", lambda **kw: next(sresps))
    assert eng.step(img_lg, 0.0).mode == "say"
    st_sl = eng.step(img_lg, 0.1)
    assert st_sl.mode == "sleep" and st_sl.next_wait_sec == 0.0
    assert eng.goal_stack == ["Delete drafts"]
    assert eng.completed_goals == []


# ---------------------------------------------------------------------------
# 8. #328 Runtime Fixes: user_input trailing `\n` parity + first-turn <|sleep|> guard
# ---------------------------------------------------------------------------


def test_user_input_tick_trailing_newline_parity_and_mod4_alignment() -> None:
    from skydive.protocol.ticks import (
        AckStatus,
        build_ack_tick,
        build_user_input_tick,
        build_visual_tick,
    )

    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)

    # Bare unpunctuated CJK & EN user prompts ALWAYS end with `\n` (token 198) -> matches Arm B / GGUF / SGLang 1:1
    for prompt_txt in ("点击计算器上的 7", "Click 7", "打开设置"):
        seg = build_user_input_tick(2.5, prompt_txt, tok)
        assert seg.token_ids[-1] == 198
        assert tok.decode(seg.token_ids) == f"<2.5 seconds>{prompt_txt}\n"
        # Idempotent if already newline-terminated (no double `\n`)
        seg2 = build_user_input_tick(2.5, f"{prompt_txt}\n", tok)
        assert seg2.token_ids == seg.token_ids

    # Subsequent visual tick stays strictly mod-4 aligned (`<|video_pad|>` at 4k)
    vis = build_visual_tick(
        l_before=len(seg.token_ids),
        timestamp_sec=2.5,
        quad_coords=[(0, 0)],
        tokenizer=tok,
        protocol_tokens=pt,
        is_keyframe=False,
    )
    first_vp = len(seg.token_ids) + vis.token_ids.index(VIDEO_TOKEN_ID)
    assert first_vp % 4 == 0

    # Ack tick with co-occurring user_text also terminates cleanly with `\n`
    ack_u = build_ack_tick(
        3.0, 1, AckStatus.REJECTED_USER_INPUT_PENDING, tok, user_text="点击计算器上的 8"
    )
    assert ack_u.token_ids[-1] == 198
    assert tok.decode(ack_u.token_ids).endswith("\n点击计算器上的 8\n")


def test_first_turn_sleep_guard_across_runner_gguf_and_sglang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#328 Part B + #337 Hardening:
    1. StatefulSessionRunner masks `sleep_id` to `-inf` BEFORE sampling while `forbids_initial_sleep`
       is True, so `<|sleep|>` NEVER pollutes KV and the model immediately selects its next-best
       `<think>`/`<|act|>`/`<|say|>`/`<|wait|>` token; once `<|act|>`/`<|say|>` fires, `<|sleep|>`
       is immediately unmasked so completion `<|sleep|>` hibernates cleanly.
    2. LocalGGUFBackend & SGLangSessionEngine pass `logit_bias` while `forbids_initial_sleep` is True
       (and omit it once acted/said), AND defense-in-depth fallback overrides advance exponential
       backoff (`0.25s -> 0.5s`, never spinning at `0.25s` forever) while keeping `goal_stack` intact!
    """
    import skydive.mac.backends as backends_mod

    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)

    # 1. StatefulSessionRunner + StreamSession:
    #    Turn 0: LM prefers <|sleep|> (+10) over <|wait|> (+5) -> masked to <|wait|> (0 <|sleep|> in KV!)
    #    Turn 1: LM prefers <|sleep|> (+10) over <think> (+5), then after </think> prefers <|sleep|> (+10)
    #            over <|say|>Done.<|/say|> (+5) -> masked BOTH times, emits <think>\nhmm\n</think><|say|>Done.<|/say|>!
    #    Turn 2: zero-delay `just_said` -> <|sleep|> is now unmasked -> completes goal & hibernates!
    say_done = tok.encode(f"{SAY_START}Done.{SAY_END}")
    script: list[int | Tuple[int, int]] = [
        (pt.sleep_id, pt.wait_id),
        (pt.sleep_id, THINK_START_ID),
        *tok.encode("\nhmm\n"),
        THINK_END_ID,
        (pt.sleep_id, say_done[0]),
        *say_done[1:],
        pt.sleep_id,
    ]
    lm = _ScriptedLM(script)
    runner = StatefulSessionRunner(lm, tok, pt, vit=_StubViT(), config=RunnerConfig(grid_hw=(2, 4)))
    sess = StreamSession(runner, goal="点击计算器上的 7")
    img = Image.fromarray(np.full((64, 128, 3), 50, np.uint8))

    r0 = sess.step(img, timestamp_sec=0.0)
    assert r0.mode == "wait" and r0.stop_reason == "wait"
    assert r0.raw_text == WAIT_TOKEN
    assert runner.silence.forbids_initial_sleep is True
    assert runner.silence.goal_stack == ["点击计算器上的 7"]
    assert runner.completed_goals == []

    r1 = sess.step(img, timestamp_sec=0.3)
    assert r1.mode == "say" and r1.text == "Done."
    assert SLEEP_TOKEN not in r1.raw_text
    assert runner.silence.acted_or_said_since_user_input is True
    assert runner.silence.forbids_initial_sleep is False

    r2 = sess.step(img, timestamp_sec=0.4)
    assert r2.mode == "sleep" and r2.stop_reason == "sleep" and r2.next_wait_sec == 0.0
    assert runner.silence.goal_stack == []
    assert runner.completed_goals == ["点击计算器上的 7"]

    # 2. LocalGGUFBackend: verify llama-server `logit_bias` on turn 0 + advancing backoff fallback!
    img_lg = Image.fromarray(np.full((128, 256, 3), 60, np.uint8))
    be = LocalGGUFBackend(llama_url="http://127.0.0.1:18080", target_size=(256, 128))
    monkeypatch.setattr(be, "_wait_until_healthy", lambda: None)
    monkeypatch.setattr(be, "_discover_media_marker", lambda: "<__media__>")
    monkeypatch.setattr(be, "_discover_sleep_token_id", lambda: pt.sleep_id)
    seen_gguf_payloads: list[dict[str, Any]] = []
    gguf_http_resps = iter([
        {"content": "", "stopping_word": SLEEP_TOKEN, "tokens_evaluated": 90, "tokens_predicted": 1},
        {"content": "", "stopping_word": SLEEP_TOKEN, "tokens_evaluated": 95, "tokens_predicted": 1},
        {"content": f"{ACT_START}click(500,500)", "stopping_word": ACT_END, "tokens_evaluated": 100, "tokens_predicted": 6},
        {"content": "", "stopping_word": SLEEP_TOKEN, "tokens_evaluated": 106, "tokens_predicted": 1},
        {"content": "", "stopping_word": SLEEP_TOKEN, "tokens_evaluated": 115, "tokens_predicted": 1},
    ])

    def _fake_http(method: str, url: str, payload: Any = None, timeout_s: float = 10.0) -> Tuple[int, dict[str, Any]]:
        del method, url, timeout_s
        seen_gguf_payloads.append(dict(payload or {}))
        return 200, next(gguf_http_resps)

    monkeypatch.setattr(backends_mod, "_http_request_json", _fake_http)
    be.connect(goal="Task 1")
    # Two consecutive fallback Turn-0 sleeps -> logit_bias sent AND backoff advances 0.25s -> 0.5s!
    g0 = be.step_frame(img_lg, 0.0)
    assert g0.mode == "wait" and g0.next_wait_sec == pytest.approx(0.25)
    assert seen_gguf_payloads[0].get("logit_bias") == [[pt.sleep_id, False]]
    assert be.goal_stack == ["Task 1"] and be.completed_goals == []

    g1 = be.step_frame(img_lg, 0.3)
    assert g1.mode == "wait" and g1.next_wait_sec == pytest.approx(0.5)
    assert seen_gguf_payloads[1].get("logit_bias") == [[pt.sleep_id, False]]
    assert be.goal_stack == ["Task 1"] and be.completed_goals == []

    # Action clears forbids_initial_sleep -> next turn omits logit_bias and completes cleanly!
    g2 = be.step_frame(img_lg, 0.8)
    assert g2.mode == "act"
    assert be.silence.forbids_initial_sleep is False

    g3 = be.step_frame(img_lg, 1.1)
    assert "logit_bias" not in seen_gguf_payloads[3]
    assert g3.mode == "sleep" and g3.next_wait_sec == 0.0
    assert be.goal_stack == [] and be.completed_goals == ["Task 1"]

    # send_user_input("Task 2") re-arms forbids_initial_sleep + logit_bias!
    be.send_user_input("Task 2", 2.0)
    assert be.silence.forbids_initial_sleep is True
    g4 = be.step_frame(img_lg, 2.1, force_keyframe=True)
    assert seen_gguf_payloads[4].get("logit_bias") == [[pt.sleep_id, False]]
    assert g4.mode == "wait" and g4.next_wait_sec == pytest.approx(0.25)
    assert be.goal_stack == ["Task 2"] and be.completed_goals == ["Task 1"]

    # 3. SGLangSessionEngine: verify sampling_params.logit_bias + advancing backoff fallback!
    eng = SGLangSessionEngine(
        SGLangConfig(base_url="http://127.0.0.1:30000", grid_hw=(4, 8), sleep_token_id=pt.sleep_id)
    )
    eng.start_session(goal="Task 1", timestamp_s=0.0)
    seen_sgl_payloads: list[dict[str, Any]] = []
    sgl_http_resps = iter([
        {"text": "", "meta_info": {"finish_reason": {"matched": SLEEP_TOKEN}, "prompt_tokens": 90, "completion_tokens": 1}},
        {"text": "", "meta_info": {"finish_reason": {"matched": SLEEP_TOKEN}, "prompt_tokens": 95, "completion_tokens": 1}},
        {"text": f"{SAY_START}On it.", "meta_info": {"finish_reason": {"matched": SAY_END}, "prompt_tokens": 100, "completion_tokens": 4}},
        {"text": "", "meta_info": {"finish_reason": {"matched": SLEEP_TOKEN}, "prompt_tokens": 104, "completion_tokens": 1}},
        {"text": "", "meta_info": {"finish_reason": {"matched": SLEEP_TOKEN}, "prompt_tokens": 115, "completion_tokens": 1}},
    ])

    def _fake_sgl_post(url: str, payload: dict[str, Any], extra_headers: Any = None) -> Tuple[int, bytes]:
        del url, extra_headers
        seen_sgl_payloads.append(dict(payload))
        return 200, json.dumps(next(sgl_http_resps)).encode("utf-8")

    monkeypatch.setattr(eng._http, "post_json", _fake_sgl_post)
    s0 = eng.step(img_lg, 0.0)
    assert s0.mode == "wait" and s0.next_wait_sec == pytest.approx(0.25)
    assert seen_sgl_payloads[0]["sampling_params"].get("logit_bias") == {str(pt.sleep_id): -100}
    assert eng.goal_stack == ["Task 1"] and eng.completed_goals == []

    s1 = eng.step(img_lg, 0.3)
    assert s1.mode == "wait" and s1.next_wait_sec == pytest.approx(0.5)
    assert seen_sgl_payloads[1]["sampling_params"].get("logit_bias") == {str(pt.sleep_id): -100}

    s2 = eng.step(img_lg, 0.8)
    assert s2.mode == "say"
    assert eng.silence.forbids_initial_sleep is False

    s3 = eng.step(img_lg, 0.9)
    assert "logit_bias" not in seen_sgl_payloads[3]["sampling_params"]
    assert s3.mode == "sleep" and s3.next_wait_sec == 0.0
    assert eng.goal_stack == [] and eng.completed_goals == ["Task 1"]

    eng.push_user_input("Task 2", timestamp_s=2.0)
    assert eng.silence.forbids_initial_sleep is True
    s4 = eng.step(img_lg, 2.1, force_keyframe=True)
    assert seen_sgl_payloads[4]["sampling_params"].get("logit_bias") == {str(pt.sleep_id): -100}
    assert s4.mode == "wait" and s4.next_wait_sec == pytest.approx(0.25)
    assert eng.goal_stack == ["Task 2"] and eng.completed_goals == ["Task 1"]

