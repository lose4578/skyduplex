"""Typing actions get a larger token budget, and an action that never ran is reported as not executed.

Regression for a recorded run: ``click(631,833);type("...")`` needed 30 tokens, was cut at 28, nothing was
executed and nobody (model or user) was told, so the model went on to click Send on an empty box.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, List

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from test_autonomous_sleep_and_think_drop import _ScriptedLM, _StubViT, _ToyTokenizer  # noqa: E402

from skydive.mac.backends import LocalGGUFBackend  # noqa: E402
from skydive.protocol.tokens import ACT_END, ACT_START, bind_protocol_tokens  # noqa: E402
from skydive.runner import RunnerConfig, StatefulSessionRunner  # noqa: E402
from skydive.server.sglang_engine import SGLangConfig, SGLangSessionEngine  # noqa: E402
from skydive.session import StreamSession  # noqa: E402

ACK = "[ack #1: rejected: invalid_action]"
CUT = f'{ACT_START}click(631,833);type("hello'
IMG = Image.fromarray(np.full((64, 128, 3), 60, np.uint8))


def _runner(text: str, *, eos: bool = False, **cfg: Any) -> StatefulSessionRunner:
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    script = tok.encode(text) + ([tok.eos_token_id] if eos else []) + [pt.wait_id]
    return StatefulSessionRunner(
        _ScriptedLM(script), tok, pt, vit=_StubViT(), config=RunnerConfig(grid_hw=(2, 4), **cfg)
    )


def _decode(text: str) -> Any:
    runner = _runner(text)
    runner.start_session(timestamp_sec=0.0, user_goal="Send a message")
    return runner.decode_micro_turn()


def _spy_kv(runner: StatefulSessionRunner) -> List[int]:
    """Collect every token id that enters the live KV, in order."""
    fed: List[int] = []
    orig = runner._forward_chunk

    def spy(token_ids: Any, *args: Any, **kwargs: Any) -> Any:
        fed.extend(int(t) for t in token_ids)
        return orig(token_ids, *args, **kwargs)

    runner._forward_chunk = spy  # type: ignore[method-assign]
    return fed


# --- token budget ---------------------------------------------------------------------------------


@pytest.mark.parametrize("prefix", ["", "click(631,833);"])
def test_typing_action_longer_than_28_tokens_completes(prefix: str) -> None:
    out = _decode(f'{ACT_START}{prefix}type("{"a" * 100}"){ACT_END}')
    assert out.stop_reason == "act_closed"
    assert out.parsed_action is not None
    assert out.parsed_action.params["text"] == "a" * 100


def test_runaway_typing_action_stops_at_the_typing_budget() -> None:
    out = _decode(f'{ACT_START}type("{"a" * 400}')
    assert out.stop_reason == "act_hard_cap"
    assert len(out.generated_ids) == 256


@pytest.mark.parametrize("body", ["x" * 60, "prototype(" + "x" * 60, "click(" + "1" * 60])
def test_other_actions_still_stop_at_28_tokens(body: str) -> None:
    out = _decode(ACT_START + body)
    assert out.stop_reason == "act_hard_cap"
    assert len(out.generated_ids) == 28


# --- the model is told ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "eos"),
    [
        (f'{ACT_START}type("{"a" * 400}', False),  # hit the cap
        (CUT, True),  # model ended the turn inside the block
        (f"{ACT_START}clik(1,2){ACT_END}", False),  # closed, but not a valid action
    ],
)
def test_session_acks_an_action_that_never_ran(text: str, eos: bool) -> None:
    runner = _runner(text, eos=eos)
    sess = StreamSession(runner, goal="Send a message")
    fed = _spy_kv(runner)
    res = sess.step(IMG, timestamp_sec=0.0)
    assert res.mode == "act" and res.action is None
    kv = runner.tokenizer.decode(fed)
    # The block is closed first, so the ack is not read as part of the quoted text.
    assert kv.count(ACT_END) == 1
    assert kv.rstrip("\n").endswith(f"{ACT_END}<0.0 seconds>{ACK}")
    assert "rejected: invalid_action" in runner.guard.recent_ledger_text()


def test_session_does_not_ack_a_valid_action_as_incomplete() -> None:
    runner = _runner(f"{ACT_START}click(500,500){ACT_END}")
    sess = StreamSession(runner, goal="Click")
    fed = _spy_kv(runner)
    assert sess.step(IMG, timestamp_sec=0.0).action is not None
    assert "[ack" not in runner.tokenizer.decode(fed)


def _gguf(monkeypatch: pytest.MonkeyPatch, replies: List[str]) -> LocalGGUFBackend:
    be = LocalGGUFBackend(llama_url="http://127.0.0.1:18080", target_size=(256, 128))
    monkeypatch.setattr(be, "_wait_until_healthy", lambda: None)
    monkeypatch.setattr(be, "_discover_media_marker", lambda: "<__media__>")
    monkeypatch.setattr(be, "_infer_llama_completion", lambda *a, **k: (replies.pop(0), "", 10, 1.0))
    be.connect(goal="Send a message")
    return be


def test_gguf_backend_acks_an_action_that_never_ran(monkeypatch: pytest.MonkeyPatch) -> None:
    be = _gguf(monkeypatch, [CUT, f"{ACT_START}zoom(100,100,300,300){ACT_END}", CUT])
    assert be.step_frame(IMG, 0.0).action is None
    assert be._prompt_history.endswith(f"{CUT}{ACT_END}<0.0 seconds>{ACK}\n")
    # Ack ids stay unique when a zoom follows, and the zoom path reports it too.
    zoom = be.step_frame(IMG, 1.0)
    be.step_zoom((0.1, 0.1, 0.3, 0.3), IMG, 1.0, ack_id=zoom.action_seq)
    assert "[ack #2: zoom_ready" in be._prompt_history
    assert be._prompt_history.endswith(f"{CUT}{ACT_END}<1.0 seconds>[ack #3: rejected: invalid_action]\n")


def test_sglang_engine_acks_an_action_that_never_ran(monkeypatch: pytest.MonkeyPatch) -> None:
    eng = SGLangSessionEngine(SGLangConfig(base_url="http://127.0.0.1:30000", grid_hw=(4, 8)))
    eng.start_session(goal="Send a message", timestamp_s=0.0)
    monkeypatch.setattr(eng, "_call_sglang_generate", lambda **k: (CUT, None, None))
    res = eng.step(IMG, 0.0)
    assert res.action is None
    assert eng._prompt_text.endswith(f"{CUT}{ACT_END}<0.0 seconds>{ACK}\n")
    assert [m["role"] for m in eng._chat_messages[-2:]] == ["assistant", "user"]
    assert ACK in json.dumps(eng._chat_messages[-1])


# --- the user is told -----------------------------------------------------------------------------


def test_console_shows_that_the_action_was_not_executed() -> None:
    from skydive.mac.console_stats import guard_chip
    from skydive.mac.console_ui import outcome_badge
    from skydive.mac.i18n import ZH
    from skydive.mac.recorder import classify_outcome

    status = "rejected: invalid_action"
    outcome = classify_outcome(None, status, False, False)
    assert outcome == "blocked"
    label, colour = outcome_badge(outcome, status)
    assert (label, colour) == ("Not executed · incomplete or invalid action", "bad")
    assert guard_chip(status) == ("Not executed", "bad")
    assert label in ZH and "Not executed" in ZH


def test_agent_reports_an_action_that_never_ran() -> None:
    from test_mac_client import FakeQuartz, _make_solid_image, _MockBackend, _MockCapturer

    from skydive.mac.backends import BackendTurn
    from skydive.mac.client import MacClientConfig, MacDesktopAgent
    from skydive.mac.input_control import MacInputController
    from skydive.mac.permissions import DisplayInfo, PermissionStatus

    display = DisplayInfo(
        display_id=1, origin_x_pt=0.0, origin_y_pt=0.0, width_pt=1440.0, height_pt=900.0,
        pixel_width=2880, pixel_height=1800, scale_factor=2.0, is_main=True,
    )
    body = CUT[len(ACT_START):]
    turn = BackendTurn(
        timestamp_s=0.0, mode="act", stop_reason="act_hard_cap", think="", text=body, raw_text=CUT,
        action=None, action_text=body, action_seq=None, needs_fresh_frame=False, compacted=False,
        vis_tokens_fed=0, vis_tokens_dense=0, kv_len=10, decode_ms=1.0, next_wait_sec=0.0,
    )
    quartz = FakeQuartz()
    logs: List[str] = []
    agent = MacDesktopAgent(
        MacClientConfig(backend="ws", dry_run=False, enable_global_hotkey_monitor=False),
        backend=_MockBackend([turn], []),
        capturer=_MockCapturer([_make_solid_image((50, 50, 50))]),
        controller=MacInputController(display=display, dry_run=False, quartz_module=quartz),
        permission_checker=lambda *, prompt=False: PermissionStatus(
            platform="darwin", screen_recording=True, accessibility=True, input_monitoring=True,
            displays=[display], capture_backend="screencapturekit", input_backend="quartz", warnings=[],
        ),
        sleep_fn=lambda _s: None,
        log_fn=logs.append,
    )
    tel = agent.run(goal="Send a message", max_ticks=1, interactive_stdin=False)[0]
    assert tel.guard_status == "rejected: invalid_action"
    assert tel.dispatched is False
    assert quartz.posted == []
    assert any("not executed" in line for line in logs)
