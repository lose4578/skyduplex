"""A `<tool_call>{json}</tool_call>` (the single-turn Bucket 3 format) leaking into the live stream
is executed like the `<|act|>` it stands for (seen live: 4B-v2 after a long first-tick think)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from skydive.protocol.ir import ActionType, parse_streaming_tool_call
from skydive.protocol.tokens import THINK_END_TOKEN, THINK_START_TOKEN, bind_protocol_tokens
from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner

W, H = 1280, 704


def test_leaked_pyautogui_hotkey_becomes_hotkey() -> None:
    # verbatim from the live run 20261223-125556 (tick 0)
    s = parse_streaming_tool_call('<think>…</think>\n\n<tool_call>{"action": "key", "key": "pyautogui.hotkey([\'cmd\', \'space\'])"}</tool_call>', W, H)
    assert s is not None and s.action_type == ActionType.HOTKEY.value and s.params == {"keys": ["cmd", "space"]}
    assert s.render_action_text(wrap_tags=False) == 'hotkey("cmd+space")'


@pytest.mark.parametrize("payload,atype,params", [
    ('{"action": "key", "key": "enter"}', "key", {"key": "enter"}),
    ('{"action": "key", "key": "cmd+a"}', "hotkey", {"keys": ["cmd", "a"]}),
    ('{"action": "hotkey", "keys": ["cmd", "space"]}', "hotkey", {"keys": ["cmd", "space"]}),
    ('{"action": "type", "text": "你好"}', "type", {"text": "你好"}),
])
def test_keyboard_payloads(payload: str, atype: str, params: dict) -> None:
    s = parse_streaming_tool_call(f"<tool_call>{payload}</tool_call>", W, H)
    assert s is not None and s.action_type == atype and s.params == params


def test_point_payloads_use_the_act_coordinate_convention() -> None:
    c = parse_streaming_tool_call('<tool_call>{"action": "click", "coordinate": [500, 250]}</tool_call>', W, H)
    assert c is not None and c.action_type == "click" and (c.x, c.y) == pytest.approx((0.5, 0.25))
    t = parse_streaming_tool_call('<tool_call>{"action": "type", "coordinate": [621, 767], "text": "hi"}</tool_call>', W, H)
    assert t is not None and t.action_type == "click_and_type" and t.params == {"text": "hi"}
    assert t.render_action_text(wrap_tags=False) == 'click(621,767);type("hi")'
    d = parse_streaming_tool_call('<tool_call>{"action": "drag", "coordinate": [100, 100], "end_coordinate": [300, 400]}</tool_call>', W, H)
    assert d is not None and d.action_type == "drag" and (d.end_x, d.end_y) == pytest.approx((0.3, 0.4))
    lc = parse_streaming_tool_call('<tool_call>{"action": "left_click", "coordinate": [10, 20]}</tool_call>', W, H)
    assert lc is not None and lc.action_type == "click"


@pytest.mark.parametrize("text", [
    '<tool_call>{"action": "click"}</tool_call>',  # no point
    '<tool_call>{"action": "drag", "coordinate": [1, 2]}</tool_call>',  # no end point
    '<tool_call>{"action": "wait"}</tool_call>',  # not a GUI action
    '<tool_call>{"action": "terminate", "status": "success"}</tool_call>',
    '<tool_call>{"action": "key"}</tool_call>',  # no key
    '<tool_call>{"action": "click", "coordinate": [1, 2]',  # unfinished
    '<tool_call>not json</tool_call>',
    'click(1,2)',
])
def test_unusable_payloads_are_ignored(text: str) -> None:
    assert parse_streaming_tool_call(text, W, H) is None


def _toy_tokenizer():  # the scripted-runner harness of tests/test_behavior_fix.py
    spec = importlib.util.spec_from_file_location("_bf", Path(__file__).with_name("test_behavior_fix.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod._ToyTokenizer()


def _run(text: str):
    tok = _toy_tokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    script = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]

    class _ScriptedLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(248320, 16)
            self.step = 0

        def get_input_embeddings(self) -> nn.Module:
            return self.emb

        def forward(self, inputs_embeds, attention_mask, position_ids=None, ple_input_ids=None, past_key_values=None, use_cache=True):
            logits = torch.full((1, inputs_embeds.shape[1], 248320), -10.0, dtype=torch.float32)
            logits[:, -1, script[min(self.step, len(script) - 1)]] = 10.0
            if inputs_embeds.shape[1] == 1:
                self.step += 1
            return type("Out", (), {"logits": logits, "past_key_values": "kv"})()

    runner = StatefulSessionRunner(_ScriptedLM(), tok, pt, config=RunnerConfig(grid_hw=(2, 4), max_uninterrupted_tokens=4096))
    runner.start_session(user_goal="open DingTalk")
    return runner.decode_micro_turn()


def test_runner_turns_a_leaked_tool_call_into_an_action() -> None:
    out = _run(f'{THINK_START_TOKEN}open spotlight{THINK_END_TOKEN}\n\n<tool_call>{{"action": "key", "key": "pyautogui.hotkey([\'cmd\', \'space\'])"}}</tool_call>')
    assert out.stop_reason == "tool_call" and out.mode == "act"
    assert out.parsed_action is not None and out.parsed_action.action_type == "hotkey"
    assert out.parsed_action.params == {"keys": ["cmd", "space"]}


def test_runner_leaves_plain_text_and_bad_tool_calls_alone() -> None:
    out = _run(f'{THINK_START_TOKEN}hm{THINK_END_TOKEN}<tool_call>{{"action": "wait"}}</tool_call>')
    assert out.stop_reason == "eos" and out.mode == "text" and out.parsed_action is None
