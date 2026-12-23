"""Unit tests for strict native-only Qwen thinking & `reasoning_effort` protocol (`src/skydive/protocol/effort.py`).

Verifies:
1. Byte-exact & token-ID + loss-mask parity against Qwen4's `encoding_qwen4.py` (when local weights exist
   under `$SKY_OSS_CKPT/models/Qwen4-35B-A3B-FP8`) across ALL 4 Qwen4-native effort levels (`off`, `low`, `high`, `xhigh`),
   both non-empty and adaptive 0-CoT empty reasoning, and `add_generation_prompt=True`.
2. STRICT NATIVE-ONLY GUARD: `model_family="qwen3_5"` raises `ValueError` on ANY non-None `reasoning_effort`
   across protocol helpers, `SyncCompactor`, and `RunnerConfig`; `patch_qwen35_chat_template_with_effort` does NOT exist.
3. Native `Qwen3.5-4B` (`enable_thinking=True/False`) produces zero `Reasoning effort is set to ...` headers and
   exact `<think>\n...\n</think>\n\n` / `<think>\n\n</think>\n\n` formatting.
4. `SyncCompactor` & `StatefulSessionRunner` preserve Qwen4-native effort headers across 16K compaction + `None` backward compat.
5. `RunnerConfig.for_mode()` metadata/mode presets & `decode_micro_turn()` `reasoning_effort="off"` short-circuit on `qwen4`.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from typing import Any, List

import pytest
import torch

from skydive.protocol import effort as effort_mod
from skydive.protocol.effort import (
    REASONING_EFFORT_INSTRUCTIONS,
    SUPPORTED_REASONING_EFFORTS,
    build_generation_prompt_suffix,
    build_streaming_system_prefix,
    effort_system_message,
    encode_chat_conversation_with_loss_mask,
    encode_think_block_with_loss_mask,
    format_assistant_turn,
    format_effort_system_header,
    format_think_block,
    normalize_reasoning_effort,
    validate_effort_for_model_family,
)
from skydive.protocol.ir import ActionStep, ActionType
from skydive.protocol.tokens import DEFAULT_QWEN_VOCAB_SIZE, bind_protocol_tokens
from skydive.runner.compaction import CompactionConfig, SyncCompactor
from skydive.runner.stateful_runner import (
    GUI_SYSTEM_PROMPT,
    VIDEO_SYSTEM_PROMPT,
    RunnerConfig,
    StatefulSessionRunner,
)


_CKPT_ROOT = Path(os.environ.get("SKY_OSS_CKPT", "./checkpoints"))
QWEN4_DIR = _CKPT_ROOT / "models" / "Qwen4-35B-A3B-FP8"
QWEN35_DIR = _CKPT_ROOT / "models" / "Qwen3.5-4B"


class _MockQwenTokenizer:
    """Deterministic lightweight tokenizer implementing both HF `encode` and Qwen4 `tokenize_segment`."""

    SPECIALS = [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|endoftext|>",
    ]

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.id_to_tok: dict[int, str] = {}
        self.eos_token_id = 151643
        self._register("<|endoftext|>", 151643)
        self._register("<|im_start|>", 248045)
        self._register("<|im_end|>", 248046)
        self._register("<think>", 248068)
        self._register("</think>", 248069)
        self._register("<|vision_start|>", 248053)
        self._register("<|vision_end|>", 248054)
        self._register("<|image_pad|>", 248056)
        self._register("<|video_pad|>", 248057)
        self._register(" ", 220)
        self._register("\n", 198)
        self._next_id = 1000
        self.vocab_size = 248320
        self._added_specials: List[str] = []

    def _register(self, tok: str, tid: int) -> None:
        self.vocab[tok] = tid
        self.id_to_tok[tid] = tok

    def _tok_plain(self, text: str) -> List[int]:
        out: List[int] = []
        for ch in text:
            if ch not in self.vocab:
                self._register(ch, self._next_id)
                self._next_id += 1
            out.append(self.vocab[ch])
        return out

    def tokenize_segment(self, text: str, allow_special: bool = True) -> List[int]:
        if not text:
            return []
        if not allow_special:
            return self._tok_plain(text)
        out: List[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = None
            for sp in self.SPECIALS:
                if text.startswith(sp, i):
                    matched = sp
                    break
            if matched is not None:
                out.append(self.vocab[matched])
                i += len(matched)
            else:
                out.extend(self._tok_plain(text[i]))
                i += 1
        return out

    def encode(self, text: str, add_special_tokens: bool = False, split_special_tokens: bool = False) -> List[int]:
        return self.tokenize_segment(text, allow_special=not split_special_tokens)

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        toks = [self.id_to_tok.get(int(i), "") for i in ids]
        if skip_special_tokens:
            toks = [t for t in toks if t not in self.SPECIALS]
        return "".join(toks)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab.get(tok, -1)

    def add_special_tokens(self, mapping: dict[str, Any]) -> int:
        added = 0
        for tok in mapping.get("additional_special_tokens", []):
            if tok not in self.vocab:
                tid = 248077 + len(self._added_specials)
                self._register(tok, tid)
                self._added_specials.append(tok)
                if tok not in self.SPECIALS:
                    self.SPECIALS.append(tok)
                added += 1
        return added

    def __len__(self) -> int:
        return 248077 + len(self._added_specials)


def _load_qwen4_encoder_module() -> Any:
    enc_path = QWEN4_DIR / "encoding_qwen4.py"
    if not enc_path.is_file():
        pytest.skip(f"Local Qwen4 encoding_qwen4.py not found at {enc_path}")
    spec = importlib.util.spec_from_file_location("encoding_qwen4_ref", str(enc_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4_ref"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_normalize_reasoning_effort_matches_qwen4_mapping() -> None:
    assert normalize_reasoning_effort(None, None) == "high"
    assert normalize_reasoning_effort("off", None) == "off"
    assert normalize_reasoning_effort("low", None) == "low"
    assert normalize_reasoning_effort("high", None) == "high"
    assert normalize_reasoning_effort("xhigh", None) == "xhigh"
    assert normalize_reasoning_effort(None, False) == "off"
    assert normalize_reasoning_effort("off", False) == "off"
    assert normalize_reasoning_effort(None, True) == "high"
    for bad in [(False, "low"), (False, "high"), (False, "xhigh"), (True, "off")]:
        with pytest.raises(ValueError):
            normalize_reasoning_effort(bad[1], bad[0])
    with pytest.raises(ValueError):
        normalize_reasoning_effort("ultra")


@pytest.mark.parametrize("effort", ["off", "low", "high", "xhigh"])
@pytest.mark.parametrize("reasoning", ["", "I see the Submit button at top-right."])
def test_exact_token_id_and_loss_mask_parity_with_encoding_qwen4(effort: str, reasoning: str) -> None:
    """Verify 100% byte, token-ID, and label/loss-mask parity vs official `encoding_qwen4.py`."""
    q4_mod = _load_qwen4_encoder_module()
    tok = _MockQwenTokenizer()
    enc = q4_mod.Qwen4ChatEncoder(tok)

    messages = [
        {"role": "system", "content": "You are Skydive, a desktop GUI agent."},
        {"role": "user", "content": "Click Submit."},
        {
            "role": "assistant",
            "reasoning_content": reasoning,
            "content": '{"action": "click", "point": [500, 300]}',
        },
    ]

    ref_ids, ref_labels = enc.render_tokens_and_labels(
        messages,
        reasoning_effort=effort,
        add_generation_prompt=False,
    )
    ref_weights = [1.0 if lb != q4_mod.IGNORE_INDEX else 0.0 for lb in ref_labels]

    got_ids, got_weights = encode_chat_conversation_with_loss_mask(
        tok,
        messages,
        reasoning_effort=effort,  # type: ignore[arg-type]
        model_family="qwen4",
        add_generation_prompt=False,
    )
    assert got_ids == ref_ids, f"Token ID mismatch for effort={effort}, reasoning={reasoning!r}"
    assert got_weights == ref_weights, f"Loss mask mismatch for effort={effort}, reasoning={reasoning!r}"

    # Verify generation prompt parity too
    prompt_msgs = messages[:2]
    ref_gen_str = enc.render_string(prompt_msgs, reasoning_effort=effort, add_generation_prompt=True)
    ref_gen_ids = enc.render_tokens(prompt_msgs, reasoning_effort=effort, add_generation_prompt=True)
    got_gen_ids, got_gen_w = encode_chat_conversation_with_loss_mask(
        tok,
        prompt_msgs,
        reasoning_effort=effort,  # type: ignore[arg-type]
        model_family="qwen4",
        add_generation_prompt=True,
    )
    assert got_gen_ids == ref_gen_ids
    assert all(w == 0.0 for w in got_gen_w)
    assert ref_gen_str.startswith(format_effort_system_header(effort))  # type: ignore[arg-type]
    assert ref_gen_str.endswith(build_generation_prompt_suffix(effort, model_family="qwen4"))  # type: ignore[arg-type]


@pytest.mark.parametrize("effort", ["off", "low", "high", "xhigh"])
def test_exact_real_qwen4_tokenizer_parity(effort: str) -> None:
    """Verify byte & token-ID parity with the REAL `Qwen4-35B-A3B-FP8` tokenizer on disk."""
    if not (QWEN4_DIR / "tokenizer.json").is_file() and not (QWEN4_DIR / "tokenizer-compat").is_dir():
        pytest.skip("Local Qwen4 tokenizer not found")
    from transformers import AutoTokenizer

    q4_mod = _load_qwen4_encoder_module()
    tok = AutoTokenizer.from_pretrained(str(QWEN4_DIR), trust_remote_code=True)
    enc = q4_mod.Qwen4ChatEncoder(tok)

    messages = [
        {"role": "system", "content": "You are Skydive."},
        {"role": "user", "content": "Archive EM-3."},
        {"role": "assistant", "reasoning_content": "", "content": '{"action":"click","point":[796,370]}'},
    ]
    ref_ids, ref_labels = enc.render_tokens_and_labels(messages, reasoning_effort=effort)
    ref_weights = [1.0 if lb != q4_mod.IGNORE_INDEX else 0.0 for lb in ref_labels]

    got_ids, got_weights = encode_chat_conversation_with_loss_mask(
        tok,
        messages,
        reasoning_effort=effort,  # type: ignore[arg-type]
        model_family="qwen4",
    )
    assert got_ids == ref_ids
    assert got_weights == ref_weights

    # Specifically verify `</think>` loss mask semantics: 0.0 on off+empty, 1.0 on low/high/xhigh+empty!
    think_close_id = tok.encode("</think>", add_special_tokens=False)[0]
    tc_idx = got_ids.index(think_close_id)
    if effort == "off":
        assert got_weights[tc_idx] == 0.0
    else:
        assert got_weights[tc_idx] == 1.0


@pytest.mark.parametrize("effort", ["off", "low", "high", "xhigh"])
def test_qwen35_forbids_non_native_reasoning_effort_everywhere(effort: str) -> None:
    """Strict native-only guard: Qwen3.5-4B MUST reject any non-None reasoning_effort."""
    assert not hasattr(effort_mod, "patch_qwen35_chat_template_with_effort")

    tok = _MockQwenTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=tok.vocab_size)
    compactor = SyncCompactor(CompactionConfig())
    dummy_kf = torch.zeros((4, 8, 16), dtype=torch.float32)

    with pytest.raises(ValueError, match="FORBIDDEN"):
        validate_effort_for_model_family(effort, "qwen3_5")
    with pytest.raises(ValueError, match="FORBIDDEN"):
        build_streaming_system_prefix("You are Skydive.", effort, model_family="qwen3_5")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="FORBIDDEN"):
        build_generation_prompt_suffix(effort, model_family="qwen3_5")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="FORBIDDEN"):
        encode_think_block_with_loss_mask(tok, "plan", reasoning_effort=effort, model_family="qwen3_5")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="FORBIDDEN"):
        encode_chat_conversation_with_loss_mask(
            tok,
            [{"role": "user", "content": "hi"}],
            reasoning_effort=effort,  # type: ignore[arg-type]
            model_family="qwen3_5",
        )
    with pytest.raises(ValueError, match="FORBIDDEN"):
        RunnerConfig(model_family="qwen3_5", reasoning_effort=effort)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="FORBIDDEN"):
        compactor.build_prefix(
            system_prompt="You are Skydive.",
            goal_stack=["Click Submit"],
            ledger_entries=[],
            note_text="Started.",
            latest_keyframe_embeds=dummy_kf,
            timestamp_sec=1.0,
            tokenizer=tok,
            protocol_tokens=pt,
            reasoning_effort=effort,  # type: ignore[arg-type]
            model_family="qwen3_5",
        )


def test_qwen35_native_enable_thinking_has_zero_effort_headers() -> None:
    tok = _MockQwenTokenizer()
    msgs = [
        {"role": "system", "content": "You are Skydive."},
        {"role": "user", "content": "Click Save."},
        {"role": "assistant", "reasoning_content": "Locate Save button.", "content": '{"action":"click"}'},
    ]
    ids_on, w_on = encode_chat_conversation_with_loss_mask(
        tok, msgs, enable_thinking=True, model_family="qwen3_5", add_generation_prompt=False
    )
    dec_on = tok.decode(ids_on)
    assert "Reasoning effort is set to" not in dec_on
    assert "<think>\nLocate Save button.\n</think>\n\n" in dec_on
    assert any(w == 1.0 for w in w_on)

    ids_gen_off, w_gen_off = encode_chat_conversation_with_loss_mask(
        tok, msgs[:2], enable_thinking=False, model_family="qwen3_5", add_generation_prompt=True
    )
    dec_off = tok.decode(ids_gen_off)
    assert "Reasoning effort is set to" not in dec_off
    assert dec_off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert all(w == 0.0 for w in w_gen_off)


def test_compaction_and_runner_preserve_effort_header_and_backward_compat() -> None:
    tok = _MockQwenTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=tok.vocab_size)
    compactor = SyncCompactor(CompactionConfig())
    dummy_kf = torch.zeros((4, 8, 16), dtype=torch.float32)

    # Legacy / Qwen3.5 `reasoning_effort=None` must NOT inject an effort header
    pref_none = compactor.build_prefix(
        system_prompt="You are Skydive.",
        goal_stack=["Click Submit"],
        ledger_entries=[],
        note_text="Started.",
        latest_keyframe_embeds=dummy_kf,
        timestamp_sec=1.0,
        tokenizer=tok,
        protocol_tokens=pt,
        reasoning_effort=None,
        model_family="qwen3_5",
    )
    dec_none = tok.decode(pref_none.token_ids[:40])
    assert "Reasoning effort is set to" not in dec_none
    assert dec_none.startswith("You are Skydive.\n")

    # Active Qwen4 `reasoning_effort` MUST appear at token 0 before Section 1 after 16K compaction
    for effort in SUPPORTED_REASONING_EFFORTS:
        pref = compactor.build_prefix(
            system_prompt="You are Skydive.",
            goal_stack=["Click Submit"],
            ledger_entries=[],
            note_text="Started.",
            latest_keyframe_embeds=dummy_kf,
            timestamp_sec=1.0,
            tokenizer=tok,
            protocol_tokens=pt,
            reasoning_effort=effort,
            model_family="qwen4",
        )
        hdr = format_effort_system_header(effort)
        hdr_ids = tok.encode(hdr, add_special_tokens=False)
        assert pref.token_ids[: len(hdr_ids)] == hdr_ids
        assert build_streaming_system_prefix("You are Skydive.", effort, model_family="qwen4").startswith(hdr)
        # Idempotent if caller already prefixed the header
        assert build_streaming_system_prefix(hdr + "You are Skydive.", effort, model_family="qwen4") == (
            hdr + "You are Skydive.\n"
        )


def test_format_helpers_for_qwen4_and_qwen35() -> None:
    assert effort_system_message("high") == {"role": "system", "content": REASONING_EFFORT_INSTRUCTIONS["high"]}
    assert format_think_block("", model_family="qwen4") == "<think></think>"
    assert format_think_block("check modal", model_family="qwen4") == "<think>check modal</think>"
    assert format_think_block("", model_family="qwen3_5") == "<think>\n\n</think>\n\n"
    assert format_think_block("check modal", model_family="qwen3_5") == "<think>\ncheck modal\n</think>\n\n"
    assert format_assistant_turn("plan", '{"action":"click"}', model_family="qwen4") == (
        '<think>plan</think>{"action":"click"}'
    )
    tok = _MockQwenTokenizer()
    t_ids_off, t_w_off = encode_think_block_with_loss_mask(tok, "", reasoning_effort="off", model_family="qwen4")
    t_ids_hi, t_w_hi = encode_think_block_with_loss_mask(tok, "", reasoning_effort="high", model_family="qwen4")
    assert t_ids_off == t_ids_hi
    assert t_w_off == [0.0, 0.0]
    assert t_w_hi == [0.0, 1.0]


def test_runner_config_for_mode_metadata_and_qwen4_reconciliation() -> None:
    # __post_init__ reconciles is_qwen4 <-> model_family
    c_q4a = RunnerConfig(is_qwen4=True)
    assert c_q4a.is_qwen4 is True and c_q4a.model_family == "qwen4"
    c_q4b = RunnerConfig(model_family="qwen4")
    assert c_q4b.is_qwen4 is True and c_q4b.model_family == "qwen4"

    # GUI mode presets (grid_hw=None -> dynamic native aspect ratio via smart_resize_128x32)
    gui_def = RunnerConfig.for_mode("gui")
    assert gui_def.mode == "gui"
    assert gui_def.grid_hw is None
    assert gui_def.system_prompt == GUI_SYSTEM_PROMPT
    assert gui_def.gate_config.tau_sem_floor == pytest.approx(0.0274)
    assert gui_def.gate_config.fps == pytest.approx(30.0)
    assert gui_def.max_uninterrupted_tokens == 512

    gui_hi = RunnerConfig.for_mode("gui", model_family="qwen4", reasoning_effort="high")
    gui_xhi = RunnerConfig.for_mode("gui", model_family="qwen4", reasoning_effort="xhigh")
    assert gui_hi.max_uninterrupted_tokens == 768
    assert gui_xhi.max_uninterrupted_tokens == 1536

    # Video mode presets (grid_hw=None -> dynamic low_res aspect ratio)
    vid = RunnerConfig.for_mode("video")
    assert vid.mode == "video"
    assert vid.grid_hw is None
    assert vid.system_prompt == VIDEO_SYSTEM_PROMPT
    assert vid.gate_config.tau_sem_floor == pytest.approx(0.0274)
    assert vid.gate_config.fps == pytest.approx(2.0)
    assert vid.compaction_config.max_stale_keyframes == 0
    assert vid.compaction_config.compact_on_goal_switch_after_stale == 0
    assert vid.max_uninterrupted_tokens == 32

    # Metadata dict (from skyduplex_config.json) applied before explicit overrides
    metadata = {
        "model_family": "qwen4",
        "mrope_mode": "full_canvas",
        "coord_config": {"coord_format": "0-999", "coord_order": "yx"},
        "gate_config": {"tau_sem_floor": 0.031, "keyframe_dirty_ratio": 0.30},
        "default_reasoning_effort": "high",
        "modes": {
            "gui": {
                "grid_hw": [25, 40],
                "system_prompt": "Custom GUI prompt",
                "fps": 15.0,
            }
        },
    }
    cfg_meta = RunnerConfig.for_mode("gui", metadata=metadata, max_uninterrupted_tokens=96)
    assert cfg_meta.model_family == "qwen4" and cfg_meta.is_qwen4 is True
    assert cfg_meta.reasoning_effort == "high"
    assert cfg_meta.grid_hw == (25, 40)
    assert cfg_meta.system_prompt == "Custom GUI prompt"
    assert cfg_meta.gate_config.tau_sem_floor == pytest.approx(0.031)
    assert cfg_meta.gate_config.keyframe_dirty_ratio == pytest.approx(0.30)
    assert cfg_meta.gate_config.fps == pytest.approx(15.0)
    assert cfg_meta.coord_config.coord_format.value == "0-999"
    assert cfg_meta.coord_config.coord_order.value == "yx"
    assert cfg_meta.max_uninterrupted_tokens == 96  # explicit override wins!


class _EffortDecodeMockOutput:
    def __init__(self, logits: torch.Tensor, past_key_values: Any) -> None:
        self.logits = logits
        self.past_key_values = past_key_values


class _EffortDecodeMockLM(torch.nn.Module):
    """Minimal scripted LM verifying `reasoning_effort='off'` short-circuit & `<|wait|>` non-wrapping."""

    def __init__(self, vocab_size: int = DEFAULT_QWEN_VOCAB_SIZE, hidden_dim: int = 8) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden_dim)
        self.lm_head = torch.nn.Linear(hidden_dim, vocab_size, bias=False)
        self.scripted_next: List[int] = []
        self._ptr = 0

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embed

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: Any = None,
        use_cache: bool = True,
    ) -> _EffortDecodeMockOutput:
        b, l, _ = inputs_embeds.shape
        logits = torch.full((b, l, self.embed.num_embeddings), -10.0, device=inputs_embeds.device)
        if self.scripted_next and self._ptr < len(self.scripted_next):
            nxt = self.scripted_next[self._ptr]
            self._ptr += 1
            logits[:, -1, nxt] = 10.0
        prev_len = int(past_key_values) if past_key_values is not None else 0
        return _EffortDecodeMockOutput(logits=logits, past_key_values=prev_len + l)


def test_decode_micro_turn_reasoning_effort_off_short_circuits_think_without_wrapping_wait() -> None:
    tok = _MockQwenTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=tok.vocab_size)
    model = _EffortDecodeMockLM(vocab_size=tok.vocab_size)
    cfg = RunnerConfig.for_mode(
        "gui",
        reasoning_effort="off",
        model_family="qwen4",
        grid_hw=(4, 8),
    )
    expected_think = "<think></think>"
    runner = StatefulSessionRunner(model, tok, pt, config=cfg)
    runner.start_session(initial_frame_embeds=torch.zeros((4, 8, 8)), timestamp_sec=0.0, user_goal="Click OK")

    # 1. Bare <|wait|> must NEVER be wrapped in <think>
    assert runner.last_logits is not None
    runner.last_logits = torch.full_like(runner.last_logits, -10.0)
    runner.last_logits[:, pt.wait_id] = 10.0
    model.scripted_next = []
    model._ptr = 0
    out_wait = runner.decode_micro_turn()
    assert out_wait.stop_reason == "wait"
    assert out_wait.generated_ids == [pt.wait_id]
    assert "<think>" not in out_wait.generated_text

    # 2. If model emits <think> while reasoning_effort="off", runner immediately injects empty close
    #    and advances cleanly into <|act|> without leaking any thinking tokens!
    act_str = ActionStep(action_type=ActionType.CLICK, width=256, height=128, x=0.5, y=0.5).render_action_text()
    act_ids = tok.encode(act_str, add_special_tokens=False)
    assert pt.think_start_id is not None
    # Initial logits predict <think>; forward([<think>]) returns logits (unused because close_ids injected);
    # forward(close_ids) returns act_ids[0], then each subsequent single-token forward returns act_ids[k].
    runner.last_logits = torch.full_like(runner.last_logits, -10.0)
    runner.last_logits[:, pt.think_start_id] = 10.0
    model.scripted_next = [tok.vocab["x"]] + act_ids  # "x" would have leaked as thought if not short-circuited!
    model._ptr = 0

    out_act = runner.decode_micro_turn()
    assert out_act.stop_reason == "act_closed"
    assert out_act.mode == "act"
    assert out_act.parsed_action is not None
    assert out_act.parsed_action.action_type == "click"
    assert out_act.generated_text.startswith(expected_think + act_str)
    assert runner.open_block is None
