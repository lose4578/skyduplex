"""Unit tests for Mandatory Real-OS Grounding Gate G1 (`scripts/eval_real_os_grounding.py`)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, List

from PIL import Image
import pytest
import torch
import torch.nn as nn

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "eval_real_os_grounding.py"
_SPEC = importlib.util.spec_from_file_location("eval_real_os_grounding", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
erg = importlib.util.module_from_spec(_SPEC)
sys.modules["eval_real_os_grounding"] = erg
_SPEC.loader.exec_module(erg)

from skydive.perception.vit_wrapper import FrozenStaticPairViT, MockVisualEncoder
from skydive.protocol.tokens import (
    ACT_END,
    ACT_START,
    IMAGE_TOKEN_ID,
    NOTE_END,
    NOTE_START,
    SAY_END,
    SAY_START,
    SLEEP_TOKEN,
    VIDEO_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    WAIT_TOKEN,
    ProtocolTokens,
)


class _DummyTokenizer:
    eos_token_id = 2

    def __init__(self) -> None:
        self._tok2id: dict[str, int] = {
            "<|im_start|>": 10,
            "<|im_end|>": 11,
            "<think>": 12,
            "</think>": 13,
            "<tool_call>": 14,
            "</tool_call>": 15,
            SAY_START: 248077,
            SAY_END: 248078,
            ACT_START: 248079,
            ACT_END: 248080,
            NOTE_START: 248081,
            NOTE_END: 248082,
            WAIT_TOKEN: 248083,
            SLEEP_TOKEN: 248084,
            "\n": 198,
        }
        self._id2tok: dict[int, str] = {v: k for k, v in self._tok2id.items()}
        self._next_id = 100

    def _intern(self, tok: str) -> int:
        if tok not in self._tok2id:
            while self._next_id in self._id2tok:
                self._next_id += 1
            self._tok2id[tok] = self._next_id
            self._id2tok[self._next_id] = tok
            self._next_id += 1
        return self._tok2id[tok]

    def encode(self, text: str, add_special_tokens: bool = False, split_special_tokens: bool = False) -> List[int]:
        if not text:
            return []
        specials = [] if split_special_tokens else sorted(self._tok2id.keys(), key=len, reverse=True)
        out: List[int] = []
        i = 0
        while i < len(text):
            matched = None
            for sp in specials:
                if text.startswith(sp, i):
                    matched = sp
                    break
            if matched is not None:
                out.append(self._tok2id[matched])
                i += len(matched)
            else:
                out.append(self._intern(text[i]))
                i += 1
        return out

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._id2tok.get(int(i), "") for i in ids)


class _ScriptedCausalLM(nn.Module):
    """Minimal mock LM emitting scripted token sequences conditioned on prefill mode / zoom ticks."""

    def __init__(self, tok: _DummyTokenizer, scripted_responses: List[str], hidden_size: int = 64) -> None:
        super().__init__()
        self.tok = tok
        self.vocab_size = 248320
        self.embed = nn.Embedding(self.vocab_size, hidden_size)
        self.scripted_ids: List[List[int]] = [tok.encode(s, add_special_tokens=False) for s in scripted_responses]
        self._resp_idx = 0
        self._pos = 0
        self._decoded_since_prefill = False

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: Any = None,
        ple_input_ids: Any = None,
        past_key_values: Any = None,
        use_cache: bool = True,
    ) -> Any:
        seq_len = int(inputs_embeds.shape[1])
        if seq_len > 1:
            if self._decoded_since_prefill:
                self._resp_idx += 1
                self._decoded_since_prefill = False
            self._pos = 0
        else:
            self._decoded_since_prefill = True

        seq = self.scripted_ids[min(self._resp_idx, len(self.scripted_ids) - 1)]
        if self._pos < len(seq):
            nxt = seq[self._pos]
            self._pos += 1
        else:
            nxt = self.tok.eos_token_id

        logits = torch.full((1, seq_len, self.vocab_size), -10.0, dtype=torch.float32)
        logits[0, -1, nxt] = 20.0
        return type("Out", (), {"logits": logits, "past_key_values": ("dummy_cache", seq_len)})()


def _make_pt() -> ProtocolTokens:
    return ProtocolTokens(
        say_start_id=248077,
        say_end_id=248078,
        act_start_id=248079,
        act_end_id=248080,
        note_start_id=248081,
        note_end_id=248082,
        wait_id=248083,
        sleep_id=248084,
        pad_align_id=198,
        vision_start_id=VISION_START_ID,
        vision_end_id=VISION_END_ID,
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        think_start_id=12,
        think_end_id=13,
        vocab_size=248320,
    )


def test_point_in_polygon_and_bbox_hit() -> None:
    poly = [(0.2, 0.2), (0.4, 0.2), (0.3, 0.4)]
    s_poly = erg.RealOSGroundingSample(
        sample_id="poly_1",
        benchmark="osworld_g",
        instruction="Click triangle",
        orig_width=1920,
        orig_height=1080,
        os_platform="linux",
        ui_type="icon",
        bbox_norm=(0.2, 0.2, 0.4, 0.4),
        polygon_norm=poly,
    )
    assert erg.check_point_hit(s_poly, (0.30, 0.25)) is True
    assert erg.check_point_hit(s_poly, (0.21, 0.39)) is False  # inside bbox, outside triangle!

    s_ref = erg.RealOSGroundingSample(
        sample_id="ref_1",
        benchmark="osworld_g",
        instruction="Missing button",
        orig_width=1920,
        orig_height=1080,
        os_platform="linux",
        ui_type="refusal",
        is_refusal=True,
    )
    assert erg.check_point_hit(s_ref, (0.5, 0.5)) is False


def test_parse_static_tool_call_variants() -> None:
    # Flat B0 OS-Atlas / Jedi format
    p1 = erg.parse_static_tool_call('<tool_call>{"action": "click", "coordinate": [500, 250]}</tool_call>', 1920, 1080)
    assert p1.parsed and p1.strict_tool_call and not p1.is_refusal
    assert p1.pred_xy == pytest.approx((0.5, 0.25))

    # Nested Qwen computer_use format with leading think
    p2 = erg.parse_static_tool_call(
        '<think>\n\n</think>\n\n<tool_call>{"name": "computer_use", "arguments": {"action": "click", "coordinate": [100, 900]}}</tool_call>',
        1920,
        1080,
    )
    assert p2.parsed and p2.strict_tool_call and p2.pred_xy == pytest.approx((0.1, 0.9))

    # Refusal format
    p3 = erg.parse_static_tool_call(
        '<tool_call>{"action": "refuse", "reason": "target_not_found"}</tool_call>',
        1920,
        1080,
    )
    assert p3.parsed and p3.is_refusal and p3.pred_xy is None


def test_end_to_end_3_modes_and_merge_shards(tmp_path: Path) -> None:
    tok = _DummyTokenizer()
    pt = _make_pt()
    vit = FrozenStaticPairViT(MockVisualEncoder(hidden_size=64), model_id="Qwen/Qwen3.5-4B")
    img = Image.new("RGB", (1920, 1080), color=(240, 244, 248))

    s_icon = erg.RealOSGroundingSample(
        sample_id="ssp_1",
        benchmark="screenspot_pro",
        instruction="Filter icon",
        orig_width=1920,
        orig_height=1080,
        os_platform="macos",
        ui_type="icon",
        group="Dev",
        is_icon=True,
        is_tiny_icon=True,
        bbox_norm=(0.48, 0.48, 0.52, 0.52),
        bbox_area_frac=0.0016,
        image=img,
    )
    s_ref = erg.RealOSGroundingSample(
        sample_id="osg_ref_1",
        benchmark="osworld_g",
        instruction="Click nonexistent menu",
        orig_width=1920,
        orig_height=1080,
        os_platform="linux",
        ui_type="refusal",
        is_refusal=True,
        image=img,
    )

    # Scripted responses in exact execution order:
    # Sample 0 (s_icon):
    #   1. static_tool_call -> hit (500, 500)
    #   2. streaming_act -> attempts zoom(400,400,600,600), gets zoom_unavailable, misses with click(100,100)
    #   3. streaming_zoom -> emits zoom(400,400,600,600), gets crop, emits zoom_click(500,500) -> global (0.5, 0.5) HIT!
    # Sample 1 (s_ref):
    #   4. static_tool_call -> refuse HIT
    #   5. streaming_act -> <|say|>I cannot find that menu on screen.<|/say|> HIT (shared with streaming_zoom!)
    scripted = [
        '<tool_call>{"action": "click", "coordinate": [500, 500]}</tool_call>',
        f"{ACT_START}zoom(400,400,600,600){ACT_END}",
        f"{ACT_START}click(100,100){ACT_END}",
        f"{ACT_START}zoom(400,400,600,600){ACT_END}",
        f"{ACT_START}zoom_click(500,500){ACT_END}",
        '<tool_call>{"action": "refuse", "reason": "target_not_found"}</tool_call>',
        f"{SAY_START}I cannot find that menu on screen.{SAY_END}",
    ]
    model = _ScriptedCausalLM(tok, scripted)

    rows_by_mode = erg.run_evaluation(
        model=model,
        tokenizer=tok,
        pt=pt,
        vit=vit,
        samples=[s_icon, s_ref],
        modes=erg.ALL_EVAL_MODES,
        model_family="qwen3_5",
        streaming_effort=None,
        static_effort=None,
        static_prompt_style="b0_trained",
        force_corner_anchors=True,
        progress_every=0,
    )

    report = erg.aggregate_all_results(rows_by_mode, {"checkpoint": "mock"})
    comb = report["combined"]
    assert comb["modes"]["static_tool_call"]["overall_hit_rate"] == 1.0
    assert comb["modes"]["streaming_act"]["overall_hit_rate"] == 0.5  # missed s_icon, hit s_ref
    assert comb["modes"]["streaming_zoom"]["overall_hit_rate"] == 1.0  # post-zoom hit s_icon + hit s_ref!
    assert comb["modes"]["streaming_zoom"]["zoom"]["zoom_trigger_count"] == 1
    assert comb["modes"]["streaming_zoom"]["zoom"]["zoom_bbox_hit_rate"] == 1.0
    assert comb["deltas"]["streaming_minus_static"]["overall_hit_delta"] == -0.5
    assert comb["deltas"]["streaming_zoom_minus_static"]["overall_hit_delta"] == 0.0
    assert comb["deltas"]["zoom_net_gain_vs_streaming"]["overall_hit_delta"] == 0.5

    # Verify shard merge round-trip
    s0 = tmp_path / "shard0.json"
    s1 = tmp_path / "shard1.json"
    s0.write_text(
        json.dumps({"checkpoint": "mock", "predictions_by_mode": {m: [rows[0]] for m, rows in rows_by_mode.items()}}),
        encoding="utf-8",
    )
    s1.write_text(
        json.dumps({"checkpoint": "mock", "predictions_by_mode": {m: [rows[1]] for m, rows in rows_by_mode.items()}}),
        encoding="utf-8",
    )
    merged = erg.merge_shard_predictions([s0, s1], tmp_path / "merged.json")
    assert merged["combined"]["modes"]["streaming_zoom"]["overall_hit_rate"] == 1.0
    assert (tmp_path / "merged.md").is_file()
