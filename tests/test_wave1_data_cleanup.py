"""Unit tests for Wave-1 data cleanup & 7-invariant lint suite (`#73`–`#77`).

Covers:
  1. `skydive.datasets.agentnet` P1-29/30 fixes (`moveto+dragto`, degenerate drag rejection,
     `moveto+scroll`, `moveto+hscroll+scroll`, `write+press('enter')`, `press('backspace')+write`
     unrepresentable multi-op drop, `triple_click`/`middle_click`, `norm_end_x/y` preservation).
  2. `scripts/inject_corner_anchors_cache.py` P1-25 remapping of `extra["decision_targets"]`.
  3. `scripts/repair_agentnet_cache_labels.py` end-to-end 0-GPU repair (drag + scroll repaired,
     multi-op dropped, `CachedSample.validate()` & 7-invariant linter PASS).
  4. `scripts/clean_wave1_caches.py` + `scripts/lint_training_caches.py` on ALL 7 invariants:
     - `F-P1-8` (`z2_dense_ocr` random Turn-0 masked)
     - `G-02A` (Qwen4 `effort="off"` non-empty `<think>` -> native `low`)
     - `C-P1-13` (literal protocol token inside `<think>` re-encoded + downstream mod-4 intact)
     - `F-P1-6` (legacy system prompt -> `DEFAULT_GUI_SYSTEM_PROMPT` + mod-4 intact)
     - `F-P0-4` (S4 dummy `[Action Receipt Ledger]` / `(no prior actions)` -> `(none)`)
     - `F-P0-2/3` (occluded rejected click, legacy S3 `click(500,550)`, S1 zero-vis blind retry)
     - `>16K` clean visual-span-safe trimming (`n_vs == n_ve`, mod-4, exact `visual_embeds`/`quad_coords`)
     - `P1-25` (`decision_targets[i]["prefix_end_idx"]` remapped after corner injection + cleanup)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import pytest
import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from skydive.cache.schema import (
    CacheKeySpec,
    CacheSampleMeta,
    CacheShardReader,
    CacheShardWriter,
    CachedSample,
    ThinkSpan,
)
from skydive.datasets.agentnet import (
    _build_single_turn_sample,
    _parse_step_action,
    format_tool_call_response,
)
from skydive.protocol.mrope import compute_sparse_mrope_positions
from skydive.protocol.rendering import DEFAULT_GUI_SYSTEM_PROMPT
from skydive.protocol.tokens import (
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
)

import clean_wave1_caches as cwc
import inject_corner_anchors_cache as icac
import lint_training_caches as ltc
import repair_agentnet_cache_labels as racl


# ---------------------------------------------------------------------------
# Lightweight deterministic mock tokenizer with exact Qwen3.5 / Qwen4 special IDs
# ---------------------------------------------------------------------------
class _MockQwenTokenizer:
    """Fast local byte/special-token tokenizer sharing exact Qwen3.5/Qwen4 special IDs."""

    SPECIALS: Dict[str, int] = {
        "<|im_start|>": 248045,
        "<|im_end|>": 248046,
        "<|vision_start|>": VISION_START_ID,
        "<|vision_end|>": VISION_END_ID,
        "<|image_pad|>": IMAGE_TOKEN_ID,
        "<|video_pad|>": VIDEO_TOKEN_ID,
        "<tool_call>": 248058,
        "</tool_call>": 248059,
        "<think>": 248068,
        "</think>": 248069,
        "<|say|>": 248077,
        "<|/say|>": 248078,
        "<|act|>": 248079,
        "<|/act|>": 248080,
        "<note>": 248081,
        "</note>": 248082,
        "<|wait|>": 248083,
        "<|sleep|>": 248084,
    }

    def __init__(self) -> None:
        self._str_to_id: Dict[str, int] = dict(self.SPECIALS)
        self._id_to_str: Dict[int, str] = {v: k for k, v in self.SPECIALS.items()}
        self._str_to_id["\n"] = 198
        self._id_to_str[198] = "\n"
        for b in range(256):
            ch = chr(b)
            if ch == "\n":
                continue
            tid = 1000 + b
            self._str_to_id[ch] = tid
            self._id_to_str[tid] = ch
        self._sorted_specials = sorted(self.SPECIALS.keys(), key=len, reverse=True)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        out: List[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for sp in self._sorted_specials:
                if text.startswith(sp, i):
                    out.append(self.SPECIALS[sp])
                    i += len(sp)
                    matched = True
                    break
            if matched:
                continue
            ch = text[i]
            if ch in self._str_to_id:
                out.append(self._str_to_id[ch])
            else:
                out.append(1000 + (ord(ch) % 256))
            i += 1
        return out

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        parts: List[str] = []
        for tid in ids:
            if skip_special_tokens and tid in self.SPECIALS.values():
                continue
            parts.append(self._id_to_str.get(int(tid), ""))
        return "".join(parts)


def _make_streaming_sample(
    tok: _MockQwenTokenizer,
    *,
    sample_id: str,
    bucket: str,
    scenario_type: str,
    prefix_text: str,
    ticks: List[Tuple[str, List[Tuple[int, int]], str, float]],
    grid_hw: Tuple[int, int] = (2, 8),
    is_s3_fork: bool = False,
    s3_fork_offsets: List[int] | None = None,
    extra: Dict[str, Any] | None = None,
    d_llm: int = 16,
) -> CachedSample:
    """Build a valid mod-4 aligned streaming CachedSample from `(ts_tag, quads, post_text, post_lw)` ticks."""
    ids: List[int] = []
    lw: List[float] = []
    vis_coords: List[Tuple[int, int]] = []
    quad_coords: List[Tuple[int, int]] = []
    think_spans: List[ThinkSpan] = []

    pre_ids = tok.encode(prefix_text)
    ids.extend(pre_ids)
    lw.extend([0.0] * len(pre_ids))

    for t_idx, (ts_tag, quads, post_text, post_lw) in enumerate(ticks):
        if quads:
            ts_ids = tok.encode(ts_tag)
            needed_pad = (3 - ((len(ids) + len(ts_ids)) % 4)) % 4
            ids.extend([198] * needed_pad)
            lw.extend([0.0] * needed_pad)
            ids.extend(ts_ids)
            lw.extend([0.0] * len(ts_ids))
            ids.append(VISION_START_ID)
            lw.append(0.0)
            for qh, qw0 in quads:
                quad_coords.append((qh, qw0))
                for off in range(4):
                    ids.append(VIDEO_TOKEN_ID)
                    lw.append(0.0)
                    vis_coords.append((qh, qw0 + off))
            ids.append(VISION_END_ID)
            lw.append(0.0)

        if post_text:
            seg_start = len(ids)
            p_ids = tok.encode(post_text)
            ids.extend(p_ids)
            # Mark `[ack #...]` segments unsupervised automatically
            if "[ack #" in post_text and "<|act|>" not in post_text and "<think>" not in post_text:
                lw.extend([0.0] * len(p_ids))
            else:
                lw.extend([post_lw] * len(p_ids))
            # Track `<think>...</think>` spans
            k = 0
            while k < len(p_ids):
                if p_ids[k] == 248068:
                    k_en = k + 1
                    while k_en < len(p_ids) and p_ids[k_en] != 248069:
                        k_en += 1
                    if k_en < len(p_ids):
                        think_spans.append(
                            ThinkSpan(
                                start=seg_start + k,
                                end=seg_start + k_en + 1,
                                step_idx=t_idx,
                                is_s3_exempt=is_s3_fork,
                                content_start=seg_start + k + 1,
                                content_end=seg_start + k_en,
                            )
                        )
                        k = k_en + 1
                        continue
                k += 1

    s3_indices = list(s3_fork_offsets or [])
    for idx in s3_indices:
        lw[idx] = 0.20

    mrope = compute_sparse_mrope_positions(
        input_ids=ids,
        visual_coords=vis_coords if vis_coords else None,
        grid_hw=grid_hw,
        mode="full_canvas",
    )
    vis_embeds = torch.randn((len(vis_coords), d_llm), dtype=torch.bfloat16)
    quad_t = (
        torch.tensor(quad_coords, dtype=torch.int32)
        if quad_coords
        else torch.empty((0, 2), dtype=torch.int32)
    )
    meta = CacheSampleMeta(
        sample_id=sample_id,
        bucket=bucket,
        scenario_type=scenario_type,
        is_s3_fork=is_s3_fork,
        think_spans=think_spans,
        s3_fork_token_indices=s3_indices,
        extra=dict(extra or {}),
    )
    rec = CachedSample(
        visual_embeds=vis_embeds,
        quad_coords=quad_t,
        input_ids=torch.tensor(ids, dtype=torch.int64),
        position_ids=mrope.position_ids.to(dtype=torch.int64),
        loss_weights=torch.tensor(lw, dtype=torch.float32),
        ple_input_ids=mrope.ple_input_ids.to(dtype=torch.int64),
        meta=meta,
    )
    if not is_s3_fork or s3_indices:
        rec.validate(strict_s3_weights=True)
    return rec


# ---------------------------------------------------------------------------
# 1. AgentNet P1-29 / P1-30 parser & formatter unit tests
# ---------------------------------------------------------------------------
def test_agentnet_parser_drag_scroll_enter_and_multi_op_rejection() -> None:
    # moveTo + dragTo -> lossless drag with BOTH coordinate & end_coordinate
    ir_drag = _parse_step_action(
        {"code": "pyautogui.moveTo(x=0.1, y=0.2); pyautogui.dragTo(x=0.8, y=0.9, button='left')"}
    )
    assert ir_drag["action_type"] == "drag"
    assert ir_drag["norm_x"] == pytest.approx(0.1)
    assert ir_drag["norm_y"] == pytest.approx(0.2)
    assert ir_drag["norm_end_x"] == pytest.approx(0.8)
    assert ir_drag["norm_end_y"] == pytest.approx(0.9)
    tc_drag = format_tool_call_response(ir_drag, coord_format="0-1000")
    obj_drag = json.loads(tc_drag[len("<tool_call>") : -len("</tool_call>")])
    assert obj_drag == {"action": "drag", "coordinate": [100, 200], "end_coordinate": [800, 900]}

    # Degenerate dragTo without start point -> rejected as "other", AND formatter raises ValueError
    ir_bad_drag = _parse_step_action({"code": "pyautogui.dragTo(x=0.8, y=0.9)"})
    assert ir_bad_drag["action_type"] == "other"
    assert ir_bad_drag["params"]["unrepresentable_reason"] == "drag_missing_end_coordinate"
    with pytest.raises(ValueError, match="missing start/end coordinates"):
        format_tool_call_response({"action_type": "drag", "norm_x": 0.1, "norm_y": 0.2, "params": {}})

    # moveTo + scroll -> scroll preserving cursor coordinate & delta
    ir_scroll = _parse_step_action({"code": "pyautogui.moveTo(0.4, 0.6); pyautogui.scroll(-5)"})
    assert ir_scroll["action_type"] == "scroll"
    tc_scroll = format_tool_call_response(ir_scroll, coord_format="0-1000")
    obj_scroll = json.loads(tc_scroll[len("<tool_call>") : -len("</tool_call>")])
    assert obj_scroll == {"action": "scroll", "coordinate": [400, 600], "delta": -5.0}

    # moveTo + hscroll + scroll -> accumulates BOTH dx and delta
    ir_hscroll = _parse_step_action(
        {"code": "pyautogui.moveTo(0.5, 0.5); pyautogui.hscroll(3); pyautogui.scroll(-2)"}
    )
    assert ir_hscroll["action_type"] == "scroll"
    obj_hscroll = json.loads(
        format_tool_call_response(ir_hscroll, coord_format="0-1000")[len("<tool_call>") : -len("</tool_call>")]
    )
    assert obj_hscroll == {"action": "scroll", "coordinate": [500, 500], "delta": -2.0, "dx": 3.0}

    # write + press('enter') -> type with press_enter=True
    ir_enter = _parse_step_action({"code": "pyautogui.write('hello world'); pyautogui.press('enter')"})
    assert ir_enter["action_type"] == "type"
    obj_enter = json.loads(
        format_tool_call_response(ir_enter, coord_format="0-1000")[len("<tool_call>") : -len("</tool_call>")]
    )
    assert obj_enter == {"action": "type", "text": "hello world", "press_enter": True}

    # press('backspace') + write('abc') -> unrepresentable multi-op MUST be rejected as "other"
    ir_multi = _parse_step_action({"code": "pyautogui.press('backspace'); pyautogui.write('abc')"})
    assert ir_multi["action_type"] == "other"
    assert ir_multi["params"]["unrepresentable_reason"] == "multi_op_sequence"

    # triple_click & middle_click
    assert _parse_step_action({"code": "pyautogui.tripleClick(0.2, 0.3)"})["action_type"] == "triple_click"
    assert _parse_step_action({"code": "pyautogui.middleClick(0.2, 0.3)"})["action_type"] == "middle_click"

    # _build_single_turn_sample preserves norm_end_x/y inside rec["ir"]
    built = _build_single_turn_sample(
        sample_id="s_drag",
        task_id="t1",
        instruction="Drag slider",
        image_relpath="images/a.png",
        width=1920,
        height=1080,
        action_ir=ir_drag,
        coord_format="0-1000",
    )
    assert built["ir"]["norm_end_x"] == pytest.approx(0.8)
    assert built["ir"]["norm_end_y"] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# 2. Corner anchor injection P1-25 decision_targets remapping
# ---------------------------------------------------------------------------
def test_inject_corner_anchors_remaps_decision_targets() -> None:
    tok = _MockQwenTokenizer()
    full_quads = [(0, 0), (0, 4), (1, 0), (1, 4)]
    sparse_quads_no_corners = [(0, 4)]  # missing (0,0) and (1,4) -> injects +8 video_pad tokens!
    rec = _make_streaming_sample(
        tok,
        sample_id="dt_remap_01",
        bucket="bucket1_farm",
        scenario_type="regular",
        prefix_text=f"{DEFAULT_GUI_SYSTEM_PROMPT}\nUser: Click button.\n",
        ticks=[
            ("<0.0 seconds>", full_quads, "<|wait|>", 1.0),
            ("<0.5 seconds>", sparse_quads_no_corners, "<think></think><|act|>click(250,300)<|/act|>", 1.0),
        ],
        grid_hw=(2, 8),
    )
    orig_ids = rec.input_ids.tolist()
    orig_think = orig_ids.index(248068)
    rec.meta.extra["decision_targets"] = [
        {"step_idx": 0, "action_type": "click", "target_point_norm": [0.25, 0.30], "prefix_end_idx": orig_think}
    ]

    injected, stats = icac.inject_corners_into_sample(rec, default_grid_hw=(2, 8))
    assert stats["corners_added"] == 2
    new_p = injected.meta.extra["decision_targets"][0]["prefix_end_idx"]
    assert new_p == orig_think + 8
    assert int(injected.input_ids[new_p].item()) == 248068
    assert float(injected.loss_weights[new_p].item()) > 0.0
    assert ltc.lint_sample(
        injected.input_ids.tolist(),
        injected.loss_weights.tolist(),
        int(injected.visual_embeds.shape[0]),
        injected.meta,
        tok,
        model_family="qwen3_5",
    ) == []


# ---------------------------------------------------------------------------
# 3. End-to-end 0-GPU `repair_agentnet_cache_labels.py` test
# ---------------------------------------------------------------------------
def test_repair_agentnet_cache_labels_end_to_end() -> None:
    tok = _MockQwenTokenizer()
    d_llm = 16

    def _make_static_agentnet(sid: str, old_tc: str) -> CachedSample:
        pre = tok.encode("<|im_start|>user\n<|vision_start|>")
        vis = [IMAGE_TOKEN_ID] * 16
        mid = tok.encode("<|vision_end|>\nDo step.<|im_end|>\n<|im_start|>assistant\n<think></think>")
        sup = tok.encode(old_tc + "<|im_end|>")
        tail = [198]
        ids = pre + vis + mid + sup + tail
        lw = [0.0] * (len(pre) + len(vis) + len(mid)) + [1.0] * len(sup) + [0.0]
        coords = [(r, c) for r in range(2) for c in range(8)]
        mrope = compute_sparse_mrope_positions(input_ids=ids, visual_coords=coords, grid_hw=(2, 8), mode="full_canvas")
        t_st = len(pre) + len(vis) + len(mid) - 2
        meta = CacheSampleMeta(
            sample_id=sid,
            bucket="bucket3_agentnet",
            scenario_type="static_single_turn",
            is_s3_fork=False,
            visual_token_id=IMAGE_TOKEN_ID,
            think_spans=[ThinkSpan(start=t_st, end=t_st + 2, step_idx=0, content_start=t_st + 1, content_end=t_st + 1)],
            extra={"grid_hw": [2, 8], "reasoning_effort": "off", "model_family": "qwen4"},
        )
        return CachedSample(
            visual_embeds=torch.randn((16, d_llm), dtype=torch.bfloat16),
            quad_coords=torch.tensor([(0, 0), (0, 4), (1, 0), (1, 4)], dtype=torch.int32),
            input_ids=torch.tensor(ids, dtype=torch.int64),
            position_ids=mrope.position_ids.to(dtype=torch.int64),
            loss_weights=torch.tensor(lw, dtype=torch.float32),
            ple_input_ids=mrope.ple_input_ids.to(dtype=torch.int64),
            meta=meta,
        )

    # Corrupted drag missing end_coordinate
    s_drag = _make_static_agentnet("s1", '<tool_call>{"action": "drag", "coordinate": [100, 200]}</tool_call>')
    viols_before = ltc.lint_sample(s_drag.input_ids.tolist(), s_drag.loss_weights.tolist(), 16, s_drag.meta, tok, model_family="qwen4")
    assert any(c == "inv4_drag_missing_end_coordinate" for c, _ in viols_before)

    fixed_drag, status_drag, _ = racl.repair_agentnet_sample(
        s_drag, "pyautogui.moveTo(0.1, 0.2); pyautogui.dragTo(0.8, 0.9)", tok
    )
    assert status_drag == "repaired" and fixed_drag is not None
    assert torch.equal(fixed_drag.visual_embeds, s_drag.visual_embeds)
    assert ltc.lint_sample(
        fixed_drag.input_ids.tolist(), fixed_drag.loss_weights.tolist(), 16, fixed_drag.meta, tok, model_family="qwen4"
    ) == []

    # Corrupted backspace+write multi-op -> dropped cleanly
    s_multi = _make_static_agentnet("s2", '<tool_call>{"action": "type", "text": "backspace"}</tool_call>')
    viols_multi = ltc.lint_sample(s_multi.input_ids.tolist(), s_multi.loss_weights.tolist(), 16, s_multi.meta, tok, model_family="qwen4")
    assert any(c == "inv4_type_backspace_corruption" for c, _ in viols_multi)

    fixed_multi, status_multi, detail_multi = racl.repair_agentnet_sample(
        s_multi, "pyautogui.press('backspace'); pyautogui.write('hello')", tok
    )
    assert status_multi == "dropped" and fixed_multi is None
    assert detail_multi["reason"] == "multi_op_sequence"


# ---------------------------------------------------------------------------
# 4. All Wave-1 corner-cache defects cleaned -> 0 lint violations
# ---------------------------------------------------------------------------
def test_clean_wave1_fixes_all_defects_and_passes_7_invariant_lint() -> None:
    tok = _MockQwenTokenizer()
    full_quads = [(0, 0), (0, 4), (1, 0), (1, 4)]

    # (A) Combined Qwen4 G-02A + F-P1-6 + F-P0-4 + C-P1-13 + F-P0-2/3 + P1-25 stale decision_targets
    bad_prefix = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "You are a real-time full-duplex GUI agent.\n"
        "[GOAL_STACK]\n- Submit form.\n[/GOAL_STACK]\n"
        "[ACTION_LEDGER]\n[Action Receipt Ledger]\n(no prior actions)\n[/ACTION_LEDGER]\n"
        "<note>Fresh session.</note>"
    )
    rec = _make_streaming_sample(
        tok,
        sample_id="combo_defect_01",
        bucket="bucket1_farm",
        scenario_type="s3_fork_pos",
        prefix_text=bad_prefix,
        ticks=[
            # Tick 0: occluded rejected click + S3 pivot think containing a literal <|act|> token (C-P1-13)
            (
                "<0.0 seconds>",
                full_quads,
                "<think>Wait, saw <|act|> popup!</think><|act|>click(488,241)<|/act|>",
                1.0,
            ),
            # Env ack: rejected target_changed (no visual tokens yet!)
            ("", [], "<0.5 seconds>[ack #1: rejected: target_changed]", 0.0),
            # S1 blind retry with 0 intervening visual tokens!
            ("", [], "<think></think><|act|>click(488,241)<|/act|>", 1.0),
            # Env ack + fresh visual frame + legacy S3 hardcoded click(500,550)
            ("<1.0 seconds>", full_quads, "<think></think><|act|>click(500,550)<|/act|>", 1.0),
            ("", [], "<1.2 seconds>[ack #2: dispatched]", 0.0),
            # Fresh visual frame + valid surviving final click(300,400)
            ("<1.5 seconds>", full_quads, "<think>Now modal is gone.</think><|act|>click(300,400)<|/act|>", 1.0),
            ("", [], "<1.7 seconds>[ack #3: dispatched]", 0.0),
        ],
        grid_hw=(2, 8),
        is_s3_fork=True,
        extra={
            "reasoning_effort": "off",
            "model_family": "qwen4",
            # Deliberately stale decision_target index (pointing 12 tokens early!)
            "decision_targets": [
                {
                    "step_idx": 1,
                    "action_type": "click",
                    "target_point_norm": [0.30, 0.40],
                    "coord_scale": 1000.0,
                    "prefix_end_idx": 5,
                }
            ],
        },
    )
    # Set S3 fork token on first inner token of first think block
    first_think_inner = rec.input_ids.tolist().index(248068) + 1
    rec.loss_weights[first_think_inner] = 0.20
    rec.meta.s3_fork_token_indices = [first_think_inner]
    rec.validate(strict_s3_weights=True)

    viols_before = {
        c for c, _ in ltc.lint_sample(rec.input_ids.tolist(), rec.loss_weights.tolist(), int(rec.visual_embeds.shape[0]), rec.meta, tok, model_family="qwen4")
    }
    assert "inv2_qwen4_off_nonempty_think" in viols_before
    assert "inv3_protocol_token_in_think" in viols_before
    assert "inv5_s4_dummy_ledger_leak" in viols_before
    assert "inv5_legacy_s3_click_500_550" in viols_before
    assert "inv5_occluded_rejected_act_supervised" in viols_before
    assert "inv5_s1_blind_retry_zero_vis" in viols_before
    assert "inv6_old_system_prompt" in viols_before
    assert "inv7_stale_decision_targets" in viols_before

    cleaned, status, hits = cwc.clean_wave1_sample(
        rec, tok, 198, model_family="qwen4", default_grid_hw=(2, 8)
    )
    assert status == "cleaned" and cleaned is not None
    assert cleaned.meta.extra["reasoning_effort"] == "low"
    assert hits.get("fix_q4_off_think") == 1
    assert hits.get("fix_old_sys_prompt") == 1
    assert hits.get("clean_dummy_ledger") == 1
    assert hits.get("clean_protocol_in_think") == 1
    assert hits.get("mask_occluded_rejected_act") == 1
    assert hits.get("mask_s1_blind_retry") == 1
    assert hits.get("mask_legacy_s3_500_550") == 1
    assert hits.get("remap_decision_targets") == 1

    # Verify surviving decision_target points EXACTLY to the surviving final click(300,400)'s `<think>`
    dts = cleaned.meta.extra["decision_targets"]
    assert len(dts) == 1
    p_idx = dts[0]["prefix_end_idx"]
    assert int(cleaned.input_ids[p_idx].item()) == 248068
    assert float(cleaned.loss_weights[p_idx].item()) > 0.0
    assert "click(300,400)" in tok.decode(cleaned.input_ids[p_idx : p_idx + 60].tolist())
    assert ltc.lint_sample(
        cleaned.input_ids.tolist(), cleaned.loss_weights.tolist(), int(cleaned.visual_embeds.shape[0]), cleaned.meta, tok, model_family="qwen4"
    ) == []

    # (B) `F-P1-8`: `z2_dense_ocr` random Turn-0 masked cleanly while Turn-1 OCR answer remains supervised
    pre = tok.encode(f"{DEFAULT_GUI_SYSTEM_PROMPT}\nUser: Read text.\n<0.0 seconds>")
    pad_n = (3 - (len(pre) % 4)) % 4
    v0_ids = [198] * pad_n + [VISION_START_ID] + [VIDEO_TOKEN_ID] * 16 + [VISION_END_ID]
    turn0 = tok.encode("<think></think><|act|>zoom(100,100,500,500)<|/act|>")
    crop_pre = tok.encode("<0.5 seconds>")
    v1_ids = [VISION_START_ID] + [IMAGE_TOKEN_ID] * 16 + [VISION_END_ID]
    turn1 = tok.encode("<think>Reading crop.</think><|say|>Hello world.<|/say|>")
    z_ids = pre + v0_ids + turn0 + crop_pre + v1_ids + turn1
    z_lw = (
        [0.0] * (len(pre) + len(v0_ids))
        + [1.0] * len(turn0)
        + [0.0] * (len(crop_pre) + len(v1_ids))
        + [1.0] * len(turn1)
    )
    coords = [(r, c) for r in range(2) for c in range(8)] * 2
    mrope = compute_sparse_mrope_positions(input_ids=z_ids, visual_coords=coords, grid_hw=(2, 8), mode="full_canvas")
    z_rec = CachedSample(
        visual_embeds=torch.randn((32, 16), dtype=torch.bfloat16),
        quad_coords=torch.tensor([(0, 0), (0, 4), (1, 0), (1, 4)], dtype=torch.int32),
        input_ids=torch.tensor(z_ids, dtype=torch.int64),
        position_ids=mrope.position_ids.to(dtype=torch.int64),
        loss_weights=torch.tensor(z_lw, dtype=torch.float32),
        ple_input_ids=mrope.ple_input_ids.to(dtype=torch.int64),
        meta=CacheSampleMeta(
            sample_id="zm_z2_sample_01",
            bucket="zoom_foveation_pack_v1",
            scenario_type="z2_dense_ocr",
            is_s3_fork=False,
            extra={"sub_kind": "z2_dense_ocr"},
        ),
    )
    assert any(
        c == "inv5_z2_turn0_supervised"
        for c, _ in ltc.lint_sample(z_rec.input_ids.tolist(), z_rec.loss_weights.tolist(), 32, z_rec.meta, tok, model_family="qwen3_5")
    )
    z_clean, z_status, z_hits = cwc.clean_wave1_sample(z_rec, tok, 198, model_family="qwen3_5", default_grid_hw=(2, 8))
    assert z_status == "cleaned" and z_clean is not None and z_hits.get("mask_z2_turn0") == 1
    assert float(z_clean.loss_weights.sum().item()) == pytest.approx(float(len(turn1)))
    assert ltc.lint_sample(z_clean.input_ids.tolist(), z_clean.loss_weights.tolist(), 32, z_clean.meta, tok, model_family="qwen3_5") == []

    # (C) `>max_seq_len` clean visual-span-safe trimming (using small cap=220 for fast exact check)
    long_ticks = [
        (f"<{i * 0.5:.1f} seconds>", full_quads, "<think></think><|act|>click(100,100)<|/act|>", 1.0)
        for i in range(6)
    ]
    long_rec = _make_streaming_sample(
        tok,
        sample_id="long_trim_01",
        bucket="bucket4_showui",
        scenario_type="showui_pi",
        prefix_text=f"{DEFAULT_GUI_SYSTEM_PROMPT}\nUser: Task.\n",
        ticks=long_ticks,
        grid_hw=(2, 8),
    )
    assert len(long_rec.input_ids) > 220
    trimmed, t_status, t_hits = cwc.clean_wave1_sample(
        long_rec, tok, 198, model_family="qwen3_5", default_grid_hw=(2, 8), trim_max_seq_len=220
    )
    assert t_status == "cleaned" and trimmed is not None and t_hits.get("trimmed_over16k") == 1
    assert len(trimmed.input_ids) <= 220
    assert ltc.lint_sample(
        trimmed.input_ids.tolist(),
        trimmed.loss_weights.tolist(),
        int(trimmed.visual_embeds.shape[0]),
        trimmed.meta,
        tok,
        model_family="qwen3_5",
        max_seq_len=220,
    ) == []


def test_disk_sharded_clean_and_lint_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify disk-sharded clean_wave1_cache_dir -> new versioned dir -> lint_cache_dir == 0."""
    tok = _MockQwenTokenizer()
    monkeypatch.setattr(cwc, "_load_local_tokenizer", lambda _p: (tok, 198))
    monkeypatch.setattr(ltc, "_load_local_tokenizer", lambda _p: tok)

    full_quads = [(0, 0), (0, 4), (1, 0), (1, 4)]
    src_root = tmp_path / "src_cache"
    dst_root = tmp_path / "dst_cache"
    ck = CacheKeySpec(
        vit_model_id="Qwen/Qwen3.5-4B",
        grid_hw=(2, 8),
        bitrate_tier="test_1080p",
        gate_params_hash="abcdef0123456789",
    )
    writer = CacheShardWriter(cache_root=src_root, bucket="bucket1_farm", cache_key=ck)
    dirty = _make_streaming_sample(
        tok,
        sample_id="disk_dirty_01",
        bucket="bucket1_farm",
        scenario_type="regular",
        prefix_text=(
            "You are a real-time full-duplex GUI agent.\n"
            "[GOAL_STACK]\n- Open mail.\n[/GOAL_STACK]\n"
            "[ACTION_LEDGER]\n[Action Receipt Ledger]\n(no prior actions)\n[/ACTION_LEDGER]\n"
            "<note>Init.</note>"
        ),
        ticks=[
            ("<0.0 seconds>", full_quads, "<think></think><|act|>click(120,240)<|/act|>", 1.0),
        ],
        grid_hw=(2, 8),
        extra={
            "decision_targets": [
                {"step_idx": 0, "action_type": "click", "target_point_norm": [0.12, 0.24], "prefix_end_idx": 1}
            ]
        },
    )
    writer.add(dirty)
    writer.close()
    src_dir = src_root / "clean" / "bucket1_farm" / ck.cache_key_hash()

    # Lint BEFORE cleanup must report violations
    before = ltc.lint_cache_dir(src_dir, tokenizer_path=tmp_path, workers=1)
    assert not before["passed"]
    assert before["violation_counts"]["inv5_s4_dummy_ledger_leak"] == 1
    assert before["violation_counts"]["inv6_old_system_prompt"] == 1
    assert before["violation_counts"]["inv7_stale_decision_targets"] == 1

    # Dry-run must NOT create output dir
    dry = cwc.clean_wave1_cache_dir(src_dir, dst_root, tokenizer_path=tmp_path, workers=1, dry_run=True)
    assert dry["status_counts"]["cleaned"] == 1
    assert not dst_root.exists()

    # Actual clean write to new versioned cache dir
    res = cwc.clean_wave1_cache_dir(src_dir, dst_root, tokenizer_path=tmp_path, workers=1, dry_run=False)
    out_dir = Path(res["out_dir"])
    assert out_dir.exists() and out_dir != src_dir
    assert res["total_samples"] == 1

    # Lint AFTER cleanup must pass with 0 violations!
    after = ltc.lint_cache_dir(out_dir, tokenizer_path=tmp_path, workers=1)
    assert after["passed"]
    assert after["total_violations"] == 0

    # Verify reader loads cleanly & passes CachedSample.validate(strict_s3_weights=True)
    reader = CacheShardReader(out_dir, allow_research_only=True)
    rec_out = reader[0]
    rec_out.validate(strict_s3_weights=True)
    assert torch.equal(rec_out.visual_embeds, dirty.visual_embeds)
    reader.close()


def test_s3_mid_think_visual_splice_is_preserved_not_flagged_by_inv3() -> None:
    """Legitimate unsupervised S3 mid-think visual splices inside <think> MUST pass INV3 untouched."""
    tok = _MockQwenTokenizer()
    full_quads = [(0, 0), (0, 4), (1, 0), (1, 4)]
    pre = tok.encode(f"{DEFAULT_GUI_SYSTEM_PROMPT}\nUser: Open mail.\n")
    ts0 = tok.encode("<0.0 seconds>")
    pad0 = (3 - ((len(pre) + len(ts0)) % 4)) % 4
    vis0 = [VISION_START_ID] + [VIDEO_TOKEN_ID] * 16 + [VISION_END_ID]
    think_open = tok.encode("<think>Checking button,")
    ts1 = tok.encode("<1.0 seconds>")
    pad1 = (3 - ((len(pre) + pad0 + len(ts0) + len(vis0) + len(think_open) + len(ts1)) % 4)) % 4
    vis1 = [VISION_START_ID] + [VIDEO_TOKEN_ID] * 16 + [VISION_END_ID]
    think_post = tok.encode("Wait, modal appeared!</think><|act|>click(200,300)<|/act|>")

    ids = pre + [198] * pad0 + ts0 + vis0 + think_open + [198] * pad1 + ts1 + vis1 + think_post
    lw = (
        [0.0] * (len(pre) + pad0 + len(ts0) + len(vis0))
        + [0.0] * len(think_open)
        + [0.0] * (pad1 + len(ts1) + len(vis1))
        + [1.0] * len(think_post)
    )
    fork_idx = len(ids) - len(think_post)
    lw[fork_idx] = 0.20

    coords = [(r, c) for r in range(2) for c in range(8)] * 2
    mrope = compute_sparse_mrope_positions(input_ids=ids, visual_coords=coords, grid_hw=(2, 8), mode="full_canvas")
    rec = CachedSample(
        visual_embeds=torch.randn((32, 16), dtype=torch.bfloat16),
        quad_coords=torch.tensor(full_quads * 2, dtype=torch.int32),
        input_ids=torch.tensor(ids, dtype=torch.int64),
        position_ids=mrope.position_ids.to(dtype=torch.int64),
        loss_weights=torch.tensor(lw, dtype=torch.float32),
        ple_input_ids=mrope.ple_input_ids.to(dtype=torch.int64),
        meta=CacheSampleMeta(
            sample_id="s3_mid_splice_ok",
            bucket="bucket1_farm",
            scenario_type="s3_fork_pos",
            is_s3_fork=True,
            s3_fork_token_indices=[fork_idx],
            extra={"has_mid_think_splice": True},
        ),
    )
    rec.validate(strict_s3_weights=True)
    assert ltc.lint_sample(ids, lw, 32, rec.meta, tok, model_family="qwen3_5") == []

    cleaned, status, hits = cwc.clean_wave1_sample(rec, tok, 198, model_family="qwen3_5", default_grid_hw=(2, 8))
    assert status == "unchanged" and cleaned is not None and not hits
    assert torch.equal(cleaned.input_ids, rec.input_ids)
