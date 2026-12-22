"""Unit tests for P0-7 (B2R anti-shortcut & diversity), P1-10 (B3/ShowUI syntax), and P2 dedup guards."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pytest

from skydive.datasets.agentnet import _parse_step_action, format_tool_call_response
from skydive.datasets.dedup import (
    OSWorldInstructionDeduper,
    OSWorldTask,
    VideoDedupIndex,
    build_video_dedup_index,
)
from skydive.datasets.jedi import build_jedi_multiturn_sample, build_jedi_sample, parse_jedi_action
from skydive.datasets.onestreamer import (
    CandidateEvent,
    compute_b2r_integrity_metrics,
    pair_stratified_wait_negatives,
    randomize_clip_start_ms,
    synthesize_positive_sequence,
)
from skydive.datasets.showui_pi import ShowUIStepIR, render_streaming_events


def _make_ev(idx: int, src: str = "COIN") -> CandidateEvent:
    return CandidateEvent(
        event_id=f"ev_{idx:04d}",
        event_type="alerts_reminders",
        source_jsonl="core.jsonl",
        source_name=src,
        video_path=f"/v/{idx:04d}.mp4",
        norm_video_id=f"vid_{idx:04d}",
        coarse_start_s=60.0,
        coarse_end_s=65.0,
        instruction=f"Notify when event {idx} starts",
        event_description=f"event {idx} started",
        tar_name="tar_0.tar",
        member_path=f"{idx:04d}.mp4",
    )


def test_p07_randomize_clip_start_no_30s_shortcut() -> None:
    rng = random.Random(42)
    rel_t_vis = []
    for i in range(500):
        orig_tv = 60_000 + i * 17
        cs = randomize_clip_start_ms(orig_tv, min_lead_ms=2_000, max_lead_ms=30_000, rng=rng)
        lead = orig_tv - cs
        assert 2_000 <= lead <= 30_000
        rel_t_vis.append(lead)
    # Peak single value share must be << 2%
    from collections import Counter
    _, peak = Counter(rel_t_vis).most_common(1)[0]
    assert peak / len(rel_t_vis) <= 0.02


def test_p07_negative_fallback_respects_max_source_reuse() -> None:
    rng = random.Random(7)
    positives = []
    for i in range(40):
        # Deliberately create 1 long clip and 39 short clips so fallback is exercised heavily!
        tv = 45_000 if i == 0 else rng.randint(5_000, 12_000)
        tail = rng.randint(500, 5_000)
        ev = _make_ev(i, src="UCF-Crime" if i < 10 else "COIN")
        rec = synthesize_positive_sequence(ev, tv, post_onset_tail_ms=tail)
        rec["reencoded_video_path"] = f"/tmp/ev_{i:04d}_pos.mp4"
        rec["neg_source_video_path"] = f"/tmp/ev_{i:04d}_negsrc.mp4"
        # Force a few long target strata matching clip 0's span
        if i in (1, 2, 3, 4, 5):
            rec["wait_stratum"] = "40p_s"
            rec["wait_duration_s"] = 41.0
        positives.append(rec)

    negs, _ = pair_stratified_wait_negatives(positives, max_source_reuse=2, seed=42)
    assert len(negs) == len(positives)
    m = compute_b2r_integrity_metrics(positives, negs)
    assert m["max_neg_source_reuse"] <= 2
    assert m["unique_neg_sources"] >= 20
    assert m["early_say_before_t_vis"] == 0
    assert m["ucf_crime_pos_count"] == 10

    # Strict unique mode guarantees 1:1 unique sources
    negs_u, _ = pair_stratified_wait_negatives(
        positives, max_source_reuse=1, strict_unique_sources=True, seed=42
    )
    mu = compute_b2r_integrity_metrics(positives, negs_u)
    assert mu["max_neg_source_reuse"] == 1
    assert mu["unique_neg_sources"] == len(positives)


def test_p07_integrity_metrics_detects_30s_shortcut_and_auc() -> None:
    pos = [synthesize_positive_sequence(_make_ev(i), 30_000) for i in range(50)]
    # Even when each neg has its own trimmed reencoded_video_path, reuse must be counted by source_pos_id/video_path!
    neg_short = [
        {
            "t_end_ms": 5_000,
            "source_pos_id": "dup_only",
            "video_path": "/v/dup_only.mp4",
            "reencoded_video_path": f"/trimmed/neg_{i}.mp4",
        }
        for i in range(50)
    ]
    m = compute_b2r_integrity_metrics(pos, neg_short)
    assert m["max_t_vis_share"] == 1.0
    assert m["max_neg_source_reuse"] == 50
    assert m["unique_neg_sources"] == 1
    assert m["t_end_auc"] == 1.0


def test_p110_agentnet_ast_parser_and_clean_tool_call() -> None:
    tc = _parse_step_action({"code": "pyautogui.tripleClick(0.25, 0.50)"})
    assert tc["action_type"] == "triple_click"
    assert tc["norm_x"] == 0.25 and tc["norm_y"] == 0.5

    dc = _parse_step_action({"code": "pyautogui.doubleClick(x=0.1, y=0.2)"})
    assert dc["action_type"] == "double_click"

    ck2 = _parse_step_action({"code": "pyautogui.click(0.3, 0.4, clicks=2)"})
    assert ck2["action_type"] == "double_click"
    ck3 = _parse_step_action({"code": "pyautogui.click(0.3, 0.4, clicks=3)"})
    assert ck3["action_type"] == "triple_click"
    ckr = _parse_step_action({"code": "pyautogui.click(0.3, 0.4, button='right')"})
    assert ckr["action_type"] == "right_click"

    dr = _parse_step_action({"code": "pyautogui.moveTo(0.1, 0.2); pyautogui.dragTo(0.8, 0.9)"})
    assert dr["action_type"] == "drag"
    assert dr["norm_x"] == 0.1 and dr["norm_end_x"] == 0.8 and dr["norm_end_y"] == 0.9
    rendered_dr = json.loads(
        re.search(r"\{.*\}", format_tool_call_response(dr)).group(0)
    )
    assert rendered_dr["coordinate"] == [100, 200]
    assert rendered_dr["end_coordinate"] == [800, 900]

    ty = _parse_step_action({"code": "pyautogui.write(\"hello 'world'!\")"})
    assert ty["action_type"] == "type"
    assert ty["params"]["text"] == "hello 'world'!"

    hk = _parse_step_action({"code": "pyautogui.hotkey('control', 'a')"})
    assert hk["action_type"] == "key"
    assert hk["params"]["key"] == "ctrl+a"
    rendered_hk = format_tool_call_response(hk)
    assert "pyautogui" not in rendered_hk
    assert '"key": "ctrl+a"' in rendered_hk

    # Legacy raw key string gets reparsed cleanly without leaking pyautogui
    legacy_out = format_tool_call_response(
        {"action_type": "key", "norm_x": None, "norm_y": None, "params": {"raw": "pyautogui.press('return')"}}
    )
    assert "pyautogui" not in legacy_out
    assert '"key": "enter"' in legacy_out


def test_p110_jedi_strict_action_and_prefix() -> None:
    # Unknown action must return None (NOT coerced to click)
    assert parse_jedi_action('<tool_call>{"action": "swipe_magic", "coordinate": [100, 100]}</tool_call>', 1920, 1080) is None
    # Bare wait on non-refusal pack must return None
    assert parse_jedi_action('<tool_call>{"action": "wait", "time": 10}</tool_call>', 1920, 1080, is_refusal_subset=False) is None
    # Wait on explicit refusal pack maps to refuse
    ref = parse_jedi_action('<tool_call>{"action": "wait", "time": 10}</tool_call>', 1920, 1080, is_refusal_subset=True)
    assert ref is not None and ref["action_type"] == "refuse"

    s1 = build_jedi_sample(
        sample_id="j1",
        subset="comp_v1",
        instruction="Save button",
        image_relpath="images_s/00/j1.jpg",
        width=1920,
        height=1080,
        action_ir={"action_type": "click", "norm_x": 0.5, "norm_y": 0.5, "params": {}},
    )
    assert "Click on: Save button" in s1["messages"][0]["content"]

    sm = build_jedi_multiturn_sample(
        sample_id="j2",
        subset="comp_v1",
        turns=[
            ("Click on: Already prefixed", {"action_type": "click", "norm_x": 0.2, "norm_y": 0.3, "params": {}}),
            ("Export icon", {"action_type": "click", "norm_x": 0.7, "norm_y": 0.8, "params": {}}),
        ],
        image_relpath="images_s/01/j2.jpg",
        width=1920,
        height=1080,
    )
    assert sm["messages"][0]["content"].count("Click on:") == 1
    assert sm["messages"][2]["content"] == "Click on: Export icon"


def test_p110_showui_no_space_act_syntax() -> None:
    step_click = ShowUIStepIR(
        step_idx=0, action_type="click", norm_x=0.14, norm_y=0.562,
        norm_end_x=None, norm_end_y=None, width=1000, height=1000,
        resized_width=1024, resized_height=1024, t_start_ms=0, t_end_ms=100,
        t_feasible_ms=100, t_exec_ms=100, wait_ticks_ms=[], params={},
        frame_indices=[0],
    )
    step_drag = ShowUIStepIR(
        step_idx=1, action_type="drag", norm_x=0.516, norm_y=0.378,
        norm_end_x=0.495, norm_end_y=0.524, width=1000, height=1000,
        resized_width=1024, resized_height=1024, t_start_ms=100, t_end_ms=200,
        t_feasible_ms=200, t_exec_ms=200, wait_ticks_ms=[], params={},
        frame_indices=[1],
    )
    evs = render_streaming_events("Drag item", [step_click, step_drag])
    acts = [e["text"] for e in evs if e["kind"] == "action"]
    assert acts == ["<|act|>click(140,562)<|/act|>", "<|act|>drag(516,378,495,524)<|/act|>"]


def test_p2_dedup_strict_guards(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_video_dedup_index(tmp_path / "missing_dedup", require_files=True)

    vidx = VideoDedupIndex()
    excl, reason = vidx.check_overlap("vid_abc", source="COIN")
    assert excl and "ovobench_conservative_source" in reason

    oidx = OSWorldInstructionDeduper(
        [
            OSWorldTask(
                task_id="t1",
                domain="chrome",
                instruction="Open settings and clear browser cookies",
                norm_instruction="open settings and clear browser cookies",
            )
        ]
    )
    with pytest.raises(RuntimeError, match="OSWorld leakage"):
        oidx.assert_zero_leaks(["open settings and clear browser cookies!"])
