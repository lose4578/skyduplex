"""Regression tests for B1 causal timing (P0-3), S1/S3 supervision (P0-4), waits/sleep (P0-5), and P0-12 RS guards."""

from __future__ import annotations

import inspect
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from skydive.farm import phase2_render
from skydive.farm.apps.registry import EVAL_MODAL_TEMPLATES
from scripts.repair_b1_causal_timing import repair_render_record
from scripts.gen_effort_aligned_bucket1 import (
    EVAL_MODALS,
    TRUE_DOM_LEAK_RE,
    _assign_efforts,
    _load_probe_exclusions,
    _verify_rollout,
)


def test_phase2_render_freezes_causal_edges_before_dispatch_and_deterministic_theme() -> None:
    src = inspect.getsource(phase2_render.render_script_phase2)
    # P0-3: pre_dispatch_target_stable must be captured BEFORE _exec_playwright_action
    assert "pre_dispatch_target_stable" in src
    assert src.index("pre_dispatch_target_stable =") < src.index("_exec_playwright_action(")
    # P0-4: explicit supervised S3 modal dismiss & S1 reject events
    assert "s3_modal_dismiss_events" in src
    assert "s1_reject_events" in src
    # P0-5: explicit completion_sleep_ms
    assert "completion_sleep_ms" in src
    # P2: deterministic sha256 instead of Python hash()
    assert "hashlib.sha256" in src
    assert "hash(f\"" not in src


def test_repair_b1_causal_timing_fixes_inversions_events_waits_and_sleep() -> None:
    bad_rec = {
        "script_id": "test_s1_s3",
        "scenario": "s3",
        "duration_ms": 6000.0,
        "receipts": [
            {"seq": 1, "step_idx": 0, "t_close_ms": 1200.0, "t_fresh_frame_ms": 1220.0, "status": "rejected: target_changed", "patch_diff": 0.25},
            {"seq": 2, "step_idx": 0, "t_close_ms": 1500.0, "t_fresh_frame_ms": 1520.0, "status": "dispatched", "patch_diff": 0.0},
            {"seq": 3, "step_idx": 0, "t_close_ms": 1750.0, "t_fresh_frame_ms": 1770.0, "status": "dispatched", "patch_diff": 0.0},
            {"seq": 4, "step_idx": 1, "t_close_ms": 3400.0, "t_fresh_frame_ms": 3420.0, "status": "dispatched", "patch_diff": 0.0},
        ],
        "feasible_timings": [
            # Inverted! t_feasible (1400) > t_fresh (1220)
            {"step_idx": 0, "enable_edge_ms": 1350.0, "info_edge_ms": 1350.0, "causal_lower_bound_ms": 0.0, "t_feasible_ms": 1400.0, "wait_ticks_ms": [], "tick_ms": 33.333},
            {"step_idx": 1, "enable_edge_ms": 3600.0, "info_edge_ms": 3600.0, "causal_lower_bound_ms": 1770.0, "t_feasible_ms": 3633.3, "wait_ticks_ms": [], "tick_ms": 33.333},
        ],
        "meta": {"is_s3_positive": True, "s3_template_id": "session_timeout", "s3_pivot_word": "Wait"},
    }
    rep, st = repair_render_record(bad_rec)
    assert st["inverted_before"] == 2
    assert st["inverted_after"] == 0
    assert st["s1_reject_events"] == 1
    assert st["s3_dismiss_events"] == 1
    assert rep["feasible_timings"][0]["t_feasible_ms"] < 1200.0
    assert rep["feasible_timings"][1]["t_feasible_ms"] < 3400.0
    assert len(rep["feasible_timings"][0]["wait_ticks_ms"]) >= 1
    assert rep["meta"]["completion_sleep_ms"] >= 3420.0
    assert rep["meta"]["s1_reject_events"][0]["supervised_expansion"] is True
    assert rep["meta"]["s3_modal_dismiss_events"][0]["supervised"] is True
    # Blocker B (#539): S3 modal dismissal & S1 retry MUST consume disjoint receipts in strict causal order
    s1 = rep["meta"]["s1_reject_events"][0]
    md = rep["meta"]["s3_modal_dismiss_events"][0]
    assert md["receipt_seq"] == 2
    assert s1["retry_seq"] == 3
    assert md["receipt_seq"] != s1["retry_seq"]
    assert s1["t_reject_fresh_ms"] < md["t_close_ms"] < md["t_fresh_frame_ms"] < s1["t_retry_close_ms"] < s1["t_retry_fresh_ms"]


def test_repair_s3_dispatched_dispatched_orders_dismiss_before_step0() -> None:
    rec = {
        "script_id": "test_s3_dd",
        "scenario": "s3",
        "duration_ms": 20000.0,
        "receipts": [
            {"seq": 1, "step_idx": 0, "t_close_ms": 17000.0, "t_fresh_frame_ms": 17745.0, "status": "dispatched", "patch_diff": 0.03},
            {"seq": 2, "step_idx": 0, "t_close_ms": 17825.0, "t_fresh_frame_ms": 18330.0, "status": "dispatched", "patch_diff": 0.0},
        ],
        "feasible_timings": [
            {"step_idx": 0, "enable_edge_ms": 18674.0, "info_edge_ms": 18674.0, "causal_lower_bound_ms": 0.0, "t_feasible_ms": 18707.0, "wait_ticks_ms": [], "tick_ms": 33.333},
        ],
        "meta": {"is_s3_positive": True, "s3_template_id": "session_timeout", "s3_pivot_word": "Wait"},
    }
    rep, st = repair_render_record(rec)
    assert st["inverted_after"] == 0
    assert st["s1_reject_events"] == 0
    assert st["s3_dismiss_events"] == 1
    md = rep["meta"]["s3_modal_dismiss_events"][0]
    tf0 = rep["feasible_timings"][0]["t_feasible_ms"]
    assert md["receipt_seq"] == 1
    assert md["t_close_ms"] < md["t_fresh_frame_ms"] < tf0 < 17825.0


def test_repair_recovery_pack_adds_wait_ticks() -> None:
    rec = {
        "script_id": "rec_r2_crm_000",
        "scenario": "recovery_r2_backdrop_noop",
        "duration_ms": 5000.0,
        "receipts": [
            {"seq": 1, "step_idx": 0, "t_close_ms": 900.0, "t_fresh_frame_ms": 920.0, "status": "dispatched", "patch_diff": 0.0},
            {"seq": 2, "step_idx": 1, "t_close_ms": 2100.0, "t_fresh_frame_ms": 2120.0, "status": "dispatched", "patch_diff": 0.0},
        ],
        "feasible_timings": [
            {"step_idx": 0, "enable_edge_ms": 500.0, "info_edge_ms": 500.0, "causal_lower_bound_ms": 0.0, "t_feasible_ms": 533.3, "wait_ticks_ms": [], "tick_ms": 33.333},
            {"step_idx": 1, "enable_edge_ms": 1700.0, "info_edge_ms": 1700.0, "causal_lower_bound_ms": 920.0, "t_feasible_ms": 1733.3, "wait_ticks_ms": [], "tick_ms": 33.333},
        ],
        "meta": {"stratum": "R2"},
    }
    rep, st = repair_render_record(rec)
    assert st["inverted_after"] == 0
    assert st["waits_added"] >= 2
    assert len(rep["feasible_timings"][0]["wait_ticks_ms"]) >= 1
    assert len(rep["feasible_timings"][1]["wait_ticks_ms"]) >= 1
    assert rep["meta"]["completion_sleep_ms"] >= 2120.0


def test_p012_effort_b1_guards_and_strict_bbox() -> None:
    # EVAL_MODALS matches registry 1:1
    assert EVAL_MODALS == {t.template_id for t in EVAL_MODAL_TEMPLATES}

    # Numeric coords & DOM leaks rejected; visible ticket IDs allowed
    assert TRUE_DOM_LEAK_RE.search("Click at (520, 410)")
    assert TRUE_DOM_LEAK_RE.search("Click [0.42, 0.78]")
    assert TRUE_DOM_LEAK_RE.search("data-testid='save'")
    assert not TRUE_DOM_LEAK_RE.search("Ticket #ISS-101 needs review on the board.")

    # Strict GT bbox / <=0.05 verification (no relaxed 0.30 modal acceptance!)
    item = {
        "gt_action": "click",
        "is_modal_dismiss": True,
        "gt_point_norm": [0.50, 0.50],
        "gt_bbox_norm": {"x1": 0.45, "y1": 0.47, "x2": 0.55, "y2": 0.53},
    }
    ok_far, _, _, r_far = _verify_rollout(
        'Dismissing modal.</think><tool_call>{"action": "click", "coordinate": [700, 500]}</tool_call>',
        item,
        "low",
    )
    assert not ok_far and r_far == "outside_gt_bbox"

    ok_hit, think_hit, _, r_hit = _verify_rollout(
        'Dismissing modal.</think><tool_call>{"action": "click", "coordinate": [500, 500]}</tool_call>',
        item,
        "low",
    )
    assert ok_hit and r_hit == "ok" and think_hit == "Dismissing modal."

    # 50/30/10/10 mix assignment
    dummy = [{"stratum": "r1_modal_first" if i < 20 else "b1_easy"} for i in range(100)]
    assigned = _assign_efforts(dummy, seed=42)
    counts = {e: sum(1 for x in assigned if x["target_effort"] == e) for e in ("low", "high", "xhigh", "off")}
    assert counts == {"low": 50, "high": 30, "xhigh": 10, "off": 10}
    assert all(x["stratum"] == "r1_modal_first" for x in assigned if x["target_effort"] == "xhigh")

    # Probe exclusions load non-empty B1 goals when probe_60.jsonl exists
    sids, goals = _load_probe_exclusions()
    probe_60 = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean" / "deep_think_pack_v1" / "probe_60.jsonl"
    if probe_60.exists():
        assert len(goals) >= 20


def test_pack_b_bilingual_rollout_verifier_and_no_act_guards() -> None:
    from scripts.gen_full_duplex_chat_b1 import verify_pack_b_rollout

    # B2a pure QA: MUST reject any <|act|>/tool_call and DOM/coord leaks; accept clean ZH/EN <|say|>
    qa_zh = {"stratum": "b2_pure_qa", "lang": "zh", "must_not_act": True}
    ok, _, say_clean, _, r = verify_pack_b_rollout("看到客户列表页。</think><|say|>当前页面显示的是客户列表，顶部有搜索栏。<|/say|><|im_end|><|endoftext|><|endoftext|>", qa_zh, "low")
    assert ok and r == "ok" and "<|im_end|>" not in say_clean and "<|endoftext|>" not in say_clean
    ok, _, _, _, r = verify_pack_b_rollout("看到列表。</think><|say|>当前是客户列表。<|/say|><|act|>click(500,500)<|/act|>", qa_zh, "low")
    assert not ok and r == "forbidden_act_on_chat_turn"
    ok, _, _, _, r = verify_pack_b_rollout("看到 data-testid='x'。</think><|say|>当前是客户列表。<|/say|>", qa_zh, "low")
    assert not ok and r == "dom_leak_think"
    ok, _, _, _, r = verify_pack_b_rollout("Check page.</think><|say|>It shows the customer table.<|/say|>", qa_zh, "low")
    assert not ok and r == "lang_mismatch:zh"

    # B2b_pivot: MUST emit <|say|> BEFORE GT-bbox-verified action!
    piv_en = {
        "stratum": "b2_pivot_act",
        "lang": "en",
        "must_not_act": False,
        "gt_action": "click",
        "gt_point_norm": [0.50, 0.50],
        "gt_bbox_norm": {"x1": 0.46, "y1": 0.47, "x2": 0.54, "y2": 0.53},
    }
    ok, _, _, _, r = verify_pack_b_rollout(
        'I see the Save button.</think><|say|>Sure, clicking Save now.<|/say|><tool_call>{"action": "click", "coordinate": [500, 500]}</tool_call>',
        piv_en,
        "low",
    )
    assert ok and r == "ok"
    ok, _, _, _, r = verify_pack_b_rollout(
        'Clicking Save.</think><|say|>Sure, clicking Save now.<|/say|><tool_call>{"action": "click", "coordinate": [800, 200]}</tool_call>',
        piv_en,
        "low",
    )
    assert not ok and r.startswith("outside_gt_bbox")
    ok, _, _, _, r = verify_pack_b_rollout(
        'Clicking Save.</think><tool_call>{"action": "click", "coordinate": [500, 500]}</tool_call>',
        piv_en,
        "low",
    )
    assert not ok and r == "missing_say"
