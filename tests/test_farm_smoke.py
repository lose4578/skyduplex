"""Comprehensive smoke & invariant tests for `skydive.teacher` and `skydive.farm`."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import pytest

# Allow running directly without editable install
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from skydive.farm import (
    ALL_TEMPLATES,
    APP_SPECS,
    BACKOFF_SCHEDULE_MS,
    DeterministicAppServer,
    EVAL_MODAL_TEMPLATES,
    EVAL_ONLY_APPS,
    EVAL_TEMPLATES,
    S3_FORK_LOSS_WEIGHT,
    SCENARIO_MIX,
    TRAIN_APPS,
    TRAIN_MODAL_TEMPLATES,
    TRAIN_TEMPLATES,
    StepTimingInputs,
    allocate_exact_scenario_schedule,
    assert_pixel_only_payload,
    build_independent_s5_distractors,
    build_reference_script,
    build_s4_five_section_prefix,
    check_fresh_frame_guard,
    classify_branch_deviation,
    compute_backoff_waits,
    compute_t_feasible,
    decide_s2_recovery,
    detect_privilege_leakage,
    plan_scenario,
    render_script_phase2,
    rerender_flipped_scripts,
    rewrite_and_verify_step,
    sample_leakage_audit,
    validate_all_templates,
)
from skydive.teacher import (
    CostTracker,
    MuzeAPIError,
    MuzeTeacherClient,
    ResponseCache,
    build_phase3_rewrite_messages,
)
from skydive.teacher.client import compute_cache_key


# ---------------------------------------------------------------------------
# 1. Teacher Client Tests (no live API calls!)
# ---------------------------------------------------------------------------

def _fake_ok_body(text: str, pt: int = 120, ct: int = 30) -> dict:
    return {
        "id": "chatcmpl-test",
        "model": "gpt-6.2-sol",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
    }


def test_teacher_cache_round_robin_cost_and_redaction(tmp_path: Path) -> None:
    calls: list[str] = []
    cache_dir = tmp_path / "muze_cache"
    tracker = CostTracker(log_path=tmp_path / "cost.jsonl")

    client = MuzeTeacherClient(
        env_file=None,
        base_url="https://mock.local",
        api_keys=["sk-SUPER-SECRET-KEY-0", "sk-SUPER-SECRET-KEY-1"],
        model="gpt-6.2-sol",
        reasoning_effort="medium",
        cache_path=cache_dir,
        cost_tracker=tracker,
        base_backoff_s=0.01,
    )
    # Secrets NEVER appear in repr
    assert "SUPER-SECRET" not in repr(client)

    def fake_post(payload, api_key):
        calls.append(api_key)
        # First attempt returns HTTP 200 gateway error -> must retry and NOT cache!
        if len(calls) == 1:
            return 200, {"error": {"message": f"overloaded {api_key}"}}, "", None
        return 200, _fake_ok_body('{"action_type": "click", "point_norm": [0.5, 0.5]}'), "", None

    client._post_sync_raw = fake_post  # type: ignore[method-assign]

    parsed1, resp1 = client.chat_json_sync([{"role": "user", "content": "hi"}], cache_namespace="test")
    assert parsed1["action_type"] == "click"
    assert not resp1.cache_hit
    assert len(calls) == 2  # retried past HTTP 200 error!
    assert calls[0] != calls[1]  # round-robin rotated across keys!

    # Second identical call hits content-addressed JSON cache (ZERO extra HTTP call, ZERO added cost!)
    parsed2, resp2 = client.chat_json_sync([{"role": "user", "content": "hi"}], cache_namespace="test")
    assert parsed2 == parsed1
    assert resp2.cache_hit
    assert len(calls) == 2
    assert tracker.summary().live_calls == 1
    assert tracker.summary().cache_hits == 1
    assert tracker.summary().saved_cost_usd > 0
    assert (cache_dir.glob("*/*.json"))
    # Confirm no secret ever entered the JSONL usage log
    log_text = (tmp_path / "cost.jsonl").read_text(encoding="utf-8")
    assert "SUPER-SECRET" not in log_text

    # Unparseable JSON gets evicted from cache
    def bad_json_post(payload, api_key):
        return 200, _fake_ok_body("NOT VALID JSON AT ALL"), "", None

    client._post_sync_raw = bad_json_post  # type: ignore[method-assign]
    count_before = client.cache.count()  # type: ignore[union-attr]
    with pytest.raises(ValueError):
        client.chat_json_sync([{"role": "user", "content": "bad_json"}], cache_namespace="test")
    assert client.cache.count() == count_before  # type: ignore[union-attr]

    # Secret redaction inside MuzeAPIError
    def auth_err_post(payload, api_key):
        return 401, None, f"invalid key {api_key}", None

    client._post_sync_raw = auth_err_post  # type: ignore[method-assign]
    with pytest.raises(MuzeAPIError) as exc_info:
        client.chat_sync([{"role": "user", "content": "auth_fail"}], cache_namespace="test", bypass_cache=True)
    assert "SUPER-SECRET" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    client.close()


def test_teacher_cache_key_includes_reasoning_mode() -> None:
    k1 = compute_cache_key(
        model="gpt-6.2-sol",
        reasoning_effort="medium",
        reasoning_param_mode="reasoning_effort",
        messages=[{"role": "user", "content": "test"}],
        temperature=0.0,
        max_tokens=100,
        response_format=None,
        cache_namespace="ns",
    )
    k2 = compute_cache_key(
        model="gpt-6.2-sol",
        reasoning_effort="medium",
        reasoning_param_mode="model_suffix",
        messages=[{"role": "user", "content": "test"}],
        temperature=0.0,
        max_tokens=100,
        response_format=None,
        cache_namespace="ns",
    )
    k3 = compute_cache_key(
        model="gpt-6.2-sol",
        reasoning_effort="medium",
        reasoning_param_mode="none",
        messages=[{"role": "user", "content": "test"}],
        temperature=0.0,
        max_tokens=100,
        response_format=None,
        cache_namespace="ns",
    )
    assert len({k1, k2, k3}) == 3


# ---------------------------------------------------------------------------
# 2. Deterministic Web Apps & Zero-External-Network Checks
# ---------------------------------------------------------------------------

def test_all_6_apps_serve_zero_external_network_and_perturb() -> None:
    assert len(TRAIN_APPS) == 4
    assert len(EVAL_ONLY_APPS) == 2
    assert all(APP_SPECS[a].eval_only for a in EVAL_ONLY_APPS)
    assert all(not APP_SPECS[a].eval_only for a in TRAIN_APPS)
    assert len(TRAIN_MODAL_TEMPLATES) >= 12
    assert len(EVAL_MODAL_TEMPLATES) >= 4
    assert all(t.eval_only for t in EVAL_MODAL_TEMPLATES)

    for app_id in list(TRAIN_APPS) + list(EVAL_ONLY_APPS):
        with DeterministicAppServer(app_id, seed=7, simulate_latency=False) as srv:
            with urllib.request.urlopen(srv.base_url + "/", timeout=5) as resp:
                assert resp.status == 200
                csp = resp.headers.get("Content-Security-Policy", "")
                assert "default-src 'self'" in csp
                html = resp.read().decode("utf-8")
                # Zero external CDNs / fonts / images!
                assert "http://" not in html and "https://" not in html
                assert "s3-modal-backdrop" in html
                assert "s1-banner" in html
                assert "s5-spinner" in html
            # Programmatic perturbation endpoints work
            cmd = srv.perturb({"kind": "s3_modal", "template_id": "session_timeout"})
            assert cmd["seq"] >= 1
            code, pdata = srv.api_call("GET", "/__farm__/perturb_state")
            assert code == 200 and len(pdata["commands"]) == 1


# ---------------------------------------------------------------------------
# 3. ALL 100 Train Templates + 16 Eval Templates Pass 3-Gate Anti-Cheat!
# ---------------------------------------------------------------------------

def test_all_100_train_and_16_eval_templates_pass_three_gates() -> None:
    assert len(TRAIN_TEMPLATES) == 100
    assert len(EVAL_TEMPLATES) == 16
    assert len(ALL_TEMPLATES) == 116
    assert all(not t.eval_only for t in TRAIN_TEMPLATES)
    assert all(t.eval_only for t in EVAL_TEMPLATES)

    summary = validate_all_templates(include_eval=True, seed=42, random_steps=25)
    assert summary["total_templates"] == 116
    assert summary["gate1_pass_count"] == 116
    assert summary["gate2_fail_count"] == 116
    assert summary["gate3_fail_count"] == 116
    assert summary["all_gates_pass_count"] == 116, f"Failed: {summary['failed']}"


# ---------------------------------------------------------------------------
# 4. t_feasible Retiming & Scenarios
# ---------------------------------------------------------------------------

def test_t_feasible_and_backoff_schedule() -> None:
    res = compute_t_feasible(
        StepTimingInputs(
            step_idx=0,
            target_enabled_ms=400.0,
            target_pixel_stable_ms=900.0,
            last_info_change_ms=750.0,
            prev_effect_settled_ms=100.0,
            user_instruction_done_ms=200.0,
            tick_ms=1000.0 / 30.0,
        )
    )
    assert res.enable_edge_ms == 900.0
    assert res.info_edge_ms == 750.0
    assert res.causal_lower_bound_ms == 200.0
    assert res.t_feasible_ms == pytest.approx(900.0 + 1000.0 / 30.0, abs=0.01)
    assert len(res.wait_ticks_ms) >= 1
    assert BACKOFF_SCHEDULE_MS == (250, 500, 1000, 2000, 4000, 8000, 16000, 30000)
    waits = compute_backoff_waits(0.0, 2000.0)
    assert waits == (250, 750, 1750)


def test_scenario_mix_s3_s4_s5_and_s2_recovery() -> None:
    assert abs(sum(SCENARIO_MIX.values()) - 1.0) < 1e-9
    assert SCENARIO_MIX["regular_s2"] == 0.48
    assert SCENARIO_MIX["s1"] == 0.08
    assert SCENARIO_MIX["s3"] == 0.08
    assert SCENARIO_MIX["s4_chained"] == 0.06
    assert SCENARIO_MIX["s5"] == 0.20
    assert SCENARIO_MIX["user_interrupt"] == 0.10
    assert S3_FORK_LOSS_WEIGHT == pytest.approx(0.20)

    sched = allocate_exact_scenario_schedule(100, seed=42)
    assert len(sched) == 100
    assert sched.count("regular_s2") == 48
    assert sched.count("s5") == 20
    assert sched.count("user_interrupt") == 10

    assert decide_s2_recovery(is_idempotent=True) == "retry_action"
    assert decide_s2_recovery(is_idempotent=False) == "verify_state_before_retry"

    p = build_s4_five_section_prefix(
        system_prompt="System prompt.",
        goal_stack=["Archive EM-1", "Send follow-up"],
        receipts=[{"seq": 1, "t_ms": 500.0, "status": "dispatched", "action": "click"}],
        past_note="Archived EM-1 successfully.",
    )
    assert p["cursor_reset_s"] == 0
    assert "<note>Archived EM-1 successfully.</note>" in p["text"]
    assert "Archive EM-1" in p["text"]

    import random

    s5_events = build_independent_s5_distractors(random.Random(99), duration_ms=15000.0, density="high")
    assert any(e.kind == "spinner_start" for e in s5_events)
    assert any(e.kind == "scroll_storm" for e in s5_events)


# ---------------------------------------------------------------------------
# 5. Phase 1 / Phase 2 Guard, Branches, & Flip Re-Render
# ---------------------------------------------------------------------------

def test_phase1_phase2_guard_and_rerender(tmp_path: Path) -> None:
    # Reject eval_only templates in Phase 1 / Phase 2 training paths
    script = build_reference_script(TRAIN_TEMPLATES[0], seed=42)
    assert script.checker_passed and script.video_discarded

    eval_script = build_reference_script(EVAL_TEMPLATES[0], seed=42)
    with pytest.raises(ValueError):
        render_script_phase2(eval_script, output_dir=tmp_path, headless_api_fallback=True)

    # Fresh-frame guard outcomes
    r_ok = check_fresh_frame_guard(
        seq=1, step_idx=0, t_close_ms=100, t_fresh_frame_ms=116.7,
        pre_act_frame_bytes=b"same", fresh_frame_bytes=b"same", point_norm=[0.5, 0.5],
    )
    assert r_ok.status == "dispatched"
    r_chg = check_fresh_frame_guard(
        seq=2, step_idx=0, t_close_ms=100, t_fresh_frame_ms=116.7,
        pre_act_frame_bytes=b"a", fresh_frame_bytes=b"b", point_norm=[0.5, 0.5],
    )
    assert r_chg.status == "rejected: target_changed"
    r_usr = check_fresh_frame_guard(
        seq=3, step_idx=0, t_close_ms=100, t_fresh_frame_ms=116.7,
        pre_act_frame_bytes=b"a", fresh_frame_bytes=b"a", point_norm=[0.5, 0.5], user_input_pending=True,
    )
    assert r_usr.status == "rejected: user_input_pending"

    # A/B/C/D classification
    assert classify_branch_deviation(guard_rejected=True, checker_passed=True, hit_miss_early=False, state_diverged_legally=False) == "A_keep_s1"
    assert classify_branch_deviation(guard_rejected=False, checker_passed=False, hit_miss_early=True, state_diverged_legally=False) == "B_rerender_offset"
    assert classify_branch_deviation(guard_rejected=False, checker_passed=False, hit_miss_early=False, state_diverged_legally=True) == "C_rerender_branch"
    assert classify_branch_deviation(guard_rejected=False, checker_passed=False, hit_miss_early=False, state_diverged_legally=False) == "D_drop"

    # Phase 2 dry-run: zero future receipt leakage into s=0 S4 prefix + monotonic guard timings
    import random

    s4_plan = plan_scenario(random.Random(1), scenario="regular_s2", num_steps=len(script.steps), s4_prefix_rate=1.0)
    res = render_script_phase2(script, output_dir=tmp_path, scenario_plan=s4_plan, headless_api_fallback=True)
    assert res.kept and res.checker_passed and len(res.feasible_timings) == len(script.steps)
    assert res.s4_prefix is not None
    assert "(no prior actions)" in res.s4_prefix["sections"]["section3_ack_ledger"]
    assert "step_0" not in res.s4_prefix["sections"]["section3_ack_ledger"]
    assert all(r["t_close_ms"] <= r["t_fresh_frame_ms"] for r in res.receipts)
    assert len(res.frame_timestamps_ms) == len(script.steps)

    # Prior completed receipts appear cleanly without leaking current-episode receipts
    res_chained = render_script_phase2(
        script,
        output_dir=tmp_path,
        scenario_plan=s4_plan,
        prior_receipts=[{"seq": 99, "t_ms": 120.0, "status": "dispatched", "action": "prior_task_click"}],
        headless_api_fallback=True,
    )
    assert res_chained.s4_prefix is not None
    ledger = res_chained.s4_prefix["sections"]["section3_ack_ledger"]
    assert "prior_task_click" in ledger and "step_0" not in ledger

    flipped = rerender_flipped_scripts(
        [script],
        [{"script_id": script.script_id, "step_idx": 0, "new_use_cot": False, "new_expected_tokens": 16}],
        output_dir=tmp_path,
        headless_api_fallback=True,
    )
    assert len(flipped) == 1 and flipped[0].variant_id == "v2_flipped" and flipped[0].checker_passed


def test_cfr_30fps_duration_parity_math() -> None:
    """Verify wall-clock CFR frame-repeat pacing holds encoded MKV duration within <5% of capture time."""
    fps = 30
    # Simulated irregular software Chromium capture timestamps over 5.2s
    capture_ts_ms = [0.0, 180.0, 410.0, 720.0, 1150.0, 1890.0, 2600.0, 3450.0, 4120.0, 5200.0]
    emitted = 0
    for ts_ms in capture_ts_ms:
        target_total = max(emitted + 1, int(round((ts_ms / 1000.0) * fps)) + 1)
        emitted += max(1, target_total - emitted)
    cfr_duration_ms = (emitted / float(fps)) * 1000.0
    wall_duration_ms = capture_ts_ms[-1]
    drift = abs(cfr_duration_ms - wall_duration_ms) / max(wall_duration_ms, 100.0)
    assert drift < 0.05, f"CFR drift too high: {drift:.4f}"
    # Every frame timestamp maps 1:1 to frame_idx = round(ts_ms / 1000 * 30)
    assert emitted == int(round((5200.0 / 1000.0) * fps)) + 1


# ---------------------------------------------------------------------------
# 6. Phase 3 Pixel-Only Privilege Boundary & Leakage Audit
# ---------------------------------------------------------------------------

def test_phase3_pixel_only_boundary_and_audit(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        assert_pixel_only_payload({"selector": "#submit-btn", "goal": "Submit"})
    with pytest.raises(ValueError):
        assert_pixel_only_payload({"a11y_tree": [], "goal": "Submit"})

    assert detect_privilege_leakage("Click the element with data-testid='save-btn'")
    assert detect_privilege_leakage("Found via /api/crm/customers endpoint")
    assert not detect_privilege_leakage("The blue Save button is visible in the bottom right corner of the modal dialog.")

    client = MuzeTeacherClient(
        env_file=None,
        api_keys=["sk-mock-0"],
        cache_path=tmp_path / "p3_cache",
    )

    def mock_p3(payload, api_key):
        sys_txt = payload["messages"][0]["content"]
        if "reasoning writer" in sys_txt:
            user_txt = payload["messages"][1]["content"][0]["text"]
            if "is_s3_interrupt=true" in user_txt:
                return 200, _fake_ok_body(json.dumps({"think": "Wait, a warning dialog appeared over the table so I must dismiss it before continuing the task."})), "", None
            return 200, _fake_ok_body(json.dumps({"think": "The blue Edit button sits on the right side of Ben Patel's table row and is ready to click."})), "", None
        # Reproducer returns matching click coordinates
        return 200, _fake_ok_body(json.dumps({"action_type": "click", "point_norm": [0.81, 0.34], "confidence": 0.95})), "", None

    client._post_sync_raw = mock_p3  # type: ignore[method-assign]

    st_reg = rewrite_and_verify_step(
        client,
        step_idx=0,
        frame_png=b"\x89PNG\r\n\x1a\n",
        goal="Edit Ben Patel",
        action_type="click",
        point_norm=[0.80, 0.35],
        is_s3_interrupt=False,
    )
    assert st_reg.status == "kept_cot" and st_reg.reproduced_ok
    assert not st_reg.think_text.startswith("Wait")

    st_s3 = rewrite_and_verify_step(
        client,
        step_idx=1,
        frame_png=b"\x89PNG\r\n\x1a\n",
        goal="Edit Ben Patel",
        action_type="click",
        point_norm=[0.80, 0.35],
        is_s3_interrupt=True,
    )
    assert st_s3.status == "kept_cot" and st_s3.think_text.startswith("Wait")

    audit = sample_leakage_audit([st_reg, st_s3], sample_size=10)
    assert audit["leakage_rate"] == 0.0 and audit["passes_target_under_2pct"]

    # Confirm Phase 3 user prompt contains zero forbidden selector/DOM keys
    msgs = build_phase3_rewrite_messages(frame_png=b"png", goal="Click Save", action_type="click", point_norm=[0.5, 0.5])
    user_text = msgs[1]["content"][0]["text"]
    assert "a11y_tree" not in user_text and "data-testid" not in user_text and "selector" not in user_text

    client.close()


def test_layout_seed_jitter_opt_in_and_deterministic() -> None:
    for app_id in TRAIN_APPS:
        with DeterministicAppServer(app_id, seed=11, simulate_latency=False) as srv:
            with urllib.request.urlopen(srv.base_url + "/", timeout=5) as resp:
                base_html = resp.read().decode("utf-8")
            with urllib.request.urlopen(srv.base_url + "/?layout_seed=none", timeout=5) as resp:
                none_html = resp.read().decode("utf-8")
            assert base_html == none_html
            assert "jitterDone" not in base_html

            with urllib.request.urlopen(srv.base_url + "/?layout_seed=123", timeout=5) as resp:
                j1 = resp.read().decode("utf-8")
            with urllib.request.urlopen(srv.base_url + "/?layout_seed=123", timeout=5) as resp:
                j2 = resp.read().decode("utf-8")
            with urllib.request.urlopen(srv.base_url + "/?layout_seed=456", timeout=5) as resp:
                j3 = resp.read().decode("utf-8")
            assert j1 == j2
            assert j1 != j3
            assert j1 != base_html
            assert "jitterDone" in j1
            assert "translate(" in j1
            assert "http://" not in j1 and "https://" not in j1

        with DeterministicAppServer(app_id, seed=11, layout_seed=777, simulate_latency=False) as srv_j:
            with urllib.request.urlopen(srv_j.base_url + "/", timeout=5) as resp:
                html_j = resp.read().decode("utf-8")
            assert "jitterDone" in html_j
            assert "translate(" in html_j
