"""Phase 2: 1x student-speed ZERO-PAUSE continuous 30-FPS lossless RGB renderer.

Implements Blueprint §5.2 Phase 2 invariants:
- Fresh seeded DeterministicAppServer + Playwright headless Chromium (`1280x704`).
- ZERO pause / ZERO `cgroup.freeze` during recording!
- Continuous 30-FPS lossless RGB capture piped directly into ffmpeg (`libx264rgb -crf 0`) + guest monotonic clock log.
- Sampled student decode speed factor (`2–8 ms/tok`).
- Live `+16.7ms` fresh-frame guard in the loop:
  - `[ack #k: dispatched]`
  - `[ack #k: rejected: target_changed]`
  - `[ack #k: rejected: user_input_pending]`
- A/B/C/D branch deviation handler:
  - A: natural guard rejection -> keep as real S1 sample
  - B: premature dispatch -> bump timing offset & FULL clean continuous rerender
  - C: valid different state branch -> complete new branch script & FULL clean continuous rerender
  - D: non-reproducible failure -> drop & log
- Clean `rerender_flipped_scripts(...)` entrypoint for `SFT-v1 -> 32+32` CoT/0-CoT flips!
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .apps.server import DeterministicAppServer
from .phase1_scripts import SemanticScript, SemanticStep, _exec_playwright_action
from .scenarios import (
    ScenarioPlan,
    build_s4_five_section_prefix,
    plan_scenario,
)
from .t_feasible import FeasibleTimingResult, retime_script_steps
from .tasks.templates import TaskTemplate, get_template

STUDENT_MS_PER_TOK_RANGE: tuple[float, float] = (2.0, 8.0)
TARGET_FPS = 30
FRAME_INTERVAL_S = 1.0 / TARGET_FPS
FRESH_FRAME_AVG_WAIT_MS = 16.7


@dataclass
class GuardReceipt:
    seq: int
    step_idx: int
    t_close_ms: float
    t_fresh_frame_ms: float
    status: str  # "dispatched" | "rejected: target_changed" | "rejected: user_input_pending"
    patch_diff: float = 0.0

    def format_ack(self) -> str:
        return f"[ack #{self.seq}: {self.status}]"


@dataclass
class RenderResult:
    script_id: str
    variant_id: str
    template_id: str
    app_id: str
    scenario: str
    s4_start_prefix: bool
    kept: bool
    branch_code: str  # "OK" | "A_keep_s1" | "B_rerender_offset" | "C_rerender_branch" | "D_drop"
    checker_passed: bool
    video_path: str | None
    video_bytes: int
    duration_ms: float
    frame_count: int
    student_ms_per_tok: float
    fps: float
    receipts: list[dict[str, Any]] = field(default_factory=list)
    feasible_timings: list[dict[str, Any]] = field(default_factory=list)
    frame_timestamps_ms: list[float] = field(default_factory=list)
    s4_prefix: dict[str, Any] | None = None
    rerender_attempts: int = 1
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_patch_diff_l1(img_a_bytes: bytes, img_b_bytes: bytes, point_norm: list[float] | None) -> float:
    """Fast normalized L1 difference around target `3x3` patch (or full image if point missing)."""
    try:
        from PIL import Image  # type: ignore
        import numpy as np  # type: ignore

        a = np.asarray(Image.open(io.BytesIO(img_a_bytes)).convert("RGB"), dtype=np.int16)
        b = np.asarray(Image.open(io.BytesIO(img_b_bytes)).convert("RGB"), dtype=np.int16)
        if a.shape != b.shape:
            return 1.0
        h, w = a.shape[:2]
        if point_norm is not None and len(point_norm) == 2:
            cx = int(max(0, min(w - 1, round(point_norm[0] * w))))
            cy = int(max(0, min(h - 1, round(point_norm[1] * h))))
            hw, hh = 48, 48  # ~3x3 merged 32x32 grid neighborhood
            x1, x2 = max(0, cx - hw), min(w, cx + hw)
            y1, y2 = max(0, cy - hh), min(h, cy + hh)
            diff = np.abs(a[y1:y2, x1:x2] - b[y1:y2, x1:x2]).mean() / 255.0
        else:
            diff = np.abs(a - b).mean() / 255.0
        return float(diff)
    except Exception:
        return 0.0 if img_a_bytes == img_b_bytes else 0.15


def check_fresh_frame_guard(
    *,
    seq: int,
    step_idx: int,
    t_close_ms: float,
    t_fresh_frame_ms: float,
    pre_act_frame_bytes: bytes,
    fresh_frame_bytes: bytes,
    point_norm: list[float] | None,
    user_input_pending: bool = False,
    target_diff_threshold: float = 0.035,
) -> GuardReceipt:
    """Online-equivalent `+16.7ms` fresh-frame pre-dispatch guard (Blueprint §4.3)."""
    if user_input_pending:
        return GuardReceipt(seq, step_idx, t_close_ms, t_fresh_frame_ms, "rejected: user_input_pending", 0.0)
    diff = _compute_patch_diff_l1(pre_act_frame_bytes, fresh_frame_bytes, point_norm)
    if diff > target_diff_threshold:
        return GuardReceipt(seq, step_idx, t_close_ms, t_fresh_frame_ms, "rejected: target_changed", round(diff, 5))
    return GuardReceipt(seq, step_idx, t_close_ms, t_fresh_frame_ms, "dispatched", round(diff, 5))


def _resolve_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def _build_ffmpeg_lossless_cmd(out_mp4: Path, width: int, height: int, fps: int) -> list[str]:
    ffmpeg_bin = _resolve_ffmpeg()
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary not found in PATH (required for lossless 30-FPS RGB capture).")
    return [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264rgb",
        "-threads",
        "1",
        "-crf",
        "0",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "rgb24",
        str(out_mp4),
    ]


def classify_branch_deviation(
    *,
    guard_rejected: bool,
    checker_passed: bool,
    hit_miss_early: bool,
    state_diverged_legally: bool,
) -> str:
    """Blueprint §5.2 A/B/C/D branch deviation classification."""
    if checker_passed and guard_rejected:
        return "A_keep_s1"
    if checker_passed:
        return "OK"
    if hit_miss_early:
        return "B_rerender_offset"
    if state_diverged_legally:
        return "C_rerender_branch"
    return "D_drop"


def render_script_phase2(
    script: SemanticScript,
    *,
    output_dir: str | Path,
    variant_id: str = "v0",
    scenario_plan: ScenarioPlan | None = None,
    seed_offset: int = 0,
    fps: int = TARGET_FPS,
    allow_eval_only: bool = False,
    max_rerender_attempts: int = 3,
    branch_c_continuation_fn: Callable[[SemanticScript, dict[str, Any]], SemanticScript | None] | None = None,
    prior_receipts: list[dict[str, Any]] | None = None,
    prior_note: str | None = None,
    headless_api_fallback: bool = False,
) -> RenderResult:
    """Render one verified IR script continuously at 30 FPS lossless RGB with ZERO pause."""
    template = get_template(script.template_id)
    if template.eval_only and not allow_eval_only:
        raise ValueError(f"Refusing to render eval_only template {template.template_id!r} for training.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"p2:{script.script_id}:{variant_id}:{seed_offset}")
    plan = scenario_plan or plan_scenario(rng, num_steps=len(script.steps), eval_only_modal=template.eval_only)
    ms_per_tok = round(rng.uniform(*STUDENT_MS_PER_TOK_RANGE), 3)
    themes = ["light", "dark", "slate", "warm", "compact"]
    _h = int(hashlib.sha256(f"{script.script_id}:{variant_id}".encode("utf-8")).hexdigest()[:8], 16)
    theme = themes[(_h + seed_offset) % len(themes)]
    font_scale = rng.choice([0.92, 1.0, 1.08, 1.15])

    # Strictly pre-episode S4 prefix built at s=0 (ZERO current-episode future receipt leakage!)
    pre_episode_receipts = [dict(r) for r in (prior_receipts or [])]
    s4_prefix = (
        build_s4_five_section_prefix(
            system_prompt="You are a real-time full-duplex GUI agent.",
            goal_stack=[script.goal],
            receipts=pre_episode_receipts,
            past_note=prior_note or ("Completed prior workspace task." if pre_episode_receipts else "Initialized fresh workspace session."),
        )
        if plan.s4_start_prefix
        else None
    )

    timing_offset_ms = 0.0
    active_script = script
    last_branch = "OK"

    for attempt in range(1, max_rerender_attempts + 1):
        video_path = out_dir / f"{script.script_id}_{variant_id}.mkv"
        if headless_api_fallback:
            res = _render_api_dry_run(
                active_script, template, plan, variant_id, ms_per_tok, timing_offset_ms, attempt,
                s4_prefix=s4_prefix,
            )
            return res

        from playwright.sync_api import sync_playwright  # deferred import

        receipts: list[GuardReceipt] = []
        raw_timings: list[dict[str, Any]] = []
        s1_reject_events: list[dict[str, Any]] = []
        s3_modal_dismiss_events: list[dict[str, Any]] = []
        frame_timestamps_ms: list[float] = []
        ff_proc: subprocess.Popen[bytes] | None = None
        guard_rejected_any = False
        user_interrupt_triggered = False
        hit_miss_early = False

        with DeterministicAppServer(
            active_script.app_id,
            seed=active_script.seed,
            theme=theme,
            font_scale=font_scale,
            latency_min_ms=50,
            latency_max_ms=450,
            noop_prob=plan.s2_noop_prob,
        ) as srv:
            init_state = srv.get_state()
            if plan.s2_slow_spike_ms > 0:
                srv.perturb({"kind": "set_slow_spike", "extra_ms": plan.s2_slow_spike_ms})

            # Placeholder clock reset right after page load settles (before frame 0 & distractors!)
            stop_timers = threading.Event()
            t0_mono = time.monotonic()

            def _fire_distractors() -> None:
                for ev in plan.s5_distractors:
                    wait_s = (ev.t_ms / 1000.0) - (time.monotonic() - t0_mono)
                    if wait_s > 0:
                        if stop_timers.wait(wait_s):
                            return
                    if stop_timers.is_set():
                        return
                    cmd = {"kind": ev.kind}
                    cmd.update(ev.params)
                    srv.perturb(cmd)

            distractor_thread = threading.Thread(target=_fire_distractors, daemon=True)

            with sync_playwright() as p:
                exe_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH") or None
                browser = p.chromium.launch(
                    headless=True,
                    executable_path=exe_path,
                    args=["--no-sandbox", "--disable-dev-shm-usage"],
                )
                context = browser.new_context(viewport={"width": active_script.width, "height": active_script.height})
                page = context.new_page()
                page.route(
                    "**/*",
                    lambda route: route.continue_()
                    if route.request.url.startswith(srv.base_url) or route.request.url.startswith("data:")
                    else route.abort(),
                )
                page.goto(srv.base_url, wait_until="domcontentloaded")
                page.wait_for_timeout(600)

                # Reset monotonic clock right before frame 0 so t=0.0s aligns to frame 0 (zero startup padding!)
                t0_mono = time.monotonic()
                distractor_thread.start()

                tmp_video_fd, tmp_video_name = tempfile.mkstemp(prefix="skydive_p2_", suffix=".mkv")
                os.close(tmp_video_fd)
                tmp_video_path = Path(tmp_video_name)
                ff_cmd = _build_ffmpeg_lossless_cmd(tmp_video_path, active_script.width, active_script.height, fps)
                ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
                assert ff_proc.stdin is not None

                # Fast lossless CDP capture bypasses Playwright's extra font/stability waits.
                cdp_session = None
                try:
                    cdp_session = context.new_cdp_session(page)
                except Exception:
                    cdp_session = None

                frame_diff_state: dict[str, Any] = {
                    "prev_png": None,
                    "last_info_change_ms": 0.0,
                    "last_target_change_ms": 0.0,
                    "active_point": None,
                    "cfr_frames_emitted": 0,
                    "unique_captures": 0,
                    "last_raw_png": None,
                }

                def _grab_png() -> bytes:
                    if cdp_session is not None:
                        try:
                            import base64

                            shot = cdp_session.send(
                                "Page.captureScreenshot",
                                {"format": "png", "fromSurface": True, "optimizeForSpeed": True},
                            )
                            return base64.b64decode(shot["data"])
                        except Exception:
                            pass
                    return page.screenshot(type="png", animations="allow")

                def _capture_one_frame() -> bytes:
                    png = _grab_png()
                    ts_ms = round((time.monotonic() - t0_mono) * 1000.0, 2)
                    frame_diff_state["unique_captures"] += 1
                    frame_timestamps_ms.append(ts_ms)
                    prev_p = frame_diff_state["prev_png"]
                    if prev_p is not None and png != prev_p:
                        if _compute_patch_diff_l1(prev_p, png, None) > 0.004:
                            frame_diff_state["last_info_change_ms"] = ts_ms
                        apt = frame_diff_state["active_point"]
                        if apt is not None and _compute_patch_diff_l1(prev_p, png, apt) > 0.006:
                            frame_diff_state["last_target_change_ms"] = ts_ms
                    frame_diff_state["prev_png"] = png
                    frame_diff_state["last_raw_png"] = png
                    # Wall-clock CFR 30-FPS frame-repeat pacing so MKV duration == duration_ms (1:1 alignment!)
                    if ff_proc is not None and ff_proc.stdin is not None:
                        emitted = int(frame_diff_state["cfr_frames_emitted"])
                        target_total = max(emitted + 1, int(round((ts_ms / 1000.0) * fps)) + 1)
                        repeat = max(1, min(fps * 2, target_total - emitted))
                        for _ in range(repeat):
                            ff_proc.stdin.write(png)
                        frame_diff_state["cfr_frames_emitted"] = emitted + repeat
                    return png

                def _capture_for_ms(dur_ms: float) -> bytes:
                    end_t = time.monotonic() + max(0.0, dur_ms / 1000.0)
                    last_png = _capture_one_frame()
                    while time.monotonic() < end_t:
                        f_start = time.monotonic()
                        last_png = _capture_one_frame()
                        rem = FRAME_INTERVAL_S - (time.monotonic() - f_start)
                        if rem > 0.001:
                            time.sleep(rem)
                    return last_png

                seq = 0
                prev_settled_ms = 0.0
                for step in active_script.steps:
                    t_enable_ms = round((time.monotonic() - t0_mono) * 1000.0, 2)
                    frame_diff_state["active_point"] = step.point_norm
                    frame_diff_state["last_target_change_ms"] = t_enable_ms
                    pre_png = _capture_one_frame()

                    # Scenario S3: inject unexpected modal (or twin benign corner micro-change) mid-think
                    if plan.scenario == "s3" and step.step_idx == 0:
                        if plan.is_s3_positive and plan.s3_modal_template is not None:
                            srv.perturb({"kind": "s3_modal", "template_id": plan.s3_modal_template.template_id})
                        else:
                            srv.perturb({"kind": "benign_corner", "text": "Autosaved just now"})
                        _capture_for_ms(plan.s3_inject_offset_ms or 120.0)

                    # Scenario S1: pre-dispatch layout shift / banner before target step
                    if plan.scenario == "s1" and plan.s1_shift_before_step == step.step_idx:
                        if plan.s1_benign_neighbor_only:
                            srv.perturb({"kind": "benign_corner", "text": "Badge updated"})
                        else:
                            srv.perturb({"kind": "s1_shift", "height_px": 72})

                    # Sampled student decode latency (ms_per_tok * expected_tokens + timing_offset_ms)
                    think_toks = step.expected_tokens if step.use_cot else max(8, step.expected_tokens // 3)
                    decode_ms = (think_toks * ms_per_tok) + timing_offset_ms
                    _capture_for_ms(decode_ms)
                    # P0-3: Freeze causal pre-dispatch timing edges STRICTLY BEFORE t_close_ms / action dispatch!
                    # (Previously read AFTER _exec_playwright_action + 180ms capture, causing 75-84% causal inversions.)
                    pre_dispatch_target_stable = max(t_enable_ms, float(frame_diff_state["last_target_change_ms"]))
                    pre_dispatch_info_edge = max(t_enable_ms, float(frame_diff_state["last_info_change_ms"]))
                    # Measure t_close_ms AFTER decode capture finishes (guarantees t_close_ms <= t_fresh_ms!)
                    t_close_ms = round((time.monotonic() - t0_mono) * 1000.0, 2)
                    # Cap pre-dispatch edge strictly before t_close_ms to prevent frame-poll race inversion
                    pre_dispatch_target_stable = min(pre_dispatch_target_stable, max(0.0, t_close_ms - 1.0))
                    pre_dispatch_info_edge = min(pre_dispatch_info_edge, max(0.0, t_close_ms - 1.0))

                    # Live +16.7ms fresh-frame guard wait (1st fresh frame after <|act|> close)
                    _capture_for_ms(FRESH_FRAME_AVG_WAIT_MS)
                    fresh_png = _capture_one_frame()
                    t_fresh_ms = round((time.monotonic() - t0_mono) * 1000.0, 2)

                    # Scenario user_interrupt during atomic <|act|>
                    is_user_int = (plan.scenario == "user_interrupt" and plan.interrupt_phase == "act" and step.step_idx == 0 and not user_interrupt_triggered)
                    if is_user_int:
                        user_interrupt_triggered = True

                    seq += 1
                    rec = check_fresh_frame_guard(
                        seq=seq,
                        step_idx=step.step_idx,
                        t_close_ms=t_close_ms,
                        t_fresh_frame_ms=t_fresh_ms,
                        pre_act_frame_bytes=pre_png,
                        fresh_frame_bytes=fresh_png,
                        point_norm=step.point_norm,
                        user_input_pending=is_user_int,
                    )
                    receipts.append(rec)

                    can_dispatch = (rec.status == "dispatched")
                    if not can_dispatch:
                        guard_rejected_any = True
                        # Real UI recovery (NO backdoor s1_clear!): click banner dismiss if visible
                        if plan.scenario == "s1" and not plan.s1_benign_neighbor_only:
                            try:
                                btn = page.locator('[data-testid="s1-banner-close"]')
                                if btn.count() > 0 and btn.is_visible():
                                    btn.click(timeout=1500)
                            except Exception:
                                pass
                        _capture_for_ms(140.0)
                        pre_png2 = _capture_one_frame()
                        t_close2_ms = round((time.monotonic() - t0_mono) * 1000.0, 2)
                        _capture_for_ms(FRESH_FRAME_AVG_WAIT_MS)
                        fresh_png2 = _capture_one_frame()
                        t_fresh2_ms = round((time.monotonic() - t0_mono) * 1000.0, 2)
                        seq += 1
                        rec2 = check_fresh_frame_guard(
                            seq=seq,
                            step_idx=step.step_idx,
                            t_close_ms=t_close2_ms,
                            t_fresh_frame_ms=t_fresh2_ms,
                            pre_act_frame_bytes=pre_png2,
                            fresh_frame_bytes=fresh_png2,
                            point_norm=step.point_norm,
                            user_input_pending=False,
                        )
                        receipts.append(rec2)
                        can_dispatch = (rec2.status == "dispatched")
                        s1_reject_events.append(
                            {
                                "step_idx": step.step_idx,
                                "reject_seq": rec.seq,
                                "retry_seq": rec2.seq,
                                "t_reject_close_ms": rec.t_close_ms,
                                "t_reject_fresh_ms": rec.t_fresh_frame_ms,
                                "t_retry_close_ms": rec2.t_close_ms,
                                "t_retry_fresh_ms": rec2.t_fresh_frame_ms,
                                "reject_status": rec.status,
                                "retry_status": rec2.status,
                                "patch_diff": rec.patch_diff,
                                "action_type": step.action_type,
                                "point_norm": step.point_norm,
                                "supervised_expansion": True,
                            }
                        )

                    # P0-4: Explicit supervised S3 modal-dismissal action event (replaces silent un-supervised click!)
                    if plan.scenario == "s3" and plan.is_s3_positive and step.step_idx == 0:
                        try:
                            modal = page.locator('[data-testid="s3-modal"]')
                            if modal.count() > 0 and modal.is_visible():
                                btn_m = page.locator('[data-testid="s3-modal-primary"]')
                                m_box = btn_m.bounding_box(timeout=1500) if btn_m.count() > 0 else None
                                if m_box is None or m_box.get("width", 0.0) <= 0.0 or m_box.get("height", 0.0) <= 0.0:
                                    # Never fabricate hardcoded [0.5, 0.55] coordinates if modal button bbox is missing
                                    hit_miss_early = True
                                else:
                                    m_pt_norm = [
                                        round((m_box["x"] + m_box["width"] / 2.0) / active_script.width, 5),
                                        round((m_box["y"] + m_box["height"] / 2.0) / active_script.height, 5),
                                    ]
                                    t_m_close = round((time.monotonic() - t0_mono) * 1000.0, 2)
                                    _capture_for_ms(FRESH_FRAME_AVG_WAIT_MS)
                                    _capture_one_frame()
                                    t_m_fresh = round((time.monotonic() - t0_mono) * 1000.0, 2)
                                    btn_m.click(timeout=2000)
                                    seq += 1
                                    receipts.append(
                                        GuardReceipt(
                                            seq=seq,
                                            step_idx=step.step_idx,
                                            t_close_ms=t_m_close,
                                            t_fresh_frame_ms=t_m_fresh,
                                            status="dispatched",
                                            patch_diff=0.0,
                                        )
                                    )
                                    s3_modal_dismiss_events.append(
                                        {
                                            "step_idx": step.step_idx,
                                            "receipt_seq": seq,
                                            "t_close_ms": t_m_close,
                                            "t_fresh_frame_ms": t_m_fresh,
                                            "action_type": "click",
                                            "selector": '[data-testid="s3-modal-primary"]',
                                            "point_norm": m_pt_norm,
                                            "modal_template_id": plan.s3_modal_template.template_id if plan.s3_modal_template else None,
                                            "pivot_word": plan.s3_pivot_word,
                                            "supervised": True,
                                        }
                                    )
                                    _capture_for_ms(90.0)
                        except Exception:
                            hit_miss_early = True

                    # Execute the action ONLY if guard approved dispatch
                    if can_dispatch:
                        if step.api_method and step.api_path and step.action_type == "api":
                            srv.api_call(step.api_method, step.api_path, step.api_body)
                        else:
                            try:
                                _exec_playwright_action(page, asdict(step), active_script.width, active_script.height)
                            except Exception:
                                if step.api_method and step.api_path:
                                    srv.api_call(step.api_method, step.api_path, step.api_body)
                                else:
                                    hit_miss_early = True
                    else:
                        hit_miss_early = True

                    _capture_for_ms(180.0)
                    settled_ms = round((time.monotonic() - t0_mono) * 1000.0, 2)
                    raw_timings.append(
                        {
                            "step_idx": step.step_idx,
                            "target_enabled_ms": t_enable_ms,
                            "target_pixel_stable_ms": pre_dispatch_target_stable,
                            "last_info_change_ms": pre_dispatch_info_edge,
                            "prev_effect_settled_ms": prev_settled_ms,
                            "user_instruction_done_ms": 0.0,
                            "observed_exec_ms": t_fresh_ms,
                        }
                    )
                    prev_settled_ms = settled_ms

                _capture_for_ms(220.0)
                capture_end_ms = round((time.monotonic() - t0_mono) * 1000.0, 2)
                cfr_total_frames = int(frame_diff_state["cfr_frames_emitted"])
                unique_captures = int(frame_diff_state["unique_captures"])
                cfr_duration_ms = round((cfr_total_frames / float(fps)) * 1000.0, 2)
                try:
                    if ff_proc.stdin is not None:
                        ff_proc.stdin.close()
                    ff_rc = ff_proc.wait(timeout=45)
                    if ff_rc == 0 and tmp_video_path.exists() and tmp_video_path.stat().st_size > 0:
                        shutil.copyfile(str(tmp_video_path), str(video_path))
                finally:
                    tmp_video_path.unlink(missing_ok=True)
                browser.close()

            stop_timers.set()
            if distractor_thread.is_alive():
                distractor_thread.join(timeout=1.0)

            fin_state = srv.get_state()
            passed = template.verify(init_state, fin_state)
            duration_ms = capture_end_ms
            wall_with_teardown_ms = round((time.monotonic() - t0_mono) * 1000.0, 2)
            cfr_drift_pct = round(abs(cfr_duration_ms - duration_ms) / max(100.0, duration_ms) * 100.0, 2)
            assert cfr_drift_pct < 5.0, (
                f"CFR 30-FPS drift exceeded 5%: encoded={cfr_duration_ms}ms vs capture_end={duration_ms}ms ({cfr_drift_pct}%)"
            )
            state_diverged = (not passed) and (srv.get_fingerprint() != active_script.final_fingerprint) and (not hit_miss_early)

        branch_code = classify_branch_deviation(
            guard_rejected=guard_rejected_any,
            checker_passed=passed,
            hit_miss_early=hit_miss_early,
            state_diverged_legally=state_diverged,
        )
        last_branch = branch_code

        if branch_code == "B_rerender_offset" and attempt < max_rerender_attempts:
            timing_offset_ms += 120.0
            continue
        if branch_code == "C_rerender_branch" and attempt < max_rerender_attempts and branch_c_continuation_fn is not None:
            new_script = branch_c_continuation_fn(active_script, fin_state)
            if new_script is not None:
                active_script = new_script
                continue

        kept = branch_code in ("OK", "A_keep_s1")
        v_bytes = video_path.stat().st_size if video_path.exists() else 0
        feasible = retime_script_steps(raw_timings, tick_ms=1000.0 / fps)
        return RenderResult(
            script_id=active_script.script_id,
            variant_id=variant_id,
            template_id=template.template_id,
            app_id=active_script.app_id,
            scenario=plan.scenario,
            s4_start_prefix=plan.s4_start_prefix,
            kept=kept,
            branch_code=branch_code,
            checker_passed=passed,
            video_path=str(video_path) if video_path.exists() else None,
            video_bytes=v_bytes,
            duration_ms=duration_ms,
            frame_count=cfr_total_frames,
            student_ms_per_tok=ms_per_tok,
            fps=float(fps),
            receipts=[asdict(r) for r in receipts],
            feasible_timings=[asdict(t) for t in feasible],
            frame_timestamps_ms=frame_timestamps_ms,
            s4_prefix=s4_prefix,
            rerender_attempts=attempt,
            meta={
                "theme": theme,
                "font_scale": font_scale,
                "is_s3_positive": plan.is_s3_positive,
                "s3_template_id": plan.s3_modal_template.template_id if plan.s3_modal_template else None,
                "s3_fork_loss_weight": plan.s3_fork_loss_weight,
                "oversample_copies": plan.oversample_copies,
                "s3_pivot_word": plan.s3_pivot_word,
                "interrupt_phase": plan.interrupt_phase,
                "s1_reject_events": s1_reject_events,
                "s3_modal_dismiss_events": s3_modal_dismiss_events,
                "completion_sleep_ms": round(prev_settled_ms + 350.0, 2),
                "s4_prior_receipt_count": len(pre_episode_receipts),
                "unique_captures": unique_captures,
                "cfr_total_frames": cfr_total_frames,
                "cfr_encoded_duration_ms": cfr_duration_ms,
                "cfr_duration_drift_pct": cfr_drift_pct,
                "wall_with_teardown_ms": wall_with_teardown_ms,
                "unique_capture_fps": round(unique_captures / max(0.001, duration_ms / 1000.0), 2),
            },
        )

    return RenderResult(
        script_id=active_script.script_id,
        variant_id=variant_id,
        template_id=template.template_id,
        app_id=active_script.app_id,
        scenario=plan.scenario,
        s4_start_prefix=plan.s4_start_prefix,
        kept=False,
        branch_code=last_branch,
        checker_passed=False,
        video_path=None,
        video_bytes=0,
        duration_ms=0.0,
        frame_count=0,
        student_ms_per_tok=ms_per_tok,
        fps=float(fps),
        rerender_attempts=max_rerender_attempts,
    )


def _render_api_dry_run(
    script: SemanticScript,
    template: TaskTemplate,
    plan: ScenarioPlan,
    variant_id: str,
    ms_per_tok: float,
    timing_offset_ms: float,
    attempt: int,
    *,
    s4_prefix: dict[str, Any] | None = None,
) -> RenderResult:
    """Fast CPU-only dry-run verifying guard, t_feasible, scenario & S4 prefix wiring without Chromium."""
    srv = DeterministicAppServer(script.app_id, seed=script.seed, simulate_latency=False)
    init_state = srv.get_state()
    receipts: list[GuardReceipt] = []
    raw_timings: list[dict[str, Any]] = []
    frame_timestamps_ms: list[float] = []
    t_ms = 0.0
    for i, step in enumerate(script.steps):
        t_enable = t_ms
        think_toks = step.expected_tokens if step.use_cot else max(8, step.expected_tokens // 3)
        decode_ms = (think_toks * ms_per_tok) + timing_offset_ms
        t_close = t_ms + decode_ms
        t_fresh = t_close + FRESH_FRAME_AVG_WAIT_MS
        frame_timestamps_ms.append(round(t_fresh, 2))
        pre_b = b"frame_a"
        fresh_b = b"frame_changed" if (plan.scenario == "s1" and plan.s1_shift_before_step == i and not plan.s1_benign_neighbor_only) else b"frame_a"
        rec = check_fresh_frame_guard(
            seq=i + 1,
            step_idx=i,
            t_close_ms=round(t_close, 2),
            t_fresh_frame_ms=round(t_fresh, 2),
            pre_act_frame_bytes=pre_b,
            fresh_frame_bytes=fresh_b,
            point_norm=step.point_norm,
            user_input_pending=(plan.scenario == "user_interrupt" and plan.interrupt_phase == "act" and i == 0),
        )
        receipts.append(rec)
        if step.api_method and step.api_path:
            srv.api_call(step.api_method, step.api_path, step.api_body)
        t_settled = t_fresh + 160.0
        raw_timings.append(
            {
                "step_idx": i,
                "target_enabled_ms": t_enable,
                "target_pixel_stable_ms": t_enable + 33.3,
                "last_info_change_ms": t_enable + 33.3,
                "prev_effect_settled_ms": t_ms,
                "user_instruction_done_ms": 0.0,
            }
        )
        t_ms = t_settled

    passed = template.verify(init_state, srv.get_state())
    feasible = retime_script_steps(raw_timings, tick_ms=1000.0 / TARGET_FPS)
    guard_rej = any(r.status != "dispatched" for r in receipts)
    branch = classify_branch_deviation(
        guard_rejected=guard_rej,
        checker_passed=passed,
        hit_miss_early=False,
        state_diverged_legally=False,
    )
    return RenderResult(
        script_id=script.script_id,
        variant_id=variant_id,
        template_id=template.template_id,
        app_id=script.app_id,
        scenario=plan.scenario,
        s4_start_prefix=plan.s4_start_prefix,
        kept=branch in ("OK", "A_keep_s1"),
        branch_code=branch,
        checker_passed=passed,
        video_path=None,
        video_bytes=0,
        duration_ms=round(t_ms, 2),
        frame_count=int(math.ceil(t_ms / (1000.0 / TARGET_FPS))),
        student_ms_per_tok=ms_per_tok,
        fps=float(TARGET_FPS),
        receipts=[asdict(r) for r in receipts],
        feasible_timings=[asdict(t) for t in feasible],
        frame_timestamps_ms=frame_timestamps_ms,
        s4_prefix=s4_prefix,
        rerender_attempts=attempt,
        meta={"dry_run": True, "s3_fork_loss_weight": plan.s3_fork_loss_weight},
    )


def rerender_flipped_scripts(
    scripts: list[SemanticScript],
    flips: list[dict[str, Any]],
    *,
    output_dir: str | Path,
    headless_api_fallback: bool = False,
) -> list[RenderResult]:
    """Clean Phase 2 re-render entrypoint for `SFT-v1 -> 32+32` flipped `(script_id, step_idx)` labels.

    Each item in `flips` has: `{"script_id": str, "step_idx": int, "new_use_cot": bool, "new_expected_tokens": int?}`.
    Only scripts containing at least one flip are re-rendered cleanly with updated timing!
    """
    by_script: dict[str, list[dict[str, Any]]] = {}
    for fl in flips:
        by_script.setdefault(str(fl["script_id"]), []).append(fl)

    results: list[RenderResult] = []
    script_map = {s.script_id: s for s in scripts}
    for sid, fl_list in by_script.items():
        orig = script_map.get(sid)
        if orig is None:
            continue
        # Clone steps and apply CoT <-> 0-CoT flips
        new_steps: list[SemanticStep] = [SemanticStep(**asdict(st)) for st in orig.steps]
        for fl in fl_list:
            idx = int(fl["step_idx"])
            if 0 <= idx < len(new_steps):
                new_use_cot = bool(fl["new_use_cot"])
                new_steps[idx].use_cot = new_use_cot
                if "new_expected_tokens" in fl:
                    new_steps[idx].expected_tokens = int(fl["new_expected_tokens"])
                else:
                    new_steps[idx].expected_tokens = 42 if new_use_cot else 18
        updated = SemanticScript(**{**{k: v for k, v in asdict(orig).items() if k != "steps"}, "steps": new_steps})
        res = render_script_phase2(
            updated,
            output_dir=output_dir,
            variant_id="v2_flipped",
            headless_api_fallback=headless_api_fallback,
        )
        results.append(res)
    return results
