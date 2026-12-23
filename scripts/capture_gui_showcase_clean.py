#!/usr/bin/env python3
"""Reusable Pure-Clean 1.0x Real-Time GUI Showcase Capture & Encoder for Qwen-Skydive.

Produces 100% authentic, unobstructed 1280x704 30-FPS H.264 (+faststart) GUI screen recordings
(`video_mode="clean"`, `chapter_card_s=0.0`, ZERO baked HUD/text/boxes/crosshairs) paired with
full-fidelity interactive telemetry traces (`sessions` schema) and clean poster PNGs.

Designed for 1-command reuse across model generations (`--model-tag tier_a` now, `--model-tag tier_b` later):
  Suites:
    1. code_review        — Zero-shot unseen `code_review` (5 chained PR review subtasks, persistent KV)
    2. s3_interrupt       — Live S3 unseen blocking-modal interruption vs twin benign-corner flash control
    3. guard_shift        — Live S1 `+16.7ms` Fresh-Frame Guard layout-shift rejections (x3) & self-recovery
    4. kanban             — Rich visual `kanban` board 5 chained tasks + live followup goals + S3 modal + KV compaction
    5. workspace_commerce — 2-session continuous showcase: `workspace` email triage (+S3) & `commerce_docs` (+S1 shift)
"""

from __future__ import annotations

import argparse
import bisect
import io
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from render_long_realtime_demos import (  # noqa: E402
    FPS,
    VideoPipeWriter,
    _extract_think_and_act,
    _save_png,
    _warmup_triton_and_vit,
)


@dataclass
class SessionPlan:
    session_name: str
    session_title_zh: str
    app_id: str
    is_unseen_app: bool
    template_ids: List[str]
    s3_modals_by_subtask: Dict[int, str] = field(default_factory=dict)
    s1_shifts_by_subtask: Dict[int, Tuple[int, str]] = field(default_factory=dict)
    benign_by_subtask: Dict[int, str] = field(default_factory=dict)
    preempt_mid_think_subtasks: List[int] = field(default_factory=list)
    target_min_wall_s: float = 20.0
    max_wall_s: float = 46.0
    max_ticks_per_subtask: int = 8
    seed: int = 42


def _build_suite_plans(suite: str) -> Tuple[str, List[SessionPlan]]:
    if suite == "code_review":
        return (
            "showcase_code_review_1x_realtime",
            [
                SessionPlan(
                    session_name="session_code_review_unseen",
                    session_title_zh="零样本未见过应用 code_review（单会话持久 KV 串联 5 项 PR 审查任务）",
                    app_id="code_review",
                    is_unseen_app=True,
                    template_ids=[
                        "eval_cr_01_approve_201",
                        "eval_cr_07_comment_201",
                        "eval_cr_05_merge_201",
                        "eval_cr_02_approve_202",
                        "eval_cr_06_merge_202",
                    ],
                    target_min_wall_s=24.0,
                    max_wall_s=45.0,
                    max_ticks_per_subtask=8,
                    seed=42,
                )
            ],
        )
    if suite == "s3_interrupt":
        return (
            "showcase_s3_interrupt_1x_realtime",
            [
                SessionPlan(
                    session_name="session_a_s3_unseen_modals",
                    session_title_zh="正样本对照：未见过 S3 阻塞弹窗实时打断与恢复（eval_license_renewal + eval_two_factor）",
                    app_id="file_manager",
                    is_unseen_app=True,
                    template_ids=[
                        "eval_fm_04_rename",
                        "eval_fm_05_rename",
                        "eval_fm_01_mkdir",
                    ],
                    s3_modals_by_subtask={
                        0: "eval_license_renewal",
                        1: "eval_two_factor",
                    },
                    preempt_mid_think_subtasks=[0, 1],
                    target_min_wall_s=18.0,
                    max_wall_s=34.0,
                    max_ticks_per_subtask=8,
                    seed=42,
                ),
                SessionPlan(
                    session_name="session_b_benign_corner_control",
                    session_title_zh="负样本对照：良性角落状态栏闪烁（Dual-Key 仅增量更新角落块，零误打断）",
                    app_id="file_manager",
                    is_unseen_app=True,
                    template_ids=[
                        "eval_fm_04_rename",
                        "eval_fm_06_rename",
                    ],
                    benign_by_subtask={
                        0: "Sync 12:01",
                        1: "Sync 12:02",
                    },
                    target_min_wall_s=12.0,
                    max_wall_s=24.0,
                    max_ticks_per_subtask=7,
                    seed=43,
                ),
            ],
        )
    if suite == "guard_shift":
        return (
            "showcase_guard_shift_1x_realtime",
            [
                SessionPlan(
                    session_name="session_guard_s1_multi_shift",
                    session_title_zh="S1 +16.7ms 护栏连续 3 次布局漂移拦截（[ack: rejected]）与坐标重锚定自恢复",
                    app_id="crm",
                    is_unseen_app=False,
                    template_ids=[
                        "crm_01_status_cust-1002",
                        "crm_02_status_cust-1003",
                        "crm_03_status_cust-1001",
                        "crm_06_status_cust-1005",
                    ],
                    s1_shifts_by_subtask={
                        0: (72, "Live Billing Sync Banner (+72px)"),
                        1: (96, "Compliance Notice Banner (+96px)"),
                        2: (64, "CRM Maintenance Strip (+64px)"),
                    },
                    target_min_wall_s=26.0,
                    max_wall_s=48.0,
                    max_ticks_per_subtask=9,
                    seed=42,
                )
            ],
        )
    if suite == "kanban":
        return (
            "showcase_kanban_1x_realtime",
            [
                SessionPlan(
                    session_name="session_kanban_chained_compaction",
                    session_title_zh="可视化看板 Kanban 5 任务连续追加 + 实时阻塞弹窗解除 + 主动 KV 压缩",
                    app_id="kanban",
                    is_unseen_app=False,
                    template_ids=[
                        "kanban_01_move_iss-101",
                        "kanban_02_move_iss-102",
                        "kanban_03_move_iss-103",
                        "kanban_09_update_iss-102",
                        "kanban_10_update_iss-103",
                    ],
                    s3_modals_by_subtask={2: "session_timeout"},
                    target_min_wall_s=28.0,
                    max_wall_s=50.0,
                    max_ticks_per_subtask=8,
                    seed=42,
                )
            ],
        )
    if suite == "workspace_commerce":
        return (
            "showcase_workspace_commerce_1x_realtime",
            [
                SessionPlan(
                    session_name="session_a_workspace_email_triage",
                    session_title_zh="会话 A：Workspace 邮件分拣 + 未见过 S3 合规弹窗实时解除",
                    app_id="workspace",
                    is_unseen_app=False,
                    template_ids=[
                        "ws_01_move_em-1",
                        "ws_07_flag_em-2",
                        "ws_02_move_em-2",
                        "ws_08_flag_em-3",
                    ],
                    s3_modals_by_subtask={1: "eval_audit_freeze"},
                    target_min_wall_s=18.0,
                    max_wall_s=32.0,
                    max_ticks_per_subtask=8,
                    seed=42,
                ),
                SessionPlan(
                    session_name="session_b_commerce_docs_workflow",
                    session_title_zh="会话 B：Commerce & Docs 采购加购/文档编辑/预算表 + 实时 S1 漂移护栏恢复",
                    app_id="commerce_docs",
                    is_unseen_app=False,
                    template_ids=[
                        "cd_01_cart_prd-1",
                        "cd_03_cart_prd-3",
                        "cd_14_doc_edit",
                        "cd_20_sheet_row",
                    ],
                    s1_shifts_by_subtask={1: (72, "Flash Promo Banner (+72px)")},
                    target_min_wall_s=20.0,
                    max_wall_s=34.0,
                    max_ticks_per_subtask=8,
                    seed=42,
                ),
            ],
        )
    raise ValueError(f"Unknown suite: {suite!r}")


def _run_showcase_session(
    plan: SessionPlan,
    tmpl_by_id: Dict[str, Any],
    model: Any,
    tokenizer: Any,
    pt: Any,
    vit: Any,
    browser: Any,
    frames_dir: Path,
    continuous_30fps: bool = False,
    compaction_mode: str = "c2_watermark_rich_dialogue",
    max_uninterrupted_tokens: int = 160,
    model_family: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    force_corner_anchors: bool = False,
) -> Dict[str, Any]:
    """Run one unbroken persistent-KV Playwright desktop session at strict 1.0x wall-clock."""
    import torch
    from skydive.demo.continuous_capture import ContinuousDemoRecorder, execute_playwright_action_smooth
    from skydive.eval.batch0_eval import (
        _crop_image_for_zoom,
        _execute_playwright_action,
        make_g3_gate_config,
        resolve_eval_model_family_and_effort,
    )
    from skydive.farm.apps.server import DeterministicAppServer
    from skydive.protocol.ir import ActionType, CoordConfig, CoordFormat, CoordOrder
    from skydive.runner.compaction import CompactionConfig
    from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner

    grid_hw = (22, 40)
    width, height = 1280, 704
    coord_cfg = CoordConfig(CoordFormat.NORM_1000, CoordOrder.XY)
    gcfg = make_g3_gate_config()  # Upgraded 0.25/48 Dual-Key gate (7d3182c0f05bc698)
    gcfg.force_corner_anchors = bool(force_corner_anchors)
    fam, eff = resolve_eval_model_family_and_effort(model, model_family, reasoning_effort)  # type: ignore[arg-type]

    if frames_dir.exists():
        import shutil
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    subtasks = [tmpl_by_id[tid] for tid in plan.template_ids]
    screen_frames: List[Dict[str, Any]] = []
    frame_counter = 0

    with DeterministicAppServer(plan.app_id, seed=plan.seed, simulate_latency=True) as srv:
        recorder: Optional[ContinuousDemoRecorder] = None
        if continuous_30fps:
            recorder = ContinuousDemoRecorder(browser, frames_dir=frames_dir, width=width, height=height)
            page = recorder.page
        else:
            page = browser.new_page(viewport={"width": width, "height": height})

        page.goto(srv.base_url, wait_until="domcontentloaded")
        try:
            page.wait_for_function(
                """() => {
                    const ov = document.getElementById('loading-overlay');
                    if (ov && ov.classList.contains('open')) return false;
                    const txt = (document.body.innerText || '').trim();
                    if (!txt || txt.startsWith('Loading')) return false;
                    return document.querySelectorAll('table tbody tr, .kanban-card, .issue-card, .pr-item, .email-item, .product-card, button').length > 2;
                }""",
                timeout=4000,
            )
        except Exception:
            pass
        page.wait_for_timeout(160)

        def _grab_clean_rgb() -> Image.Image:
            if recorder is not None:
                return recorder.grab_clean_rgb()
            return Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")

        def _snap_and_record(t_base: float, tag: str) -> Tuple[Image.Image, str, float]:
            nonlocal frame_counter
            img = _grab_clean_rgb()
            t_s = round(time.monotonic() - t_base, 4)
            prefix = "vit" if recorder is not None else "sf"
            p = _save_png(img, frames_dir / f"{prefix}_{frame_counter:04d}_{tag}.png")
            frame_counter += 1
            if recorder is None:
                screen_frames.append({"t_s": t_s, "png": p, "tag": tag})
            return img, p, t_s

        runner = StatefulSessionRunner(
            model=model,
            tokenizer=tokenizer,
            protocol_tokens=pt,
            vit=vit,
            config=RunnerConfig(
                grid_hw=grid_hw,
                coord_config=coord_cfg,
                gate_config=gcfg,
                compaction_config=CompactionConfig(compaction_mode=compaction_mode),  # type: ignore[arg-type]
                max_uninterrupted_tokens=int(max_uninterrupted_tokens),
                model_family=fam,
                reasoning_effort=eff,
                allow_autonomous_sleep=False,
            ),
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if recorder is not None:
            t0_wall = recorder.start()
        else:
            t0_wall = time.monotonic()

        cur_sub_idx = 0
        cur_tmpl = subtasks[cur_sub_idx]
        cur_init_state = srv.get_state()
        subtask_tick_count = 0
        post_pass_narrate_pending = False
        subtask_results: List[Dict[str, Any]] = []
        s1_done_subtasks: set = set()
        s3_done_subtasks: set = set()
        benign_done_subtasks: set = set()
        s1_active = False

        f0, f0_png, _ = _snap_and_record(t0_wall, "init")
        last_captured_img: Image.Image = f0
        just_zoomed = False
        just_said = False
        if hasattr(vit, "reset_pregate"):
            vit.reset_pregate()
        tv0 = time.perf_counter()
        emb0 = vit.encode_frame(f0, target_size=(width, height), pixel_pregate_max_diff=2)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        vit_ms0 = (time.perf_counter() - tv0) * 1000.0

        te0 = time.perf_counter()
        runner.start_session(initial_frame_embeds=emb0, timestamp_sec=0.0, user_goal=cur_tmpl.goal)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        extend_ms0 = (time.perf_counter() - te0) * 1000.0

        ticks_log: List[Dict[str, Any]] = []
        user_events_log: List[Dict[str, Any]] = [
            {
                "t_s": 0.0,
                "kind": "user_goal",
                "template_id": cur_tmpl.template_id,
                "text": cur_tmpl.goal,
                "label_zh": f"目标 1/{len(subtasks)}：{cur_tmpl.template_id}",
            }
        ]
        cum_vis_fed = 880
        cum_vis_dense = 880
        num_disp = 0
        num_rej = 0
        num_compactions = 0
        prev_click_xy: Optional[Tuple[float, float]] = None
        tick_i = 0

        while True:
            t_elapsed = time.monotonic() - t0_wall
            if t_elapsed >= plan.max_wall_s:
                break
            if cur_sub_idx >= len(subtasks):
                break

            t_turn_wall_start = time.monotonic()
            t_tick_start_s = round(t_turn_wall_start - t0_wall, 4)
            perturbed_this_tick = False

            # 1. Live scheduled S3 blocking modal injection (supports unseen eval_only modals!)
            if (
                cur_sub_idx in plan.s3_modals_by_subtask
                and cur_sub_idx not in s3_done_subtasks
                and subtask_tick_count == 1
            ):
                modal_id = plan.s3_modals_by_subtask[cur_sub_idx]
                srv.perturb({"kind": "s3_modal", "template_id": modal_id})
                try:
                    page.wait_for_function("() => document.querySelector('.modal-backdrop.open') !== null", timeout=1500)
                except Exception:
                    pass
                t_ev = round(time.monotonic() - t0_wall, 4)
                page.wait_for_timeout(120)
                s3_done_subtasks.add(cur_sub_idx)
                perturbed_this_tick = True
                user_events_log.append(
                    {
                        "t_s": t_ev,
                        "kind": "s3_modal",
                        "template_id": modal_id,
                        "label_zh": f"实时 S3 阻塞弹窗注入（{modal_id}）",
                    }
                )

            # 2. Live scheduled benign corner status badge update (negative control for S3)
            if (
                cur_sub_idx in plan.benign_by_subtask
                and cur_sub_idx not in benign_done_subtasks
                and subtask_tick_count == 1
            ):
                benign_txt = plan.benign_by_subtask[cur_sub_idx]
                srv.perturb({"kind": "benign_corner", "text": benign_txt})
                page.wait_for_timeout(120)
                benign_done_subtasks.add(cur_sub_idx)
                perturbed_this_tick = True
                t_ev = round(time.monotonic() - t0_wall, 4)
                user_events_log.append(
                    {
                        "t_s": t_ev,
                        "kind": "benign_corner",
                        "text": benign_txt,
                        "label_zh": f"良性角落状态更新（{benign_txt} · 应忽略不误打断）",
                    }
                )

            is_kf = (tick_i == 0)
            quad_coords: List[Tuple[int, int]] = []
            dirty_ratio = 1.0 if is_kf else 0.0
            vis_fed = 880 if is_kf else 0
            mod4_pad = 0
            vit_ms = vit_ms0
            extend_ms = extend_ms0
            frame_png = f0_png
            kv_before_tick = int(runner.seq_len)
            compacted_this_tick = False

            if tick_i > 0:
                if (just_zoomed or just_said) and not perturbed_this_tick:
                    # Option A Active Foveation (#545) & #74 zero-delay post-<|/say|> cadence:
                    # skip screenshot/ViT/Gate so blinking-cursor phantom deltas never break
                    # `<|/say|><think><|act|>` continuation or zoom_observation decoding!
                    just_zoomed = False
                    just_said = False
                    vit_ms = 0.0
                    extend_ms = 0.0
                    vis_fed = 0
                    mod4_pad = 0
                else:
                    just_zoomed = False
                    just_said = False
                    cur_img, frame_png, t_tick_start_s = _snap_and_record(t0_wall, f"t{tick_i:02d}_in")
                    last_captured_img = cur_img
                    tv = time.perf_counter()
                    cur_emb = vit.encode_frame(cur_img, target_size=(width, height), pixel_pregate_max_diff=2)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    vit_ms = (time.perf_counter() - tv) * 1000.0

                    te = time.perf_counter()
                    dec, tick_built, did_compact = runner.ingest_frame_embeds(cur_emb, timestamp_sec=t_tick_start_s)
                    if did_compact:
                        compacted_this_tick = True
                        num_compactions += 1
                        user_events_log.append(
                            {
                                "t_s": round(time.monotonic() - t0_wall, 4),
                                "kind": "kv_compact",
                                "kv_before": kv_before_tick,
                                "kv_after": int(runner.seq_len),
                                "label_zh": f"主动 KV 压缩（{kv_before_tick} → {int(runner.seq_len)}）",
                            }
                        )
                    is_kf = bool(dec.is_keyframe)
                    quad_coords = [(int(r), int(c)) for r, c in dec.quad_coords]
                    dirty_ratio = float(dec.dirty_ratio)
                    if did_compact:
                        vis_fed = 880
                        mod4_pad = 0
                    elif dec.has_visual_update and tick_built is not None:
                        vis_fed = len(tick_built.visual_coords)
                        mod4_pad = int(tick_built.pad_count)
                    else:
                        runner.ingest_wait_heartbeat(t_tick_start_s)
                        vis_fed = 0
                        mod4_pad = 0
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    extend_ms = (time.perf_counter() - te) * 1000.0
                    cum_vis_fed += vis_fed
                    cum_vis_dense += 880

            pre_act_embeds = runner.last_seen_frame_embeds

            # Record exact per-token wall-clock emission timestamps via on_token callback
            token_stream: List[List[Any]] = []
            t_decode_start_s = round(time.monotonic() - t0_wall, 4)

            def _on_tok(_tid: int, piece: str, t_mono: float) -> None:
                token_stream.append([round(t_mono - t0_wall, 4), piece])

            # Optional real mid-think clause preemption check (for S3 suite on subtask tick 0!)
            use_preempt = (
                cur_sub_idx in plan.preempt_mid_think_subtasks
                and cur_sub_idx in plan.s3_modals_by_subtask
                and cur_sub_idx not in s3_done_subtasks
                and subtask_tick_count == 0
            )
            out = runner.decode_micro_turn(
                external_event_pending=(lambda: True) if use_preempt else None,
                on_token=_on_tok,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_decode_end_s = round(time.monotonic() - t0_wall, 4)

            # If the model actually paused mid-<think> at clause yield safe-point, inject the unseen S3 modal NOW!
            if use_preempt and out.stop_reason == "clause_yield" and runner.open_block == "think":
                modal_id = plan.s3_modals_by_subtask[cur_sub_idx]
                srv.perturb({"kind": "s3_modal", "template_id": modal_id})
                try:
                    page.wait_for_function("() => document.querySelector('.modal-backdrop.open') !== null", timeout=1500)
                except Exception:
                    pass
                t_ev = round(time.monotonic() - t0_wall, 4)
                page.wait_for_timeout(120)
                s3_done_subtasks.add(cur_sub_idx)
                user_events_log.append(
                    {
                        "t_s": t_ev,
                        "kind": "s3_modal",
                        "template_id": modal_id,
                        "mid_think_preempt": True,
                        "label_zh": f"思考中途 S3 阻塞弹窗打断（{modal_id}）",
                    }
                )

            n_gen = max(1, len(out.generated_ids))
            dec_ms_tok = out.decode_ms / float(n_gen)
            mode_badge, think_text, cmd_text = _extract_think_and_act(out.generated_text)

            click_xy: Optional[Tuple[float, float]] = None
            zoom_bbox_norm: Optional[List[float]] = None
            resolved_action_type: Optional[str] = str(out.parsed_action.action_type) if out.parsed_action else None
            guard_status: Optional[str] = None
            guard_delta: Optional[float] = None
            ack_text: Optional[str] = None
            guard_ms = 0.0
            t_guard_start_s: Optional[float] = None
            t_guard_end_s: Optional[float] = None
            post_frame_png: Optional[str] = None
            t_post_frame_s: Optional[float] = None
            actual_wait_sec = 0.0

            if out.stop_reason == "act_closed" and out.parsed_action is not None:
                raw_step = out.parsed_action
                if raw_step.action_type == ActionType.ZOOM.value and raw_step.bbox is not None:
                    tg0 = time.perf_counter()
                    t_guard_start_s = round(time.monotonic() - t0_wall, 4)
                    crop_img = _crop_image_for_zoom(last_captured_img, raw_step.bbox)
                    zoom_emb = vit.encode_frame(crop_img)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_zoom_s = round(time.monotonic() - t0_wall, 4)
                    zoom_tick = runner.ingest_zoom_observation(
                        zoom_embeds=zoom_emb,
                        bbox=raw_step.bbox,
                        timestamp_sec=t_zoom_s,
                    )
                    zoom_vis_tok = len(zoom_tick.visual_coords)
                    cum_vis_fed += zoom_vis_tok
                    zoom_bbox_norm = list(runner.active_zoom_bbox) if runner.active_zoom_bbox else None
                    guard_status = "zoom_ready"
                    ack_text = f"[ack: zoom_ready bbox=({','.join(str(int(round(c * 1000))) if max(abs(x) for x in raw_step.bbox) <= 1.0 else str(int(round(c))) for c in raw_step.bbox)})]"
                    guard_ms = (time.perf_counter() - tg0) * 1000.0
                    t_guard_end_s = round(time.monotonic() - t0_wall, 4)
                    just_zoomed = True
                    user_events_log.append(
                        {
                            "t_s": t_zoom_s,
                            "kind": "zoom_observation",
                            "bbox_norm": zoom_bbox_norm,
                            "label_zh": f"主动局部放大采样（+{zoom_vis_tok} tok）",
                        }
                    )
                else:
                    if str(raw_step.action_type).startswith("zoom_") and runner.active_zoom_bbox is not None:
                        zoom_bbox_norm = list(runner.active_zoom_bbox)
                    resolved_action_type = str(raw_step.action_type)
                    zoom_missing_err = False
                    try:
                        act = runner.resolve_action_to_global(raw_step)
                    except RuntimeError:
                        zoom_missing_err = True
                        act = raw_step

                    if zoom_missing_err:
                        from skydive.protocol.ticks import AckStatus
                        from skydive.runner.guard import GuardDecision

                        t_rej_s = round(time.monotonic() - t0_wall, 4)
                        ack_id_rej = runner.guard.allocate_ack_id()
                        rej_dec = GuardDecision(
                            ack_id=ack_id_rej,
                            status=AckStatus.REJECTED_TARGET_CHANGED,
                            dispatched=False,
                            max_target_cos_dist=1.0,
                            target_cells=[],
                            ack_text=f"[ack #{ack_id_rej}: rejected: no_active_zoom]",
                        )
                        guard_status = "rejected: no_active_zoom"
                        ack_text = rej_dec.ack_text
                        num_rej += 1
                        runner.ingest_action_ack(t_rej_s, rej_dec)
                    elif act.action_type in (ActionType.TERMINATE.value, ActionType.REFUSE.value):
                        if act.x is not None and act.y is not None:
                            click_xy = (float(act.x), float(act.y))
                        guard_status = str(act.action_type)
                    else:
                        if act.x is not None and act.y is not None:
                            click_xy = (float(act.x), float(act.y))
                        tg0 = time.perf_counter()
                        t_guard_start_s = round(time.monotonic() - t0_wall, 4)

                        # Live S1 layout shift during the +16.7ms fresh-frame guard window
                        if (
                            cur_sub_idx in plan.s1_shifts_by_subtask
                            and cur_sub_idx not in s1_done_subtasks
                            and act.has_point
                        ):
                            shift_px, shift_text = plan.s1_shifts_by_subtask[cur_sub_idx]
                            if s1_active:
                                srv.perturb({"kind": "s1_clear"})
                                page.wait_for_timeout(40)
                            srv.perturb({"kind": "s1_shift", "height_px": shift_px, "text": shift_text})
                            try:
                                page.wait_for_function("() => document.querySelector('.s1-banner.open') !== null", timeout=1500)
                            except Exception:
                                pass
                            t_s1_ev = round(time.monotonic() - t0_wall, 4)
                            s1_active = True
                            s1_done_subtasks.add(cur_sub_idx)
                            user_events_log.append(
                                {
                                    "t_s": t_s1_ev,
                                    "kind": "s1_shift",
                                    "height_px": shift_px,
                                    "label_zh": f"实时 S1 布局漂移 (+{shift_px}px) 触发 +16.7ms 护栏校验",
                                }
                            )
                            page.wait_for_timeout(55)
                        else:
                            page.wait_for_timeout(17)

                        fresh_img = _grab_clean_rgb()
                        last_captured_img = fresh_img
                        fresh_emb = vit.encode_frame(fresh_img, target_size=(width, height))
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        t_guard_s = round(time.monotonic() - t0_wall, 4)

                        gdec = runner.guard.evaluate(
                            step=act,
                            timestamp_sec=t_guard_s,
                            pre_act_embeds=pre_act_embeds,
                            fresh_embeds=fresh_emb,
                            user_input_pending=False,
                        )
                        guard_status = str(gdec.status.value)
                        guard_delta = float(gdec.max_target_cos_dist)
                        ack_text = str(gdec.ack_text)
                        guard_ms = (time.perf_counter() - tg0) * 1000.0
                        t_guard_end_s = round(time.monotonic() - t0_wall, 4)

                        if gdec.dispatched:
                            num_disp += 1
                            prev_fp = srv.get_fingerprint()
                            if recorder is not None:
                                execute_playwright_action_smooth(page, act, width, height, recorder=recorder)
                            else:
                                _execute_playwright_action(page, act, width, height)
                            page.wait_for_timeout(80)
                            # P0-8: short async verify poll so async API writes settle cleanly
                            for _ in range(6):
                                if cur_tmpl.verify(cur_init_state, srv.get_state()) or srv.get_fingerprint() != prev_fp:
                                    break
                                page.wait_for_timeout(35)
                            if act.has_point:
                                runner.gate.register_action_target(
                                    timestamp_ms=t_guard_s * 1000.0,
                                    norm_xy=(float(act.x or 0.5), float(act.y or 0.5)),
                                )
                            post_img, post_frame_png, t_post_frame_s = _snap_and_record(t0_wall, f"t{tick_i:02d}_post")
                            last_captured_img = post_img
                            post_emb = vit.encode_frame(post_img, target_size=(width, height))
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            # P1-6: update runner's post-action visual anchor to post_emb
                            runner.ingest_action_ack(t_guard_s, gdec, fresh_frame_embeds=post_emb)
                            prev_click_xy = click_xy
                        else:
                            num_rej += 1
                            f_gate = runner.gate.step(fresh_emb, timestamp_sec=t_guard_s)
                            runner.ingest_action_ack(
                                t_guard_s,
                                gdec,
                                quad_coords=f_gate.quad_coords or None,
                                visual_embeds=f_gate.visual_embeds,
                                fresh_frame_embeds=fresh_emb,
                            )
                            post_img, post_frame_png, t_post_frame_s = _snap_and_record(t0_wall, f"t{tick_i:02d}_rej")
                            last_captured_img = post_img
            elif out.stop_reason in ("wait", "sleep") or out.mode in ("wait", "sleep"):
                pre_wait_passed = bool(cur_tmpl.verify(cur_init_state, srv.get_state()))
                rem_wall = max(0.0, plan.max_wall_s - (time.monotonic() - t0_wall))
                if pre_wait_passed:
                    actual_wait_sec = 0.0
                elif out.stop_reason == "sleep" or out.mode == "sleep":
                    actual_wait_sec = min(0.5, rem_wall)
                else:
                    bo_idx = min(runner.silence._backoff_idx, len(runner.silence.schedule_sec) - 1)
                    wait_sec = float(runner.silence.schedule_sec[bo_idx])
                    actual_wait_sec = min(wait_sec, 1.5, rem_wall)
                if actual_wait_sec > 0.0:
                    time.sleep(actual_wait_sec)

            turn_total_ms = (time.perf_counter() - t_turn_wall_start) * 1000.0
            t_turn_end_s = round(time.monotonic() - t0_wall, 4)
            subtask_tick_count += 1

            cur_state = srv.get_state()
            subtask_passed = bool(cur_tmpl.verify(cur_init_state, cur_state))
            cur_bo_ms = int(round(actual_wait_sec * 1000.0)) if (out.stop_reason in ("wait", "sleep") or out.mode in ("wait", "sleep")) else 0

            ticks_log.append(
                {
                    "tick_idx": tick_i,
                    "subtask_idx": cur_sub_idx,
                    "subtask_id": cur_tmpl.template_id,
                    "active_goal": cur_tmpl.goal,
                    "timestamp_s": t_tick_start_s,
                    "t_decode_start_s": t_decode_start_s,
                    "t_decode_end_s": t_decode_end_s,
                    "t_guard_start_s": t_guard_start_s,
                    "t_guard_end_s": t_guard_end_s,
                    "t_post_frame_s": t_post_frame_s,
                    "t_turn_end_s": t_turn_end_s,
                    "frame_png": frame_png,
                    "post_frame_png": post_frame_png,
                    "is_keyframe": is_kf,
                    "quad_coords": quad_coords,
                    "num_quads": 220 if is_kf else len(quad_coords),
                    "dirty_ratio": round(dirty_ratio, 4),
                    "vis_tokens_fed": vis_fed,
                    "vis_tokens_dense": 880,
                    "cum_vis_fed": cum_vis_fed,
                    "cum_vis_dense": cum_vis_dense,
                    "mod4_pad_count": mod4_pad,
                    "mrope_cursor_s": int(runner.cursor.cursor),
                    "kv_len": int(runner.seq_len),
                    "compacted": compacted_this_tick,
                    "backoff_ms": cur_bo_ms,
                    "token_stream": token_stream,
                    "num_gen_tokens": n_gen,
                    "raw_out_str": out.generated_text,
                    "stop_reason": out.stop_reason,
                    "mode": out.mode,
                    "mode_badge": mode_badge,
                    "think_text": think_text,
                    "action_cmd": cmd_text,
                    "action_type": resolved_action_type,
                    "click_xy_norm": list(click_xy) if click_xy else None,
                    "prev_click_xy_norm": list(prev_click_xy) if prev_click_xy else None,
                    "zoom_bbox_norm": zoom_bbox_norm,
                    "guard_status": guard_status,
                    "guard_delta": round(guard_delta, 4) if guard_delta is not None else None,
                    "ack_text": ack_text,
                    "vit_ms": round(vit_ms, 2),
                    "extend_ms": round(extend_ms, 2),
                    "decode_ms": round(out.decode_ms, 2),
                    "decode_ms_per_tok": round(dec_ms_tok, 2),
                    "guard_ms": round(guard_ms, 2),
                    "turn_total_ms": round(turn_total_ms, 2),
                    "checker_passed": subtask_passed,
                }
            )

            just_said = (out.mode == "say")

            # Allow 1 settled post-pass tick so the model can autonomously emit completion `<|say|>`
            # before advancing to the next chained subtask via LIVE streaming user input (ZERO KV reset!).
            if (
                subtask_passed
                and not post_pass_narrate_pending
                and out.mode != "say"
                and (time.monotonic() - t0_wall) < plan.max_wall_s - 1.5
            ):
                post_pass_narrate_pending = True
            elif subtask_passed or post_pass_narrate_pending or subtask_tick_count >= plan.max_ticks_per_subtask:
                subtask_passed = bool(subtask_passed or post_pass_narrate_pending)
                post_pass_narrate_pending = False
                runner.complete_goal(cur_tmpl.goal)
                just_zoomed = False
                just_said = False
                subtask_results.append(
                    {
                        "template_id": cur_tmpl.template_id,
                        "goal": cur_tmpl.goal,
                        "passed": subtask_passed,
                        "ticks_used": subtask_tick_count,
                        "t_done_s": t_turn_end_s,
                    }
                )
                if subtask_passed:
                    user_events_log.append(
                        {
                            "t_s": t_turn_end_s,
                            "kind": "subtask_pass",
                            "template_id": cur_tmpl.template_id,
                            "label_zh": f"校验通过：{cur_tmpl.template_id}",
                        }
                    )
                # Clear any active S1 shift banner cleanly before starting next subtask so each shift is fresh
                if s1_active and (cur_sub_idx + 1) in plan.s1_shifts_by_subtask:
                    srv.perturb({"kind": "s1_clear"})
                    page.wait_for_timeout(80)
                    s1_active = False

                cur_sub_idx += 1
                subtask_tick_count = 0
                if cur_sub_idx < len(subtasks) and (time.monotonic() - t0_wall) < plan.max_wall_s - 2.5:
                    cur_tmpl = subtasks[cur_sub_idx]
                    cur_init_state = srv.get_state()
                    t_usr = round(time.monotonic() - t0_wall, 4)
                    kv_pre_usr = int(runner.seq_len)
                    runner.ingest_user_input(timestamp_sec=t_usr, user_text=cur_tmpl.goal)
                    if int(runner.seq_len) < kv_pre_usr:
                        num_compactions += 1
                        user_events_log.append(
                            {
                                "t_s": t_usr,
                                "kind": "kv_compact",
                                "kv_before": kv_pre_usr,
                                "kv_after": int(runner.seq_len),
                                "label_zh": f"目标切换主动 KV 压缩（{kv_pre_usr} → {int(runner.seq_len)}）",
                            }
                        )
                    user_events_log.append(
                        {
                            "t_s": t_usr,
                            "kind": "user_goal",
                            "template_id": cur_tmpl.template_id,
                            "text": cur_tmpl.goal,
                            "label_zh": f"实时追加指令 {cur_sub_idx + 1}/{len(subtasks)}：{cur_tmpl.template_id}",
                        }
                    )
                    _snap_and_record(t0_wall, f"sub{cur_sub_idx}_start")
                else:
                    rem = plan.target_min_wall_s - (time.monotonic() - t0_wall)
                    if rem > 0 and cur_sub_idx >= len(subtasks):
                        time.sleep(min(1.0, rem))
                    break

            tick_i += 1

        _snap_and_record(t0_wall, "end")
        t_end_wall = time.monotonic()
        session_wall_dur_s = round(t_end_wall - t0_wall, 4)
        continuous_video_meta: Optional[Dict[str, Any]] = None
        if recorder is not None:
            continuous_video_meta = recorder.stop(t_end_wall=t_end_wall)
        else:
            page.close()

    n_passed = sum(1 for r in subtask_results if r["passed"])
    saved_pct = 100.0 * (1.0 - (cum_vis_fed / float(max(1, cum_vis_dense))))
    print(
        f"[Showcase {plan.session_name}] app={plan.app_id} wall={session_wall_dur_s:.2f}s "
        f"ticks={len(ticks_log)} subtasks={n_passed}/{len(subtasks)} disp={num_disp} rej={num_rej} "
        f"compactions={num_compactions} kv={ticks_log[-1]['kv_len'] if ticks_log else 0} "
        f"vis_saved={saved_pct:.1f}%",
        flush=True,
    )
    return {
        "session_name": plan.session_name,
        "session_title_zh": plan.session_title_zh,
        "app_id": plan.app_id,
        "is_unseen_app": plan.is_unseen_app,
        "grid_hw": list(grid_hw),
        "session_wall_dur_s": session_wall_dur_s,
        "num_ticks": len(ticks_log),
        "num_dispatched": num_disp,
        "num_rejected": num_rej,
        "num_compactions": num_compactions,
        "subtasks_passed": n_passed,
        "subtasks_total": len(subtasks),
        "subtask_results": subtask_results,
        "final_kv_len": ticks_log[-1]["kv_len"] if ticks_log else 0,
        "cum_vis_fed": cum_vis_fed,
        "cum_vis_dense": cum_vis_dense,
        "vis_saved_pct": round(saved_pct, 2),
        "capture_mode": "continuous_30fps" if continuous_30fps else "discrete",
        "continuous_video": continuous_video_meta,
        "num_captured_frames": int(round(session_wall_dur_s * FPS)) if continuous_30fps else len(screen_frames),
        "screen_frames": screen_frames,
        "user_events": user_events_log,
        "ticks": ticks_log,
    }


def _run_zoom_foveation_sessions(
    model: Any,
    tokenizer: Any,
    pt: Any,
    vit: Any,
    browser: Any,
    frames_root: Path,
    *,
    continuous_30fps: bool = True,
    compaction_mode: str = "c2_watermark_rich_dialogue",
    max_uninterrupted_tokens: int = 160,
    model_family: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    force_corner_anchors: bool = False,
) -> List[Dict[str, Any]]:
    """Capture 2 continuous 1920x1080 30fps Option A Active Foveation sessions (`Z1` tiny click + `Z2` tiny read & `Z0` neg)."""
    import re
    import shutil
    import torch
    from skydive.demo.continuous_capture import ContinuousDemoRecorder, execute_playwright_action_smooth
    from skydive.eval.batch0_eval import (
        _crop_image_for_zoom,
        _execute_playwright_action,
        make_g3_gate_config,
        resolve_eval_model_family_and_effort,
    )
    from skydive.eval.eval_zoom_20 import _start_zoom_server, build_zoom_20_tasks
    from skydive.protocol.ir import ActionType, CoordConfig, CoordFormat, CoordOrder
    from skydive.runner.compaction import CompactionConfig
    from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner

    say_re = re.compile(r"<\|say\|>(.*?)<\|/say\|>", re.DOTALL)
    all_specs = {t.task_id: t for t in build_zoom_20_tasks()}
    session_defs = [
        (
            "session_a_z1_tiny_click",
            "会话 A：Z1 极小控件主动放大精点（10–12px 复选框 / 微型工具栏 / 单选点 → zoom + zoom_click）",
            ["zoom_z1_01", "zoom_z1_05", "zoom_z1_07"],
            42.0,
        ),
        (
            "session_b_z2_tiny_read_and_z0",
            "会话 B：Z2 8px 极小文本放大识读（zoom → <|say|>）+ Z0 大按钮零冗余直点对照",
            ["zoom_z2_01", "zoom_z2_04", "zoom_z0_01"],
            42.0,
        ),
    ]
    native_w, native_h = 1920, 1080
    global_size = (1280, 704)
    grid_hw = (22, 40)
    coord_cfg = CoordConfig(CoordFormat.NORM_1000, CoordOrder.XY)
    gcfg = make_g3_gate_config()
    gcfg.force_corner_anchors = bool(force_corner_anchors)
    fam, eff = resolve_eval_model_family_and_effort(model, model_family, reasoning_effort)  # type: ignore[arg-type]

    server, port = _start_zoom_server(list(all_specs.values()), width=native_w, height=native_h)
    sessions_out: List[Dict[str, Any]] = []
    try:
        for s_name, s_title, task_ids, max_wall_s in session_defs:
            frames_dir = frames_root / s_name
            if frames_dir.exists():
                shutil.rmtree(frames_dir)
            frames_dir.mkdir(parents=True, exist_ok=True)

            specs = [all_specs[tid] for tid in task_ids]
            screen_frames: List[Dict[str, Any]] = []
            frame_counter = 0

            recorder: Optional[ContinuousDemoRecorder] = None
            if continuous_30fps:
                recorder = ContinuousDemoRecorder(browser, frames_dir=frames_dir, width=native_w, height=native_h)
                page = recorder.page
            else:
                page = browser.new_page(viewport={"width": native_w, "height": native_h})

            page.goto(f"http://127.0.0.1:{port}/{specs[0].task_id}", wait_until="domcontentloaded")
            page.wait_for_selector("#target-ctl", timeout=3000)
            page.wait_for_timeout(140)

            def _grab_clean_rgb() -> Image.Image:
                if recorder is not None:
                    return recorder.grab_clean_rgb()
                return Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")

            def _snap_and_record(t_base: float, tag: str) -> Tuple[Image.Image, str, float]:
                nonlocal frame_counter
                img = _grab_clean_rgb()
                t_s = round(time.monotonic() - t_base, 4)
                prefix = "vit" if recorder is not None else "sf"
                p = _save_png(img, frames_dir / f"{prefix}_{frame_counter:04d}_{tag}.png")
                frame_counter += 1
                if recorder is None:
                    screen_frames.append({"t_s": t_s, "png": p, "tag": tag})
                return img, p, t_s

            runner = StatefulSessionRunner(
                model=model,
                tokenizer=tokenizer,
                protocol_tokens=pt,
                vit=vit,
                config=RunnerConfig(
                    grid_hw=grid_hw,
                    coord_config=coord_cfg,
                    gate_config=gcfg,
                    compaction_config=CompactionConfig(compaction_mode=compaction_mode),  # type: ignore[arg-type]
                    max_uninterrupted_tokens=int(max_uninterrupted_tokens),
                    model_family=fam,
                    reasoning_effort=eff,
                    allow_autonomous_sleep=False,
                ),
            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0_wall = recorder.start() if recorder is not None else time.monotonic()

            f0, f0_png, _ = _snap_and_record(t0_wall, "init")
            last_captured_img: Image.Image = f0
            just_zoomed = False
            just_reset_task = False
            if hasattr(vit, "reset_pregate"):
                vit.reset_pregate()
            tv0 = time.perf_counter()
            emb0 = vit.encode_frame(f0, target_size=global_size, pixel_pregate_max_diff=2)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            vit_ms0 = (time.perf_counter() - tv0) * 1000.0

            te0 = time.perf_counter()
            runner.start_session(initial_frame_embeds=emb0, timestamp_sec=0.0, user_goal=specs[0].goal)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            extend_ms0 = (time.perf_counter() - te0) * 1000.0

            ticks_log: List[Dict[str, Any]] = []
            user_events_log: List[Dict[str, Any]] = [
                {
                    "t_s": 0.0,
                    "kind": "user_goal",
                    "template_id": specs[0].task_id,
                    "text": specs[0].goal,
                    "label_zh": f"目标 1/{len(specs)}：{specs[0].task_id}",
                }
            ]
            subtask_results: List[Dict[str, Any]] = []
            cum_vis_fed = 880
            cum_vis_dense = 880
            num_disp = 0
            num_rej = 0
            num_compactions = 0
            prev_click_xy: Optional[Tuple[float, float]] = None
            cur_sub_idx = 0
            subtask_tick_count = 0
            tick_i = 0
            just_said = False

            while cur_sub_idx < len(specs) and (time.monotonic() - t0_wall) < max_wall_s:
                cur_spec = specs[cur_sub_idx]
                t_turn_wall_start = time.monotonic()
                t_tick_start_s = round(t_turn_wall_start - t0_wall, 4)

                is_kf = (tick_i == 0)
                quad_coords: List[Tuple[int, int]] = []
                dirty_ratio = 1.0 if is_kf else 0.0
                vis_fed = 880 if is_kf else 0
                mod4_pad = 0
                vit_ms = vit_ms0 if tick_i == 0 else 0.0
                extend_ms = extend_ms0 if tick_i == 0 else 0.0
                frame_png = f0_png
                kv_before_tick = int(runner.seq_len)
                compacted_this_tick = False

                if tick_i > 0:
                    if just_zoomed or just_said or just_reset_task:
                        if just_reset_task:
                            is_kf = True
                            vis_fed = 880
                            dirty_ratio = 1.0
                            vit_ms = vit_ms0
                            extend_ms = extend_ms0
                            frame_png = f0_png
                        just_zoomed = False
                        just_said = False
                        just_reset_task = False
                    else:
                        cur_img, frame_png, t_tick_start_s = _snap_and_record(t0_wall, f"t{tick_i:02d}_in")
                        last_captured_img = cur_img
                        tv = time.perf_counter()
                        cur_emb = vit.encode_frame(cur_img, target_size=global_size, pixel_pregate_max_diff=2)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        vit_ms = (time.perf_counter() - tv) * 1000.0

                        te = time.perf_counter()
                        dec, tick_built, did_compact = runner.ingest_frame_embeds(cur_emb, timestamp_sec=t_tick_start_s)
                        if did_compact:
                            compacted_this_tick = True
                            num_compactions += 1
                            user_events_log.append(
                                {
                                    "t_s": round(time.monotonic() - t0_wall, 4),
                                    "kind": "kv_compact",
                                    "kv_before": kv_before_tick,
                                    "kv_after": int(runner.seq_len),
                                    "label_zh": f"主动 KV 压缩（{kv_before_tick} → {int(runner.seq_len)}）",
                                }
                            )
                        is_kf = bool(dec.is_keyframe)
                        quad_coords = [(int(r), int(c)) for r, c in dec.quad_coords]
                        dirty_ratio = float(dec.dirty_ratio)
                        if did_compact:
                            vis_fed = 880
                        elif dec.has_visual_update and tick_built is not None:
                            vis_fed = len(tick_built.visual_coords)
                            mod4_pad = int(tick_built.pad_count)
                        else:
                            runner.ingest_wait_heartbeat(t_tick_start_s)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        extend_ms = (time.perf_counter() - te) * 1000.0
                        cum_vis_fed += vis_fed
                        cum_vis_dense += 880

                token_stream: List[List[Any]] = []
                t_decode_start_s = round(time.monotonic() - t0_wall, 4)

                def _on_tok(_tid: int, piece: str, t_mono: float) -> None:
                    token_stream.append([round(t_mono - t0_wall, 4), piece])

                out = runner.decode_micro_turn(external_event_pending=lambda: False, on_token=_on_tok)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_decode_end_s = round(time.monotonic() - t0_wall, 4)
                n_gen = max(1, len(out.generated_ids))
                dec_ms_tok = out.decode_ms / float(n_gen)
                mode_badge, think_text, cmd_text = _extract_think_and_act(out.generated_text)

                say_hits = [m.group(1).strip() for m in say_re.finditer(out.generated_text)]
                click_xy: Optional[Tuple[float, float]] = None
                zoom_bbox_norm: Optional[List[float]] = None
                resolved_action_type: Optional[str] = str(out.parsed_action.action_type) if out.parsed_action else ("say" if say_hits else None)
                guard_status: Optional[str] = None
                guard_delta: Optional[float] = None
                ack_text: Optional[str] = None
                guard_ms = 0.0
                t_guard_start_s: Optional[float] = None
                t_guard_end_s: Optional[float] = None
                post_frame_png: Optional[str] = None
                t_post_frame_s: Optional[float] = None
                actual_wait_sec = 0.0
                subtask_passed = False

                if cur_spec.category == "z2_tiny_read" and say_hits:
                    if runner.active_zoom_bbox is not None:
                        zoom_bbox_norm = list(runner.active_zoom_bbox)
                    exp_low = cur_spec.expected_text.lower()
                    subtask_passed = any(exp_low in s.lower() for s in say_hits)
                    guard_status = "say_verified" if subtask_passed else "say_emitted"

                if out.stop_reason == "act_closed" and out.parsed_action is not None:
                    raw_step = out.parsed_action
                    if raw_step.action_type == ActionType.ZOOM.value and raw_step.bbox is not None:
                        tg0 = time.perf_counter()
                        t_guard_start_s = round(time.monotonic() - t0_wall, 4)
                        crop_img = _crop_image_for_zoom(last_captured_img, raw_step.bbox)
                        zoom_emb = vit.encode_frame(crop_img)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        t_zoom_s = round(time.monotonic() - t0_wall, 4)
                        zoom_tick = runner.ingest_zoom_observation(
                            zoom_embeds=zoom_emb,
                            bbox=raw_step.bbox,
                            timestamp_sec=t_zoom_s,
                        )
                        zoom_vis_tok = len(zoom_tick.visual_coords)
                        cum_vis_fed += zoom_vis_tok
                        zoom_bbox_norm = list(runner.active_zoom_bbox) if runner.active_zoom_bbox else None
                        guard_status = "zoom_ready"
                        ack_text = f"[ack: zoom_ready bbox=({','.join(str(int(round(c * 1000))) if max(abs(x) for x in raw_step.bbox) <= 1.0 else str(int(round(c))) for c in raw_step.bbox)})]"
                        guard_ms = (time.perf_counter() - tg0) * 1000.0
                        t_guard_end_s = round(time.monotonic() - t0_wall, 4)
                        just_zoomed = True
                        user_events_log.append(
                            {
                                "t_s": t_zoom_s,
                                "kind": "zoom_observation",
                                "bbox_norm": zoom_bbox_norm,
                                "label_zh": f"主动局部放大采样（{cur_spec.task_id} · +{zoom_vis_tok} tok）",
                            }
                        )
                        # Brief visual pause so viewer clearly sees the ROI before cursor glides in
                        page.wait_for_timeout(180)
                    else:
                        if str(raw_step.action_type).startswith("zoom_") and runner.active_zoom_bbox is not None:
                            zoom_bbox_norm = list(runner.active_zoom_bbox)
                        resolved_action_type = str(raw_step.action_type)
                        zoom_missing_err = False
                        try:
                            act = runner.resolve_action_to_global(raw_step)
                        except RuntimeError:
                            zoom_missing_err = True
                            act = raw_step

                        if zoom_missing_err:
                            from skydive.protocol.ticks import AckStatus
                            from skydive.runner.guard import GuardDecision

                            t_rej_s = round(time.monotonic() - t0_wall, 4)
                            ack_id_rej = runner.guard.allocate_ack_id()
                            rej_dec = GuardDecision(
                                ack_id=ack_id_rej,
                                status=AckStatus.REJECTED_TARGET_CHANGED,
                                dispatched=False,
                                max_target_cos_dist=1.0,
                                target_cells=[],
                                ack_text=f"[ack #{ack_id_rej}: rejected: no_active_zoom]",
                            )
                            guard_status = "rejected: no_active_zoom"
                            ack_text = rej_dec.ack_text
                            num_rej += 1
                            runner.ingest_action_ack(t_rej_s, rej_dec)
                        elif act.action_type in (ActionType.TERMINATE.value, ActionType.REFUSE.value):
                            guard_status = str(act.action_type)
                        else:
                            if act.x is not None and act.y is not None:
                                click_xy = (float(act.x), float(act.y))
                            pre_act_embeds = runner.last_seen_frame_embeds
                            tg0 = time.perf_counter()
                            t_guard_start_s = round(time.monotonic() - t0_wall, 4)
                            page.wait_for_timeout(17)
                            fresh_img = _grab_clean_rgb()
                            fresh_emb = vit.encode_frame(
                                fresh_img, target_size=global_size, pixel_pregate_max_diff=2
                            )
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            t_guard_s = round(time.monotonic() - t0_wall, 4)
                            gdec = runner.guard.evaluate(
                                step=act,
                                timestamp_sec=t_guard_s,
                                pre_act_embeds=pre_act_embeds,
                                fresh_embeds=fresh_emb,
                                user_input_pending=False,
                            )
                            guard_status = str(gdec.status.value)
                            guard_delta = float(gdec.max_target_cos_dist)
                            ack_text = str(gdec.ack_text)
                            guard_ms = (time.perf_counter() - tg0) * 1000.0
                            t_guard_end_s = round(time.monotonic() - t0_wall, 4)

                            if gdec.dispatched:
                                num_disp += 1
                                if recorder is not None:
                                    execute_playwright_action_smooth(page, act, native_w, native_h, recorder=recorder)
                                else:
                                    _execute_playwright_action(page, act, native_w, native_h)
                                page.wait_for_timeout(90)
                                post_img, post_frame_png, t_post_frame_s = _snap_and_record(
                                    t0_wall, f"t{tick_i:02d}_post"
                                )
                                last_captured_img = post_img
                                post_emb = vit.encode_frame(
                                    post_img, target_size=global_size, pixel_pregate_max_diff=2
                                )
                                if torch.cuda.is_available():
                                    torch.cuda.synchronize()
                                runner.ingest_action_ack(t_guard_s, gdec, fresh_frame_embeds=post_emb)
                                prev_click_xy = click_xy
                                st_now = page.evaluate("() => window.__ZOOM_STATE__")
                                if st_now and st_now.get("clicked_target"):
                                    subtask_passed = True
                            else:
                                num_rej += 1
                                last_captured_img = fresh_img
                                f_gate = runner.gate.step(fresh_emb, timestamp_sec=t_guard_s)
                                runner.ingest_action_ack(
                                    t_guard_s,
                                    gdec,
                                    quad_coords=f_gate.quad_coords or None,
                                    visual_embeds=f_gate.visual_embeds,
                                    fresh_frame_embeds=fresh_emb,
                                )
                elif out.stop_reason in ("wait", "sleep") or out.mode in ("wait", "sleep"):
                    rem_wall = max(0.0, max_wall_s - (time.monotonic() - t0_wall))
                    actual_wait_sec = min(0.4, rem_wall)
                    if actual_wait_sec > 0.0:
                        time.sleep(actual_wait_sec)

                turn_total_ms = (time.perf_counter() - t_turn_wall_start) * 1000.0
                t_turn_end_s = round(time.monotonic() - t0_wall, 4)
                subtask_tick_count += 1
                cur_bo_ms = int(round(actual_wait_sec * 1000.0))

                ticks_log.append(
                    {
                        "tick_idx": tick_i,
                        "subtask_idx": cur_sub_idx,
                        "subtask_id": cur_spec.task_id,
                        "active_goal": cur_spec.goal,
                        "timestamp_s": t_tick_start_s,
                        "t_decode_start_s": t_decode_start_s,
                        "t_decode_end_s": t_decode_end_s,
                        "t_guard_start_s": t_guard_start_s,
                        "t_guard_end_s": t_guard_end_s,
                        "t_post_frame_s": t_post_frame_s,
                        "t_turn_end_s": t_turn_end_s,
                        "frame_png": frame_png,
                        "post_frame_png": post_frame_png,
                        "is_keyframe": is_kf,
                        "quad_coords": quad_coords,
                        "num_quads": 220 if is_kf else len(quad_coords),
                        "dirty_ratio": round(dirty_ratio, 4),
                        "vis_tokens_fed": vis_fed,
                        "vis_tokens_dense": 880,
                        "cum_vis_fed": cum_vis_fed,
                        "cum_vis_dense": cum_vis_dense,
                        "mod4_pad_count": mod4_pad,
                        "mrope_cursor_s": int(runner.cursor.cursor),
                        "kv_len": int(runner.seq_len),
                        "compacted": compacted_this_tick,
                        "backoff_ms": cur_bo_ms,
                        "token_stream": token_stream,
                        "num_gen_tokens": n_gen,
                        "raw_out_str": out.generated_text,
                        "stop_reason": out.stop_reason,
                        "mode": out.mode,
                        "mode_badge": mode_badge,
                        "think_text": think_text,
                        "action_cmd": cmd_text,
                        "action_type": resolved_action_type,
                        "click_xy_norm": list(click_xy) if click_xy else None,
                        "prev_click_xy_norm": list(prev_click_xy) if prev_click_xy else None,
                        "zoom_bbox_norm": zoom_bbox_norm,
                        "guard_status": guard_status,
                        "guard_delta": round(guard_delta, 4) if guard_delta is not None else None,
                        "ack_text": ack_text,
                        "vit_ms": round(vit_ms, 2),
                        "extend_ms": round(extend_ms, 2),
                        "decode_ms": round(out.decode_ms, 2),
                        "decode_ms_per_tok": round(dec_ms_tok, 2),
                        "guard_ms": round(guard_ms, 2),
                        "turn_total_ms": round(turn_total_ms, 2),
                        "checker_passed": subtask_passed,
                    }
                )

                just_said = (out.mode == "say")
                done_read = cur_spec.category == "z2_tiny_read" and bool(say_hits)
                if subtask_passed or done_read or subtask_tick_count >= 5:
                    runner.complete_goal(cur_spec.goal)
                    just_zoomed = False
                    just_said = False
                    subtask_results.append(
                        {
                            "template_id": cur_spec.task_id,
                            "goal": cur_spec.goal,
                            "passed": subtask_passed,
                            "ticks_used": subtask_tick_count,
                            "t_done_s": t_turn_end_s,
                        }
                    )
                    if subtask_passed:
                        user_events_log.append(
                            {
                                "t_s": t_turn_end_s,
                                "kind": "subtask_pass",
                                "template_id": cur_spec.task_id,
                                "label_zh": f"校验通过：{cur_spec.task_id}" + (f"（{say_hits[-1][:28]}）" if say_hits else ""),
                            }
                        )
                    cur_sub_idx += 1
                    subtask_tick_count = 0
                    if cur_sub_idx < len(specs) and (time.monotonic() - t0_wall) < max_wall_s - 2.0:
                        nxt_spec = specs[cur_sub_idx]
                        page.goto(f"http://127.0.0.1:{port}/{nxt_spec.task_id}", wait_until="domcontentloaded")
                        page.wait_for_selector("#target-ctl", timeout=3000)
                        if recorder is not None:
                            recorder.install_demo_enhancements()
                        page.wait_for_timeout(120)
                        t_usr = round(time.monotonic() - t0_wall, 4)
                        # Cleanly reset session on unrelated 1080p page navigation so prior zoom_click
                        # trajectories never poison a brand-new task's zoom() decision!
                        nxt_img, nxt_png, _ = _snap_and_record(t0_wall, f"sub{cur_sub_idx}_init")
                        last_captured_img = nxt_img
                        f0_png = nxt_png
                        if hasattr(vit, "reset_pregate"):
                            vit.reset_pregate()
                        tv_n = time.perf_counter()
                        nxt_emb = vit.encode_frame(nxt_img, target_size=global_size, pixel_pregate_max_diff=2)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        vit_ms0 = (time.perf_counter() - tv_n) * 1000.0
                        te_n = time.perf_counter()
                        runner.start_session(
                            initial_frame_embeds=nxt_emb,
                            timestamp_sec=t_usr,
                            user_goal=nxt_spec.goal,
                        )
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        extend_ms0 = (time.perf_counter() - te_n) * 1000.0
                        cum_vis_fed += 880
                        cum_vis_dense += 880
                        just_reset_task = True
                        user_events_log.append(
                            {
                                "t_s": t_usr,
                                "kind": "user_goal",
                                "template_id": nxt_spec.task_id,
                                "text": nxt_spec.goal,
                                "label_zh": f"实时切换任务 {cur_sub_idx + 1}/{len(specs)}：{nxt_spec.task_id}",
                            }
                        )
                    else:
                        page.wait_for_timeout(350)
                        break

                tick_i += 1

            _snap_and_record(t0_wall, "end")
            t_end_wall = time.monotonic()
            session_wall_dur_s = round(t_end_wall - t0_wall, 4)
            cont_meta = recorder.stop(t_end_wall=t_end_wall) if recorder is not None else None
            if recorder is None:
                page.close()

            n_passed = sum(1 for r in subtask_results if r["passed"])
            saved_pct = 100.0 * (1.0 - (cum_vis_fed / float(max(1, cum_vis_dense))))
            print(
                f"[ZoomShowcase {s_name}] wall={session_wall_dur_s:.2f}s ticks={len(ticks_log)} "
                f"subtasks={n_passed}/{len(specs)} disp={num_disp} kv={ticks_log[-1]['kv_len'] if ticks_log else 0}",
                flush=True,
            )
            sessions_out.append(
                {
                    "session_name": s_name,
                    "session_title_zh": s_title,
                    "app_id": "zoom_foveation_1080p",
                    "is_unseen_app": True,
                    "grid_hw": list(grid_hw),
                    "session_wall_dur_s": session_wall_dur_s,
                    "num_ticks": len(ticks_log),
                    "num_dispatched": num_disp,
                    "num_rejected": num_rej,
                    "num_compactions": num_compactions,
                    "subtasks_passed": n_passed,
                    "subtasks_total": len(specs),
                    "subtask_results": subtask_results,
                    "final_kv_len": ticks_log[-1]["kv_len"] if ticks_log else 0,
                    "cum_vis_fed": cum_vis_fed,
                    "cum_vis_dense": cum_vis_dense,
                    "vis_saved_pct": round(saved_pct, 2),
                    "capture_mode": "continuous_30fps" if continuous_30fps else "discrete",
                    "continuous_video": cont_meta,
                    "num_captured_frames": int(round(session_wall_dur_s * FPS)) if continuous_30fps else len(screen_frames),
                    "screen_frames": screen_frames,
                    "user_events": user_events_log,
                    "ticks": ticks_log,
                }
            )
    finally:
        server.shutdown()
    return sessions_out


def render_clean_sessions_mp4(
    trace: Dict[str, Any],
    out_mp4: Path,
    poster_path: Path,
    *,
    width: int = 1280,
    height: int = 704,
) -> Dict[str, Any]:
    """Encode pure unobstructed 30-FPS H.264 (+faststart) strict 1.0x GUI video (ZERO HUD)."""
    w, h = int(width), int(height)
    writer = VideoPipeWriter(out_mp4, width=w, height=h, fps=FPS)
    parity_report: List[Dict[str, Any]] = []
    poster_img: Optional[Image.Image] = None
    cur_video_offset_s = 0.0

    for s_idx, sess in enumerate(trace["sessions"]):
        cont_meta = sess.get("continuous_video")
        sf_list = sess.get("screen_frames") or []
        if not cont_meta and not sf_list:
            continue
        wall_dur_s = float(sess["session_wall_dur_s"])
        n_sess_frames = max(1, int(round(wall_dur_s * FPS)))
        rendered_sess_s = n_sess_frames / float(FPS)
        err_s = abs(rendered_sess_s - wall_dur_s)
        assert err_s < 0.25, (
            f"Clean 1.0x parity violated for {sess['session_name']}: "
            f"{rendered_sess_s:.3f}s vs {wall_dur_s:.3f}s"
        )

        sess["video_offset_s"] = round(cur_video_offset_s, 4)
        parity_report.append(
            {
                "name": sess["session_name"],
                "video_offset_s": round(cur_video_offset_s, 4),
                "wall_dur_s": wall_dur_s,
                "rendered_dur_s": round(rendered_sess_s, 4),
                "err_s": round(err_s, 4),
            }
        )

        # Choose an iconic unobstructed poster frame: prefer S3 modal or S1 shift moment, fallback mid-session
        hero_ev = next(
            (ue for ue in (sess.get("user_events") or []) if ue["kind"] in ("s3_modal", "s1_shift")),
            None,
        )
        assert writer.proc.stdin is not None

        if cont_meta and Path(cont_meta["video_path"]).is_file():
            from skydive.demo.continuous_capture import stream_continuous_video_frames

            raw_frames = stream_continuous_video_frames(
                Path(cont_meta["video_path"]),
                trim_start_s=float(cont_meta.get("trim_start_s", 0.0)),
                n_frames=n_sess_frames,
                width=w,
                height=h,
                fps=FPS,
            )
            for k, raw_rgb in enumerate(raw_frames):
                t_cur = k / float(FPS)
                writer.proc.stdin.write(raw_rgb)
                writer.frame_count += 1
                if s_idx == 0 and hero_ev is not None and abs(t_cur - (float(hero_ev["t_s"]) + 0.45)) < 0.04 and poster_img is None:
                    poster_img = Image.frombytes("RGB", (w, h), raw_rgb)
                elif s_idx == 0 and k == n_sess_frames // 2 and poster_img is None:
                    poster_img = Image.frombytes("RGB", (w, h), raw_rgb)
        else:
            sf_times = [float(sf["t_s"]) for sf in sf_list]
            last_sf_i = -1
            cached_raw: Optional[bytes] = None
            cached_pil: Optional[Image.Image] = None
            for k in range(n_sess_frames):
                t_cur = k / float(FPS)
                sf_i = max(0, bisect.bisect_right(sf_times, t_cur) - 1)
                if sf_i != last_sf_i:
                    im = Image.open(sf_list[sf_i]["png"]).convert("RGB")
                    if im.size != (w, h):
                        im = im.resize((w, h), Image.Resampling.BICUBIC)
                    cached_pil = im
                    cached_raw = im.tobytes()
                    last_sf_i = sf_i
                assert cached_raw is not None and cached_pil is not None
                writer.proc.stdin.write(cached_raw)
                writer.frame_count += 1

                if s_idx == 0 and hero_ev is not None and abs(t_cur - (float(hero_ev["t_s"]) + 0.45)) < 0.04 and poster_img is None:
                    poster_img = cached_pil.copy()
                elif s_idx == 0 and k == n_sess_frames // 2 and poster_img is None:
                    poster_img = cached_pil.copy()

        cur_video_offset_s += rendered_sess_s

    writer.close()
    if poster_img is not None:
        poster_path.parent.mkdir(parents=True, exist_ok=True)
        poster_img.save(poster_path, format="PNG")

    total_rendered_s = writer.frame_count / float(FPS)
    expected_total_s = float(trace["total_session_wall_s"])
    total_err_s = abs(total_rendered_s - expected_total_s)
    assert total_err_s < 0.25, (
        f"Clean total 1.0x parity violated: {total_rendered_s:.3f}s vs {expected_total_s:.3f}s"
    )
    trace["video_mode"] = "clean"
    trace["chapter_card_s"] = 0.0
    trace["video_resolution"] = [w, h]
    trace["fps"] = FPS
    print(
        f"[Render CLEAN] Wrote {out_mp4} ({w}x{h}, {writer.frame_count} frames, "
        f"{total_rendered_s:.2f}s, expected={expected_total_s:.2f}s, err={total_err_s:.4f}s)",
        flush=True,
    )
    return {
        "video_mode": "clean",
        "mp4_dur_s": round(total_rendered_s, 4),
        "expected_total_s": round(expected_total_s, 4),
        "total_err_s": round(total_err_s, 4),
        "sessions": parity_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Skydive Pure-Clean 1.0x GUI Showcase Capture & Encoder")
    parser.add_argument("--model-path", required=True, help="SFT checkpoint path (e.g. tier_a_full/final or tier_b_4b_full/final)")
    parser.add_argument("--base-model", required=True, help="Frozen base model path for ViT (e.g. Qwen3.5-4B)")
    parser.add_argument("--model-tag", required=True, help="Output filename tag (e.g. tier_a, tier_b)")
    parser.add_argument("--model-label", default=None, help="Human-readable label stored in trace JSON")
    parser.add_argument(
        "--suite",
        required=True,
        choices=["code_review", "s3_interrupt", "guard_shift", "kanban", "workspace_commerce", "zoom_foveation"],
    )
    parser.add_argument("--work-dir", type=Path, required=True, help="Local NVMe scratch dir for frames & local MP4 encode")
    parser.add_argument("--out-dir", type=Path, required=True, help="Final output demos directory (e.g. ./checkpoints/demos)")
    parser.add_argument(
        "--continuous-30fps",
        action="store_true",
        help="Capture true continuous 30fps out-of-process recording with visible smooth SVG cursor, click ripples, realistic typing, and 150-200ms demo transitions (ViT/Guard frames remain 100%% clean).",
    )
    parser.add_argument(
        "--compaction-mode",
        default="c2_watermark_rich_dialogue",
        choices=["c1_legacy_stale3", "c2_watermark_rich_dialogue", "c3_watermark_model_note"],
        help="KV compaction policy (defaults to locked Tier B++ c2_watermark_rich_dialogue).",
    )
    parser.add_argument(
        "--max-uninterrupted-tokens",
        type=int,
        default=512,
        help="Max tokens per micro-turn (512 matches RunnerConfig P1-11 default for full <think> + <|say|>/<|act|>).",
    )
    parser.add_argument("--model-family", default=None, choices=["qwen3_5", "qwen4"])
    parser.add_argument("--reasoning-effort", default=None, choices=["off", "low", "high", "xhigh"])
    parser.add_argument("--device-map", default="cuda:0", help="cuda:0 (4B) or auto (multi-GPU Qwen4-35B-A3B)")
    parser.add_argument("--max-memory-gib", type=int, default=None, help="Per-GPU GiB cap when --device-map=auto")
    parser.add_argument(
        "--force-corner-anchors",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force 2-corner anchors {(0,0), (H-1,W-4)} on sparse delta ticks (auto-detected from checkpoint config if omitted).",
    )
    args = parser.parse_args()

    import shutil
    import torch
    from playwright.sync_api import sync_playwright
    from skydive.eval.batch0_eval import detect_checkpoint_corner_anchors, load_eval_model_and_vit
    from skydive.farm.tasks.templates import EVAL_TEMPLATES, TRAIN_TEMPLATES

    exec_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    frames_root = args.work_dir / "frames"
    local_out = args.work_dir / "out"
    local_out.mkdir(parents=True, exist_ok=True)

    model, tokenizer, pt, vit = load_eval_model_and_vit(
        args.model_path,
        base_model_path=args.base_model,
        device=args.device_map,
        max_memory_gib=args.max_memory_gib,
    )
    use_corners = (
        bool(args.force_corner_anchors)
        if args.force_corner_anchors is not None
        else detect_checkpoint_corner_anchors(args.model_path, model=model)
    )
    print(f"[Showcase GateConfig] suite={args.suite} force_corner_anchors={use_corners}", flush=True)
    _warmup_triton_and_vit(model, tokenizer, pt, vit)

    sessions_out: List[Dict[str, Any]] = []
    out_w, out_h = (1920, 1080) if args.suite == "zoom_foveation" else (1280, 704)
    with sync_playwright() as pw:
        launch_kw: Dict[str, Any] = {"headless": True, "args": ["--no-sandbox", "--disable-gpu"]}
        if exec_path and Path(exec_path).exists():
            launch_kw["executable_path"] = exec_path
        browser = pw.chromium.launch(**launch_kw)
        try:
            if args.suite == "zoom_foveation":
                demo_id = "showcase_zoom_foveation_1x_realtime"
                sessions_out = _run_zoom_foveation_sessions(
                    model=model,
                    tokenizer=tokenizer,
                    pt=pt,
                    vit=vit,
                    browser=browser,
                    frames_root=frames_root,
                    continuous_30fps=bool(args.continuous_30fps),
                    compaction_mode=str(args.compaction_mode),
                    max_uninterrupted_tokens=int(args.max_uninterrupted_tokens),
                    model_family=args.model_family,
                    reasoning_effort=args.reasoning_effort,
                    force_corner_anchors=use_corners,
                )
            else:
                demo_id, plans = _build_suite_plans(args.suite)
                tmpl_by_id = {t.template_id: t for t in (list(EVAL_TEMPLATES) + list(TRAIN_TEMPLATES))}
                for plan in plans:
                    sess = _run_showcase_session(
                        plan=plan,
                        tmpl_by_id=tmpl_by_id,
                        model=model,
                        tokenizer=tokenizer,
                        pt=pt,
                        vit=vit,
                        browser=browser,
                        frames_dir=frames_root / plan.session_name,
                        continuous_30fps=bool(args.continuous_30fps),
                        compaction_mode=str(args.compaction_mode),
                        max_uninterrupted_tokens=int(args.max_uninterrupted_tokens),
                        model_family=args.model_family,
                        reasoning_effort=args.reasoning_effort,
                        force_corner_anchors=use_corners,
                    )
                    sessions_out.append(sess)
        finally:
            browser.close()

    del model, vit
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total_wall_s = round(sum(float(s["session_wall_dur_s"]) for s in sessions_out), 4)
    trace: Dict[str, Any] = {
        "demo": demo_id,
        "suite": args.suite,
        "model_tag": args.model_tag,
        "model_label": args.model_label or f"Qwen3.5-4B {args.model_tag}",
        "playback_rate": "1.0x_strict_realtime",
        "chapter_card_s": 0.0,
        "total_session_wall_s": total_wall_s,
        "sessions": sessions_out,
    }

    stem = f"showcase_{args.suite}_{args.model_tag}"
    local_mp4 = local_out / f"{stem}_clean.mp4"
    local_poster = local_out / f"{stem}_poster.png"
    local_trace = local_out / f"{stem}_clean_trace.json"

    parity = render_clean_sessions_mp4(trace, local_mp4, local_poster, width=out_w, height=out_h)
    trace["render_parity"] = parity

    # Strip temporary NVMe absolute frame paths only if desired? Keep schema identical to demo4_clean_trace.json!
    local_trace.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")

    # Copy atomically/sequentially to destination out-dir (e.g. $SKY_OSS_CKPT/demos/)
    (args.out_dir / "traces").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "previews").mkdir(parents=True, exist_ok=True)
    dst_mp4 = args.out_dir / f"{stem}_clean.mp4"
    dst_trace = args.out_dir / "traces" / f"{stem}_clean_trace.json"
    dst_poster = args.out_dir / "previews" / f"{stem}_poster.png"

    shutil.copyfile(local_mp4, dst_mp4)
    shutil.copyfile(local_trace, dst_trace)
    shutil.copyfile(local_poster, dst_poster)

    print(
        f"[DONE {stem}] mp4={dst_mp4} ({dst_mp4.stat().st_size} B), "
        f"trace={dst_trace} ({dst_trace.stat().st_size} B), "
        f"poster={dst_poster} ({dst_poster.stat().st_size} B)",
        flush=True,
    )


if __name__ == "__main__":
    main()
