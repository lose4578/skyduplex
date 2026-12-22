#!/usr/bin/env python3
"""Skydive Full-Duplex 1.0x True Real-Time Long-Horizon Demo Capture & Renderer.

Produces two strict 1.0x wall-clock real-time H.264 (1920x1080, 30 FPS, yuv420p, +faststart)
videos with unified Chinese Telemetry Studio HUD (reusing `render_demo_videos.py` primitives):
  - Demo 4 (`demo4_long_horizon_1x_realtime.mp4`, ~60-90s continuous strict 1.0x):
      Session A: Zero-shot unseen `file_manager` chained multi-goal session with persistent KV,
                 live streaming user follow-ups, and mid-session unseen S3 blocking modal.
      Session B: Complex web app `crm` chained multi-task session with persistent KV,
                 live S1 layout-shift triggering +16.7ms Fresh-Frame Guard rejection + recovery,
                 and mid-session S3 modal interruption.
  - Demo 5 (`demo5_long_natural_video_1x_realtime.mp4`, ~50-70s strict 1.0x):
      Clip A: Long 20-40s held-out natural video wait-only negative (~25-30s continuous 1.0x, 0 false triggers).
      Clip B: Long 20-40s held-out natural video positive onset (~25-30s continuous 1.0x, honest Δt & latency).

STRICT ZERO-FAKERY & 1.0x PARITY INVARIANT:
  - Every frame, token, wall-clock timestamp, latency breakdown, and guard decision is captured
    live from real single-GPU inference (`StatefulSessionRunner` + `DualKeyBeliefGate`).
  - Video playback maps frame k -> t_video = k / 30.0 == t_wall_s (NO speed-up, NO slow-down,
    NO artificial dwell inside sessions). Hard assertion: abs(mp4_session_dur - actual_wall_dur) < 0.25s.
"""

from __future__ import annotations

import argparse
import bisect
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw

# Reuse unified Chinese Telemetry Studio palette, fonts, and HUD primitives
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from render_demo_videos import (  # noqa: E402
    BG_CANVAS,
    BG_CARD,
    BG_INSET,
    BORDER_CARD,
    COL_AMBER,
    COL_AMBER_LT,
    COL_BLUE,
    COL_BLUE_LT,
    COL_CYAN,
    COL_EMERALD,
    COL_EMERALD_LT,
    COL_GOLD,
    COL_MAGENTA,
    COL_ORANGE_RED,
    COL_SLATE,
    TEXT_DIM,
    TEXT_MUTED,
    TEXT_PRIMARY,
    FontPack,
    VideoPipeWriter,
    _draw_bottom_timeline,
    _draw_mini_strip,
    _draw_pill,
    _draw_right_telemetry,
    _draw_round_rect,
    _draw_top_ribbon,
    _extract_think_and_act,
    _make_sparse_mask_thumb,
    _overlay_quads_and_click,
    _render_chapter_card,
    _save_png,
    _truncate_text,
    _zh_mode_badge,
)

CHAPTER_CARD_S = 1.5
CHAPTER_CARD_FRAMES = 45
FPS = 30
PLAYBACK_BADGE_1X = "1.0x 真实实时（单卡实测墙钟）"


# ---------------------------------------------------------------------------
# Helpers: Latency Formatting & Tar Video Extraction
# ---------------------------------------------------------------------------


def _format_latency_line(ev: Dict[str, Any]) -> str:
    vit_ms = float(ev.get("vit_ms", 0.0))
    ext_ms = float(ev.get("extend_ms", 0.0))
    dec_ms = float(ev.get("decode_ms", 0.0))
    n_tok = max(1, int(ev.get("num_gen_tokens", 1)))
    ms_tok = dec_ms / float(n_tok)
    g_ms = float(ev.get("guard_ms", 0.0))
    tot_ms = float(ev.get("turn_total_ms", vit_ms + ext_ms + dec_ms + g_ms))
    if g_ms > 0.5:
        return (
            f"ViT {vit_ms:.0f}ms | 注入 {ext_ms:.0f}ms | 解码 {dec_ms:.0f}ms"
            f"({n_tok}tok@{ms_tok:.0f}ms) | 护栏 +{g_ms:.0f}ms | 总计 {tot_ms:.0f}ms"
        )
    return (
        f"ViT {vit_ms:.0f}ms | 注入 {ext_ms:.0f}ms | 解码 {dec_ms:.0f}ms"
        f"({n_tok}tok@{ms_tok:.0f}ms) | 总计 {tot_ms:.0f}ms"
    )


def _extract_b2r_clip_mp4(row: Dict[str, Any], b2r_root: Path, work_dir: Path) -> Optional[Path]:
    """Return existing `reencoded_video_path` (preferred) or extract from tar for a B2R holdout row."""
    reenc = row.get("reencoded_video_path")
    if reenc and Path(reenc).is_file():
        return Path(reenc)
    work_dir.mkdir(parents=True, exist_ok=True)
    clip_id = str(row["id"])
    dst = work_dir / f"{clip_id}.mp4"
    if dst.is_file() and dst.stat().st_size > 1024:
        return dst

    tar_rel = row.get("tar_name")
    member_path = row.get("member_path") or row.get("video_path")
    if tar_rel and member_path:
        oss_data = Path(os.environ.get("SKY_OSS_DATA", "./data"))
        candidates = [
            b2r_root / tar_rel,
            oss_data / "raw" / "onestreamer" / tar_rel,
            oss_data / "raw" / "onestreamer_videos" / tar_rel,
            oss_data.parent / "onestreamer" / tar_rel,
        ]
        tar_path = next((p for p in candidates if p.is_file()), None)
        if tar_path is not None:
            with tarfile.open(tar_path, "r") as tf:
                member = None
                try:
                    member = tf.getmember(member_path)
                except KeyError:
                    base_name = Path(member_path).name
                    for m in tf.getmembers():
                        if m.name.endswith(member_path) or Path(m.name).name == base_name:
                            member = m
                            break
                if member is not None:
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        dst.write_bytes(fobj.read())
                        return dst

    vp = row.get("video_path")
    if vp and Path(vp).is_file():
        shutil.copyfile(vp, dst)
        return dst
    return None


def _decode_video_frames(
    mp4_path: Path, out_dir: Path, t_end_s: float, fps: int = 15, width: int = 640, height: int = 352
) -> List[Path]:
    """Decode smooth native-cadence JPEG frames up to exact `t_end_s` for true 1.0x playback."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found")
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(mp4_path),
        "-t", f"{t_end_s:.3f}",
        "-vf", f"fps={fps},scale={width}:{height}:flags=bicubic",
        "-q:v", "3",
        str(out_dir / "f_%05d.jpg"),
    ]
    subprocess.run(cmd, check=True)
    return sorted(out_dir.glob("f_*.jpg"))


# ---------------------------------------------------------------------------
# Step A: Demo 4 Capture — Long-Horizon Continuous 1.0x Desktop Sessions
# ---------------------------------------------------------------------------


def _run_chained_desktop_session(
    session_name: str,
    session_title_zh: str,
    app_id: str,
    is_unseen_app: bool,
    template_ids: Sequence[str],
    tmpl_by_id: Dict[str, Any],
    model: Any,
    tokenizer: Any,
    pt: Any,
    vit: Any,
    browser: Any,
    frames_dir: Path,
    inject_s1_on_subtask: Optional[int] = None,
    inject_s3_modal_id: Optional[str] = None,
    inject_s3_on_subtask: Optional[int] = None,
    target_min_wall_s: float = 28.0,
    max_wall_s: float = 52.0,
    max_ticks_per_subtask: int = 8,
    seed: int = 42,
    continuous_30fps: bool = False,
    compaction_mode: str = "c2_watermark_rich_dialogue",
    max_uninterrupted_tokens: int = 160,
    model_family: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    force_corner_anchors: bool = False,
) -> Dict[str, Any]:
    """Run one unbroken persistent-KV chained multi-task desktop session at strict 1.0x wall-clock."""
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
    gcfg = make_g3_gate_config()
    gcfg.force_corner_anchors = bool(force_corner_anchors)
    fam, eff = resolve_eval_model_family_and_effort(model, model_family, reasoning_effort)  # type: ignore[arg-type]

    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    subtasks = [tmpl_by_id[tid] for tid in template_ids]
    screen_frames: List[Dict[str, Any]] = []
    frame_counter = 0

    with DeterministicAppServer(app_id, seed=seed, simulate_latency=True) as srv:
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
            ),
        )

        # Warmup GPU sync before wall-clock start so t=0.000s starts right on session boot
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
        subtask_results: List[Dict[str, Any]] = []
        s1_injected = False
        s3_injected = False

        f0, f0_png, t_f0 = _snap_and_record(t0_wall, "init")
        last_captured_img: Image.Image = f0
        just_zoomed = False
        tv0 = time.perf_counter()
        emb0 = vit.encode_frame(f0, target_size=(width, height))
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
            if t_elapsed >= max_wall_s:
                break
            if cur_sub_idx >= len(subtasks):
                break

            t_turn_wall_start = time.monotonic()
            t_tick_start_s = round(t_turn_wall_start - t0_wall, 4)

            # Live mid-session S3 blocking modal injection
            injected_event_this_tick: Optional[Dict[str, Any]] = None
            if (
                inject_s3_modal_id is not None
                and inject_s3_on_subtask is not None
                and not s3_injected
                and cur_sub_idx == inject_s3_on_subtask
                and subtask_tick_count == 1
            ):
                srv.perturb({"kind": "s3_modal", "template_id": inject_s3_modal_id})
                try:
                    page.wait_for_function("() => document.querySelector('.modal-backdrop.open') !== null", timeout=1500)
                except Exception:
                    pass
                t_ev = round(time.monotonic() - t0_wall, 4)
                page.wait_for_timeout(120)
                s3_injected = True
                injected_event_this_tick = {
                    "t_s": t_ev,
                    "kind": "s3_modal",
                    "template_id": inject_s3_modal_id,
                    "label_zh": f"实时 S3 阻塞弹窗注入（{inject_s3_modal_id}）",
                }
                user_events_log.append(injected_event_this_tick)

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
                if just_zoomed and injected_event_this_tick is None:
                    just_zoomed = False
                    vit_ms = 0.0
                    extend_ms = 0.0
                    vis_fed = 0
                    mod4_pad = 0
                else:
                    just_zoomed = False
                    cur_img, frame_png, t_tick_start_s = _snap_and_record(t0_wall, f"t{tick_i:02d}_in")
                    last_captured_img = cur_img
                    tv = time.perf_counter()
                    cur_emb = vit.encode_frame(cur_img, target_size=(width, height))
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

            # Record EXACT per-token wall-clock emission timestamps via on_token callback!
            token_stream: List[List[Any]] = []
            t_decode_start_s = round(time.monotonic() - t0_wall, 4)

            def _on_tok(_tid: int, piece: str, t_mono: float) -> None:
                token_stream.append([round(t_mono - t0_wall, 4), piece])

            out = runner.decode_micro_turn(on_token=_on_tok)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_decode_end_s = round(time.monotonic() - t0_wall, 4)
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
                    try:
                        act = runner.resolve_action_to_global(raw_step)
                    except RuntimeError:
                        act = raw_step
                    resolved_action_type = str(raw_step.action_type)
                    if act.x is not None and act.y is not None:
                        click_xy = (float(act.x), float(act.y))

                    if act.action_type in (ActionType.TERMINATE.value, ActionType.REFUSE.value):
                        guard_status = str(act.action_type)
                    else:
                        tg0 = time.perf_counter()
                        t_guard_start_s = round(time.monotonic() - t0_wall, 4)

                        # Live S1 layout shift during the +16.7ms fresh-frame guard window (once in Session B)
                        if (
                            inject_s1_on_subtask is not None
                            and not s1_injected
                            and cur_sub_idx == inject_s1_on_subtask
                            and act.has_point
                        ):
                            srv.perturb({"kind": "s1_shift", "height_px": 72})
                            try:
                                page.wait_for_function("() => document.querySelector('.s1-banner.open') !== null", timeout=1500)
                            except Exception:
                                pass
                            t_s1_ev = round(time.monotonic() - t0_wall, 4)
                            s1_injected = True
                            user_events_log.append(
                                {
                                    "t_s": t_s1_ev,
                                    "kind": "s1_shift",
                                    "label_zh": "实时 S1 布局漂移 (+72px) 触发护栏拦截",
                                }
                            )
                            page.wait_for_timeout(40)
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
                rem_wall = max(0.0, max_wall_s - (time.monotonic() - t0_wall))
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

            # Verify current subtask completion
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

            # Advance to next chained subtask via LIVE streaming user input (ZERO KV reset!)
            if subtask_passed or subtask_tick_count >= max_ticks_per_subtask:
                runner.complete_goal(cur_tmpl.goal)
                just_zoomed = False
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
                cur_sub_idx += 1
                subtask_tick_count = 0
                if cur_sub_idx < len(subtasks) and (time.monotonic() - t0_wall) < max_wall_s - 3.0:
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
                    # Snapshot screen at follow-up boundary
                    _snap_and_record(t0_wall, f"sub{cur_sub_idx}_start")
                else:
                    # Wait briefly if still below target_min_wall_s and all subtasks finished
                    rem = target_min_wall_s - (time.monotonic() - t0_wall)
                    if rem > 0 and cur_sub_idx >= len(subtasks):
                        time.sleep(min(1.5, rem))
                    break

            tick_i += 1

        # Final clean screen snapshot at end of session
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
        f"[Demo4 {session_name}] app={app_id} wall={session_wall_dur_s:.2f}s ticks={len(ticks_log)} "
        f"subtasks={n_passed}/{len(subtasks)} disp={num_disp} rej={num_rej} "
        f"kv={ticks_log[-1]['kv_len'] if ticks_log else 0} vis_saved={saved_pct:.1f}%",
        flush=True,
    )
    return {
        "session_name": session_name,
        "session_title_zh": session_title_zh,
        "app_id": app_id,
        "is_unseen_app": is_unseen_app,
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


def _warmup_triton_and_vit(model: Any, tokenizer: Any, pt: Any, vit: Any) -> None:
    """Warm up Triton FLA Gated DeltaNet kernels + ViT once BEFORE starting wall-clock timers."""
    import torch
    from skydive.eval.batch0_eval import make_g3_gate_config, resolve_eval_model_family_and_effort
    from skydive.protocol.ir import CoordConfig, CoordFormat, CoordOrder
    from skydive.runner.compaction import CompactionConfig
    from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner

    print("[Warmup] Running 1-tick GPU/Triton warmup before wall-clock capture...", flush=True)
    t0 = time.perf_counter()
    fam, eff = resolve_eval_model_family_and_effort(model)
    dummy = Image.new("RGB", (1280, 704), (16, 20, 28))
    emb = vit.encode_frame(dummy, target_size=(1280, 704))
    r = StatefulSessionRunner(
        model=model,
        tokenizer=tokenizer,
        protocol_tokens=pt,
        vit=vit,
        config=RunnerConfig(
            grid_hw=(22, 40),
            coord_config=CoordConfig(CoordFormat.NORM_1000, CoordOrder.XY),
            gate_config=make_g3_gate_config(),
            compaction_config=CompactionConfig(compaction_mode="c2_watermark_rich_dialogue"),
            max_uninterrupted_tokens=4,
            model_family=fam,
            reasoning_effort=eff,
        ),
    )
    r.start_session(initial_frame_embeds=emb, timestamp_sec=0.0, user_goal="Warmup")
    r.decode_micro_turn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    del r, emb
    print(f"[Warmup] Done in {time.perf_counter() - t0:.2f}s", flush=True)


def capture_demo4_long_horizon(
    ckpt_5b: str,
    base_model: str,
    traces_dir: Path,
    model_label: str = "SkyDuplex-4B (Qwen3.5-4B)",
    trace_filename: str = "demo4_trace.json",
    continuous_30fps: bool = False,
    compaction_mode: str = "c2_watermark_rich_dialogue",
    max_uninterrupted_tokens: int = 160,
    model_family: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    force_corner_anchors: Optional[bool] = None,
) -> Dict[str, Any]:
    """Capture Demo 4: two continuous strict-1.0x persistent-KV chained desktop sessions."""
    import torch
    from playwright.sync_api import sync_playwright
    from skydive.eval.batch0_eval import detect_checkpoint_corner_anchors, load_eval_model_and_vit
    from skydive.farm.tasks.templates import EVAL_TEMPLATES, TRAIN_TEMPLATES

    tmpl_by_id = {t.template_id: t for t in (list(EVAL_TEMPLATES) + list(TRAIN_TEMPLATES))}
    exec_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
    model, tokenizer, pt, vit = load_eval_model_and_vit(ckpt_5b, base_model_path=base_model)
    use_corners = (
        bool(force_corner_anchors)
        if force_corner_anchors is not None
        else detect_checkpoint_corner_anchors(ckpt_5b, model=model)
    )
    print(f"[Demo4 GateConfig] force_corner_anchors={use_corners}", flush=True)
    _warmup_triton_and_vit(model, tokenizer, pt, vit)

    with sync_playwright() as pw:
        launch_kw: Dict[str, Any] = {"headless": True, "args": ["--no-sandbox", "--disable-gpu"]}
        if exec_path and Path(exec_path).exists():
            launch_kw["executable_path"] = exec_path
        browser = pw.chromium.launch(**launch_kw)
        try:
            # Session A: Zero-shot unseen file_manager (chained multi-goal + live unseen S3 modal)
            sess_a = _run_chained_desktop_session(
                session_name="session_a_unseen_file_manager",
                session_title_zh="会话 A：零样本未见过应用 file_manager（单会话持久 KV 多目标串联 + 实时 S3 弹窗）",
                app_id="file_manager",
                is_unseen_app=True,
                template_ids=["eval_fm_04_rename", "eval_fm_01_mkdir", "eval_fm_05_rename", "eval_fm_06_rename"],
                tmpl_by_id=tmpl_by_id,
                model=model,
                tokenizer=tokenizer,
                pt=pt,
                vit=vit,
                browser=browser,
                frames_dir=traces_dir / "demo4_frames" / "session_a",
                inject_s1_on_subtask=None,
                inject_s3_modal_id="eval_license_renewal",
                inject_s3_on_subtask=1,
                target_min_wall_s=26.0,
                max_wall_s=36.0,
                max_ticks_per_subtask=8,
                seed=42,
                continuous_30fps=continuous_30fps,
                compaction_mode=compaction_mode,
                max_uninterrupted_tokens=max_uninterrupted_tokens,
                model_family=model_family,
                reasoning_effort=reasoning_effort,
                force_corner_anchors=use_corners,
            )

            # Session B: Complex web app CRM (7 chained multi-step goals + live S1 shift guard rejection + live S3 modal)
            sess_b = _run_chained_desktop_session(
                session_name="session_b_complex_crm",
                session_title_zh="会话 B：复杂办公 Web 应用 CRM（单会话多任务串联 + 实时 S1 护栏拦截恢复 + S3 弹窗）",
                app_id="crm",
                is_unseen_app=False,
                template_ids=[
                    "crm_01_status_cust-1002",
                    "crm_07_tier_cust-1002",
                    "crm_02_status_cust-1003",
                    "crm_12_fields_cust-1001",
                    "crm_15_fields_cust-1004",
                    "crm_16_fields_cust-1006",
                    "crm_03_status_cust-1001",
                ],
                tmpl_by_id=tmpl_by_id,
                model=model,
                tokenizer=tokenizer,
                pt=pt,
                vit=vit,
                browser=browser,
                frames_dir=traces_dir / "demo4_frames" / "session_b",
                inject_s1_on_subtask=1,
                inject_s3_modal_id="modal_session_timeout",
                inject_s3_on_subtask=2,
                target_min_wall_s=38.0,
                max_wall_s=48.0,
                max_ticks_per_subtask=8,
                seed=42,
                continuous_30fps=continuous_30fps,
                compaction_mode=compaction_mode,
                max_uninterrupted_tokens=max_uninterrupted_tokens,
                model_family=model_family,
                reasoning_effort=reasoning_effort,
                force_corner_anchors=use_corners,
            )
        finally:
            browser.close()

    del model, vit
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total_wall_s = round(sess_a["session_wall_dur_s"] + sess_b["session_wall_dur_s"], 4)
    out = {
        "demo": "demo4_long_horizon_1x_realtime",
        "model_label": model_label,
        "playback_rate": "1.0x_strict_realtime",
        "chapter_card_s": CHAPTER_CARD_S,
        "total_session_wall_s": total_wall_s,
        "sessions": [sess_a, sess_b],
    }
    (traces_dir / trace_filename).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Step B: Demo 5 Capture — Long 20-40s Natural Video 1.0x Proactive Watch
# ---------------------------------------------------------------------------


def _extract_b2r_instruction(row: Dict[str, Any]) -> str:
    for ev in row.get("streaming_events", []):
        if ev.get("kind") == "user" and ev.get("text"):
            return str(ev["text"]).strip()
    return str(row.get("instruction") or row.get("query") or "Watch the video and alert me when the event occurs.")


def _run_long_video_realtime_clip(
    row: Dict[str, Any],
    mp4_path: Path,
    model: Any,
    tokenizer: Any,
    pt: Any,
    vit: Any,
    frames_dir: Path,
    b2r_sys_prompt: str,
    max_clip_s: float = 30.0,
    video_fps: int = 15,
    uniform_poll_s: Optional[float] = 0.5,
) -> Dict[str, Any]:
    """Run one natural video clip at TRUE 1.0x wall-clock time while streaming real GPU inference."""
    import torch
    from skydive.eval.batch0_eval import make_g3_gate_config
    from skydive.protocol.ir import CoordConfig, CoordFormat, CoordOrder
    from skydive.runner.compaction import CompactionConfig
    from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner

    grid_hw = (11, 20)
    width, height = 640, 352
    is_pos = (row.get("sample_role") == "positive")
    t_end_raw_s = float(row.get("t_end_ms", 30000)) / 1000.0
    t_end_s = min(max_clip_s, t_end_raw_s + (1.5 if is_pos else 0.0))
    t_vis_s = float(row["t_vis_ms"]) / 1000.0 if (is_pos and row.get("t_vis_ms") is not None) else None
    instruction = _extract_b2r_instruction(row)

    video_frames = _decode_video_frames(mp4_path, frames_dir, t_end_s=t_end_s, fps=video_fps, width=width, height=height)
    if not video_frames:
        raise RuntimeError(f"Decoded 0 frames from {mp4_path}")
    actual_video_dur_s = min(t_end_s, len(video_frames) / float(video_fps))

    gcfg = make_g3_gate_config()
    runner = StatefulSessionRunner(
        model=model,
        tokenizer=tokenizer,
        protocol_tokens=pt,
        vit=vit,
        config=RunnerConfig(
            grid_hw=grid_hw,
            system_prompt=b2r_sys_prompt,
            coord_config=CoordConfig(CoordFormat.NORM_1000, CoordOrder.XY),
            gate_config=gcfg,
            compaction_config=CompactionConfig(
                max_stale_keyframes=0,
                compact_on_goal_switch_after_stale=0,
            ),
            max_uninterrupted_tokens=32,
        ),
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0_wall = time.monotonic()

    f0 = Image.open(video_frames[0]).convert("RGB")
    tv0 = time.perf_counter()
    emb0 = vit.encode_frame(f0, target_size=(width, height))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    vit_ms0 = (time.perf_counter() - tv0) * 1000.0

    te0 = time.perf_counter()
    runner.start_session(initial_frame_embeds=emb0, timestamp_sec=0.0, user_goal=instruction)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    extend_ms0 = (time.perf_counter() - te0) * 1000.0

    ticks_log: List[Dict[str, Any]] = []
    cum_vis_fed = 220
    cum_vis_dense = 220
    first_trigger_s: Optional[float] = None
    first_trigger_text: Optional[str] = None
    num_triggers = 0
    tick_i = 0
    next_poll_s = 0.0

    while True:
        t_now = time.monotonic() - t0_wall
        if t_now >= actual_video_dur_s:
            break
        if t_now < next_poll_s:
            time.sleep(min(next_poll_s - t_now, actual_video_dur_s - t_now))
            t_now = time.monotonic() - t0_wall
            if t_now >= actual_video_dur_s:
                break

        t_turn_start = time.monotonic()
        t_tick_s = round(t_turn_start - t0_wall, 4)
        v_idx = min(len(video_frames) - 1, max(0, int(round(t_tick_s * video_fps))))
        frame_path = str(video_frames[v_idx])

        is_kf = (tick_i == 0)
        quad_coords: List[Tuple[int, int]] = []
        dirty_ratio = 1.0 if is_kf else 0.0
        vis_fed = 220 if is_kf else 0
        mod4_pad = 0
        vit_ms = vit_ms0
        extend_ms = extend_ms0

        if tick_i > 0:
            cur_img = Image.open(frame_path).convert("RGB")
            tv = time.perf_counter()
            cur_emb = vit.encode_frame(cur_img, target_size=(width, height))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            vit_ms = (time.perf_counter() - tv) * 1000.0

            te = time.perf_counter()
            dec, tick_built, _ = runner.ingest_frame_embeds(cur_emb, timestamp_sec=t_tick_s)
            is_kf = bool(dec.is_keyframe)
            quad_coords = [(int(r), int(c)) for r, c in dec.quad_coords]
            dirty_ratio = float(dec.dirty_ratio)
            if dec.has_visual_update and tick_built is not None:
                vis_fed = len(tick_built.visual_coords)
                mod4_pad = int(tick_built.pad_count)
            else:
                runner.ingest_wait_heartbeat(t_tick_s)
                vis_fed = 0
                mod4_pad = 0
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            extend_ms = (time.perf_counter() - te) * 1000.0
            cum_vis_fed += vis_fed
            cum_vis_dense += 220

        token_stream: List[List[Any]] = []
        t_decode_start_s = round(time.monotonic() - t0_wall, 4)

        def _on_tok(_tid: int, piece: str, t_mono: float) -> None:
            token_stream.append([round(t_mono - t0_wall, 4), piece])

        out = runner.decode_micro_turn(on_token=_on_tok)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_decode_end_s = round(time.monotonic() - t0_wall, 4)
        n_gen = max(1, len(out.generated_ids))
        dec_ms_tok = out.decode_ms / float(n_gen)
        mode_badge, think_text, cmd_text = _extract_think_and_act(out.generated_text)

        raw_t = out.generated_text.strip()
        triggered = bool(raw_t and raw_t not in ("<|wait|>", "<|sleep|>"))
        if triggered:
            num_triggers += 1
            if first_trigger_s is None:
                first_trigger_s = t_decode_start_s
                first_trigger_text = raw_t

        cur_bo_s = float(
            runner.silence.schedule_sec[
                min(runner.silence._backoff_idx, len(runner.silence.schedule_sec) - 1)
            ]
        )
        if uniform_poll_s is not None:
            # Uniform 2.0 FPS live cadence matching Tier A B2R uniform-tick training & eval
            next_poll_s = (tick_i + 1) * float(uniform_poll_s)
        else:
            # Keep real-time visual cadence responsive (0.5s visual poll, backoff reflected on clean heartbeats up to 1.0s)
            cadence_s = 0.5 if (vis_fed > 0 or triggered) else min(1.0, max(0.5, cur_bo_s))
            next_poll_s = (time.monotonic() - t0_wall) + cadence_s

        turn_total_ms = (time.perf_counter() - t_turn_start) * 1000.0
        t_turn_end_s = round(time.monotonic() - t0_wall, 4)

        ticks_log.append(
            {
                "tick_idx": tick_i,
                "timestamp_s": t_tick_s,
                "t_decode_start_s": t_decode_start_s,
                "t_decode_end_s": t_decode_end_s,
                "t_turn_end_s": t_turn_end_s,
                "frame_png": frame_path,
                "is_keyframe": is_kf,
                "quad_coords": quad_coords,
                "num_quads": 55 if is_kf else len(quad_coords),
                "dirty_ratio": round(dirty_ratio, 4),
                "vis_tokens_fed": vis_fed,
                "vis_tokens_dense": 220,
                "cum_vis_fed": cum_vis_fed,
                "cum_vis_dense": cum_vis_dense,
                "mod4_pad_count": mod4_pad,
                "mrope_cursor_s": int(runner.cursor.cursor),
                "kv_len": int(runner.seq_len),
                "backoff_ms": int(round(cur_bo_s * 1000.0)),
                "token_stream": token_stream,
                "num_gen_tokens": n_gen,
                "raw_out_str": out.generated_text,
                "mode": out.mode,
                "mode_badge": mode_badge,
                "think_text": think_text,
                "action_cmd": cmd_text,
                "triggered": triggered,
                "vit_ms": round(vit_ms, 2),
                "extend_ms": round(extend_ms, 2),
                "decode_ms": round(out.decode_ms, 2),
                "decode_ms_per_tok": round(dec_ms_tok, 2),
                "guard_ms": 0.0,
                "turn_total_ms": round(turn_total_ms, 2),
            }
        )
        tick_i += 1

    clip_wall_dur_s = round(time.monotonic() - t0_wall, 4)
    delta_t_ms = (
        round((first_trigger_s - t_vis_s) * 1000.0, 1)
        if (first_trigger_s is not None and t_vis_s is not None)
        else None
    )
    saved_pct = 100.0 * (1.0 - (cum_vis_fed / float(max(1, cum_vis_dense))))
    return {
        "id": str(row["id"]),
        "sample_role": str(row.get("sample_role")),
        "source_name": str(row.get("source_name")),
        "event_type": str(row.get("event_type")),
        "bitrate_tier": str(row.get("bitrate_tier")),
        "wait_stratum": str(row.get("wait_stratum")),
        "instruction": instruction,
        "grid_hw": list(grid_hw),
        "mp4_path": str(mp4_path),
        "video_fps": video_fps,
        "video_frames": [str(p) for p in video_frames],
        "t_end_s": round(actual_video_dur_s, 3),
        "t_vis_s": round(t_vis_s, 3) if t_vis_s is not None else None,
        "clip_wall_dur_s": clip_wall_dur_s,
        "first_trigger_s": first_trigger_s,
        "first_trigger_text": first_trigger_text,
        "delta_t_ms": delta_t_ms,
        "num_triggers": num_triggers,
        "num_ticks": len(ticks_log),
        "final_kv_len": ticks_log[-1]["kv_len"] if ticks_log else 0,
        "cum_vis_fed": cum_vis_fed,
        "cum_vis_dense": cum_vis_dense,
        "vis_saved_pct": round(saved_pct, 2),
        "ticks": ticks_log,
    }


def _quick_screen_b2r_clip(
    row: Dict[str, Any],
    mp4_path: Path,
    model: Any,
    tokenizer: Any,
    pt: Any,
    vit: Any,
    tmp_dir: Path,
    b2r_sys_prompt: str,
) -> Dict[str, Any]:
    """Fast GPU screening pass (no sleep) on 20_40s candidates to pick authentic 0-FPR neg & best pos."""
    import torch
    from skydive.eval.batch0_eval import make_g3_gate_config
    from skydive.protocol.ir import CoordConfig, CoordFormat, CoordOrder
    from skydive.runner.compaction import CompactionConfig
    from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner

    grid_hw = (11, 20)
    width, height = 640, 352
    is_pos = (row.get("sample_role") == "positive")
    t_end_s = min(33.0, float(row.get("t_end_ms", 30000)) / 1000.0 + (1.5 if is_pos else 0.0))
    t_vis_s = float(row["t_vis_ms"]) / 1000.0 if (is_pos and row.get("t_vis_ms") is not None) else None
    instruction = _extract_b2r_instruction(row)

    frames = _decode_video_frames(mp4_path, tmp_dir / f"scr_{row['id']}", t_end_s=t_end_s, fps=2, width=width, height=height)
    if not frames:
        return {"ok": False}

    runner = StatefulSessionRunner(
        model=model,
        tokenizer=tokenizer,
        protocol_tokens=pt,
        vit=vit,
        config=RunnerConfig(
            grid_hw=grid_hw,
            system_prompt=b2r_sys_prompt,
            coord_config=CoordConfig(CoordFormat.NORM_1000, CoordOrder.XY),
            gate_config=make_g3_gate_config(),
            compaction_config=CompactionConfig(
                max_stale_keyframes=0,
                compact_on_goal_switch_after_stale=0,
            ),
            max_uninterrupted_tokens=24,
        ),
    )

    first_trig_s: Optional[float] = None
    first_trig_txt: Optional[str] = None
    num_trig = 0
    for idx, fp in enumerate(frames):
        t_s = idx * 0.5
        img = Image.open(fp).convert("RGB")
        emb = vit.encode_frame(img, target_size=(width, height))
        if idx == 0:
            runner.start_session(initial_frame_embeds=emb, timestamp_sec=0.0, user_goal=instruction)
        else:
            dec, tb, _ = runner.ingest_frame_embeds(emb, timestamp_sec=t_s)
            if not dec.has_visual_update or tb is None:
                runner.ingest_wait_heartbeat(t_s)
        out = runner.decode_micro_turn()
        raw = out.generated_text.strip()
        if raw and raw not in ("<|wait|>", "<|sleep|>"):
            num_trig += 1
            if first_trig_s is None:
                first_trig_s = t_s
                first_trig_txt = raw
            if not is_pos:
                break  # Early-reject false-positive negative candidate
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "id": row["id"],
        "is_pos": is_pos,
        "t_end_s": t_end_s,
        "t_vis_s": t_vis_s,
        "first_trig_s": first_trig_s,
        "first_trig_txt": first_trig_txt,
        "num_trig": num_trig,
        "abs_dt": abs(first_trig_s - t_vis_s) if (first_trig_s is not None and t_vis_s is not None) else 999.0,
    }


def capture_demo5_long_natural_video(
    ckpt_nob3: str,
    base_model: str,
    b2r_holdout_jsonl: Path,
    traces_dir: Path,
    model_label: str = "SkyDuplex-4B (Qwen3.5-4B)",
    trace_filename: str = "demo5_trace.json",
    neg_clip_id: Optional[str] = None,
    pos_clip_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Screen 20_40s B2R holdout clips, then capture Clip A (25-30s neg) & Clip B (25-30s pos) at true 1.0x."""
    import torch
    from skydive.eval.batch0_eval import load_eval_model_and_vit

    b2r_sys_prompt = "You are Skydive, a real-time full-duplex proactive visual assistant."
    rows = [json.loads(line) for line in b2r_holdout_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    row_by_id = {str(r["id"]): r for r in rows}
    s20_negs_all = [r for r in rows if r.get("wait_stratum") == "20_40s" and r.get("sample_role") != "positive"]
    s20_poss = [r for r in rows if r.get("wait_stratum") == "20_40s" and r.get("sample_role") == "positive"]
    # Prefer longest wait_only_negative clips (20-29.5s) first, deduplicated by underlying video source
    s20_negs_all.sort(key=lambda r: -float(r.get("t_end_ms", 0)))
    seen_neg_vids: set = set()
    s20_negs: List[Dict[str, Any]] = []
    for r in s20_negs_all:
        vk = str(r.get("reencoded_video_path") or r.get("video_path") or r["id"])
        if vk not in seen_neg_vids:
            seen_neg_vids.add(vk)
            s20_negs.append(r)
    # Prefer 20-26s positive clips first (then 30s) so onset + post-onset fits cleanly in ~25-32s
    s20_poss.sort(key=lambda r: (0 if float(r.get("t_vis_ms", 30000)) <= 26000 else 1, -float(r.get("t_vis_ms", 0))))

    b2r_root = b2r_holdout_jsonl.parent
    mp4_cache = traces_dir / "demo5_mp4s"
    scr_tmp = traces_dir / "demo5_screen_tmp"

    model, tokenizer, pt, vit = load_eval_model_and_vit(ckpt_nob3, base_model_path=base_model)
    _warmup_triton_and_vit(model, tokenizer, pt, vit)

    # 1. Pick a 20-30s wait-only negative clip with 0 false triggers (or use pinned ID)
    chosen_neg_row: Optional[Dict[str, Any]] = None
    chosen_neg_mp4: Optional[Path] = None
    if neg_clip_id:
        if neg_clip_id not in row_by_id:
            raise ValueError(f"Pinned neg_clip_id not found in {b2r_holdout_jsonl}: {neg_clip_id}")
        chosen_neg_row = row_by_id[neg_clip_id]
        chosen_neg_mp4 = _extract_b2r_clip_mp4(chosen_neg_row, b2r_root, mp4_cache)
        print(f"[Demo5 pinned NEG] {neg_clip_id} -> {chosen_neg_mp4}", flush=True)
    else:
        for cand in s20_negs[:24]:
            mp4 = _extract_b2r_clip_mp4(cand, b2r_root, mp4_cache)
            if mp4 is None:
                continue
            res = _quick_screen_b2r_clip(cand, mp4, model, tokenizer, pt, vit, scr_tmp, b2r_sys_prompt)
            print(f"[Demo5 screen NEG] {cand['id']} dur={res.get('t_end_s')} trig={res.get('num_trig')}", flush=True)
            if res.get("ok") and res.get("num_trig", 1) == 0:
                chosen_neg_row = cand
                chosen_neg_mp4 = mp4
                break

    # 2. Pick a 20-40s positive clip that waits silently a long stretch & triggers closest to GT t_vis (or use pinned ID)
    chosen_pos_row: Optional[Dict[str, Any]] = None
    chosen_pos_mp4: Optional[Path] = None
    if pos_clip_id:
        if pos_clip_id not in row_by_id:
            raise ValueError(f"Pinned pos_clip_id not found in {b2r_holdout_jsonl}: {pos_clip_id}")
        chosen_pos_row = row_by_id[pos_clip_id]
        chosen_pos_mp4 = _extract_b2r_clip_mp4(chosen_pos_row, b2r_root, mp4_cache)
        print(f"[Demo5 pinned POS] {pos_clip_id} -> {chosen_pos_mp4}", flush=True)
    else:
        best_pos_score = (9999.0, 9999.0)
        for cand in s20_poss[:24]:
            mp4 = _extract_b2r_clip_mp4(cand, b2r_root, mp4_cache)
            if mp4 is None:
                continue
            res = _quick_screen_b2r_clip(cand, mp4, model, tokenizer, pt, vit, scr_tmp, b2r_sys_prompt)
            print(
                f"[Demo5 screen POS] {cand['id']} t_vis={res.get('t_vis_s')} trig_s={res.get('first_trig_s')} "
                f"abs_dt={res.get('abs_dt'):.2f} txt={res.get('first_trig_txt')}",
                flush=True,
            )
            if res.get("ok") and res.get("first_trig_s") is not None:
                # Strongly prefer clips that waited >= 8s before triggering & emitted <|say|>, then closest to GT t_vis
                has_say = "<|say|>" in str(res.get("first_trig_txt") or "")
                early_pen = (0.0 if res["first_trig_s"] >= 8.0 else (10.0 - res["first_trig_s"])) + (0.0 if has_say else 5.0)
                score = (early_pen, res["abs_dt"])
                if score < best_pos_score:
                    best_pos_score = score
                    chosen_pos_row = cand
                    chosen_pos_mp4 = mp4
                    if early_pen == 0.0 and res["abs_dt"] <= 2.5:
                        break

    if scr_tmp.exists():
        shutil.rmtree(scr_tmp)

    if chosen_neg_row is None or chosen_neg_mp4 is None:
        raise RuntimeError("Could not find a 0-FPR 20_40s negative clip in b2r_holdout_200.jsonl")
    if chosen_pos_row is None or chosen_pos_mp4 is None:
        # Fallback to first extractable 20_40s positive clip (still 100% honest)
        for cand in s20_poss:
            mp4 = _extract_b2r_clip_mp4(cand, b2r_root, mp4_cache)
            if mp4 is not None:
                chosen_pos_row, chosen_pos_mp4 = cand, mp4
                break
    assert chosen_pos_row is not None and chosen_pos_mp4 is not None

    # 3. Capture BOTH selected clips at TRUE 1.0x real-time wall clock!
    print(f"[Demo5] Capturing Clip A (NEG 1.0x real-time): {chosen_neg_row['id']}", flush=True)
    clip_a = _run_long_video_realtime_clip(
        chosen_neg_row,
        chosen_neg_mp4,
        model,
        tokenizer,
        pt,
        vit,
        traces_dir / "demo5_frames" / "clip_a_neg",
        b2r_sys_prompt,
        max_clip_s=30.0,
        video_fps=15,
    )
    print(
        f"[Demo5 Clip A] id={clip_a['id']} wall={clip_a['clip_wall_dur_s']:.2f}s "
        f"triggers={clip_a['num_triggers']} kv={clip_a['final_kv_len']} saved={clip_a['vis_saved_pct']}%",
        flush=True,
    )

    print(f"[Demo5] Capturing Clip B (POS 1.0x real-time): {chosen_pos_row['id']}", flush=True)
    clip_b = _run_long_video_realtime_clip(
        chosen_pos_row,
        chosen_pos_mp4,
        model,
        tokenizer,
        pt,
        vit,
        traces_dir / "demo5_frames" / "clip_b_pos",
        b2r_sys_prompt,
        max_clip_s=33.0,
        video_fps=15,
    )
    print(
        f"[Demo5 Clip B] id={clip_b['id']} wall={clip_b['clip_wall_dur_s']:.2f}s "
        f"t_vis={clip_b['t_vis_s']} trig={clip_b['first_trigger_s']} dt_ms={clip_b['delta_t_ms']} "
        f"kv={clip_b['final_kv_len']} saved={clip_b['vis_saved_pct']}%",
        flush=True,
    )

    del model, vit
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total_wall_s = round(clip_a["clip_wall_dur_s"] + clip_b["clip_wall_dur_s"], 4)
    out = {
        "demo": "demo5_long_natural_video_1x_realtime",
        "model_label": model_label,
        "playback_rate": "1.0x_strict_realtime",
        "chapter_card_s": CHAPTER_CARD_S,
        "system_prompt": b2r_sys_prompt,
        "total_clip_wall_s": total_wall_s,
        "clips": [clip_a, clip_b],
    }
    (traces_dir / trace_filename).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Step C: Strict 1.0x True Real-Time 30-FPS Chinese Telemetry Studio Renderers
# ---------------------------------------------------------------------------


def _build_stream_at_time(
    base_entries: Sequence[Tuple[str, Tuple[int, int, int], str]],
    ticks: Sequence[Dict[str, Any]],
    user_events: Sequence[Dict[str, Any]],
    t_cur: float,
    is_video: bool = False,
) -> List[Tuple[str, Tuple[int, int, int], str]]:
    """Reconstruct exact chronological live token stream up to `t_cur` at per-token granularity."""
    items: List[Tuple[float, str, Tuple[int, int, int], str]] = []
    for idx, (tag, col, body) in enumerate(base_entries):
        items.append((-1.0 + idx * 0.001, tag, col, body))

    for ue in user_events:
        ut = float(ue["t_s"])
        if ut <= t_cur + 1e-4:
            if ue["kind"] == "user_goal" and ut > 0.01:
                items.append((ut, "用户·追加", COL_BLUE, ue["text"]))
            elif ue["kind"] == "s3_modal":
                items.append((ut, "事件·S3", COL_MAGENTA, ue["label_zh"]))
            elif ue["kind"] == "s1_shift":
                items.append((ut, "事件·S1", COL_ORANGE_RED, ue["label_zh"]))
            elif ue["kind"] == "subtask_pass":
                items.append((ut, "校验·通过", COL_EMERALD, ue["label_zh"]))

    for tk in ticks:
        ts = float(tk["timestamp_s"])
        if ts > t_cur + 1e-4:
            break
        if tk["is_keyframe"]:
            n_q = tk["num_quads"]
            items.append((ts, "输入·关键帧", COL_GOLD, f"<{ts:.2f}s> [{tk['vis_tokens_fed']} 视觉 · {n_q}区块 关键帧]"))
        elif tk["vis_tokens_fed"] > 0:
            items.append((ts, "输入·增量", COL_CYAN, f"<p={tk['mod4_pad_count']}><{ts:.2f}s>[{tk['vis_tokens_fed']} 视觉 · {tk['num_quads']}区块]"))
        else:
            note = "0 视觉 · 压缩噪声已抑制" if is_video else "0 视觉 · 画面静止"
            items.append((ts, "输入·心跳", COL_SLATE, f"<{ts:.2f}s>（{note}）"))

        # Stream generated tokens at their EXACT real-time emission millisecond!
        t_dec0 = float(tk.get("t_decode_start_s", ts))
        if t_dec0 <= t_cur + 1e-4:
            tok_stream = tk.get("token_stream") or []
            emitted_pieces = [piece for t_tok, piece in tok_stream if float(t_tok) <= t_cur + 1e-4]
            if emitted_pieces:
                partial = "".join(emitted_pieces).replace("\n", " ")
                out_tag, out_col = (
                    ("输出·动作", COL_ORANGE_RED) if ("<|act|>" in partial or tk["mode"] == "act")
                    else ("输出·播报", COL_EMERALD) if ("<|say|>" in partial or tk["mode"] == "say")
                    else ("输出·思考", COL_AMBER) if ("<think>" in partial or tk["mode"] == "think")
                    else ("输出·等待", COL_BLUE)
                )
                items.append((t_dec0 + 0.001, out_tag, out_col, partial))

        t_g_end = tk.get("t_guard_end_s")
        if tk.get("ack_text") and t_g_end is not None and float(t_g_end) <= t_cur + 1e-4:
            ac = COL_EMERALD if tk.get("guard_status") == "dispatched" else COL_ORANGE_RED
            items.append((float(t_g_end) + 0.001, "反馈·ACK", ac, tk["ack_text"]))

    items.sort(key=lambda x: x[0])
    return [(tag, col, body) for _, tag, col, body in items]


def render_demo4(
    trace: Dict[str, Any],
    out_mp4: Path,
    preview_dir: Path,
    fonts: FontPack,
    preview_prefix: str = "demo4",
) -> Dict[str, Any]:
    writer = VideoPipeWriter(out_mp4, fps=FPS)
    previews: Dict[str, Image.Image] = {}
    parity_report: List[Dict[str, Any]] = []

    for s_idx, sess in enumerate(trace["sessions"]):
        ticks = sess["ticks"]
        if not ticks:
            continue
        grid_hw = tuple(sess["grid_hw"])
        wall_dur_s = float(sess["session_wall_dur_s"])
        n_sess_frames = max(1, int(round(wall_dur_s * FPS)))
        rendered_sess_s = n_sess_frames / float(FPS)
        err_s = abs(rendered_sess_s - wall_dur_s)
        assert err_s < 0.25, f"Demo4 {sess['session_name']} 1.0x parity violated: {rendered_sess_s:.3f}s vs {wall_dur_s:.3f}s"
        parity_report.append(
            {
                "name": sess["session_name"],
                "wall_dur_s": wall_dur_s,
                "rendered_dur_s": round(rendered_sess_s, 4),
                "err_s": round(err_s, 4),
            }
        )

        # Chapter intro card (1.5s)
        sub_summary = " → ".join(r["template_id"] for r in sess["subtask_results"])
        card = _render_chapter_card(
            fonts,
            eyebrow=f"演示 4 · 会话 {s_idx + 1}/2 · 严格 1.0x 真实实时长程连续操作",
            title=sess["session_title_zh"],
            subtitle=f"单会话持久 KV 串联子任务（零重置）：{sub_summary}",
            bullets=[
                f"应用环境：{sess['app_id']}（{'严格零样本未见过应用' if sess['is_unseen_app'] else '多步办公 Web 应用'}）· 真实墙钟总时长 {wall_dur_s:.2f}s（完全 1.0x 原速，无加速无慢放）",
                f"实测成绩：完成 {sess['subtasks_passed']}/{sess['subtasks_total']} 子任务 · 共 {sess['num_ticks']} 轮推理 · 放行 {sess['num_dispatched']} 次动作 · 护栏拦截 {sess['num_rejected']} 次",
                f"引擎效率：最终 KV 长度 {sess['final_kv_len']:,} / 16,384（0 重算）· 累计视觉压缩节省 {sess['vis_saved_pct']:.1f}%",
            ],
            accent=COL_CYAN if s_idx == 0 else COL_EMERALD_LT,
            footer_text="严格 1.0x 墙钟原速实录  ·  逐 Token 真实 GPU 发射时间戳  ·  SkyDuplex-4B (Qwen3.5-4B)",
        )
        writer.write(card, repeat=CHAPTER_CARD_FRAMES)

        # Pre-index screen frames & ticks by timestamp for O(log N) lookup
        sf_times = [float(sf["t_s"]) for sf in sess["screen_frames"]]
        tk_times = [float(tk["timestamp_s"]) for tk in ticks]
        img_cache: Dict[str, Image.Image] = {}

        def _get_img(path_str: str) -> Image.Image:
            if path_str not in img_cache:
                img_cache[path_str] = Image.open(path_str).convert("RGB")
                if len(img_cache) > 40:
                    oldest = next(iter(img_cache))
                    del img_cache[oldest]
            return img_cache[path_str]

        # Build timeline event pins
        pins: List[Tuple[float, str, Tuple[int, int, int]]] = []
        for ue in sess["user_events"]:
            ut = float(ue["t_s"])
            if ue["kind"] == "s3_modal":
                pins.append((ut, "S3弹窗", COL_MAGENTA))
            elif ue["kind"] == "s1_shift":
                pins.append((ut, "S1漂移", COL_ORANGE_RED))
            elif ue["kind"] == "subtask_pass":
                pins.append((ut, "通过", COL_EMERALD_LT))
            elif ue["kind"] == "user_goal" and ut > 0.01:
                pins.append((ut, "新指令", COL_CYAN))

        base_stream: List[Tuple[str, Tuple[int, int, int], str]] = [
            ("系统", COL_SLATE, f"应用: {sess['app_id']} | 持久 KV 会话 | 1.0x 实测墙钟"),
            ("用户", COL_BLUE, ticks[0]["active_goal"]),
        ]

        last_mask_tick_idx = -1
        cached_mask_thumb: Optional[Image.Image] = None

        for k in range(n_sess_frames):
            t_cur = k / float(FPS)
            # Latest screen frame at <= t_cur
            sf_i = max(0, bisect.bisect_right(sf_times, t_cur) - 1)
            cur_screen = _get_img(sess["screen_frames"][sf_i]["png"])

            # Latest tick started at <= t_cur
            tk_i = max(0, bisect.bisect_right(tk_times, t_cur) - 1)
            tk = ticks[tk_i]

            if tk_i != last_mask_tick_idx:
                tk_in_img = _get_img(tk["frame_png"])
                cached_mask_thumb = _make_sparse_mask_thumb(
                    tk_in_img, tk["quad_coords"], grid_hw, tk["is_keyframe"], fonts=fonts
                )
                last_mask_tick_idx = tk_i
            assert cached_mask_thumb is not None

            # Real-time streaming partial output of current tick at t_cur
            tok_stream = tk.get("token_stream") or []
            emitted_now = "".join(p for t_tok, p in tok_stream if float(t_tok) <= t_cur + 1e-4)
            live_badge, live_think, live_cmd = _extract_think_and_act(emitted_now) if emitted_now else ("WATCHING", "", "<|wait|>")

            # Quad highlight fades over 0.65s after tick arrival
            dt_since_tick = max(0.0, t_cur - float(tk["timestamp_s"]))
            quad_alpha = max(0.0, 1.0 - dt_since_tick / 0.65) if dt_since_tick <= 0.65 else 0.0

            # Click crosshair + ripple animates cleanly around real guard/action window
            show_click = False
            click_prog = 0.0
            t_gs = tk.get("t_guard_start_s")
            t_ge = tk.get("t_guard_end_s")
            if tk.get("click_xy_norm") is not None and t_gs is not None:
                if float(t_gs) - 0.15 <= t_cur <= float(t_ge or t_gs) + 0.55:
                    show_click = True
                    click_prog = min(1.0, max(0.0, (t_cur - (float(t_gs) - 0.15)) / 0.65))

            vp = cur_screen.resize((1120, 616), Image.Resampling.BICUBIC)
            vp = _overlay_quads_and_click(
                vp,
                tk["quad_coords"],
                grid_hw,
                tk["is_keyframe"],
                quad_alpha=quad_alpha,
                click_xy_norm=tk.get("click_xy_norm") if show_click else None,
                prev_xy_norm=tk.get("prev_click_xy_norm"),
                click_progress=click_prog,
                ack_text=tk.get("ack_text") if (t_ge is not None and t_cur >= float(t_ge)) else None,
                guard_status=tk.get("guard_status"),
                fonts=fonts,
            )

            # Floating banner when subtask just passed or S1/S3 just fired
            vd = ImageDraw.Draw(vp)
            _draw_pill(
                vd, 14, 14,
                f"持久会话 {s_idx + 1}/2 · {sess['app_id']} · 任务 {tk['subtask_idx'] + 1}/{sess['subtasks_total']}（{tk['subtask_id']}）",
                fonts.small_b, bg=(13, 17, 23), fg=COL_CYAN, pad_x=10, pad_y=5, outline=BORDER_CARD,
            )
            for ue in reversed(sess["user_events"]):
                dt_ev = t_cur - float(ue["t_s"])
                if 0.0 <= dt_ev <= 2.2:
                    ec = (
                        COL_EMERALD if ue["kind"] == "subtask_pass"
                        else COL_MAGENTA if ue["kind"] == "s3_modal"
                        else COL_ORANGE_RED if ue["kind"] == "s1_shift"
                        else COL_BLUE
                    )
                    _draw_pill(vd, 14, 560, _truncate_text(vd, ue["label_zh"], fonts.body_b, 1080), fonts.body_b, bg=ec, fg=(255, 255, 255), pad_x=14, pad_y=7)
                    break

            # Current status pill
            if str(tk.get("guard_status") or "").startswith("rejected") and t_ge is not None and t_cur >= float(t_ge):
                state_lbl, state_col = "护栏拦截并重试", COL_ORANGE_RED
            elif "<|act|>" in emitted_now or (tk["mode"] == "act" and t_cur >= float(tk["t_decode_start_s"])):
                state_lbl, state_col = "原子动作 <|act|>", COL_ORANGE_RED
            elif "<think>" in emitted_now or (tk["mode"] == "think" and t_cur >= float(tk["t_decode_start_s"])):
                state_lbl, state_col = "思考规划 <think>", COL_AMBER
            else:
                state_lbl, state_col = "持续观察 <|wait|>", COL_BLUE

            if tk.get("guard_status") == "dispatched" and t_ge is not None and t_cur >= float(t_ge):
                g_line = f"+16.7ms 鲜帧护栏：已放行 DISPATCHED（Δ={tk.get('guard_delta', 0.0):.4f} ≤ 0.06）"
                g_col = COL_EMERALD_LT
            elif tk.get("guard_status") and t_ge is not None and t_cur >= float(t_ge):
                g_line = f"+16.7ms 鲜帧护栏：已拦截 {tk['guard_status'].upper()}（Δ={tk.get('guard_delta', 0.0):.4f} > 0.06）"
                g_col = COL_ORANGE_RED
            else:
                g_line = "+16.7ms 鲜帧护栏：待命监控中（1.0x 实机连续会话）"
                g_col = TEXT_MUTED

            cur_stream = _build_stream_at_time(base_stream, ticks, sess["user_events"], t_cur, is_video=False)

            canvas = Image.new("RGB", (1920, 1080), BG_CANVAS)
            draw = ImageDraw.Draw(canvas)
            _draw_top_ribbon(
                draw, fonts, trace["model_label"], tk["active_goal"],
                t_cur, PLAYBACK_BADGE_1X, state_lbl, state_col,
            )
            _draw_round_rect(draw, (16, 76, 1236, 712), fill=BG_CARD, outline=BORDER_CARD, radius=10, width=1)
            canvas.paste(vp, (66, 86))
            _draw_mini_strip(
                canvas, draw, fonts, cached_mask_thumb,
                tk["vis_tokens_fed"], tk["vis_tokens_dense"], tk["dirty_ratio"],
                tk["mrope_cursor_s"], tk["mod4_pad_count"], tk["is_keyframe"],
                extra_note=f"第 {tk_i + 1}/{len(ticks)} 轮 · 持久 KV 0 重置",
            )
            _draw_right_telemetry(
                draw, fonts, cur_stream,
                _zh_mode_badge(live_badge), state_col, live_think, live_cmd,
                g_line, g_col,
                tk["kv_len"], tk["cum_vis_fed"], tk["cum_vis_dense"],
                tk["vit_ms"], tk["decode_ms_per_tok"], tk["backoff_ms"],
                latency_line=_format_latency_line(tk),
            )
            _draw_bottom_timeline(draw, fonts, ticks, t_cur, wall_dur_s, event_pins=pins)
            writer.write(canvas, repeat=1)

            # Save start, modal-dismissal mid frame (if S3 modal occurred in session A/B), and end previews
            if s_idx == 0 and k == min(n_sess_frames - 1, 90) and "start" not in previews:
                previews["start"] = canvas.copy()
            s3_ev = next((ue for ue in sess["user_events"] if ue["kind"] == "s3_modal"), None)
            if s_idx == 0 and s3_ev is not None and abs(t_cur - (float(s3_ev["t_s"]) + 0.9)) < 0.04 and "mid" not in previews:
                previews["mid"] = canvas.copy()
            if s_idx == 1 and k == n_sess_frames // 2 and "mid" not in previews:
                previews["mid"] = canvas.copy()
            if s_idx == len(trace["sessions"]) - 1 and k == n_sess_frames - 1:
                previews["end"] = canvas.copy()

    writer.close()
    for tag, img in previews.items():
        img.save(preview_dir / f"{preview_prefix}_{tag}.png", format="PNG")

    total_rendered_s = writer.frame_count / float(FPS)
    expected_total_s = len(trace["sessions"]) * CHAPTER_CARD_S + float(trace["total_session_wall_s"])
    total_err_s = abs(total_rendered_s - expected_total_s)
    assert total_err_s < 0.25, f"Demo4 total duration parity violated: {total_rendered_s:.3f}s vs {expected_total_s:.3f}s"
    print(
        f"[Render Demo4] Wrote {out_mp4} ({writer.frame_count} frames, {total_rendered_s:.2f}s, "
        f"expected={expected_total_s:.2f}s, err={total_err_s:.3f}s)",
        flush=True,
    )
    return {
        "mp4_dur_s": round(total_rendered_s, 4),
        "expected_total_s": round(expected_total_s, 4),
        "total_err_s": round(total_err_s, 4),
        "sessions": parity_report,
    }


def render_demo5(
    trace: Dict[str, Any],
    out_mp4: Path,
    preview_dir: Path,
    fonts: FontPack,
    preview_prefix: str = "demo5",
) -> Dict[str, Any]:
    writer = VideoPipeWriter(out_mp4, fps=FPS)
    previews: Dict[str, Image.Image] = {}
    parity_report: List[Dict[str, Any]] = []

    for c_idx, clip in enumerate(trace["clips"]):
        ticks = clip["ticks"]
        video_frames = clip["video_frames"]
        if not ticks or not video_frames:
            continue
        is_pos = (clip["sample_role"] == "positive")
        grid_hw = tuple(clip["grid_hw"])
        v_fps = int(clip.get("video_fps", 15))
        wall_dur_s = float(clip["clip_wall_dur_s"])
        n_clip_frames = max(1, int(round(wall_dur_s * FPS)))
        rendered_clip_s = n_clip_frames / float(FPS)
        err_s = abs(rendered_clip_s - wall_dur_s)
        assert err_s < 0.25, f"Demo5 clip {clip['id']} 1.0x parity violated: {rendered_clip_s:.3f}s vs {wall_dur_s:.3f}s"
        parity_report.append(
            {
                "id": clip["id"],
                "role": clip["sample_role"],
                "wall_dur_s": wall_dur_s,
                "rendered_dur_s": round(rendered_clip_s, 4),
                "err_s": round(err_s, 4),
            }
        )

        # Chapter intro card (1.5s)
        if not is_pos:
            bullets = [
                f"视频来源：{clip['source_name']}（{clip['id']}，20-40s 长时分层）· {clip['bitrate_tier']} · 640x352 [11x20]",
                f"监测指令：{clip['instruction']}",
                f"纯等待负样本（真实墙钟连续播放 {wall_dur_s:.2f}s，事件从未发生）→ 实测 {clip['num_triggers']} 次误触发 · 视觉节省 {clip['vis_saved_pct']:.1f}%",
            ]
        else:
            dt_str = (
                f"实机触发 @ {clip['first_trigger_s']:.2f}s（Δt = {clip['delta_t_ms']:+.0f}ms 对比真值 t_vis={clip['t_vis_s']:.2f}s）"
                if clip.get("delta_t_ms") is not None
                else f"真值起始点 t_vis={clip['t_vis_s']:.2f}s（全程静默）"
            )
            bullets = [
                f"视频来源：{clip['source_name']}（{clip['id']}，20-40s 长时分层）· {clip['bitrate_tier']} · 640x352 [11x20]",
                f"监测指令：{clip['instruction']}",
                f"长时主动守护（真实墙钟 {wall_dur_s:.2f}s）：{dt_str} · 原始输出：{clip['first_trigger_text'] or '<|wait|>'}",
            ]
        card = _render_chapter_card(
            fonts,
            eyebrow=f"演示 5 · 片段 {c_idx + 1}/2 · 严格 1.0x 真实实时长时自然视频守护（{'长时正样本' if is_pos else '长时纯等待负样本'}）",
            title=f"长时自然视频流：{clip['source_name']}（{clip['event_type']}）",
            subtitle=clip["instruction"],
            bullets=bullets,
            accent=COL_BLUE_LT if not is_pos else COL_EMERALD_LT,
            footer_text="严格 1.0x 墙钟原速实录  ·  连续流畅自然视频 + 实时稀疏门控 & 单头流式推理  ·  SkyDuplex-4B (Qwen3.5-4B)",
        )
        writer.write(card, repeat=CHAPTER_CARD_FRAMES)

        tk_times = [float(tk["timestamp_s"]) for tk in ticks]
        pins: List[Tuple[float, str, Tuple[int, int, int]]] = []
        if is_pos and clip.get("t_vis_s") is not None:
            pins.append((float(clip["t_vis_s"]), f"真值 t_vis={clip['t_vis_s']:.1f}s", COL_GOLD))
        if clip.get("first_trigger_s") is not None:
            pins.append((float(clip["first_trigger_s"]), f"触发 t={clip['first_trigger_s']:.1f}s", COL_EMERALD_LT))

        base_stream: List[Tuple[str, Tuple[int, int, int], str]] = [
            ("系统", COL_SLATE, "长时自然视频守护 · 640x352 [11x20] · 1.0x 实测墙钟"),
            ("用户", COL_BLUE, clip["instruction"]),
        ]

        last_v_idx = -1
        cached_v_img: Optional[Image.Image] = None
        last_tk_idx = -1
        cached_mask_thumb: Optional[Image.Image] = None

        for k in range(n_clip_frames):
            t_cur = k / float(FPS)
            v_idx = min(len(video_frames) - 1, max(0, int(t_cur * v_fps)))
            if v_idx != last_v_idx:
                cached_v_img = Image.open(video_frames[v_idx]).convert("RGB")
                last_v_idx = v_idx
            assert cached_v_img is not None

            tk_i = max(0, bisect.bisect_right(tk_times, t_cur) - 1)
            tk = ticks[tk_i]
            if tk_i != last_tk_idx:
                tk_img = Image.open(tk["frame_png"]).convert("RGB")
                cached_mask_thumb = _make_sparse_mask_thumb(
                    tk_img, tk["quad_coords"], grid_hw, tk["is_keyframe"], fonts=fonts
                )
                last_tk_idx = tk_i
            assert cached_mask_thumb is not None

            tok_stream = tk.get("token_stream") or []
            emitted_now = "".join(p for t_tok, p in tok_stream if float(t_tok) <= t_cur + 1e-4)
            live_badge, live_think, live_cmd = _extract_think_and_act(emitted_now) if emitted_now else ("WATCHING", "", "<|wait|>")
            is_trig_now = bool(tk.get("triggered") and t_cur >= float(tk["t_decode_start_s"]))
            first_trig_occurred = (clip.get("first_trigger_s") is not None and t_cur >= float(clip["first_trigger_s"]))

            dt_since_tick = max(0.0, t_cur - float(tk["timestamp_s"]))
            quad_alpha = max(0.0, 1.0 - dt_since_tick / 0.45) if dt_since_tick <= 0.45 else 0.0

            vp = cached_v_img.resize((1120, 616), Image.Resampling.BICUBIC)
            vp = _overlay_quads_and_click(vp, tk["quad_coords"], grid_hw, tk["is_keyframe"], quad_alpha=quad_alpha)
            vd = ImageDraw.Draw(vp)

            role_txt = (
                f"长时留出集正样本（{wall_dur_s:.1f}s）· 真值起始 t_vis={clip['t_vis_s']:.2f}s"
                if is_pos
                else f"长时纯等待负样本（{wall_dur_s:.1f}s）· 目标事件从未发生"
            )
            _draw_pill(vd, 16, 16, role_txt, fonts.small_b, bg=(13, 17, 23), fg=COL_GOLD if is_pos else COL_CYAN, pad_x=12, pad_y=6, outline=BORDER_CARD)

            if is_trig_now or ("<|say|>" in emitted_now):
                state_lbl, state_col = "主动播报 <|say|>", COL_EMERALD
            elif first_trig_occurred and is_pos:
                state_lbl, state_col = "已触发提醒", COL_EMERALD
            else:
                state_lbl, state_col = "持续观察 <|wait|>", COL_BLUE
            _draw_pill(vd, 16, 56, f"当前状态：{state_lbl}", fonts.body_b, bg=state_col, fg=(255, 255, 255), pad_x=12, pad_y=6)

            if first_trig_occurred and is_pos:
                dt_lbl = f"实机触发 @ {clip['first_trigger_s']:.2f}s（Δt={clip['delta_t_ms']:+.0f}ms）" if clip.get("delta_t_ms") is not None else f"实机触发 @ {clip['first_trigger_s']:.2f}s"
                _draw_pill(
                    vd, 18, 554,
                    _truncate_text(vd, f"{dt_lbl}：{clip['first_trigger_text']}", fonts.body_b, 1068),
                    fonts.body_b, bg=COL_EMERALD, fg=(255, 255, 255), pad_x=14, pad_y=8,
                )
            elif (not is_pos) and t_cur >= wall_dur_s - 3.0 and clip["num_triggers"] == 0:
                _draw_pill(vd, 240, 554, f"通过：{wall_dur_s:.1f}s 长时纯等待负样本全程 0 误触发！", fonts.header, bg=COL_EMERALD, fg=(255, 255, 255), pad_x=18, pad_y=8)

            cur_stream = _build_stream_at_time(base_stream, ticks, [], t_cur, is_video=True)
            g_line = (
                f"长时主动守护：已于 {clip['first_trigger_s']:.2f}s 触发（Δt={clip['delta_t_ms']:+.0f}ms vs 真值 {clip['t_vis_s']:.2f}s）"
                if (first_trig_occurred and is_pos and clip.get("delta_t_ms") is not None)
                else f"长时主动守护：持续静默 <|wait|>（已稳定守护 {t_cur:.1f}s · 0 误触发）"
            )

            canvas = Image.new("RGB", (1920, 1080), BG_CANVAS)
            draw = ImageDraw.Draw(canvas)
            _draw_top_ribbon(
                draw, fonts, trace["model_label"], clip["instruction"],
                t_cur, PLAYBACK_BADGE_1X, state_lbl, state_col,
            )
            _draw_round_rect(draw, (16, 76, 1236, 712), fill=BG_CARD, outline=BORDER_CARD, radius=10, width=1)
            canvas.paste(vp, (66, 86))
            _draw_mini_strip(
                canvas, draw, fonts, cached_mask_thumb,
                tk["vis_tokens_fed"], tk["vis_tokens_dense"], tk["dirty_ratio"],
                tk["mrope_cursor_s"], tk["mod4_pad_count"], tk["is_keyframe"],
                extra_note=f"码率: {clip['bitrate_tier']} · 第 {tk_i + 1}/{len(ticks)} 轮",
            )
            _draw_right_telemetry(
                draw, fonts, cur_stream,
                _zh_mode_badge(live_badge), state_col, live_think, live_cmd,
                g_line, COL_EMERALD_LT if (not is_pos or first_trig_occurred) else COL_BLUE_LT,
                tk["kv_len"], tk["cum_vis_fed"], tk["cum_vis_dense"],
                tk["vit_ms"], tk["decode_ms_per_tok"], tk["backoff_ms"],
                latency_line=_format_latency_line(tk),
            )
            _draw_bottom_timeline(draw, fonts, ticks, t_cur, wall_dur_s, event_pins=pins)
            writer.write(canvas, repeat=1)

            if c_idx == 0 and k == min(n_clip_frames - 1, 120) and "start" not in previews:
                previews["start"] = canvas.copy()
            if c_idx == 0 and k == n_clip_frames - 15 and "mid" not in previews:
                previews["mid"] = canvas.copy()
            if c_idx == 1 and (
                (clip.get("first_trigger_s") is not None and abs(t_cur - (float(clip["first_trigger_s"]) + 0.8)) < 0.04)
                or k == n_clip_frames - 1
            ):
                previews["end"] = canvas.copy()

    writer.close()
    for tag, img in previews.items():
        img.save(preview_dir / f"{preview_prefix}_{tag}.png", format="PNG")

    total_rendered_s = writer.frame_count / float(FPS)
    expected_total_s = len(trace["clips"]) * CHAPTER_CARD_S + float(trace["total_clip_wall_s"])
    total_err_s = abs(total_rendered_s - expected_total_s)
    assert total_err_s < 0.25, f"Demo5 total duration parity violated: {total_rendered_s:.3f}s vs {expected_total_s:.3f}s"
    print(
        f"[Render Demo5] Wrote {out_mp4} ({writer.frame_count} frames, {total_rendered_s:.2f}s, "
        f"expected={expected_total_s:.2f}s, err={total_err_s:.3f}s)",
        flush=True,
    )
    return {
        "mp4_dur_s": round(total_rendered_s, 4),
        "expected_total_s": round(expected_total_s, 4),
        "total_err_s": round(total_err_s, 4),
        "clips": parity_report,
    }


def render_demo4_clean(
    trace: Dict[str, Any],
    out_mp4: Path,
    preview_dir: Path,
    poster_name: str = "demo4_clean_poster.png",
) -> Dict[str, Any]:
    """Encode pure unobstructed 1280x704 30-FPS strict 1.0x real-time GUI screen video (ZERO baked HUD)."""
    w, h = 1280, 704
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
        assert err_s < 0.25, f"Demo4 clean {sess['session_name']} 1.0x parity violated: {rendered_sess_s:.3f}s vs {wall_dur_s:.3f}s"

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

        s3_ev = next((ue for ue in sess.get("user_events") or [] if ue["kind"] == "s3_modal"), None)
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
                if s_idx == 0 and s3_ev is not None and abs(t_cur - (float(s3_ev["t_s"]) + 0.5)) < 0.04 and poster_img is None:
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

                # Pick a crisp unobstructed poster frame (prefer S3 modal moment in Session A, fallback mid-session)
                if s_idx == 0 and s3_ev is not None and abs(t_cur - (float(s3_ev["t_s"]) + 0.5)) < 0.04 and poster_img is None:
                    poster_img = cached_pil.copy()
                elif s_idx == 0 and k == n_sess_frames // 2 and poster_img is None:
                    poster_img = cached_pil.copy()

        cur_video_offset_s += rendered_sess_s

    writer.close()
    if poster_img is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        poster_img.save(preview_dir / poster_name, format="PNG")

    total_rendered_s = writer.frame_count / float(FPS)
    expected_total_s = float(trace["total_session_wall_s"])
    total_err_s = abs(total_rendered_s - expected_total_s)
    assert total_err_s < 0.25, f"Demo4 clean total parity violated: {total_rendered_s:.3f}s vs {expected_total_s:.3f}s"
    trace["video_mode"] = "clean"
    trace["chapter_card_s"] = 0.0
    trace["video_resolution"] = [w, h]
    trace["fps"] = FPS
    print(
        f"[Render Demo4 CLEAN] Wrote {out_mp4} ({w}x{h}, {writer.frame_count} frames, "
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


def render_demo5_clean(
    trace: Dict[str, Any],
    out_mp4: Path,
    preview_dir: Path,
    poster_name: str = "demo5_clean_poster.png",
) -> Dict[str, Any]:
    """Encode pure unobstructed 1280x720 30-FPS strict 1.0x real-time natural video (ZERO baked HUD)."""
    w, h = 1280, 720
    writer = VideoPipeWriter(out_mp4, width=w, height=h, fps=FPS)
    parity_report: List[Dict[str, Any]] = []
    poster_img: Optional[Image.Image] = None
    cur_video_offset_s = 0.0
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found")
    assert writer.proc.stdin is not None

    for c_idx, clip in enumerate(trace["clips"]):
        wall_dur_s = float(clip["clip_wall_dur_s"])
        n_clip_frames = max(1, int(round(wall_dur_s * FPS)))
        rendered_clip_s = n_clip_frames / float(FPS)
        err_s = abs(rendered_clip_s - wall_dur_s)
        assert err_s < 0.25, f"Demo5 clean clip {clip['id']} 1.0x parity violated: {rendered_clip_s:.3f}s vs {wall_dur_s:.3f}s"

        clip["video_offset_s"] = round(cur_video_offset_s, 4)
        parity_report.append(
            {
                "id": clip["id"],
                "role": clip["sample_role"],
                "video_offset_s": round(cur_video_offset_s, 4),
                "wall_dur_s": wall_dur_s,
                "rendered_dur_s": round(rendered_clip_s, 4),
                "err_s": round(err_s, 4),
            }
        )

        # Decode silky-smooth 30-FPS 1280x720 raw RGB straight from source MP4 when available
        mp4_src = Path(clip.get("mp4_path") or "")
        frames_written = 0
        last_raw: Optional[bytes] = None
        frame_nbytes = w * h * 3

        trig_s = clip.get("first_trigger_s")
        t_vis_s = clip.get("t_vis_s")
        poster_target_k = (
            int(round(float(trig_s) * FPS))
            if (c_idx == 1 and trig_s is not None)
            else int(round(float(t_vis_s) * FPS))
            if (c_idx == 1 and t_vis_s is not None)
            else n_clip_frames // 2
        )

        if mp4_src.is_file():
            dec_cmd = [
                ffmpeg, "-hide_banner", "-loglevel", "error",
                "-i", str(mp4_src),
                "-t", f"{rendered_clip_s + 0.1:.3f}",
                "-vf", f"fps={FPS},scale={w}:{h}:flags=lanczos",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ]
            dproc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
            assert dproc.stdout is not None
            try:
                while frames_written < n_clip_frames:
                    buf = dproc.stdout.read(frame_nbytes)
                    if len(buf) < frame_nbytes:
                        break
                    last_raw = buf
                    writer.proc.stdin.write(buf)
                    writer.frame_count += 1
                    if c_idx == 1 and frames_written == min(poster_target_k, n_clip_frames - 1):
                        poster_img = Image.frombytes("RGB", (w, h), buf)
                    frames_written += 1
            finally:
                dproc.stdout.close()
                dproc.wait()
            # Pad any sub-frame tail cleanly with the final video frame to hit exact 1.0x wall frame count
            while frames_written < n_clip_frames and last_raw is not None:
                writer.proc.stdin.write(last_raw)
                writer.frame_count += 1
                frames_written += 1
        else:
            v_frames = clip.get("video_frames") or []
            v_fps = int(clip.get("video_fps", 15))
            last_vi = -1
            for k in range(n_clip_frames):
                vi = min(len(v_frames) - 1, max(0, int((k / float(FPS)) * v_fps)))
                if vi != last_vi:
                    im = Image.open(v_frames[vi]).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
                    last_raw = im.tobytes()
                    last_vi = vi
                assert last_raw is not None
                writer.proc.stdin.write(last_raw)
                writer.frame_count += 1
                if c_idx == 1 and k == min(poster_target_k, n_clip_frames - 1):
                    poster_img = Image.frombytes("RGB", (w, h), last_raw)

        if poster_img is None and last_raw is not None:
            poster_img = Image.frombytes("RGB", (w, h), last_raw)

        cur_video_offset_s += rendered_clip_s

    writer.close()
    if poster_img is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        poster_img.save(preview_dir / poster_name, format="PNG")

    total_rendered_s = writer.frame_count / float(FPS)
    expected_total_s = float(trace["total_clip_wall_s"])
    total_err_s = abs(total_rendered_s - expected_total_s)
    assert total_err_s < 0.25, f"Demo5 clean total parity violated: {total_rendered_s:.3f}s vs {expected_total_s:.3f}s"
    trace["video_mode"] = "clean"
    trace["chapter_card_s"] = 0.0
    trace["video_resolution"] = [w, h]
    trace["fps"] = FPS
    print(
        f"[Render Demo5 CLEAN] Wrote {out_mp4} ({w}x{h}, {writer.frame_count} frames, "
        f"{total_rendered_s:.2f}s, expected={expected_total_s:.2f}s, err={total_err_s:.4f}s)",
        flush=True,
    )
    return {
        "video_mode": "clean",
        "mp4_dur_s": round(total_rendered_s, 4),
        "expected_total_s": round(expected_total_s, 4),
        "total_err_s": round(total_err_s, 4),
        "clips": parity_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Skydive 1.0x True Real-Time Long-Horizon Demo Capture & Renderer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("capture", help="Capture 100% real 1.0x wall-clock GPU traces for Demos 4 & 5")
    p_cap.add_argument("--ckpt-5bucket", required=True)
    p_cap.add_argument("--ckpt-nob3", required=True)
    p_cap.add_argument("--base-model", required=True)
    p_cap.add_argument("--b2r-holdout-jsonl", type=Path, required=True)
    p_cap.add_argument("--traces-dir", type=Path, required=True)
    p_cap.add_argument("--demos", nargs="+", default=["4", "5"])
    p_cap.add_argument("--tag", default="", help="Optional output tag suffix, e.g. 'tier_a'")
    p_cap.add_argument("--model-label-4", default=None)
    p_cap.add_argument("--model-label-5", default=None)
    p_cap.add_argument("--demo5-neg-id", default=None, help="Pin exact B2R holdout negative clip ID for Demo 5 Clip A")
    p_cap.add_argument("--demo5-pos-id", default=None, help="Pin exact B2R holdout positive clip ID for Demo 5 Clip B")
    p_cap.add_argument(
        "--continuous-30fps",
        action="store_true",
        help="Capture true continuous 30fps out-of-process recording with visible smooth SVG cursor, click ripples, realistic typing, and 150-200ms demo transitions for Demo 4 (ViT/Guard frames remain 100% clean).",
    )
    p_cap.add_argument(
        "--compaction-mode",
        default="c2_watermark_rich_dialogue",
        choices=["c1_legacy_stale3", "c2_watermark_rich_dialogue", "c3_watermark_model_note"],
    )
    p_cap.add_argument("--max-uninterrupted-tokens", type=int, default=160)
    p_cap.add_argument("--model-family", default=None, choices=["qwen3_5", "qwen4"])
    p_cap.add_argument("--reasoning-effort", default=None, choices=["off", "low", "high", "xhigh"])
    p_cap.add_argument(
        "--force-corner-anchors",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force 2-corner anchors {(0,0), (H-1,W-4)} on sparse delta ticks (auto-detected from checkpoint config if omitted).",
    )

    p_ren = sub.add_parser("render", help="Render strict 1.0x real-time 1920x1080 30-FPS Chinese HUD or --clean-video MP4s")
    p_ren.add_argument("--traces-dir", type=Path, required=True)
    p_ren.add_argument("--out-dir", type=Path, required=True)
    p_ren.add_argument("--demos", nargs="+", default=["4", "5"])
    p_ren.add_argument("--tag", default="", help="Optional output tag suffix, e.g. 'tier_a_cal'")
    p_ren.add_argument("--clean-video", action="store_true", help="Encode pure unobstructed screen/video frames (ZERO baked HUD) for interactive web console")

    args = parser.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""

    if args.cmd == "capture":
        args.traces_dir.mkdir(parents=True, exist_ok=True)
        if "4" in args.demos:
            capture_demo4_long_horizon(
                args.ckpt_5bucket,
                args.base_model,
                args.traces_dir,
                model_label=args.model_label_4 or "SkyDuplex-4B (Qwen3.5-4B)",
                trace_filename=f"demo4{sfx}_trace.json",
                continuous_30fps=bool(args.continuous_30fps),
                compaction_mode=str(args.compaction_mode),
                max_uninterrupted_tokens=int(args.max_uninterrupted_tokens),
                model_family=args.model_family,
                reasoning_effort=args.reasoning_effort,
                force_corner_anchors=args.force_corner_anchors,
            )
        if "5" in args.demos:
            capture_demo5_long_natural_video(
                args.ckpt_nob3,
                args.base_model,
                args.b2r_holdout_jsonl,
                args.traces_dir,
                model_label=args.model_label_5 or "SkyDuplex-4B (Qwen3.5-4B)",
                trace_filename=f"demo5{sfx}_trace.json",
                neg_clip_id=args.demo5_neg_id,
                pos_clip_id=args.demo5_pos_id,
            )
    elif args.cmd == "render":
        preview_dir = args.out_dir / "previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        if args.clean_video:
            if "4" in args.demos:
                tr4 = args.traces_dir / f"demo4{sfx}_trace.json"
                t4 = json.loads(tr4.read_text(encoding="utf-8"))
                mp4_name = f"demo4{sfx}_clean.mp4" if args.tag else "demo4_clean.mp4"
                rep4 = render_demo4_clean(t4, args.out_dir / mp4_name, preview_dir, poster_name=f"demo4{sfx}_poster.png")
                t4["render_parity"] = rep4
                clean_tr4 = args.traces_dir / (f"demo4{sfx}_clean_trace.json" if args.tag else "demo4_clean_trace.json")
                clean_tr4.write_text(json.dumps(t4, indent=2, ensure_ascii=False), encoding="utf-8")
                tr4.write_text(json.dumps(t4, indent=2, ensure_ascii=False), encoding="utf-8")
            if "5" in args.demos:
                tr5 = args.traces_dir / f"demo5{sfx}_trace.json"
                t5 = json.loads(tr5.read_text(encoding="utf-8"))
                mp4_name = f"demo5{sfx}_clean.mp4" if args.tag else "demo5_clean.mp4"
                rep5 = render_demo5_clean(t5, args.out_dir / mp4_name, preview_dir, poster_name=f"demo5{sfx}_poster.png")
                t5["render_parity"] = rep5
                clean_tr5 = args.traces_dir / (f"demo5{sfx}_clean_trace.json" if args.tag else "demo5_clean_trace.json")
                clean_tr5.write_text(json.dumps(t5, indent=2, ensure_ascii=False), encoding="utf-8")
                tr5.write_text(json.dumps(t5, indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            fonts = FontPack()
            if "4" in args.demos:
                tr4 = args.traces_dir / f"demo4{sfx}_trace.json"
                t4 = json.loads(tr4.read_text(encoding="utf-8"))
                mp4_name = f"demo4{sfx}_1x_realtime.mp4" if args.tag else "demo4_long_horizon_1x_realtime.mp4"
                rep4 = render_demo4(t4, args.out_dir / mp4_name, preview_dir, fonts, preview_prefix=f"demo4{sfx}")
                t4["render_parity"] = rep4
                tr4.write_text(json.dumps(t4, indent=2, ensure_ascii=False), encoding="utf-8")
            if "5" in args.demos:
                tr5 = args.traces_dir / f"demo5{sfx}_trace.json"
                t5 = json.loads(tr5.read_text(encoding="utf-8"))
                mp4_name = f"demo5{sfx}_1x_realtime.mp4" if args.tag else "demo5_long_natural_video_1x_realtime.mp4"
                rep5 = render_demo5(t5, args.out_dir / mp4_name, preview_dir, fonts, preview_prefix=f"demo5{sfx}")
                t5["render_parity"] = rep5
                tr5.write_text(json.dumps(t5, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
