"""CPU Playwright smoke tests for out-of-process `--continuous-30fps` demo recording.

Verifies:
  1. Zero impact on DOM final bounding boxes (`DEMO_ANIM_CSS` ends at identity) and
     100% clean `grab_clean_rgb()` output (zero cursor/ripple pollution for ViT/Guard).
  2. True continuous out-of-process Playwright `record_video` recording (unblocked even during
     blocking Python GPU sleeps!), zero blank "Loading..." startup frames, smooth ~320ms
     pointer glide, click ripple, character-by-character typing, S1 shift banner, and S3 modal
     encoded into a strict 1.0x 30fps `1280x704` H.264 `+faststart` MP4 + `*_clean_trace.json`.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _resolve_chromium_executable() -> str | None:
    exec_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
    if exec_path and Path(exec_path).exists():
        return exec_path
    cache_root = Path.home() / ".cache" / "ms-playwright"
    if cache_root.is_dir():
        for pattern in ("chromium-*/chrome-linux64/chrome", "chromium-*/chrome-linux/chrome"):
            matches = sorted(cache_root.glob(pattern), reverse=True)
            if matches and matches[0].is_file():
                return str(matches[0])
    return None


def _launch_chromium(pw: Any) -> Any:
    import pytest

    kw: Dict[str, Any] = {"headless": True, "args": ["--no-sandbox", "--disable-gpu"]}
    exec_path = _resolve_chromium_executable()
    if exec_path:
        kw["executable_path"] = exec_path
    try:
        return pw.chromium.launch(**kw)
    except Exception as exc:
        msg = str(exc)
        if "Executable doesn't exist" in msg or "error while loading shared libraries" in msg:
            pytest.skip(f"Playwright Chromium unavailable in this environment: {exc}")
        raise


def _check_moov_before_mdat(mp4_path: Path) -> bool:
    data = mp4_path.read_bytes()
    pos = 0
    atoms: List[str] = []
    while pos + 8 <= len(data) and len(atoms) < 8:
        size = int.from_bytes(data[pos : pos + 4], "big")
        atype = data[pos + 4 : pos + 8].decode("ascii", errors="replace")
        atoms.append(atype)
        if size < 8:
            break
        pos += size
    return "moov" in atoms and "mdat" in atoms and atoms.index("moov") < atoms.index("mdat")


def test_clean_vit_grab_and_zero_layout_change(tmp_path: Path) -> None:
    from playwright.sync_api import sync_playwright
    from skydive.demo.continuous_capture import ContinuousDemoRecorder
    from skydive.farm.apps.server import DeterministicAppServer

    width, height = 1280, 704
    with DeterministicAppServer("file_manager", seed=42, simulate_latency=False) as srv:
        with sync_playwright() as pw:
            browser = _launch_chromium(pw)
            try:
                # 1. Baseline page WITHOUT recorder
                p_base = browser.new_page(viewport={"width": width, "height": height})
                p_base.goto(srv.base_url, wait_until="domcontentloaded")
                p_base.wait_for_selector("button:has-text('Rename')")
                p_base.wait_for_timeout(120)
                base_rgb = np.asarray(Image.open(io.BytesIO(p_base.screenshot(type="png"))).convert("RGB"))
                srv.perturb({"kind": "s3_modal", "template_id": "eval_license_renewal"})
                p_base.wait_for_timeout(140)
                base_btn_rect = p_base.eval_on_selector("#s3-modal-primary", "el => el.getBoundingClientRect().toJSON()")
                p_base.close()

                # 2. Demo page WITH out-of-process ContinuousDemoRecorder
                srv.perturb({"kind": "s3_clear"})
                rec = ContinuousDemoRecorder(browser, frames_dir=tmp_path / "f1", width=width, height=height)
                p_demo = rec.page
                p_demo.goto(srv.base_url, wait_until="domcontentloaded")
                p_demo.wait_for_selector("button:has-text('Rename')")
                p_demo.wait_for_timeout(120)
                rec.start()

                # Visible screenshot MUST contain cursor pixels at center (640, 352)
                vis_rgb = np.asarray(Image.open(io.BytesIO(p_demo.screenshot(type="png"))).convert("RGB"))
                cursor_vis_diff = np.abs(
                    vis_rgb[340:395, 625:680].astype(np.int16) - base_rgb[340:395, 625:680].astype(np.int16)
                ).max()
                assert int(cursor_vis_diff) > 100, (
                    f"Expected visible SVG cursor overlay at (640,352), got diff={cursor_vis_diff}"
                )

                # Clean ViT grab MUST be 100% cursor-free
                clean_rgb = np.asarray(rec.grab_clean_rgb())
                cursor_clean_diff = int(
                    np.abs(
                        clean_rgb[340:395, 625:680].astype(np.int16) - base_rgb[340:395, 625:680].astype(np.int16)
                    ).max()
                )
                assert cursor_clean_diff == 0, f"grab_clean_rgb leaked cursor pixels! diff={cursor_clean_diff}"
                full_diff = np.abs(clean_rgb.astype(np.int16) - base_rgb.astype(np.int16)).max(axis=2)
                full_diff[:48, 1235:] = 0  # exclude live aperiodic corner spinner
                assert int(full_diff.max()) <= 8, f"grab_clean_rgb polluted DOM! max_diff={int(full_diff.max())}"

                # After S3 modal settles (>200ms transition), final bounding box MUST match baseline exactly
                srv.perturb({"kind": "s3_modal", "template_id": "eval_license_renewal"})
                p_demo.wait_for_timeout(280)
                demo_btn_rect = p_demo.eval_on_selector("#s3-modal-primary", "el => el.getBoundingClientRect().toJSON()")
                for key in ("x", "y", "width", "height"):
                    assert abs(float(demo_btn_rect[key]) - float(base_btn_rect[key])) < 0.5, (
                        f"Modal button bbox drifted on {key}: {demo_btn_rect} vs {base_btn_rect}"
                    )

                # After page.goto() navigation (e.g. zoom_foveation subtask switching),
                # install_demo_enhancements() MUST re-inject the visible SVG cursor & clean grab must stay 0-diff.
                srv.perturb({"kind": "s3_clear"})
                p_demo.goto(srv.base_url, wait_until="domcontentloaded")
                p_demo.wait_for_selector("button:has-text('Rename')")
                p_demo.wait_for_timeout(80)
                rec.install_demo_enhancements()
                assert bool(
                    p_demo.evaluate(
                        "() => Boolean(window.__skydiveDemoCursorInstalled && document.getElementById('__skydive_demo_cursor_root'))"
                    )
                ), "install_demo_enhancements() failed to re-inject cursor after page.goto()"
                vis_after_nav = np.asarray(Image.open(io.BytesIO(p_demo.screenshot(type="png"))).convert("RGB"))
                nav_cursor_diff = int(
                    np.abs(
                        vis_after_nav[340:395, 625:680].astype(np.int16) - base_rgb[340:395, 625:680].astype(np.int16)
                    ).max()
                )
                assert nav_cursor_diff > 100, f"Expected visible SVG cursor after page.goto(), got diff={nav_cursor_diff}"
                clean_after_nav = np.asarray(rec.grab_clean_rgb())
                nav_clean_diff = int(
                    np.abs(
                        clean_after_nav[340:395, 625:680].astype(np.int16) - base_rgb[340:395, 625:680].astype(np.int16)
                    ).max()
                )
                assert nav_clean_diff == 0, f"grab_clean_rgb leaked cursor pixels after page.goto()! diff={nav_clean_diff}"

                rec.stop()
            finally:
                browser.close()


def test_continuous_30fps_end_to_end_mp4_and_trace(tmp_path: Path) -> None:
    from capture_gui_showcase_clean import render_clean_sessions_mp4
    from playwright.sync_api import sync_playwright
    from skydive.demo.continuous_capture import ContinuousDemoRecorder, execute_playwright_action_smooth
    from skydive.farm.apps.server import DeterministicAppServer
    from skydive.protocol.ir import ActionStep, ActionType

    width, height = 1280, 704
    frames_dir = tmp_path / "pw_rec"
    user_events: List[Dict[str, Any]] = []

    with DeterministicAppServer("file_manager", seed=42, simulate_latency=False) as srv:
        with sync_playwright() as pw:
            browser = _launch_chromium(pw)
            try:
                rec = ContinuousDemoRecorder(browser, frames_dir=frames_dir, width=width, height=height)
                page = rec.page
                page.goto(srv.base_url, wait_until="domcontentloaded")
                page.wait_for_selector("button:has-text('Rename')")
                page.wait_for_timeout(160)
                rec.install_demo_enhancements()
                page.wait_for_timeout(40)

                t0 = rec.start()

                # Simulate 0.8s blocking Python GPU inference — out-of-process recorder stays 100% unblocked!
                time.sleep(0.8)

                # Locate the first Rename button & smooth-glide (~320ms) click it
                btn_box = page.locator("button:has-text('Rename')").first.bounding_box()
                assert btn_box is not None
                bx = (btn_box["x"] + btn_box["width"] * 0.5) / width
                by = (btn_box["y"] + btn_box["height"] * 0.5) / height

                t_glide_start = time.monotonic() - t0
                execute_playwright_action_smooth(
                    page,
                    ActionStep(action_type=ActionType.CLICK.value, x=bx, y=by),
                    width,
                    height,
                    recorder=rec,
                )
                t_glide_end = time.monotonic() - t0

                # Clean ViT grab mid-session must not stall recorder
                _ = rec.grab_clean_rgb()

                # Smooth-glide click rename input & realistic typing (delay=30ms/char)
                inp_box = page.locator("#fm-rename-input").bounding_box()
                assert inp_box is not None
                ix = (inp_box["x"] + inp_box["width"] * 0.5) / width
                iy = (inp_box["y"] + inp_box["height"] * 0.5) / height
                t_type_start = time.monotonic() - t0
                execute_playwright_action_smooth(
                    page,
                    ActionStep(
                        action_type=ActionType.CLICK_AND_TYPE.value,
                        x=ix,
                        y=iy,
                        params={"text": "roadmap_2027.md"},
                    ),
                    width,
                    height,
                    recorder=rec,
                )
                t_type_end = time.monotonic() - t0

                # Live S1 banner + S3 modal transitions (logged at exact DOM open timestamp)
                srv.perturb({"kind": "s1_shift", "height_px": 72, "text": "Demo Live Banner (+72px)"})
                page.wait_for_function("() => document.querySelector('.s1-banner.open') !== null", timeout=2000)
                t_s1 = time.monotonic() - t0
                user_events.append({"t_s": round(t_s1, 4), "kind": "s1_shift", "label_zh": "S1"})
                page.wait_for_timeout(260)

                srv.perturb({"kind": "s3_modal", "template_id": "eval_license_renewal"})
                page.wait_for_function("() => document.querySelector('.modal-backdrop.open') !== null", timeout=2000)
                t_modal = time.monotonic() - t0
                user_events.append({"t_s": round(t_modal, 4), "kind": "s3_modal", "label_zh": "S3"})
                page.wait_for_timeout(280)

                t_end = time.monotonic()
                wall_dur_s = round(t_end - t0, 4)
                cont_meta = rec.stop(t_end_wall=t_end)
            finally:
                browser.close()

    assert Path(cont_meta["video_path"]).is_file()
    assert cont_meta["sync_slate_detected"] is True, f"Sync slate was not detected: {cont_meta}"
    assert cont_meta["sync_slate_frames"] >= 2, f"Too few sync slate frames: {cont_meta}"
    assert cont_meta["raw_webm_dur_s"] >= wall_dur_s * 0.9

    trace: Dict[str, Any] = {
        "demo": "smoke_continuous_30fps",
        "playback_rate": "1.0x_strict_realtime",
        "chapter_card_s": 0.0,
        "total_session_wall_s": wall_dur_s,
        "sessions": [
            {
                "session_name": "session_smoke_file_manager",
                "session_title_zh": "连续 30fps 录制烟测",
                "app_id": "file_manager",
                "grid_hw": [22, 40],
                "session_wall_dur_s": wall_dur_s,
                "capture_mode": "continuous_30fps",
                "continuous_video": cont_meta,
                "num_captured_frames": int(round(wall_dur_s * 30)),
                "screen_frames": [],
                "user_events": user_events,
                "ticks": [],
            }
        ],
    }
    out_mp4 = tmp_path / "smoke_continuous_clean.mp4"
    out_poster = tmp_path / "smoke_poster.png"
    parity = render_clean_sessions_mp4(trace, out_mp4, out_poster)
    trace["render_parity"] = parity

    assert out_mp4.is_file() and out_mp4.stat().st_size > 15_000
    assert out_poster.is_file()
    assert parity["video_mode"] == "clean"
    assert parity["total_err_s"] < 0.25
    assert _check_moov_before_mdat(out_mp4), "MP4 missing +faststart (moov before mdat)"

    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,pix_fmt,r_frame_rate:format=duration",
                "-of",
                "json",
                str(out_mp4),
            ],
            text=True,
        )
    )
    st = probe["streams"][0]
    dur = float(probe["format"]["duration"])
    assert st["codec_name"] == "h264"
    assert (st["width"], st["height"]) == (1280, 704)
    assert st["pix_fmt"] == "yuv420p"
    assert st["r_frame_rate"] == "30/1"
    assert abs(dur - wall_dur_s) < 0.25

    # Verify real multi-frame continuous motion inside the rendered MP4 during glide + typing!
    def _sample_mp4_frames(ts_list: List[float]) -> List[np.ndarray]:
        out_arrs = []
        for idx, ts in enumerate(ts_list):
            p_png = tmp_path / f"chk_{idx}_{ts:.2f}.png"
            subprocess.check_call(
                ["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, ts):.3f}", "-i", str(out_mp4), "-frames:v", "1", str(p_png)]
            )
            out_arrs.append(np.asarray(Image.open(p_png).convert("RGB")))
        return out_arrs

    # Frame 0 must be rendered app (not blank white or dark sync slate, and NO premature S1/S3!)
    raw_mp4 = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(out_mp4), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    fb = width * height * 3
    n_mp4 = len(raw_mp4) // fb
    mp4_frames = [np.frombuffer(raw_mp4[i * fb : (i + 1) * fb], dtype=np.uint8).reshape(height, width, 3) for i in range(n_mp4)]
    f0 = mp4_frames[0]
    assert float(f0.mean()) > 100.0 and float(f0.std()) > 10.0, f"Frame 0 blank/slate! mean={f0.mean():.1f} std={f0.std():.1f}"

    # Verify S1 amber banner (R - B > 12 in top strip) and S3 modal backdrop darkening land within ±150ms!
    s1_frame = next(
        (
            i
            for i in range(1, n_mp4)
            if float(mp4_frames[i][10:50, 200:600, 0].mean() - mp4_frames[i][10:50, 200:600, 2].mean()) > 12.0
        ),
        -1,
    )
    assert s1_frame > 0, "S1 amber banner never visually appeared in rendered MP4!"
    t_s1_mp4 = s1_frame / 30.0
    assert abs(t_s1_mp4 - t_s1) <= 0.15, f"S1 visual onset drifted beyond ±150ms: mp4={t_s1_mp4:.3f}s vs trace={t_s1:.3f}s"

    base_bg = float(mp4_frames[s1_frame][120:200, 20:100].mean())
    s3_frame = next(
        (i for i in range(s1_frame, n_mp4) if base_bg - float(mp4_frames[i][120:200, 20:100].mean()) > 8.0),
        -1,
    )
    assert s3_frame > 0, "S3 modal never visually appeared in rendered MP4!"
    t_s3_mp4 = s3_frame / 30.0
    assert abs(t_s3_mp4 - t_modal) <= 0.15, f"S3 visual onset drifted beyond ±150ms: mp4={t_s3_mp4:.3f}s vs trace={t_modal:.3f}s"

    glide_ts = [t_glide_start + (t_glide_end - t_glide_start) * u for u in (0.1, 0.3, 0.5, 0.7, 0.9)]
    glide_arrs = _sample_mp4_frames(glide_ts)
    glide_diffs = sum(
        1 for a, b in zip(glide_arrs[:-1], glide_arrs[1:]) if np.abs(a.astype(np.int16) - b.astype(np.int16)).mean() > 0.02
    )
    assert glide_diffs >= 3, f"Expected >=3 changing glide frames in rendered MP4, got {glide_diffs}"

    type_ts = [t_type_start + (t_type_end - t_type_start) * u for u in (0.2, 0.4, 0.6, 0.8)]
    type_arrs = _sample_mp4_frames(type_ts)
    type_diffs = sum(
        1 for a, b in zip(type_arrs[:-1], type_arrs[1:]) if np.abs(a.astype(np.int16) - b.astype(np.int16)).mean() > 0.01
    )
    assert type_diffs >= 2, f"Expected >=2 changing typing frames in rendered MP4, got {type_diffs}"


def test_showcase_session_tier_b_pp_zoom_c2_and_goal_lifecycle(tmp_path: Path) -> None:
    """CPU end-to-end check of `#662/#663` synced `_run_showcase_session` (Zoom + >48-tok think + C2 + P1-6 + P0-6)."""
    import pytest
    import torch
    import torch.nn as nn
    from capture_gui_showcase_clean import SessionPlan, _run_showcase_session
    from playwright.sync_api import sync_playwright
    from skydive.farm.apps.server import DeterministicAppServer
    from skydive.farm.tasks.templates import EVAL_TEMPLATES, TRAIN_TEMPLATES
    from skydive.perception.vit_wrapper import FrozenStaticPairViT
    from skydive.protocol.tokens import bind_protocol_tokens

    _tests_dir = str(Path(__file__).resolve().parent)
    if _tests_dir not in sys.path:
        sys.path.insert(0, _tests_dir)
    from test_train_infer_parity import _DummyVisual, _ToyTokenizer

    # Pre-probe the exact Approve button coordinates on code_review (1280x704, seed=42)
    with DeterministicAppServer("code_review", seed=42, simulate_latency=False) as probe_srv:
        with sync_playwright() as pw:
            b0 = _launch_chromium(pw)
            try:
                p0 = b0.new_page(viewport={"width": 1280, "height": 704})
                p0.goto(probe_srv.base_url, wait_until="domcontentloaded")
                p0.wait_for_selector("button:has-text('Approve')")
                box = p0.locator("button:has-text('Approve')").first.bounding_box()
                assert box is not None
                gx = (box["x"] + box["width"] * 0.5) / 1280.0
                gy = (box["y"] + box["height"] * 0.5) / 704.0
            finally:
                b0.close()

    # Build a 16:9-proportional zoom ROI [x1, y1, x2, y2] around (gx, gy) and local zoom_click (u, v) in [0, 1000]
    x1 = max(0.02, min(0.70, gx - 0.14))
    x2 = x1 + 0.28
    y1 = max(0.02, min(0.70, gy - 0.14))
    y2 = y1 + 0.28
    ix1, iy1, ix2, iy2 = int(round(x1 * 1000)), int(round(y1 * 1000)), int(round(x2 * 1000)), int(round(y2 * 1000))
    rx1, ry1, rx2, ry2 = ix1 / 1000.0, iy1 / 1000.0, ix2 / 1000.0, iy2 / 1000.0
    u_loc = int(round(((gx - rx1) / (rx2 - rx1)) * 1000))
    v_loc = int(round(((gy - ry1) / (ry2 - ry1)) * 1000))

    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    vit = FrozenStaticPairViT(visual_module=_DummyVisual(d_llm=16), model_id="Qwen/Qwen3.5-4B")

    # Turn 0: >75-token <think> (would fail under old max_uninterrupted_tokens=48!) + Option A zoom(...)
    long_cot = "Inspecting dense PR toolbar carefully before foveated zoom. " * 2  # >110 chars = >110 char-tokens!
    turn0_ids = tok.encode(f"<think>\n{long_cot}\n</think><|act|>zoom({ix1},{iy1},{ix2},{iy2})<|/act|>")
    assert len(turn0_ids) > 80 and len(turn0_ids) < 155
    # Turn 1: immediate post-zoom follow-up `zoom_click(u, v)` -> global Approve click -> passes subtask 0!
    turn1_ids = tok.encode(f"<think>\n\n</think><|act|>zoom_click({u_loc},{v_loc})<|/act|>")
    # Turn 2+: `<|sleep|>` once subtask 1 starts
    sleep_ids = [pt.sleep_id]

    class _ScriptedLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(248320, 16)
            self.queue: List[int] = list(turn0_ids) + list(turn1_ids) + sleep_ids * 8
            self.prefill_chunks: List[int] = []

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
            seq_l = int(inputs_embeds.shape[1])
            if seq_l > 1:
                self.prefill_chunks.append(seq_l)
            logits = torch.full((1, seq_l, 248320), -10.0, dtype=inputs_embeds.dtype)
            # Only pop queued generation tokens when runner is inside decode_micro_turn (1-token step or end of prefill? Wait:
            # decode_micro_turn samples from self.last_logits BEFORE calling _forward_chunk([next_id])!)
            nxt = self.queue[0] if self.queue else pt.wait_id
            logits[0, -1, nxt] = 10.0
            if seq_l == 1 and self.queue:
                # Wait: first token of a micro-turn is sampled from prefill's last_logits, then _forward_chunk([tok0]) runs with seq_l==1,
                # so after _forward_chunk([tok0]) we must expose tok1! Popping BEFORE setting logits on seq_l==1 shifts right on cue!
                pass
            return type("Out", (), {"logits": logits, "past_key_values": "kv"})()

    # Refined queue pop: pop on every 1-token forward BEFORE computing next logit!
    class _ExactQueueLM(_ScriptedLM):
        def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, **kw: Any) -> Any:
            seq_l = int(inputs_embeds.shape[1])
            if seq_l == 1 and self.queue:
                self.queue.pop(0)
            elif seq_l > 1:
                self.prefill_chunks.append(seq_l)
            logits = torch.full((1, seq_l, 248320), -10.0, dtype=inputs_embeds.dtype)
            nxt = self.queue[0] if self.queue else pt.sleep_id
            logits[0, -1, nxt] = 10.0
            return type("Out", (), {"logits": logits, "past_key_values": "kv"})()

    lm = _ExactQueueLM()
    tmpl_by_id = {t.template_id: t for t in (list(EVAL_TEMPLATES) + list(TRAIN_TEMPLATES))}
    plan = SessionPlan(
        session_name="smoke_zoom_c2_code_review",
        session_title_zh="Option A Zoom + C2 烟测",
        app_id="code_review",
        is_unseen_app=True,
        template_ids=["eval_cr_01_approve_201", "eval_cr_02_approve_202"],
        target_min_wall_s=0.5,
        max_wall_s=6.0,
        max_ticks_per_subtask=2,
        seed=42,
    )

    with sync_playwright() as pw:
        browser = _launch_chromium(pw)
        try:
            sess = _run_showcase_session(
                plan=plan,
                tmpl_by_id=tmpl_by_id,
                model=lm,
                tokenizer=tok,
                pt=pt,
                vit=vit,
                browser=browser,
                frames_dir=tmp_path / "zoom_frames",
                continuous_30fps=False,
                compaction_mode="c2_watermark_rich_dialogue",
                max_uninterrupted_tokens=160,
            )
        finally:
            browser.close()

    assert sess["subtasks_passed"] >= 1, f"Expected zoom -> zoom_click to pass subtask 0! sess={sess}"
    tks = sess["ticks"]
    assert tks[0]["action_type"] == "zoom"
    assert tks[0]["guard_status"] == "zoom_ready"
    assert tks[0]["zoom_bbox_norm"] == pytest.approx([rx1, ry1, rx2, ry2])
    assert tks[0]["num_gen_tokens"] > 80, "Long >80-tok <think> should NOT be truncated at 48!"
    # Tick 1 MUST immediately consume zoom_observation (vis_tokens_fed == 0, zero extraneous wait_heartbeat) and remap zoom_click -> global click!
    assert tks[1]["vis_tokens_fed"] == 0
    assert tks[1]["action_type"] == "zoom_click"
    assert tks[1]["zoom_bbox_norm"] == pytest.approx([rx1, ry1, rx2, ry2])
    assert tks[1]["guard_status"] == "dispatched"
    assert tks[1]["checker_passed"] is True
    assert abs(tks[1]["click_xy_norm"][0] - gx) < 0.01 and abs(tks[1]["click_xy_norm"][1] - gy) < 0.01
    assert any(ev["kind"] == "zoom_observation" for ev in sess["user_events"])
