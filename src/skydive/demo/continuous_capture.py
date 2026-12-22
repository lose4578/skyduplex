"""True 30fps Continuous Out-of-Process Screen Recording & Smooth Demo Interaction.

Strictly opt-in (`--continuous-30fps`) for Demo capture ONLY.
Uses Playwright's native out-of-process `record_video` (Chromium C++ compositor -> Node.js driver
-> ffmpeg VP9) so recording runs at full uninterrupted real-time cadence EVEN while Python is
blocked inside PyTorch CUDA kernels (`vit.encode_frame` / `runner.decode_micro_turn`).

Hard invariants guaranteed by design:
  1. ZERO modifications to regular evals, training, or `+16.7ms` FreshFrameGuard sampling windows.
  2. `grab_clean_rgb()` hides `#__skydive_demo_cursor_root` (zero layout reflow) during the clean
     PNG screenshot so ViT / Dual-Key Gate / FreshFrameGuard receive 100% cursor-free DOM pixels.
  3. Lightweight 150-200ms CSS transitions use independent CSS `scale`/`translate`/`opacity`
     ending at identity (`scale: 1; translate: 0 0; opacity: 1`) so existing `.modal` transforms
     and final DOM bounding boxes are 100% pixel-identical.
  4. `execute_playwright_action_smooth()` is invoked strictly AFTER `FreshFrameGuard` approves
     dispatch (`gdec.dispatched == True`), with silky-smooth ~320ms pointer glide (`steps=20`),
     visible click ripple, `delay=30ms/char` typing, and 220ms post-click settle for transitions.
  5. Exact wall-clock trim (`-ss trim_start_s -frames:v n_sess_frames`) removes pre-ready load
     frames so frame 0 is guaranteed rendered (ZERO "Loading..." freeze) with strict 1.0x parity.
"""

from __future__ import annotations

import io
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from skydive.protocol.ir import ActionStep, ActionType

DEMO_ANIM_CSS = """
@keyframes __skydive_fade_in {
  from { opacity: 0; }
  to { opacity: 1; }
}
@keyframes __skydive_modal_in {
  from { opacity: 0; scale: 0.96; }
  to { opacity: 1; scale: 1; }
}
@keyframes __skydive_banner_in {
  from { opacity: 0; translate: 0 -100%; }
  to { opacity: 1; translate: 0 0; }
}
@keyframes __skydive_click_ripple {
  0% { transform: translate(-50%, -50%) scale(0.28); opacity: 0.90; }
  100% { transform: translate(-50%, -50%) scale(2.35); opacity: 0; }
}
.modal-backdrop.open {
  animation: __skydive_fade_in 180ms ease-out both;
}
.modal-backdrop.open .modal {
  animation: __skydive_modal_in 200ms cubic-bezier(0.16, 1, 0.3, 1) both;
}
.s1-banner.open {
  animation: __skydive_banner_in 200ms cubic-bezier(0.16, 1, 0.3, 1) both;
}
button, .btn, .card, .kanban-card, .issue-card, tr {
  transition: background-color 150ms ease, border-color 150ms ease, box-shadow 150ms ease, scale 90ms ease;
}
button:active, .btn:active {
  scale: 0.97;
}
"""

DEMO_CURSOR_INIT_JS = """
(() => {
  if (window.__skydiveDemoCursorInstalled) return;
  window.__skydiveDemoCursorInstalled = true;

  const ensureRoot = () => {
    let root = document.getElementById('__skydive_demo_cursor_root');
    if (root) return root;
    if (!document.body) return null;
    root = document.createElement('div');
    root.id = '__skydive_demo_cursor_root';
    root.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:2147483647;overflow:hidden;';

    const ptr = document.createElement('div');
    ptr.id = '__skydive_demo_cursor_ptr';
    ptr.style.cssText = [
      'position:fixed',
      'left:0',
      'top:0',
      'width:24px',
      'height:24px',
      'pointer-events:none',
      'transform:translate3d(640px,352px,0)',
      'transform-origin:3px 2px',
      'transition:scale 70ms ease-out',
      'filter:drop-shadow(0 2px 4px rgba(0,0,0,0.45))',
      'will-change:transform',
    ].join(';');
    ptr.innerHTML = `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
      <path d="M3.5 2.5L19.5 11.8L12.1 13.7L8.9 20.5L3.5 2.5Z" fill="#0f172a" stroke="#ffffff" stroke-width="1.8" stroke-linejoin="round"/>
    </svg>`;
    root.appendChild(ptr);
    document.body.appendChild(root);
    return root;
  };

  const spawnRipple = (x, y) => {
    const root = ensureRoot();
    if (!root) return;
    const ring = document.createElement('div');
    ring.style.cssText = [
      'position:fixed',
      `left:${x}px`,
      `top:${y}px`,
      'width:28px',
      'height:28px',
      'border-radius:999px',
      'border:2.5px solid #10b981',
      'background:rgba(16,185,129,0.24)',
      'pointer-events:none',
      'animation:__skydive_click_ripple 280ms cubic-bezier(0.16,1,0.3,1) forwards',
    ].join(';');
    root.appendChild(ring);
    setTimeout(() => { try { ring.remove(); } catch (_) {} }, 310);
  };

  window.__skydiveSetCursorVisible = (vis) => {
    const root = document.getElementById('__skydive_demo_cursor_root');
    if (root) root.style.visibility = vis ? 'visible' : 'hidden';
  };

  window.addEventListener('mousemove', (e) => {
    ensureRoot();
    const ptr = document.getElementById('__skydive_demo_cursor_ptr');
    if (ptr) ptr.style.transform = `translate3d(${e.clientX}px,${e.clientY}px,0)`;
  }, { capture: true, passive: true });

  window.addEventListener('mousedown', (e) => {
    ensureRoot();
    const ptr = document.getElementById('__skydive_demo_cursor_ptr');
    if (ptr) {
      ptr.style.transform = `translate3d(${e.clientX}px,${e.clientY}px,0)`;
      ptr.style.scale = '0.88';
    }
    spawnRipple(e.clientX, e.clientY);
  }, { capture: true, passive: true });

  window.addEventListener('mouseup', () => {
    const ptr = document.getElementById('__skydive_demo_cursor_ptr');
    if (ptr) ptr.style.scale = '1';
  }, { capture: true, passive: true });

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', ensureRoot, { once: true });
  } else {
    ensureRoot();
  }
})();
"""


def _resolve_media_bin(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    sibling = Path(sys.executable).resolve().parent / name
    if sibling.is_file():
        return str(sibling)
    return name


def _ensure_playwright_ffmpeg() -> None:
    """Ensure Playwright's expected ffmpeg-1013 binary exists (symlink to PATH/venv ffmpeg if needed)."""
    dst = Path.home() / ".cache" / "ms-playwright" / "ffmpeg-1013" / "ffmpeg-linux"
    if dst.exists():
        return
    sys_ffmpeg = _resolve_media_bin("ffmpeg")
    if Path(sys_ffmpeg).is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            dst.symlink_to(sys_ffmpeg)
        except FileExistsError:
            pass


def _probe_video_duration(video_path: Path) -> float:
    out = subprocess.check_output(
        [
            _resolve_media_bin("ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(video_path),
        ],
        text=True,
    )
    info = json.loads(out)
    return float((info.get("format") or {}).get("duration") or 0.0)


def _detect_sync_slate_trim_s(video_path: Path, width: int, height: int, fps: int = 30, max_scan_s: float = 10.0) -> Tuple[Optional[float], int]:
    """Detect exact first clean frame after the pre-roll `#010203` sync slate disappears.

    Returns `(trim_start_s, num_slate_frames)` where `trim_start_s` is `None` if no slate was found.
    """
    cmd = [
        _resolve_media_bin("ffmpeg"),
        "-v",
        "error",
        "-t",
        f"{max_scan_s:.2f}",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps},scale={width}:{height}:flags=fast_bilinear",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = width * height * 3
    n = len(raw) // frame_bytes
    if n <= 0:
        return None, 0
    slate_indices: List[int] = []
    stds: List[float] = []
    for i in range(n):
        arr = np.frombuffer(raw[i * frame_bytes : (i + 1) * frame_bytes], dtype=np.uint8)
        # Subsample every 16th byte for ultra-fast (<40ms) exact slate detection
        sub = arr[::16]
        mean_v = float(sub.mean())
        std_v = float(sub.std())
        stds.append(std_v)
        if mean_v < 10.0 and std_v < 5.0:
            slate_indices.append(i)
    if not slate_indices:
        return None, 0
    first_clean = slate_indices[-1] + 1
    while first_clean < n and stds[first_clean] <= 10.0:
        first_clean += 1
    if first_clean >= n:
        return None, len(slate_indices)
    return round(first_clean / float(fps), 4), len(slate_indices)


class ContinuousDemoRecorder:
    """Out-of-process Playwright `record_video` recorder with exact wall-clock trim & clean ViT grabs."""

    def __init__(
        self,
        browser: Any,
        frames_dir: Path,
        width: int = 1280,
        height: int = 704,
    ) -> None:
        _ensure_playwright_ffmpeg()
        self.browser = browser
        self.frames_dir = Path(frames_dir)
        self.video_dir = self.frames_dir / "pw_video"
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)

        self.cursor_xy: Tuple[float, float] = (self.width * 0.5, self.height * 0.5)
        self.context = self.browser.new_context(
            viewport={"width": self.width, "height": self.height},
            record_video_dir=str(self.video_dir),
            record_video_size={"width": self.width, "height": self.height},
        )
        self._t_video_origin: float = time.monotonic()
        self.page = self.context.new_page()
        self._t0_wall: float = self._t_video_origin
        self._trim_start_s: float = 0.0
        self._stopped: bool = False
        self._enhancements_installed: bool = False

    def install_demo_enhancements(self, *, force: bool = False) -> None:
        """Inject demo-only 150-200ms transitions & visible SVG cursor overlay.

        Safe to call across `page.goto()` navigations: automatically re-injects whenever
        the active document lacks the cursor overlay (or when `force=True`).
        """
        if self._enhancements_installed and not force:
            try:
                already_present = bool(
                    self.page.evaluate(
                        "() => Boolean(window.__skydiveDemoCursorInstalled && document.getElementById('__skydive_demo_cursor_root'))"
                    )
                )
                if already_present:
                    return
            except Exception:
                pass
        self.page.add_style_tag(content=DEMO_ANIM_CSS)
        self.page.evaluate(DEMO_CURSOR_INIT_JS)
        cx, cy = self.cursor_xy
        try:
            self.page.evaluate(
                "([x, y]) => { const p = document.getElementById('__skydive_demo_cursor_ptr'); if (p) p.style.transform = `translate3d(${x}px,${y}px,0)`; }",
                [cx, cy],
            )
        except Exception:
            pass
        self._enhancements_installed = True

    def start(self, t0_wall: Optional[float] = None, *, sync_slate: bool = True) -> float:
        """Flash a pre-roll sync slate (100% removed BEFORE `t0_wall`) so frame 0 aligns within ±33ms.

        Always returns the exact `t0_wall` monotonic timestamp corresponding to Frame 0 of the
        trimmed video. Callers MUST use the returned `t0_wall` as their session origin (`t = 0.0s`).
        """
        self.install_demo_enhancements()
        if sync_slate and t0_wall is None:
            self.page.evaluate(
                """() => new Promise(resolve => {
                    const old = document.getElementById('__skydive_sync_slate');
                    if (old) old.remove();
                    const el = document.createElement('div');
                    el.id = '__skydive_sync_slate';
                    el.style.cssText = 'position:fixed;inset:0;z-index:2147483647;background:#010203;pointer-events:none;';
                    document.body.appendChild(el);
                    requestAnimationFrame(() => requestAnimationFrame(resolve));
                })"""
            )
            self.page.wait_for_timeout(220)
            self.page.evaluate(
                """() => new Promise(resolve => {
                    const el = document.getElementById('__skydive_sync_slate');
                    if (el) el.remove();
                    requestAnimationFrame(() => requestAnimationFrame(resolve));
                })"""
            )
            self._t0_wall = time.monotonic()
        else:
            self._t0_wall = float(t0_wall) if t0_wall is not None else time.monotonic()
        self._trim_start_s = max(0.0, self._t0_wall - self._t_video_origin)
        return self._t0_wall

    def grab_clean_rgb(self) -> Image.Image:
        """Grab 100% clean DOM RGB frame for ViT / Gate / FreshFrameGuard (cursor hidden, zero reflow)."""
        try:
            self.page.evaluate("window.__skydiveSetCursorVisible && window.__skydiveSetCursorVisible(false)")
            raw_png = self.page.screenshot(type="png")
        finally:
            try:
                self.page.evaluate("window.__skydiveSetCursorVisible && window.__skydiveSetCursorVisible(true)")
            except Exception:
                pass
        return Image.open(io.BytesIO(raw_png)).convert("RGB")

    def stop(self, t_end_wall: Optional[float] = None) -> Dict[str, Any]:
        """Flush and finalize the out-of-process WebM video; return exact trim metadata."""
        if self._stopped:
            return {}
        self._stopped = True
        end_ts = float(t_end_wall) if t_end_wall is not None else time.monotonic()
        wall_dur_s = round(max(0.1, end_ts - self._t0_wall), 4)
        # Brief cushion so final click ripple / DOM state flushes cleanly into Chromium's video pipe
        try:
            self.page.wait_for_timeout(120)
        except Exception:
            pass
        vpath = Path(self.page.video.path())
        try:
            self.page.close()
        except Exception:
            pass
        try:
            self.context.close()
        except Exception:
            pass
        raw_dur_s = _probe_video_duration(vpath)
        slate_trim_s, n_slate_frames = _detect_sync_slate_trim_s(vpath, width=self.width, height=self.height, fps=30)
        if slate_trim_s is not None:
            final_trim_s = slate_trim_s
            sync_slate_detected = True
        else:
            final_trim_s = round(self._trim_start_s, 4)
            sync_slate_detected = False
        return {
            "video_path": str(vpath),
            "trim_start_s": round(final_trim_s, 4),
            "sync_slate_detected": sync_slate_detected,
            "sync_slate_frames": int(n_slate_frames),
            "wall_dur_s": wall_dur_s,
            "raw_webm_dur_s": round(raw_dur_s, 4),
        }


def _smooth_glide_mouse(
    page: Any,
    target_x: float,
    target_y: float,
    *,
    recorder: Optional[ContinuousDemoRecorder] = None,
    move_steps: int = 20,
    step_pause_ms: int = 16,
) -> None:
    """Cubic ease-out smooth pointer glide (~320ms / ~10 frames at 30fps) onto target."""
    sx, sy = recorder.cursor_xy if recorder is not None else (target_x, target_y)
    dist = math.hypot(target_x - sx, target_y - sy)
    if dist < 2.0:
        page.mouse.move(target_x, target_y)
        if recorder is not None:
            recorder.cursor_xy = (target_x, target_y)
        return
    steps = max(6, int(move_steps))
    for i in range(1, steps + 1):
        u = i / float(steps)
        eased = 1.0 - (1.0 - u) ** 3
        nx = sx + (target_x - sx) * eased
        ny = sy + (target_y - sy) * eased
        page.mouse.move(nx, ny)
        if step_pause_ms > 0:
            page.wait_for_timeout(step_pause_ms)
    if recorder is not None:
        recorder.cursor_xy = (target_x, target_y)


def execute_playwright_action_smooth(
    page: Any,
    step: ActionStep,
    width: int,
    height: int,
    *,
    recorder: Optional[ContinuousDemoRecorder] = None,
    move_steps: int = 20,
    step_pause_ms: int = 16,
    type_delay_ms: int = 30,
    post_click_wait_ms: int = 220,
) -> None:
    """Execute a Guard-approved `ActionStep` with smooth ~320ms pointer glide, click ripple, and typing.

    MUST ONLY be called AFTER `FreshFrameGuard` approves dispatch (`gdec.dispatched == True`).
    """
    atype = step.action_type
    if atype in (
        ActionType.CLICK.value,
        ActionType.DOUBLE_CLICK.value,
        ActionType.RIGHT_CLICK.value,
        ActionType.MIDDLE_CLICK.value,
        ActionType.MOVE.value,
    ):
        px = float(step.x or 0.5) * width
        py = float(step.y or 0.5) * height
        _smooth_glide_mouse(page, px, py, recorder=recorder, move_steps=move_steps, step_pause_ms=step_pause_ms)
        if atype == ActionType.CLICK.value:
            page.mouse.click(px, py)
            page.wait_for_timeout(post_click_wait_ms)
        elif atype == ActionType.DOUBLE_CLICK.value:
            page.mouse.dblclick(px, py)
            page.wait_for_timeout(post_click_wait_ms)
        elif atype == ActionType.RIGHT_CLICK.value:
            page.mouse.click(px, py, button="right")
            page.wait_for_timeout(post_click_wait_ms)
        elif atype == ActionType.MIDDLE_CLICK.value:
            page.mouse.click(px, py, button="middle")
            page.wait_for_timeout(post_click_wait_ms)
    elif atype == ActionType.DRAG.value:
        sx = float(step.x or 0.0) * width
        sy = float(step.y or 0.0) * height
        ex = float(step.end_x or 0.0) * width
        ey = float(step.end_y or 0.0) * height
        _smooth_glide_mouse(page, sx, sy, recorder=recorder, move_steps=max(8, move_steps // 2), step_pause_ms=step_pause_ms)
        page.mouse.down()
        _smooth_glide_mouse(page, ex, ey, recorder=recorder, move_steps=move_steps, step_pause_ms=step_pause_ms)
        page.mouse.up()
        page.wait_for_timeout(post_click_wait_ms)
    elif atype == ActionType.SCROLL.value:
        px = float(step.x or 0.5) * width
        py = float(step.y or 0.5) * height
        _smooth_glide_mouse(page, px, py, recorder=recorder, move_steps=max(8, move_steps // 2), step_pause_ms=step_pause_ms)
        page.mouse.wheel(float(step.params.get("dx", 0)), float(step.params.get("dy", -300)))
    elif atype == ActionType.TYPE.value:
        page.keyboard.type(str(step.params.get("text", "")), delay=type_delay_ms)
    elif atype == ActionType.KEY.value:
        page.keyboard.press(str(step.params.get("key", "Enter")))
    elif atype == ActionType.HOTKEY.value:
        keys = step.params.get("keys", [])
        combo = "+".join(str(k) for k in keys) if isinstance(keys, (list, tuple)) else str(keys)
        page.keyboard.press(combo)
    elif atype == ActionType.CLICK_AND_TYPE.value:
        px = float(step.x or 0.5) * width
        py = float(step.y or 0.5) * height
        _smooth_glide_mouse(page, px, py, recorder=recorder, move_steps=move_steps, step_pause_ms=step_pause_ms)
        page.mouse.click(px, py)
        page.wait_for_timeout(120)
        page.keyboard.press("Control+a")
        page.keyboard.press("Backspace")
        page.keyboard.type(str(step.params.get("text", "")), delay=type_delay_ms)
        page.wait_for_timeout(100)
    elif atype == ActionType.SELECT.value:
        px = float(step.x or 0.5) * width
        py = float(step.y or 0.5) * height
        _smooth_glide_mouse(page, px, py, recorder=recorder, move_steps=move_steps, step_pause_ms=step_pause_ms)
        val = str(step.params.get("value", step.params.get("text", "")))
        selected = page.evaluate(
            """([x, y, val]) => {
                let el = document.elementFromPoint(x, y);
                if (el && el.tagName !== 'SELECT') el = el.closest('select');
                if (!el) return false;
                for (const opt of Array.from(el.options)) {
                    if (opt.value === val || opt.textContent.trim() === val) {
                        el.value = opt.value;
                        el.dispatchEvent(new Event('input', {bubbles: true}));
                        el.dispatchEvent(new Event('change', {bubbles: true}));
                        return true;
                    }
                }
                return false;
            }""",
            [px, py, val],
        )
        if not selected:
            page.mouse.click(px, py)
            page.wait_for_timeout(post_click_wait_ms)


def stream_continuous_video_frames(
    video_path: Path,
    trim_start_s: float,
    n_frames: int,
    width: int = 1280,
    height: int = 704,
    fps: int = 30,
) -> List[bytes]:
    """Decode exact `n_frames` RGB24 frames at `fps` starting at `trim_start_s` from recorded WebM."""
    raw_dur_s = _probe_video_duration(video_path)
    target_dur_s = n_frames / float(fps)
    safe_trim_s = min(max(0.0, trim_start_s), max(0.0, raw_dur_s - 0.08))
    skip_frames = int(round(safe_trim_s * fps))
    pad_dur_s = max(0.5, target_dur_s - max(0.0, raw_dur_s - safe_trim_s) + 0.5)
    vf = f"fps={fps},scale={width}:{height}:flags=lanczos,tpad=stop_mode=clone:stop_duration={pad_dur_s:.3f}"

    # When trim_start_s <= 10s, decode from frame 0 and drop exact `skip_frames` so VP9 seeking
    # introduces ZERO rounding error and frame 0 matches `_detect_sync_slate_trim_s` bit-for-bit!
    ffmpeg_bin = _resolve_media_bin("ffmpeg")
    use_frame_exact_skip = skip_frames <= int(10 * fps)
    if use_frame_exact_skip:
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-frames:v",
            str(skip_frames + n_frames),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    else:
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-ss",
            f"{safe_trim_s:.4f}",
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-frames:v",
            str(n_frames),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        skip_frames = 0

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    frame_bytes = width * height * 3
    frames: List[bytes] = []
    skipped = 0
    try:
        while skipped < skip_frames:
            chunk = proc.stdout.read(frame_bytes)
            if not chunk or len(chunk) < frame_bytes:
                break
            skipped += 1
        while len(frames) < n_frames:
            chunk = proc.stdout.read(frame_bytes)
            if not chunk or len(chunk) < frame_bytes:
                break
            frames.append(chunk)
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0 and len(frames) < n_frames:
            raise RuntimeError(f"ffmpeg decode failed (rc={rc}): {err}")
    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path} at ss={safe_trim_s}")
    while len(frames) < n_frames:
        frames.append(frames[-1])
    return frames
