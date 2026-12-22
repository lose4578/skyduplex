"""Command-line interface for SkyDuplex (`skyduplex` / `skydive`)."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

EFFORT_CHOICES = ("off", "low", "high", "xhigh")
SANDBOX_APP_CHOICES = (
    "file_manager",
    "code_review",
    "crm",
    "kanban",
    "workspace",
    "commerce_docs",
)


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        required=True,
        help="Hugging Face repo ID, ModelScope ID, or local checkpoint directory.",
    )
    parser.add_argument(
        "--base-model",
        default=None,
        help="Optional base model ID/path (only needed for dropped-ViT or LoRA checkpoints).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Target device ('auto', 'cuda:0', 'mps', 'cpu', 'auto_map', 'balanced').",
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        help="Model dtype ('auto', 'bfloat16', 'float16', 'float32').",
    )


def _save_action_overlay(image_path: str | Path, result: Any, out_path: str | Path) -> Path:
    """Draw a clean high-contrast crosshair and action label on a copy of ``image_path``."""
    from PIL import Image, ImageDraw

    with Image.open(image_path) as src:
        img = src.convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)

    label_parts = [f"mode={result.mode}"]
    action = result.action
    if action is not None and action.has_point:
        px = int(round(float(action.x) * w))
        py = int(round(float(action.y) * h))
        r = max(12, min(w, h) // 36)
        arm = int(r * 1.8)

        # Optional target bounding box
        if action.bbox is not None:
            bx1 = int(round(action.bbox[0] * w))
            by1 = int(round(action.bbox[1] * h))
            bx2 = int(round(action.bbox[2] * w))
            by2 = int(round(action.bbox[3] * h))
            draw.rectangle([bx1, by1, bx2, by2], outline=(56, 189, 248), width=3)

        # Optional drag endpoint
        if action.end_x is not None and action.end_y is not None:
            ex = int(round(float(action.end_x) * w))
            ey = int(round(float(action.end_y) * h))
            draw.line([px, py, ex, ey], fill=(250, 204, 21), width=4)
            draw.ellipse([ex - 6, ey - 6, ex + 6, ey + 6], fill=(250, 204, 21), outline=(15, 23, 42))

        # High-contrast crosshair + target ring
        draw.line([px - arm, py, px + arm, py], fill=(15, 23, 42), width=5)
        draw.line([px, py - arm, px, py + arm], fill=(15, 23, 42), width=5)
        draw.line([px - arm, py, px + arm, py], fill=(239, 68, 68), width=2)
        draw.line([px, py - arm, px, py + arm], fill=(239, 68, 68), width=2)
        draw.ellipse([px - r, py - r, px + r, py + r], outline=(15, 23, 42), width=5)
        draw.ellipse([px - r, py - r, px + r, py + r], outline=(239, 68, 68), width=3)
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(255, 255, 255))

        label_parts.append(result.action_text or action.action_type)
        label_parts.append(f"@({px},{py})")
    elif result.action_text:
        label_parts.append(result.action_text)
    elif result.text:
        label_parts.append(result.text[:80])

    label = " | ".join(label_parts)
    pad = 8
    bbox = draw.textbbox((0, 0), label)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    bx, by = 12, 12
    draw.rectangle([bx, by, bx + tw + 2 * pad, by + th + 2 * pad], fill=(15, 23, 42), outline=(239, 68, 68), width=2)
    draw.text((bx + pad, by + pad), label, fill=(248, 250, 252))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest)
    return dest


def _cmd_image(args: argparse.Namespace) -> int:
    from skydive.session import SkyDuplex

    agent = SkyDuplex.from_pretrained(
        args.model,
        base_model=args.base_model,
        device=args.device,
        dtype=args.dtype,
        reasoning_effort=args.effort,
    )
    res = agent.step_image(args.image, args.goal, reasoning_effort=args.effort)

    overlay_saved: Optional[str] = None
    if args.save_overlay:
        overlay_saved = str(_save_action_overlay(args.image, res, args.save_overlay))

    payload: Dict[str, Any] = {
        "mode": res.mode,
        "stop_reason": res.stop_reason,
        "action_type": res.action.action_type if res.action is not None else None,
        "action_text": res.action_text,
        "coords": (
            {"x": res.action.x, "y": res.action.y}
            if res.action is not None and res.action.has_point
            else None
        ),
        "think": res.think,
        "text": res.text,
        "raw_text": res.raw_text,
        "decode_ms": round(res.decode_ms, 2),
        "kv_len": res.kv_len,
        "overlay_path": overlay_saved,
    }

    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"mode      : {res.mode} ({res.stop_reason})")
        if res.think:
            print(f"think     : {res.think}")
        if res.action_text:
            print(f"action    : {res.action_text}")
            if res.action is not None and res.action.has_point:
                print(f"coords    : x={res.action.x:.4f}, y={res.action.y:.4f}")
        elif res.text:
            print(f"text      : {res.text}")
        print(f"decode_ms : {res.decode_ms:.1f} ms  (kv_len={res.kv_len})")
        if overlay_saved:
            print(f"overlay   : {overlay_saved}")
    return 0


def _cmd_video(args: argparse.Namespace) -> int:
    from skydive.session import SkyDuplex

    agent = SkyDuplex.from_pretrained(
        args.model,
        base_model=args.base_model,
        device=args.device,
        dtype=args.dtype,
        reasoning_effort=args.effort,
    )

    events_out: List[Dict[str, Any]] = []
    tot_fed = 0
    tot_dense = 0
    tot_compactions = 0
    decode_times: List[float] = []

    for ev in agent.watch_video(
        args.video,
        args.prompt,
        fps=args.fps,
        max_duration_s=args.max_duration,
        reasoning_effort=args.effort,
    ):
        tot_fed += ev.vis_tokens_fed
        tot_dense += ev.vis_tokens_dense
        tot_compactions += int(ev.compacted)
        decode_times.append(ev.decode_ms)
        events_out.append(
            {
                "timestamp_s": round(ev.timestamp_s, 3),
                "frame_index": ev.frame_index,
                "mode": ev.mode,
                "text": ev.text,
                "raw_text": ev.raw_text,
                "vis_tokens_fed": ev.vis_tokens_fed,
                "vis_tokens_dense": ev.vis_tokens_dense,
                "compacted": ev.compacted,
                "decode_ms": round(ev.decode_ms, 2),
            }
        )
        if not args.as_json and ev.mode not in ("wait", "sleep") and ev.text:
            print(f"[{ev.timestamp_s:6.1f}s] ({ev.mode}) {ev.text}", flush=True)

    saved_pct = (1.0 - tot_fed / float(tot_dense)) * 100.0 if tot_dense > 0 else 0.0
    avg_decode = sum(decode_times) / float(len(decode_times)) if decode_times else 0.0
    summary = {
        "frames": len(events_out),
        "vis_tokens_fed": tot_fed,
        "vis_tokens_dense": tot_dense,
        "vis_tokens_saved_pct": round(max(0.0, saved_pct), 2),
        "compactions": tot_compactions,
        "avg_decode_ms": round(avg_decode, 2),
    }

    if args.as_json:
        print(
            json.dumps(
                {"video": str(args.video), "fps": args.fps, "events": events_out, "summary": summary},
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(
            f"\nSummary: {summary['frames']} frames | "
            f"vis tokens {tot_fed}/{tot_dense} ({summary['vis_tokens_saved_pct']:.1f}% saved) | "
            f"compactions={tot_compactions} | avg_decode={avg_decode:.1f}ms"
        )
    return 0


def _execute_playwright_step(page: Any, step: Any, width: int, height: int) -> None:
    """Execute a guard-approved ActionStep on a Playwright browser page."""
    atype = step.action_type
    if atype in ("click", "double_click", "right_click", "middle_click", "move"):
        px = float(step.x or 0.5) * width
        py = float(step.y or 0.5) * height
        if atype == "click":
            page.mouse.click(px, py)
        elif atype == "double_click":
            page.mouse.dblclick(px, py)
        elif atype == "right_click":
            page.mouse.click(px, py, button="right")
        elif atype == "middle_click":
            page.mouse.click(px, py, button="middle")
        else:
            page.mouse.move(px, py)
    elif atype == "drag":
        page.mouse.move(float(step.x or 0.0) * width, float(step.y or 0.0) * height)
        page.mouse.down()
        page.mouse.move(float(step.end_x or 0.0) * width, float(step.end_y or 0.0) * height, steps=8)
        page.mouse.up()
    elif atype == "scroll":
        page.mouse.move(float(step.x or 0.5) * width, float(step.y or 0.5) * height)
        page.mouse.wheel(float(step.params.get("dx", 0)), float(step.params.get("dy", -300)))
    elif atype == "type":
        page.keyboard.type(str(step.params.get("text", "")), delay=15)
    elif atype == "key":
        page.keyboard.press(str(step.params.get("key", "Enter")))
    elif atype == "hotkey":
        keys = step.params.get("keys", [])
        combo = "+".join(str(k) for k in keys) if isinstance(keys, (list, tuple)) else str(keys)
        page.keyboard.press(combo)
    elif atype == "click_and_type":
        px = float(step.x or 0.5) * width
        py = float(step.y or 0.5) * height
        page.mouse.click(px, py)
        page.keyboard.press("Control+a")
        page.keyboard.press("Backspace")
        page.keyboard.type(str(step.params.get("text", "")), delay=15)
    elif atype == "select":
        px = float(step.x or 0.5) * width
        py = float(step.y or 0.5) * height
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


def _cmd_sandbox(args: argparse.Namespace) -> int:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print(
            "Playwright is required for sandbox mode. Install with:\n"
            '  pip install "skydive[sandbox]" && playwright install chromium',
            file=sys.stderr,
        )
        return 2

    from PIL import Image
    from skydive.farm.apps.server import DeterministicAppServer
    from skydive.farm.tasks.templates import get_template, list_templates
    from skydive.session import SkyDuplex

    if args.task:
        try:
            tmpl = get_template(args.task)
        except KeyError:
            avail = [t.template_id for t in list_templates(include_eval=True, app_id=args.app)]
            print(
                f"Unknown task template {args.task!r}. Available for {args.app!r}: {avail}",
                file=sys.stderr,
            )
            return 2
    else:
        candidates = list_templates(include_eval=True, app_id=args.app)
        if not candidates:
            print(f"No task templates found for app {args.app!r}.", file=sys.stderr)
            return 2
        tmpl = candidates[0]

    width, height = 1280, 704
    agent = SkyDuplex.from_pretrained(
        args.model,
        base_model=args.base_model,
        device=args.device,
        dtype=args.dtype,
        reasoning_effort=args.effort,
    )

    print(f"Sandbox app={tmpl.app_id} | task={tmpl.template_id}")
    print(f"Goal: {tmpl.goal}", flush=True)

    pw_ctx = sync_playwright().start()
    browser = None
    t0 = time.monotonic()
    success = False
    ticks_run = 0
    saved_pct = 0.0
    compactions = 0

    try:
        exec_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
        launch_kw: Dict[str, Any] = {
            "headless": bool(args.headless),
            "args": ["--no-sandbox", "--disable-dev-shm-usage"],
        }
        if exec_path:
            launch_kw["executable_path"] = exec_path
        browser = pw_ctx.chromium.launch(**launch_kw)

        with DeterministicAppServer(tmpl.app_id, seed=42, simulate_latency=True) as srv:
            init_state = srv.get_state()
            page = browser.new_page(viewport={"width": width, "height": height})
            page.goto(srv.base_url, wait_until="domcontentloaded")
            page.wait_for_timeout(150)

            def _snap() -> Any:
                return Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")

            with agent.session(goal=tmpl.goal, mode="gui", reasoning_effort=args.effort) as sess:
                for tick in range(args.max_ticks):
                    ticks_run = tick + 1
                    frame = _snap()
                    res = sess.step(frame)
                    body = res.action_text or res.text or res.mode
                    print(
                        f"[tick {tick:02d} | t={res.timestamp_sec:5.1f}s] "
                        f"{res.mode:<5} {body} ({res.decode_ms:.1f}ms, kv={res.kv_len})",
                        flush=True,
                    )

                    if res.action is not None:
                        if res.action.action_type == "terminate":
                            break
                        page.wait_for_timeout(17)
                        fresh = _snap()
                        gdec = sess.verify_and_ack(res.action, fresh)
                        if gdec.dispatched:
                            _execute_playwright_step(page, res.action, width, height)
                            page.wait_for_timeout(80)
                        else:
                            print(f"  -> guard rejected: {gdec.ack_text}", flush=True)

                        if tmpl.verify(init_state, srv.get_state()):
                            success = True
                            break
                    elif res.mode == "wait":
                        page.wait_for_timeout(int(min(res.next_wait_sec, 0.5) * 1000))
                    elif res.mode == "sleep" and not sess.runner.silence.has_active_goals:
                        break

                saved_pct = sess.vis_tokens_saved_pct
                compactions = sess.compaction_count

            success = success or tmpl.verify(init_state, srv.get_state())
            page.close()
    finally:
        if browser is not None:
            browser.close()
        pw_ctx.stop()

    elapsed = time.monotonic() - t0
    status_str = "PASS" if success else "FAIL"
    print(
        f"\nResult: {status_str} | ticks={ticks_run}/{args.max_ticks} | "
        f"vis_saved={saved_pct:.1f}% | compactions={compactions} | elapsed={elapsed:.1f}s"
    )
    return 0 if success else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    from skydive.eval.gates.g4_latency import benchmark_g4_latency
    from skydive.model_loader import detect_kernel_backends, load_skyduplex_model

    backends = detect_kernel_backends()
    loaded = load_skyduplex_model(
        args.model,
        base_model=args.base_model,
        device=args.device,
        dtype=args.dtype,
    )
    bench = benchmark_g4_latency(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        vit=loaded.vit,
        num_ticks=args.ticks,
        context_window=args.context_window,
        is_qwen4=(loaded.metadata.model_family == "qwen4"),
    )
    payload = {"backends": backends, "benchmark": bench}
    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        parity = bench.get("incremental_logit_parity", {})
        print("Kernel Backends:")
        print(
            f"  torch={backends.get('torch_version')} | "
            f"transformers={backends.get('transformers_version')} | "
            f"device={backends.get('device_name')}"
        )
        print(
            f"  fla={backends.get('has_fla')} | "
            f"causal_conv1d={backends.get('has_causal_conv1d')} | "
            f"flash_attn={backends.get('has_flash_attn')} | "
            f"cudnn_sdp={backends.get('cudnn_sdp_enabled')}"
        )
        print("\nStreaming Benchmark:")
        print(
            f"  micro-turn p50={bench['micro_turn_p50_ms']:.2f}ms | "
            f"p95={bench['micro_turn_p95_ms']:.2f}ms | "
            f"p99={bench['micro_turn_p99_ms']:.2f}ms"
        )
        if bench.get("vit_p50_ms") is not None:
            print(f"  ViT encode p50={bench['vit_p50_ms']:.2f}ms | p95={bench['vit_p95_ms']:.2f}ms")
        print(
            f"  compactions={bench['compaction_count']} | "
            f"zero_recompute={bench['zero_recompute_tick_ratio'] * 100:.2f}% | "
            f"kv_reuse={bench['prefix_kv_reuse_ratio'] * 100:.2f}%"
        )
        print(
            f"  logit parity max_abs_diff={parity.get('max_abs_diff', 0.0):.5f} | "
            f"top1_match={parity.get('top1_match_rate', 0.0) * 100:.2f}%"
        )
    return 0


def _dispatch_pyautogui(step: Any, screen_w: int, screen_h: int) -> None:
    import pyautogui  # type: ignore[import-not-found]

    atype = step.action_type
    if atype in ("click", "double_click", "right_click", "middle_click", "move"):
        px = int(round(float(step.x or 0.5) * screen_w))
        py = int(round(float(step.y or 0.5) * screen_h))
        if atype == "click":
            pyautogui.click(px, py)
        elif atype == "double_click":
            pyautogui.doubleClick(px, py)
        elif atype == "right_click":
            pyautogui.rightClick(px, py)
        elif atype == "middle_click":
            pyautogui.middleClick(px, py)
        else:
            pyautogui.moveTo(px, py)
    elif atype == "drag":
        sx = int(round(float(step.x or 0.0) * screen_w))
        sy = int(round(float(step.y or 0.0) * screen_h))
        ex = int(round(float(step.end_x or 0.0) * screen_w))
        ey = int(round(float(step.end_y or 0.0) * screen_h))
        pyautogui.moveTo(sx, sy)
        pyautogui.dragTo(ex, ey, duration=0.2)
    elif atype == "scroll":
        px = int(round(float(step.x or 0.5) * screen_w))
        py = int(round(float(step.y or 0.5) * screen_h))
        pyautogui.moveTo(px, py)
        pyautogui.scroll(int(step.params.get("dy", -300)))
    elif atype == "type":
        pyautogui.write(str(step.params.get("text", "")), interval=0.01)
    elif atype == "key":
        pyautogui.press(str(step.params.get("key", "enter")))
    elif atype == "hotkey":
        keys = step.params.get("keys", [])
        if isinstance(keys, str):
            keys = keys.split("+")
        if keys:
            pyautogui.hotkey(*[str(k).lower() for k in keys])
    elif atype == "click_and_type":
        px = int(round(float(step.x or 0.5) * screen_w))
        py = int(round(float(step.y or 0.5) * screen_h))
        pyautogui.click(px, py)
        pyautogui.write(str(step.params.get("text", "")), interval=0.01)


def _cmd_live(args: argparse.Namespace) -> int:
    do_execute = bool(args.execute)

    mss_mod = None
    cv2_mod = None
    if args.source == "screen":
        try:
            import mss  # type: ignore[import-not-found]
            mss_mod = mss
        except ImportError:
            print(
                'Screen capture requires optional desktop dependencies. Install with:\n  pip install "skydive[desktop]"',
                file=sys.stderr,
            )
            return 2
    else:
        try:
            import cv2  # type: ignore[import-not-found]
            cv2_mod = cv2
        except ImportError:
            print(
                "Webcam capture requires OpenCV. Install with:\n  pip install opencv-python",
                file=sys.stderr,
            )
            return 2

    if do_execute:
        try:
            import pyautogui  # type: ignore[import-not-found]  # noqa: F401
        except ImportError:
            print(
                'OS action dispatch (--execute) requires pyautogui. Install with:\n  pip install "skydive[desktop]"',
                file=sys.stderr,
            )
            return 2

    from PIL import Image
    from skydive.session import SkyDuplex

    agent = SkyDuplex.from_pretrained(
        args.model,
        base_model=args.base_model,
        device=args.device,
        dtype=args.dtype,
        reasoning_effort=args.effort,
    )

    mode = "gui" if args.source == "screen" else "video"
    exec_label = "EXECUTE (live OS input)" if do_execute else "DRY-RUN (no OS input)"
    print(f"SkyDuplex live [{exec_label}] | source={args.source} | fps={args.fps:g}")
    print(f"Goal: {args.goal}\nPress Ctrl+C to stop.", flush=True)

    period_s = 1.0 / max(float(args.fps), 1e-3)
    sct = mss_mod.mss() if mss_mod is not None else None
    cap = cv2_mod.VideoCapture(0) if cv2_mod is not None else None

    def _grab() -> tuple[Any, int, int]:
        if sct is not None:
            mon = sct.monitors[1]
            shot = sct.grab(mon)
            img = Image.frombytes("RGB", shot.size, shot.rgb)
            return img, int(mon["width"]), int(mon["height"])
        assert cap is not None
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError("Failed to read frame from webcam device 0.")
        rgb = bgr[:, :, ::-1]
        img = Image.fromarray(rgb, mode="RGB")
        return img, img.width, img.height

    try:
        with agent.session(goal=args.goal, mode=mode, fps=args.fps, reasoning_effort=args.effort) as sess:
            step_idx = 0
            while args.max_steps <= 0 or step_idx < args.max_steps:
                t_loop = time.monotonic()
                frame, sw, sh = _grab()
                res = sess.step(frame)
                step_idx += 1

                if res.action is not None:
                    if do_execute:
                        time.sleep(0.017)
                        fresh, sw, sh = _grab()
                        gdec = sess.verify_and_ack(res.action, fresh)
                        if gdec.dispatched:
                            print(f"[{res.timestamp_sec:6.1f}s] ACT  {res.action_text}", flush=True)
                            _dispatch_pyautogui(res.action, sw, sh)
                        else:
                            print(f"[{res.timestamp_sec:6.1f}s] GUARD {gdec.ack_text}", flush=True)
                    else:
                        print(f"[{res.timestamp_sec:6.1f}s] [DRY-RUN] {res.action_text}", flush=True)
                elif res.mode not in ("wait", "sleep") and res.text:
                    print(f"[{res.timestamp_sec:6.1f}s] ({res.mode}) {res.text}", flush=True)

                sleep_s = period_s - (time.monotonic() - t_loop)
                if sleep_s > 0:
                    time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        if sct is not None:
            sct.close()
        if cap is not None:
            cap.release()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ``skyduplex`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="skyduplex",
        description="SkyDuplex real-time full-duplex multimodal streaming CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. image
    p_img = sub.add_parser("image", help="Predict a GUI action for a single screenshot image.")
    _add_model_args(p_img)
    p_img.add_argument("--image", required=True, help="Path to input PNG/JPEG screenshot.")
    p_img.add_argument("--goal", required=True, help="User instruction or goal.")
    p_img.add_argument("--effort", choices=EFFORT_CHOICES, default=None, help="Optional Qwen4-native reasoning effort (forbidden on Qwen3.5).")
    p_img.add_argument("--save-overlay", default=None, help="Save crosshair + label overlay PNG to this path.")
    p_img.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    p_img.set_defaults(func=_cmd_image)

    # 2. video
    p_vid = sub.add_parser("video", help="Watch a video stream proactively at a fixed FPS.")
    _add_model_args(p_vid)
    p_vid.add_argument("--video", required=True, help="Path to input video file (e.g. MP4).")
    p_vid.add_argument("--prompt", required=True, help="Monitoring prompt or question.")
    p_vid.add_argument("--fps", type=float, default=2.0, help="Sampling rate in frames per second (default: 2.0).")
    p_vid.add_argument("--max-duration", type=float, default=None, help="Optional max duration in seconds.")
    p_vid.add_argument("--effort", choices=EFFORT_CHOICES, default=None, help="Optional reasoning effort.")
    p_vid.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    p_vid.set_defaults(func=_cmd_video)

    # 3. sandbox
    p_sbx = sub.add_parser("sandbox", help="Run a closed-loop agent inside a built-in Playwright sandbox app.")
    _add_model_args(p_sbx)
    p_sbx.add_argument("--app", choices=SANDBOX_APP_CHOICES, default="file_manager", help="Sandbox web app.")
    p_sbx.add_argument("--task", default=None, help="Optional task template ID (defaults to first task for --app).")
    p_sbx.add_argument("--max-ticks", type=int, default=24, help="Maximum streaming ticks (default: 24).")
    p_sbx.add_argument("--effort", choices=EFFORT_CHOICES, default=None, help="Optional reasoning effort.")
    mode_grp = p_sbx.add_mutually_exclusive_group()
    mode_grp.add_argument("--headless", dest="headless", action="store_true", default=True, help="Run Chromium headless (default).")
    mode_grp.add_argument("--headed", dest="headless", action="store_false", help="Show Chromium browser window.")
    p_sbx.set_defaults(func=_cmd_sandbox)

    # 4. bench
    p_bench = sub.add_parser("bench", help="Benchmark streaming latency, compaction SLA, and incremental logit parity.")
    _add_model_args(p_bench)
    p_bench.add_argument("--ticks", type=int, default=200, help="Number of streaming ticks to benchmark (default: 200).")
    p_bench.add_argument("--context-window", type=int, default=16384, help="Compaction context window (default: 16384).")
    p_bench.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    p_bench.set_defaults(func=_cmd_bench)

    # 5. export (delegates directly to skydive.export.main)
    sub.add_parser(
        "export",
        add_help=False,
        help="Export and verify a standalone Hugging Face / ModelScope checkpoint.",
    )

    # 6. export-gguf (delegates directly to skydive.export_gguf.main)
    sub.add_parser(
        "export-gguf",
        add_help=False,
        help="Export a standalone HF checkpoint to GGUF + mmproj + Ollama Modelfile via llama.cpp.",
    )

    # 7. serve (delegates directly to skydive.server.ws_server.main)
    sub.add_parser(
        "serve",
        add_help=False,
        help="Run the WebSocket streaming inference server (transformers StatefulSessionRunner or SGLang).",
    )

    # 8. mac (delegates directly to skydive.mac.client.main — zero torch required!)
    sub.add_parser(
        "mac",
        add_help=False,
        help="Unified lightweight macOS desktop client (WS / local GGUF llama-server / Ollama / MPS).",
    )

    # 8b. console (= mac --console; opens the settings window first when nothing is configured)
    sub.add_parser(
        "console",
        add_help=False,
        help="Resident macOS console (same as `mac --console`); first run opens the settings window.",
    )

    # 9. live
    p_live = sub.add_parser("live", help="Run a live streaming loop over desktop screen or webcam.")
    _add_model_args(p_live)
    p_live.add_argument("--source", choices=("screen", "webcam"), default="screen", help="Input source (default: screen).")
    p_live.add_argument("--goal", required=True, help="User goal or monitoring prompt.")
    p_live.add_argument("--fps", type=float, default=2.0, help="Capture FPS (default: 2.0).")
    p_live.add_argument("--effort", choices=EFFORT_CHOICES, default=None, help="Optional reasoning effort.")
    p_live.add_argument("--max-steps", type=int, default=0, help="Optional step cap (0 = run until Ctrl+C).")
    p_live.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Log proposed actions without dispatching OS input (default: True).",
    )
    p_live.add_argument(
        "--execute",
        action="store_true",
        default=False,
        help="Opt in to dispatch guard-approved actions via pyautogui.",
    )
    p_live.set_defaults(func=_cmd_live)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for ``skyduplex`` and ``skydive`` console scripts."""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if raw_args:
        cmd = raw_args[0]
        if cmd == "export":
            from skydive.export import main as export_main

            ret = export_main(raw_args[1:])
            return int(ret) if isinstance(ret, int) else 0
        if cmd == "export-gguf":
            from skydive.export_gguf import main as export_gguf_main

            ret = export_gguf_main(raw_args[1:])
            return int(ret) if isinstance(ret, int) else 0
        if cmd == "serve":
            from skydive.server.ws_server import main as serve_main

            ret = serve_main(raw_args[1:])
            return int(ret) if isinstance(ret, int) else 0
        if cmd == "mac":
            from skydive.mac.client import main as mac_main

            ret = mac_main(raw_args[1:])
            return int(ret) if isinstance(ret, int) else 0
        if cmd == "console":
            from skydive.mac.client import main as mac_main

            ret = mac_main(["--console", *raw_args[1:]])
            return int(ret) if isinstance(ret, int) else 0

    parser = build_parser()
    args = parser.parse_args(raw_args)
    try:
        return int(args.func(args))
    except ImportError as exc:
        missing_name = getattr(exc, "name", "") or str(exc)
        if any(k in missing_name for k in ("torch", "transformers", "accelerate")):
            print(
                f"Local PyTorch inference requires the inference extra ({exc}). Install with:\n"
                '  pip install "skydive[inference]"',
                file=sys.stderr,
            )
            return 2
        raise


if __name__ == "__main__":
    raise SystemExit(main())
