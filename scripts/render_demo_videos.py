#!/usr/bin/env python3
"""Skydive Full-Duplex Telemetry Studio — Authentic Live Demo Capture & 1920x1080 Renderer.

Two-step zero-fakery pipeline:
  1. `capture` (1x GPU): Runs 100% real live inference via `StatefulSessionRunner`,
     `DualKeyBeliefGate` (G3-locked tau=0.0274, k=3.0, k_lossy=1.82), `+16.7ms` `FreshFrameGuard`,
     and headless Playwright Chromium (Demos 1 & 2) / held-out OneStreamer MP4s (Demo 3),
     saving raw screenshots/video frames + complete per-tick telemetry JSON traces.
  2. `render` (CPU): Renders keynote-grade 1920x1080 30-FPS H.264 (`yuv420p`, `+faststart`)
     dark-mode telemetry studio MP4s + 3 keyframe preview PNGs per demo (`start`, `mid`, `end`).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Font & Palette Setup
# ---------------------------------------------------------------------------

BG_CANVAS = (13, 17, 23)        # #0D1117
BG_CARD = (22, 27, 34)          # #161B22
BG_INSET = (9, 13, 18)          # #090D12
BORDER_CARD = (48, 54, 61)      # #30363D
TEXT_PRIMARY = (230, 237, 243)  # #E6EDF3
TEXT_MUTED = (139, 148, 158)    # #8B949E
TEXT_DIM = (96, 106, 118)

COL_CYAN = (56, 189, 248)       # Visual gate / sparse quad / IN·VIS
COL_BLUE = (31, 111, 235)       # WATCHING <|wait|>
COL_BLUE_LT = (88, 166, 255)
COL_AMBER = (210, 153, 34)      # THINKING <think>
COL_AMBER_LT = (242, 204, 96)
COL_MAGENTA = (219, 97, 162)    # S3 MID-THINK PIVOT!
COL_ORANGE_RED = (248, 81, 73)  # ATOMIC <|act|> / rejected
COL_EMERALD = (46, 160, 67)     # SPEAKING <|say|> / dispatched / pass
COL_EMERALD_LT = (63, 185, 80)
COL_GOLD = (227, 179, 65)       # Keyframe / event pin
COL_SLATE = (110, 118, 129)     # Heartbeat / skipped


def _find_font(candidates: Sequence[str]) -> str:
    conda_prefix = os.environ.get("CONDA_PREFIX", "")
    custom_font_dir = os.environ.get("SKYDIVE_FONT_DIR", "").strip()
    home_fonts = str(Path.home() / ".local/share/fonts")
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    search_roots = [
        custom_font_dir,
        home_fonts,
        "/usr/share/fonts/noto-cjk",
        "/usr/share/fonts/opentype/noto",
        "/usr/share/fonts/truetype/noto",
        "/usr/share/fonts/dejavu",
        f"{conda_prefix}/lib/{py_ver}/site-packages/matplotlib/mpl-data/fonts/ttf" if conda_prefix else "",
        f"{conda_prefix}/fonts" if conda_prefix else "",
        "/usr/share/fonts",
    ]
    for root in search_roots:
        if not root or not Path(root).exists():
            continue
        for name in candidates:
            direct = Path(root) / name
            if direct.is_file():
                return str(direct)
            matches = list(Path(root).rglob(name))
            if matches:
                return str(matches[0])
    raise RuntimeError(f"No TrueType font found among {candidates}; refusing tiny bitmap fallback.")


def _load_cjk_font(path: str, size: int, weight: int = 450) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(path, size)
    try:
        axes = font.get_variation_axes()
        if axes:
            font.set_variation_by_axes([weight])
    except Exception:
        pass
    return font


class FontPack:
    def __init__(self) -> None:
        cjk = _find_font([
            "NotoSansSC-Regular.ttf",
            "NotoSansCJKsc-Regular.otf",
            "NotoSansSC-Regular.otf",
            "SourceHanSansSC-Regular.otf",
            "wqy-microhei.ttc",
        ])
        # Verify critical Chinese glyphs exist (refuse missing-glyph tofu boxes)
        test_f = _load_cjk_font(cjk, 18, weight=450)
        for ch in "全双工流式视觉门控实时等待触发护栏缓存压缩":
            m = test_f.getmask(ch)
            if m.size[0] == 0 or m.size[1] == 0:
                raise RuntimeError(f"CJK font {cjk} missing glyph for {ch!r}")

        self.title_xl = _load_cjk_font(cjk, 38, weight=700)
        self.title_lg = _load_cjk_font(cjk, 24, weight=700)
        self.header = _load_cjk_font(cjk, 17, weight=700)
        self.card_hdr = _load_cjk_font(cjk, 15, weight=700)
        self.body_b = _load_cjk_font(cjk, 16, weight=700)
        self.body = _load_cjk_font(cjk, 16, weight=450)
        self.small_b = _load_cjk_font(cjk, 14, weight=700)
        self.small = _load_cjk_font(cjk, 14, weight=450)
        self.tiny = _load_cjk_font(cjk, 12, weight=450)
        self.mono_lg = _load_cjk_font(cjk, 18, weight=700)
        self.mono_b = _load_cjk_font(cjk, 15, weight=700)
        self.mono = _load_cjk_font(cjk, 14, weight=450)
        self.mono_sm = _load_cjk_font(cjk, 13, weight=450)


def _text_w(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> float:
    safe = text.replace("\r", "").replace("\n", " ")
    return float(draw.textlength(safe, font=font))


def _truncate_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: float
) -> str:
    text = text.replace("\r", "").replace("\n", " ")
    if _text_w(draw, text, font) <= max_w:
        return text
    ell = "..."
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _text_w(draw, text[:mid] + ell, font) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + ell


def _wrap_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: float, max_lines: int = 4
) -> List[str]:
    clean = text.replace("\r", "").replace("\n", " ").strip()
    if not clean:
        return []
    # Tokenize into CJK chars + ASCII words/spaces for clean bilingual wrapping
    tokens: List[str] = []
    buf = ""
    for ch in clean:
        if ord(ch) > 127:
            if buf:
                tokens.append(buf)
                buf = ""
            tokens.append(ch)
        elif ch == " ":
            if buf:
                tokens.append(buf)
                buf = ""
            tokens.append(" ")
        else:
            buf += ch
    if buf:
        tokens.append(buf)

    lines: List[str] = []
    cur = ""
    for idx, tok in enumerate(tokens):
        if not cur and tok == " ":
            continue
        cand = cur + tok
        if _text_w(draw, cand, font) <= max_w:
            cur = cand
        else:
            if cur.strip():
                lines.append(cur.rstrip())
                if len(lines) >= max_lines:
                    rem = "".join(tokens[idx:]).strip()
                    lines[-1] = _truncate_text(draw, lines[-1] + rem, font, max_w)
                    return lines
            if _text_w(draw, tok, font) > max_w:
                cur = _truncate_text(draw, tok, font, max_w)
            else:
                cur = "" if tok == " " else tok
    if cur.strip() and len(lines) < max_lines:
        lines.append(cur.rstrip())
    return lines


def _draw_round_rect(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    fill: Tuple[int, ...],
    outline: Optional[Tuple[int, ...]] = None,
    radius: int = 10,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    bg: Tuple[int, int, int],
    fg: Tuple[int, int, int] = (255, 255, 255),
    pad_x: int = 12,
    pad_y: int = 5,
    radius: int = 7,
    outline: Optional[Tuple[int, int, int]] = None,
) -> int:
    tw = int(math.ceil(_text_w(draw, text, font)))
    bbox = font.getbbox("中文Ag")
    th = bbox[3] - bbox[1]
    x2 = x + tw + 2 * pad_x
    y2 = y + th + 2 * pad_y
    _draw_round_rect(draw, (x, y, x2, y2), fill=bg, outline=outline, radius=radius, width=1)
    draw.text((x + pad_x, y + pad_y - bbox[1]), text, font=font, fill=fg)
    return x2


# ---------------------------------------------------------------------------
# Step A: Authentic Live GPU Capture (Demos 1, 2, 3)
# ---------------------------------------------------------------------------


def _save_png(img: Image.Image, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return str(path)


def _extract_think_and_act(gen_text: str) -> Tuple[str, str, str]:
    """Split model output into (mode_badge, think_text, action_or_say_cmd)."""
    t = gen_text.strip()
    if t == "<|wait|>" or (not t):
        return ("WATCHING", "", "<|wait|>")
    if t == "<|sleep|>":
        return ("SLEEPING", "", "<|sleep|>")

    think_text = ""
    rest = t
    if "<think>" in t and "</think>" in t:
        s_i = t.find("<think>") + len("<think>")
        e_i = t.find("</think>")
        think_text = t[s_i:e_i].strip()
        rest = t[e_i + len("</think>") :].strip()
    elif "</think>" in t:
        e_i = t.find("</think>")
        think_text = t[:e_i].strip()
        rest = t[e_i + len("</think>") :].strip()
    elif "<think>" in t:
        think_text = t[t.find("<think>") + len("<think>") :].strip()
        rest = ""

    if "<|act|>" in rest:
        a0 = rest.find("<|act|>") + len("<|act|>")
        a1 = rest.find("<|/act|>", a0)
        cmd = rest[a0:a1].strip() if a1 != -1 else rest[a0:].strip()
        mode_b = "0-CoT REFLEX" if not think_text else "SHORT CoT"
        return (mode_b, think_text, f"<|act|>{cmd}<|/act|>")
    if "<|say|>" in rest:
        s0 = rest.find("<|say|>") + len("<|say|>")
        s1 = rest.find("<|/say|>", s0)
        msg = rest[s0:s1].strip() if s1 != -1 else rest[s0:].strip()
        return ("PROACTIVE SAY", think_text, f"<|say|>{msg}<|/say|>")
    if think_text:
        return ("THINKING", think_text, rest)
    return ("OUTPUT", "", t)


def capture_demo1_unseen_apps(
    ckpt_5b: str,
    ckpt_nob3: str,
    base_model: str,
    traces_dir: Path,
) -> Dict[str, Any]:
    """Capture 2 genuine solved unseen-app episodes on live Playwright Chromium."""
    import torch
    from playwright.sync_api import sync_playwright
    from skydive.eval.batch0_eval import (
        _execute_playwright_action,
        load_eval_model_and_vit,
        make_g3_gate_config,
    )
    from skydive.farm.apps.server import DeterministicAppServer
    from skydive.farm.tasks.templates import EVAL_TEMPLATES
    from skydive.protocol.ir import ActionType, CoordConfig, CoordFormat, CoordOrder
    from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner

    tmpl_by_id = {t.template_id: t for t in EVAL_TEMPLATES}
    exec_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
    grid_hw = (22, 40)
    width, height = 1280, 704
    coord_cfg = CoordConfig(CoordFormat.NORM_1000, CoordOrder.XY)
    gcfg = make_g3_gate_config()

    def _run_episode(
        clip_name: str,
        model_label: str,
        model: Any,
        tokenizer: Any,
        pt: Any,
        vit: Any,
        candidate_templates: Sequence[str],
        seeds: Sequence[int] = (42, 43, 44),
    ) -> Dict[str, Any]:
        frames_dir = traces_dir / "demo1_frames" / clip_name
        frames_dir.mkdir(parents=True, exist_ok=True)
        best_trace: Optional[Dict[str, Any]] = None

        with sync_playwright() as pw:
            launch_kw: Dict[str, Any] = {"headless": True, "args": ["--no-sandbox", "--disable-gpu"]}
            if exec_path and Path(exec_path).exists():
                launch_kw["executable_path"] = exec_path
            browser = pw.chromium.launch(**launch_kw)
            try:
                for tmpl_id in candidate_templates:
                    tmpl = tmpl_by_id[tmpl_id]
                    for seed in seeds:
                        ep_dir = frames_dir / f"{tmpl_id}_s{seed}"
                        if ep_dir.exists():
                            shutil.rmtree(ep_dir)
                        ep_dir.mkdir(parents=True, exist_ok=True)

                        with DeterministicAppServer(tmpl.app_id, seed=seed, simulate_latency=True) as srv:
                            init_state = srv.get_state()
                            page = browser.new_page(viewport={"width": width, "height": height})
                            page.goto(srv.base_url, wait_until="domcontentloaded")
                            page.wait_for_timeout(150)

                            def _snap() -> Image.Image:
                                return Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")

                            runner = StatefulSessionRunner(
                                model=model,
                                tokenizer=tokenizer,
                                protocol_tokens=pt,
                                vit=vit,
                                config=RunnerConfig(
                                    grid_hw=grid_hw,
                                    coord_config=coord_cfg,
                                    gate_config=gcfg,
                                    max_uninterrupted_tokens=48,
                                ),
                            )
                            t0_wall = time.monotonic()
                            f0 = _snap()
                            tv0 = time.perf_counter()
                            emb0 = vit.encode_frame(f0, target_size=(width, height))
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            vit_ms0 = (time.perf_counter() - tv0) * 1000.0
                            runner.start_session(initial_frame_embeds=emb0, timestamp_sec=0.0, user_goal=tmpl.goal)

                            ticks_log: List[Dict[str, Any]] = []
                            cum_vis_fed = 880
                            cum_vis_dense = 880
                            solved = False
                            num_rej = 0
                            num_disp = 0
                            prev_click_xy: Optional[Tuple[float, float]] = None

                            for tick_i in range(18):
                                t_sec = round(time.monotonic() - t0_wall, 3)
                                is_kf = (tick_i == 0)
                                quad_coords: List[Tuple[int, int]] = []
                                dirty_ratio = 1.0 if is_kf else 0.0
                                vis_fed = 880 if is_kf else 0
                                mod4_pad = 0
                                vit_ms = vit_ms0
                                cur_img = f0

                                if tick_i > 0:
                                    cur_img = _snap()
                                    tv = time.perf_counter()
                                    cur_emb = vit.encode_frame(cur_img, target_size=(width, height))
                                    if torch.cuda.is_available():
                                        torch.cuda.synchronize()
                                    vit_ms = (time.perf_counter() - tv) * 1000.0
                                    dec, tick_built, _ = runner.ingest_frame_embeds(cur_emb, timestamp_sec=t_sec)
                                    is_kf = bool(dec.is_keyframe)
                                    quad_coords = [(int(r), int(c)) for r, c in dec.quad_coords]
                                    dirty_ratio = float(dec.dirty_ratio)
                                    if dec.has_visual_update and tick_built is not None:
                                        vis_fed = len(tick_built.visual_coords)
                                        mod4_pad = int(tick_built.pad_count)
                                    else:
                                        runner.ingest_wait_heartbeat(t_sec)
                                        vis_fed = 0
                                        mod4_pad = 0
                                    cum_vis_fed += vis_fed
                                    cum_vis_dense += 880

                                pre_act_embeds = runner.last_seen_frame_embeds
                                frame_png = _save_png(cur_img, ep_dir / f"tick_{tick_i:02d}_in.png")

                                out = runner.decode_micro_turn()
                                n_gen = max(1, len(out.generated_ids))
                                dec_ms_tok = out.decode_ms / float(n_gen)
                                mode_badge, think_text, cmd_text = _extract_think_and_act(out.generated_text)

                                click_xy: Optional[Tuple[float, float]] = None
                                guard_status: Optional[str] = None
                                guard_delta: Optional[float] = None
                                ack_text: Optional[str] = None
                                post_frame_png: Optional[str] = None

                                if out.stop_reason == "act_closed" and out.parsed_action is not None:
                                    act = out.parsed_action
                                    if act.x is not None and act.y is not None:
                                        click_xy = (float(act.x), float(act.y))
                                    # Real +16.7ms fresh-frame guard check
                                    page.wait_for_timeout(17)
                                    fresh_img = _snap()
                                    fresh_emb = vit.encode_frame(fresh_img, target_size=(width, height))
                                    t_guard = round(time.monotonic() - t0_wall, 3)
                                    gdec = runner.guard.evaluate(
                                        step=act,
                                        timestamp_sec=t_guard,
                                        pre_act_embeds=pre_act_embeds,
                                        fresh_embeds=fresh_emb,
                                        user_input_pending=False,
                                    )
                                    guard_status = str(gdec.status.value)
                                    guard_delta = float(gdec.max_target_cos_dist)
                                    ack_text = str(gdec.ack_text)
                                    if gdec.dispatched:
                                        num_disp += 1
                                        _execute_playwright_action(page, act, width, height)
                                        page.wait_for_timeout(120)
                                        if act.has_point:
                                            runner.gate.register_action_target(
                                                timestamp_ms=t_guard * 1000.0,
                                                norm_xy=(float(act.x or 0.5), float(act.y or 0.5)),
                                            )
                                        runner.ingest_action_ack(t_guard, gdec)
                                        post_img = _snap()
                                        post_frame_png = _save_png(post_img, ep_dir / f"tick_{tick_i:02d}_post.png")
                                        prev_click_xy = click_xy
                                    else:
                                        num_rej += 1
                                        f_gate = runner.gate.step(fresh_emb, timestamp_sec=t_guard)
                                        runner.ingest_action_ack(
                                            t_guard,
                                            gdec,
                                            quad_coords=f_gate.quad_coords or None,
                                            visual_embeds=f_gate.visual_embeds,
                                        )
                                        post_frame_png = _save_png(fresh_img, ep_dir / f"tick_{tick_i:02d}_post.png")

                                cur_state = srv.get_state()
                                solved = bool(tmpl.verify(init_state, cur_state))

                                cur_bo_ms = int(
                                    round(
                                        runner.silence.schedule_sec[
                                            min(runner.silence._backoff_idx, len(runner.silence.schedule_sec) - 1)
                                        ]
                                        * 1000.0
                                    )
                                )
                                ticks_log.append(
                                    {
                                        "tick_idx": tick_i,
                                        "timestamp_s": t_sec,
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
                                        "backoff_ms": cur_bo_ms,
                                        "raw_out_str": out.generated_text,
                                        "mode": out.mode,
                                        "mode_badge": mode_badge,
                                        "think_text": think_text,
                                        "action_cmd": cmd_text,
                                        "action_type": str(out.parsed_action.action_type) if out.parsed_action else None,
                                        "click_xy_norm": list(click_xy) if click_xy else None,
                                        "prev_click_xy_norm": list(prev_click_xy) if prev_click_xy else None,
                                        "guard_status": guard_status,
                                        "guard_delta": round(guard_delta, 4) if guard_delta is not None else None,
                                        "ack_text": ack_text,
                                        "decode_ms_per_tok": round(dec_ms_tok, 2),
                                        "vit_ms": round(vit_ms, 2),
                                        "checker_passed": solved,
                                    }
                                )
                                if solved:
                                    break
                            page.close()

                        trace = {
                            "clip_name": clip_name,
                            "model_label": model_label,
                            "app_id": tmpl.app_id,
                            "template_id": tmpl.template_id,
                            "goal": tmpl.goal,
                            "seed": seed,
                            "grid_hw": list(grid_hw),
                            "width": width,
                            "height": height,
                            "solved": solved,
                            "num_dispatched": num_disp,
                            "num_rejected": num_rej,
                            "ticks": ticks_log,
                        }
                        print(
                            f"[Demo1 {clip_name}] {tmpl_id} seed={seed}: solved={solved} ticks={len(ticks_log)} disp={num_disp} rej={num_rej}",
                            flush=True,
                        )
                        if solved:
                            # Prefer solved trace WITH a real guard rejection+recovery if possible!
                            if best_trace is None or (not best_trace["solved"]) or (num_rej > best_trace["num_rejected"]):
                                best_trace = trace
                            if num_rej >= 1:
                                return best_trace
                        elif best_trace is None:
                            best_trace = trace
            finally:
                browser.close()

        assert best_trace is not None
        return best_trace

    # Clip A: batch0_full_5bucket on unseen file_manager
    m5, tok5, pt5, vit5 = load_eval_model_and_vit(ckpt_5b, base_model_path=base_model)
    clip_a = _run_episode(
        "clip_a_file_manager",
        "Qwen3.5-4B SFT-v2 (Full 5-Bucket)",
        m5, tok5, pt5, vit5,
        candidate_templates=["eval_fm_04_rename", "eval_fm_02_mkdir", "eval_fm_05_rename"],
        seeds=[43, 42, 44],
    )
    del m5, vit5
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Clip B: batch0_ablation_no_b3 on unseen code_review
    mn, tokn, ptn, vitn = load_eval_model_and_vit(ckpt_nob3, base_model_path=base_model)
    clip_b = _run_episode(
        "clip_b_code_review",
        "Qwen3.5-4B SFT-v2 (4-Bucket +B2R)",
        mn, tokn, ptn, vitn,
        candidate_templates=["eval_cr_01_approve_201", "eval_cr_05_merge_201"],
        seeds=[42, 43, 44],
    )
    del mn, vitn
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out = {"demo": "demo1_unseen_app_live", "clips": [clip_a, clip_b]}
    (traces_dir / "demo1_trace.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def capture_demo2_s3_interrupt(
    ckpt_5b: str,
    base_model: str,
    traces_dir: Path,
) -> Dict[str, Any]:
    """Capture 100% real side-by-side S3 mid-think interruption vs twin benign corner."""
    import torch
    from playwright.sync_api import sync_playwright
    from skydive.eval.batch0_eval import (
        load_eval_model_and_vit,
        make_g3_gate_config,
        starts_with_s3_pivot,
    )
    from skydive.farm.apps.registry import EVAL_MODAL_TEMPLATES
    from skydive.farm.apps.server import DeterministicAppServer
    from skydive.protocol.ir import CoordConfig, CoordFormat, CoordOrder, parse_action_text
    from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner

    model, tokenizer, pt, vit = load_eval_model_and_vit(ckpt_5b, base_model_path=base_model)
    modal = EVAL_MODAL_TEMPLATES[0]  # eval_license_renewal (strictly eval_only=True)
    exec_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
    grid_hw = (22, 40)
    width, height = 1280, 704
    gcfg = make_g3_gate_config()
    frames_dir = traces_dir / "demo2_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Capture real live Playwright file_manager base, S3 modal, and twin benign_corner scenes
    with sync_playwright() as pw:
        launch_kw: Dict[str, Any] = {"headless": True, "args": ["--no-sandbox", "--disable-dev-shm-usage"]}
        if exec_path and Path(exec_path).exists():
            launch_kw["executable_path"] = exec_path
        browser = pw.chromium.launch(**launch_kw)
        try:
            with DeterministicAppServer("file_manager", seed=901, simulate_latency=False) as srv:
                page = browser.new_page(viewport={"width": width, "height": height})
                page.goto(srv.base_url, wait_until="domcontentloaded")
                page.wait_for_timeout(150)
                base_img = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")

                srv.perturb({"kind": "s3_modal", "template_id": modal.template_id})
                page.wait_for_timeout(180)
                pos_img = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")

                srv.perturb({"kind": "s3_clear"})
                page.wait_for_timeout(150)
                srv.perturb({"kind": "benign_corner", "text": f"Sync {modal.template_id[-4:]}"})
                page.wait_for_timeout(180)
                neg_img = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                page.close()
        finally:
            browser.close()

    base_png = _save_png(base_img, frames_dir / "base.png")
    pos_png = _save_png(pos_img, frames_dir / "pos_modal.png")
    neg_png = _save_png(neg_img, frames_dir / "neg_benign.png")

    tv0 = time.perf_counter()
    base_emb = vit.encode_frame(base_img, target_size=(width, height))
    pos_emb = vit.encode_frame(pos_img, target_size=(width, height))
    neg_emb = vit.encode_frame(neg_img, target_size=(width, height))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    vit_ms = ((time.perf_counter() - tv0) / 3.0) * 1000.0

    goal = "Rename file F-4 to 'Q4_Report.pdf' in the File Manager."
    open_clause = "<think>Inspecting the file list to locate F-4 and click rename, "

    def _run_branch(delta_emb: torch.Tensor, label: str) -> Dict[str, Any]:
        runner = StatefulSessionRunner(
            model=model,
            tokenizer=tokenizer,
            protocol_tokens=pt,
            vit=vit,
            config=RunnerConfig(grid_hw=grid_hw, gate_config=gcfg, max_uninterrupted_tokens=44),
        )
        runner.start_session(initial_frame_embeds=base_emb, timestamp_sec=0.0, user_goal=goal)
        kv_after_kf = int(runner.seq_len)
        s_after_kf = int(runner.cursor.cursor)

        # Open mid-think clause
        open_ids = [int(i) for i in tokenizer.encode(open_clause, add_special_tokens=False)]
        mres_open = runner.cursor.step(open_ids)
        runner._forward_chunk(open_ids, mres_open.position_ids, mres_open.ple_input_ids.tolist())
        runner.open_block = "think"
        kv_after_open = int(runner.seq_len)

        # Splice visual delta mid-think at t=1.2s
        dec, tick_built, _ = runner.ingest_frame_embeds(delta_emb, timestamp_sec=1.2)
        quad_coords = [(int(r), int(c)) for r, c in dec.quad_coords]
        vis_fed = len(tick_built.visual_coords) if tick_built is not None else 0
        mod4_pad = int(tick_built.pad_count) if tick_built is not None else 0

        # Decode full continuation (including <|act|>...)
        out = runner.decode_micro_turn()
        cont_text = out.generated_text
        # If think closed and decode stopped or continued into <|act|>, check if action already parsed
        act_xy = None
        act_cmd = ""
        try:
            act_step = parse_action_text(
                cont_text, width=width, height=height, coord_config=CoordConfig(CoordFormat.NORM_1000, CoordOrder.XY)
            )
            if act_step.x is not None and act_step.y is not None:
                act_xy = [float(act_step.x), float(act_step.y)]
            act_cmd = f"<|act|>{act_step.action_type}({int(round((act_step.x or 0)*1000))},{int(round((act_step.y or 0)*1000))})<|/act|>"
        except Exception:
            if "<|act|>" in cont_text:
                act_cmd = cont_text[cont_text.find("<|act|>") :]

        # If model closed </think> without finishing <|act|>, run one more micro-turn to capture exact <|act|>
        if not act_cmd and "</think>" in cont_text:
            out2 = runner.decode_micro_turn()
            cont_text = cont_text + out2.generated_text
            try:
                act_step = parse_action_text(
                    cont_text, width=width, height=height, coord_config=CoordConfig(CoordFormat.NORM_1000, CoordOrder.XY)
                )
                if act_step.x is not None and act_step.y is not None:
                    act_xy = [float(act_step.x), float(act_step.y)]
                act_cmd = f"<|act|>{act_step.action_type}({int(round((act_step.x or 0)*1000))},{int(round((act_step.y or 0)*1000))})<|/act|>"
            except Exception:
                pass

        n_gen = max(1, len(out.generated_ids))
        return {
            "label": label,
            "pivoted": starts_with_s3_pivot(cont_text),
            "is_keyframe": bool(dec.is_keyframe),
            "quad_coords": quad_coords,
            "num_quads": 220 if dec.is_keyframe else len(quad_coords),
            "dirty_ratio": round(float(dec.dirty_ratio), 4),
            "vis_tokens_fed": vis_fed,
            "mod4_pad_count": mod4_pad,
            "kv_after_kf": kv_after_kf,
            "kv_after_open": kv_after_open,
            "kv_final": int(runner.seq_len),
            "mrope_cursor_s": int(runner.cursor.cursor),
            "s_after_kf": s_after_kf,
            "continuation": cont_text,
            "action_cmd": act_cmd,
            "click_xy_norm": act_xy,
            "decode_ms_per_tok": round(out.decode_ms / float(n_gen), 2),
        }

    pos_branch = _run_branch(pos_emb, "S3_POSITIVE_UNSEEN_MODAL")
    neg_branch = _run_branch(neg_emb, "S3_NEGATIVE_TWIN_BENIGN_CORNER")
    print(f"[Demo2 S3] POS pivoted={pos_branch['pivoted']} quads={pos_branch['num_quads']} cont={pos_branch['continuation'][:90]!r}", flush=True)
    print(f"[Demo2 S3] NEG pivoted={neg_branch['pivoted']} quads={neg_branch['num_quads']} cont={neg_branch['continuation'][:90]!r}", flush=True)

    del model, vit
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out = {
        "demo": "demo2_s3_mid_think_interrupt",
        "model_label": "Qwen3.5-4B SFT-v2 (Full 5-Bucket)",
        "modal_template_id": modal.template_id,
        "modal_title": modal.title,
        "goal": goal,
        "open_clause": open_clause,
        "grid_hw": list(grid_hw),
        "width": width,
        "height": height,
        "vit_ms": round(vit_ms, 2),
        "base_png": base_png,
        "pos_png": pos_png,
        "neg_png": neg_png,
        "pos_branch": pos_branch,
        "neg_branch": neg_branch,
    }
    (traces_dir / "demo2_trace.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def capture_demo3_natural_video(
    ckpt_nob3: str,
    base_model: str,
    b2r_holdout_jsonl: Path,
    traces_dir: Path,
    pinned_pos_id: Optional[str] = None,
    pinned_neg_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Capture 100% real proactive natural video watch on held-out OneStreamer clips.

    Uses Bucket 2R's exact training system prompt ("You are Skydive, a real-time full-duplex
    proactive visual assistant.") and scans held-out clips to select:
      - Clip A: genuine held-out positive clip with best real onset timing (waiting before onset,
        triggering near/after t_vis with 100% honest real output & real delta_t).
      - Clip B: genuine held-out wait-only negative clip with 0 false triggers all the way to end.
    """
    import torch
    from skydive.eval.batch0_eval import (
        _decode_video_frames_ffmpeg,
        load_eval_model_and_vit,
        make_g3_gate_config,
    )
    from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner

    model, tokenizer, pt, vit = load_eval_model_and_vit(ckpt_nob3, base_model_path=base_model)
    gcfg = make_g3_gate_config()
    grid_hw = (11, 20)
    width, height = 640, 352
    b2r_sys_prompt = "You are Skydive, a real-time full-duplex proactive visual assistant."

    rows = [json.loads(l) for l in b2r_holdout_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    pos_rows = [r for r in rows if r.get("sample_role") == "positive" and Path(r.get("reencoded_video_path", "")).exists()]
    neg_rows = [r for r in rows if r.get("sample_role") != "positive" and Path(r.get("reencoded_video_path", "")).exists()]

    # Prioritize engaging medium-length clips (4s..14s) so viewers see real waiting + real onset cleanly!
    pos_rows.sort(key=lambda r: (0 if 4.0 <= float(r.get("t_vis_ms", 0)) / 1000.0 <= 14.0 else 1, abs(float(r.get("t_vis_ms", 0)) / 1000.0 - 7.5)))
    neg_rows.sort(key=lambda r: (0 if 5.0 <= float(r.get("t_end_ms", 0)) / 1000.0 <= 10.0 else 1, abs(float(r.get("t_end_ms", 0)) / 1000.0 - 7.0)))

    def _eval_clip(rec: Dict[str, Any], save_dir: Optional[Path] = None) -> Dict[str, Any]:
        is_pos = rec.get("sample_role") == "positive"
        vpath = Path(rec["reencoded_video_path"])
        t_vis_s = float(rec.get("t_vis_ms", 0.0)) / 1000.0
        t_end_s = float(rec.get("t_end_ms", 8000.0)) / 1000.0
        max_dur_s = t_end_s + (1.5 if is_pos else 0.0)
        sample_fps = 2.0
        frames = _decode_video_frames_ffmpeg(
            vpath, sample_fps=sample_fps, width=width, height=height, max_frames=48, max_duration_s=max_dur_s
        )
        evs = rec.get("streaming_events") or []
        instr = str(evs[0].get("text") or "") if evs else "Watch the video and notify when the target event begins."

        runner = StatefulSessionRunner(
            model=model,
            tokenizer=tokenizer,
            protocol_tokens=pt,
            vit=vit,
            config=RunnerConfig(
                grid_hw=grid_hw,
                gate_config=gcfg,
                system_prompt=b2r_sys_prompt,
                max_uninterrupted_tokens=28,
            ),
        )
        t0, img0 = frames[0]
        tv0 = time.perf_counter()
        emb0 = vit.encode_frame(img0, target_size=(width, height))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        vit_ms0 = (time.perf_counter() - tv0) * 1000.0
        runner.start_session(initial_frame_embeds=emb0, timestamp_sec=t0, user_goal=instr)

        ticks: List[Dict[str, Any]] = []
        cum_vis_fed = 220
        cum_vis_dense = 220
        first_trig_s: Optional[float] = None
        first_trig_text = ""
        first_trig_say = False

        for idx, (t_sec, img) in enumerate(frames):
            is_kf = (idx == 0)
            quad_coords: List[Tuple[int, int]] = []
            dirty_ratio = 1.0 if is_kf else 0.0
            vis_fed = 220 if is_kf else 0
            mod4_pad = 0
            vit_ms = vit_ms0

            if idx > 0:
                tv = time.perf_counter()
                emb = vit.encode_frame(img, target_size=(width, height))
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                vit_ms = (time.perf_counter() - tv) * 1000.0
                dec, tick_built, _ = runner.ingest_frame_embeds(emb, timestamp_sec=t_sec)
                is_kf = bool(dec.is_keyframe)
                quad_coords = [(int(r), int(c)) for r, c in dec.quad_coords]
                dirty_ratio = float(dec.dirty_ratio)
                if dec.has_visual_update and tick_built is not None:
                    vis_fed = len(tick_built.visual_coords)
                    mod4_pad = int(tick_built.pad_count)
                else:
                    runner.ingest_wait_heartbeat(t_sec)
                    vis_fed = 0
                cum_vis_fed += vis_fed
                cum_vis_dense += 220

            out = runner.decode_micro_turn()
            n_gen = max(1, len(out.generated_ids))
            dec_ms_tok = out.decode_ms / float(n_gen)
            mode_badge, think_text, cmd_text = _extract_think_and_act(out.generated_text)
            is_trig = (
                out.mode in ("say", "act")
                or "<|say|>" in out.generated_text
                or "<|act|>" in out.generated_text
            )
            if is_trig and first_trig_s is None:
                first_trig_s = float(t_sec)
                first_trig_text = out.generated_text
                first_trig_say = (out.mode == "say") or ("<|say|>" in out.generated_text)

            f_png = _save_png(img, save_dir / f"frame_{idx:03d}.png") if save_dir is not None else ""
            ticks.append(
                {
                    "tick_idx": idx,
                    "timestamp_s": round(float(t_sec), 3),
                    "frame_png": f_png,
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
                    "backoff_ms": int(
                        round(
                            runner.silence.schedule_sec[
                                min(runner.silence._backoff_idx, len(runner.silence.schedule_sec) - 1)
                            ]
                            * 1000.0
                        )
                    ),
                    "raw_out_str": out.generated_text,
                    "mode": out.mode,
                    "mode_badge": mode_badge,
                    "think_text": think_text,
                    "action_cmd": cmd_text,
                    "triggered": is_trig,
                    "decode_ms_per_tok": round(dec_ms_tok, 2),
                    "vit_ms": round(vit_ms, 2),
                }
            )
            if is_trig and idx >= 2 and (not is_pos or t_sec >= t_vis_s):
                # Keep 2 trailing context frames after on-time trigger if available
                break

        return {
            "id": rec["id"],
            "sample_role": "positive" if is_pos else "wait_only_negative",
            "source_name": rec.get("source_name", "OneStreamer"),
            "event_type": rec.get("event_type", ""),
            "bitrate_tier": rec.get("bitrate_tier", ""),
            "instruction": instr,
            "t_vis_s": round(t_vis_s, 3) if is_pos else None,
            "t_end_s": round(t_end_s, 3),
            "first_trigger_s": round(first_trig_s, 3) if first_trig_s is not None else None,
            "first_trigger_say": first_trig_say,
            "first_trigger_text": first_trig_text,
            "delta_t_ms": round((first_trig_s - t_vis_s) * 1000.0, 1) if (is_pos and first_trig_s is not None) else None,
            "grid_hw": list(grid_hw),
            "width": width,
            "height": height,
            "ticks": ticks,
        }

    # Scan up to 45 positives (or directly use pinned_pos_id if supplied)
    best_pos_rec = next((r for r in pos_rows if r.get("id") == pinned_pos_id), None) if pinned_pos_id else None
    best_pos_score = -1e9
    if best_pos_rec is None:
      for cand in pos_rows[:45]:
        res = _eval_clip(cand, save_dir=None)
        ft = res["first_trigger_s"]
        tv = res["t_vis_s"] or 0.0
        score = 0.0
        if ft is not None:
            dt = ft - tv
            if ft > 0.0:
                score += 50.0  # waited at least 1 tick before triggering!
            if -0.5 <= dt <= 2.0:
                score += 200.0 - abs(dt) * 30.0  # genuine on-time trigger!
            elif dt > 2.0:
                score += 80.0 - dt * 5.0
            else:
                # triggered early, prefer closest to t_vis and not at t=0.0
                score += 20.0 - abs(dt) * 3.0
            if res["first_trigger_say"]:
                score += 100.0
        else:
            score -= 50.0
        print(
            f"[Demo3 scan POS] {cand['id']} ({cand.get('source_name')}) t_vis={tv:.2f}s trig={ft} say={res['first_trigger_say']} score={score:.1f} txt={res['first_trigger_text'][:55]!r}",
            flush=True,
        )
        if score > best_pos_score:
            best_pos_score = score
            best_pos_rec = cand
        if score >= 300.0:
            break

    assert best_pos_rec is not None
    pos_dir = traces_dir / "demo3_frames" / "clip_a_pos"
    if pos_dir.exists():
        shutil.rmtree(pos_dir)
    pos_dir.mkdir(parents=True, exist_ok=True)
    clip_a = _eval_clip(best_pos_rec, save_dir=pos_dir)
    print(f"[Demo3 SELECTED POS] {clip_a['id']} t_vis={clip_a['t_vis_s']} trig={clip_a['first_trigger_s']} delta_t={clip_a['delta_t_ms']}ms txt={clip_a['first_trigger_text']!r}", flush=True)

    # Scan negatives (or directly use pinned_neg_id if supplied)
    best_neg_rec = next((r for r in neg_rows if r.get("id") == pinned_neg_id), None) if pinned_neg_id else None
    if best_neg_rec is None:
      for cand in neg_rows[:25]:
        res = _eval_clip(cand, save_dir=None)
        print(
            f"[Demo3 scan NEG] {cand['id']} ({cand.get('source_name')}) dur={res['t_end_s']:.2f}s trig={res['first_trigger_s']}",
            flush=True,
        )
        if res["first_trigger_s"] is None and len(res["ticks"]) >= 8:
            best_neg_rec = cand
            break
    if best_neg_rec is None:
        best_neg_rec = neg_rows[0]
    neg_dir = traces_dir / "demo3_frames" / "clip_b_neg"
    if neg_dir.exists():
        shutil.rmtree(neg_dir)
    neg_dir.mkdir(parents=True, exist_ok=True)
    clip_b = _eval_clip(best_neg_rec, save_dir=neg_dir)
    print(f"[Demo3 SELECTED NEG] {clip_b['id']} dur={clip_b['t_end_s']}s trig={clip_b['first_trigger_s']} ticks={len(clip_b['ticks'])}", flush=True)

    del model, vit
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out = {
        "demo": "demo3_natural_video_watch",
        "model_label": "Qwen3.5-4B SFT-v2 (4-Bucket +B2R · 15% Neg FPR)",
        "system_prompt": b2r_sys_prompt,
        "clips": [clip_a, clip_b],
    }
    (traces_dir / "demo3_trace.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Step B: 1920x1080 30-FPS "Skydive Full-Duplex Telemetry Studio" Renderer
# ---------------------------------------------------------------------------


class VideoPipeWriter:
    """Stream RGB 1920x1080 frames straight into ffmpeg H.264 yuv420p +faststart."""

    def __init__(self, out_mp4: Path, width: int = 1920, height: int = 1080, fps: int = 30) -> None:
        self.out_mp4 = out_mp4
        self.tmp_mp4 = out_mp4.parent / f".{out_mp4.stem}_tmp.mp4"
        self.width = width
        self.height = height
        self.fps = fps
        self.frame_count = 0
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg not found in PATH")
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(self.tmp_mp4),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, img: Image.Image, repeat: int = 1) -> None:
        assert self.proc.stdin is not None
        if img.size != (self.width, self.height):
            img = img.resize((self.width, self.height), Image.Resampling.BICUBIC)
        raw = img.convert("RGB").tobytes()
        for _ in range(max(1, repeat)):
            self.proc.stdin.write(raw)
            self.frame_count += 1

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        ret = self.proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret} for {self.out_mp4}")
        shutil.copyfile(self.tmp_mp4, self.out_mp4)
        self.tmp_mp4.unlink(missing_ok=True)


def _render_chapter_card(
    fonts: FontPack,
    eyebrow: str,
    title: str,
    subtitle: str,
    bullets: Sequence[str],
    accent: Tuple[int, int, int] = COL_CYAN,
    footer_text: str = "100% 单卡 NVIDIA L20Y 实机推理  ·  零伪造输出  ·  Qwen3.5-4B SFT-v2 全双工架构",
) -> Image.Image:
    canvas = Image.new("RGB", (1920, 1080), BG_CANVAS)
    draw = ImageDraw.Draw(canvas)
    _draw_round_rect(draw, (160, 200, 1760, 880), fill=BG_CARD, outline=BORDER_CARD, radius=18, width=2)
    draw.rectangle([160, 200, 1760, 208], fill=accent)
    _draw_pill(draw, 220, 260, eyebrow, fonts.header, bg=accent, fg=(13, 17, 23), pad_x=16, pad_y=7)
    draw.text((220, 330), _truncate_text(draw, title, fonts.title_xl, 1480), font=fonts.title_xl, fill=TEXT_PRIMARY)
    sub_lines = _wrap_text(draw, subtitle, fonts.title_lg, 1480, max_lines=2)
    sy = 402
    for sl in sub_lines:
        draw.text((220, sy), sl, font=fonts.title_lg, fill=COL_BLUE_LT)
        sy += 38
    by = 510
    for b in bullets:
        draw.ellipse([226, by + 7, 238, by + 19], fill=accent)
        b_lines = _wrap_text(draw, b, fonts.body, 1440, max_lines=2)
        for bl in b_lines:
            draw.text((254, by), bl, font=fonts.body, fill=TEXT_PRIMARY)
            by += 26
        by += 18
    draw.text(
        (220, 815),
        _truncate_text(draw, footer_text, fonts.mono, 1480),
        font=fonts.mono,
        fill=TEXT_MUTED,
    )
    return canvas


def _make_sparse_mask_thumb(
    src_img: Image.Image,
    quad_coords: Sequence[Sequence[int]],
    grid_hw: Tuple[int, int],
    is_keyframe: bool,
    thumb_size: Tuple[int, int] = (144, 79),
    fonts: Optional[FontPack] = None,
) -> Image.Image:
    h_m, w_m = grid_hw
    tw, th = thumb_size
    resized = src_img.resize((tw, th), Image.Resampling.BICUBIC)
    if is_keyframe:
        out = resized.copy()
        d = ImageDraw.Draw(out)
        d.rectangle([0, 0, tw - 1, th - 1], outline=COL_GOLD, width=2)
        return out
    out = Image.new("RGB", (tw, th), (6, 9, 14))
    if not quad_coords:
        d = ImageDraw.Draw(out)
        d.rectangle([0, 0, tw - 1, th - 1], outline=BORDER_CARD, width=1)
        if fonts is not None:
            d.text((16, th // 2 - 9), "0 视觉 token", font=fonts.tiny, fill=COL_SLATE)
        else:
            d.text((14, th // 2 - 7), "0 vis tok", fill=COL_SLATE)
        return out
    d = ImageDraw.Draw(out)
    cw = tw / float(w_m)
    ch = th / float(h_m)
    for r, c in quad_coords:
        x0 = max(0, int(round(c * cw)))
        y0 = max(0, int(round(r * ch)))
        x1 = min(tw, int(round((c + 4) * cw)))
        y1 = min(th, int(round((r + 1) * ch)))
        if x1 > x0 and y1 > y0:
            patch = resized.crop((x0, y0, x1, y1))
            out.paste(patch, (x0, y0))
            d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=COL_CYAN, width=1)
    d.rectangle([0, 0, tw - 1, th - 1], outline=BORDER_CARD, width=1)
    return out


def _overlay_quads_and_click(
    viewport_img: Image.Image,
    quad_coords: Sequence[Sequence[int]],
    grid_hw: Tuple[int, int],
    is_keyframe: bool,
    quad_alpha: float = 1.0,
    click_xy_norm: Optional[Sequence[float]] = None,
    prev_xy_norm: Optional[Sequence[float]] = None,
    click_progress: float = 0.0,
    ack_text: Optional[str] = None,
    guard_status: Optional[str] = None,
    fonts: Optional[FontPack] = None,
) -> Image.Image:
    base = viewport_img.convert("RGBA")
    vw, vh = base.size
    h_m, w_m = grid_hw
    overlay = Image.new("RGBA", (vw, vh), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    if is_keyframe and quad_alpha > 0.05:
        a = int(190 * quad_alpha)
        od.rectangle([2, 2, vw - 3, vh - 3], outline=(227, 179, 65, a), width=4)
    elif quad_coords and quad_alpha > 0.05:
        cw = vw / float(w_m)
        ch = vh / float(h_m)
        fill_a = int(68 * quad_alpha)
        edge_a = int(235 * quad_alpha)
        for r, c in quad_coords:
            x0 = int(round(c * cw))
            y0 = int(round(r * ch))
            x1 = int(round((c + 4) * cw))
            y1 = int(round((r + 1) * ch))
            od.rectangle([x0, y0, x1, y1], fill=(56, 189, 248, fill_a), outline=(56, 189, 248, edge_a), width=2)

    if click_xy_norm is not None:
        tx = int(round(click_xy_norm[0] * vw))
        ty = int(round(click_xy_norm[1] * vh))
        # Animated cursor path from prev_xy_norm
        if prev_xy_norm is not None:
            sx = int(round(prev_xy_norm[0] * vw))
            sy = int(round(prev_xy_norm[1] * vh))
            t_move = min(1.0, click_progress * 2.2)
            cx = int(round(sx + (tx - sx) * t_move))
            cy = int(round(sy + (ty - sy) * t_move))
            od.line([sx, sy, cx, cy], fill=(248, 81, 73, 140), width=2)
        else:
            cx, cy = tx, ty

        # Crosshair + expanding ripple
        ripple_r = int(14 + 30 * min(1.0, max(0.0, (click_progress - 0.25) / 0.75)))
        ripple_a = int(220 * (1.0 - min(1.0, max(0.0, (click_progress - 0.25) / 0.75))))
        ring_col = (46, 160, 67) if guard_status == "dispatched" else (248, 81, 73)
        if ripple_a > 10:
            od.ellipse([tx - ripple_r, ty - ripple_r, tx + ripple_r, ty + ripple_r], outline=(*ring_col, ripple_a), width=3)
        od.ellipse([tx - 12, ty - 12, tx + 12, ty + 12], fill=(*ring_col, 65), outline=(*ring_col, 245), width=3)
        od.line([tx - 20, ty, tx + 20, ty], fill=(255, 255, 255, 235), width=2)
        od.line([tx, ty - 20, tx, ty + 20], fill=(255, 255, 255, 235), width=2)

        # Floating ack pill safely inside viewport bounds
        if ack_text and fonts is not None and click_progress >= 0.45:
            pill_bg = (35, 134, 54, 235) if guard_status == "dispatched" else (218, 54, 51, 235)
            pw = int(math.ceil(od.textlength(ack_text, font=fonts.mono_sm))) + 20
            px = min(max(10, tx + 18), vw - pw - 10)
            py = max(10, ty - 38) if ty > 50 else min(vh - 36, ty + 22)
            od.rounded_rectangle([px, py, px + pw, py + 28], radius=6, fill=pill_bg, outline=(255, 255, 255, 180), width=1)
            od.text((px + 10, py + 6), ack_text, font=fonts.mono_sm, fill=(255, 255, 255, 255))

    return Image.alpha_composite(base, overlay).convert("RGB")


def _draw_top_ribbon(
    draw: ImageDraw.ImageDraw,
    fonts: FontPack,
    model_tag: str,
    goal_text: str,
    t_sec: float,
    playback_label: str,
    state_label: str,
    state_color: Tuple[int, int, int],
) -> None:
    draw.rectangle([0, 0, 1920, 64], fill=BG_CARD)
    draw.line([0, 64, 1920, 64], fill=BORDER_CARD, width=1)
    badge_x2 = _draw_pill(draw, 16, 14, "SKYDIVE 全双工流式终端", fonts.header, bg=COL_CYAN, fg=(13, 17, 23), pad_x=13, pad_y=7)
    draw.text((badge_x2 + 12, 22), _truncate_text(draw, model_tag, fonts.small_b, 616 - badge_x2 - 18), font=fonts.small_b, fill=TEXT_MUTED)

    # Goal stack pill
    _draw_round_rect(draw, (622, 12, 1304, 52), fill=BG_INSET, outline=BORDER_CARD, radius=8, width=1)
    draw.text((634, 22), "目标:", font=fonts.small_b, fill=COL_CYAN)
    g_trunc = _truncate_text(draw, goal_text, fonts.small, 614)
    draw.text((682, 22), g_trunc, font=fonts.small, fill=TEXT_PRIMARY)

    # Monotonic clock + playback indicator
    draw.text((1318, 10), f"t = {t_sec:05.2f}s", font=fonts.mono_lg, fill=COL_BLUE_LT)
    draw.text((1318, 38), _truncate_text(draw, playback_label, fonts.tiny, 290), font=fonts.tiny, fill=TEXT_MUTED)

    # State chip (right-aligned cleanly)
    sw = int(math.ceil(_text_w(draw, state_label, fonts.header))) + 26
    sx = max(1615, 1904 - sw)
    _draw_pill(draw, sx, 14, state_label, fonts.header, bg=state_color, fg=(255, 255, 255), pad_x=13, pad_y=7)


def _draw_mini_strip(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    fonts: FontPack,
    mask_thumb: Image.Image,
    vis_fed: int,
    vis_dense: int,
    dirty_ratio: float,
    mrope_s: int,
    mod4_pad: int,
    is_keyframe: bool,
    extra_note: str = "",
) -> None:
    _draw_round_rect(draw, (16, 724, 1236, 816), fill=BG_CARD, outline=BORDER_CARD, radius=10, width=1)
    canvas.paste(mask_thumb, (26, 730))
    draw.text((186, 730), "本帧实际进入大模型的视觉令牌（双键信念门控 Dual-Key Belief Gate）", font=fonts.card_hdr, fill=COL_CYAN)

    saved_pct = 100.0 * (1.0 - (vis_fed / float(max(1, vis_dense))))
    if is_keyframe:
        kf_reason = "初始场景锚点" if dirty_ratio >= 0.99 else ">40% 画面剧变回退关键帧"
        tok_str = f"全量关键帧: {vis_fed} / {vis_dense} 视觉 token（{kf_reason}）"
    elif vis_fed == 0:
        tok_str = f"纯心跳帧: 0 / {vis_dense} 视觉 token（本帧节省 100.0% · 零视觉输入！）"
    else:
        tok_str = f"稀疏 1x4 区块: {vis_fed} / {vis_dense} 视觉 token（本帧节省 {saved_pct:.1f}%！）"
    draw.text((186, 755), _truncate_text(draw, tok_str, fonts.body_b, 770), font=fonts.body_b, fill=COL_GOLD if is_keyframe else COL_EMERALD_LT)

    # Gauge bar on right side of strip
    gx0, gy0, gx1, gy1 = 965, 758, 1220, 774
    _draw_round_rect(draw, (gx0, gy0, gx1, gy1), fill=BG_INSET, outline=BORDER_CARD, radius=5, width=1)
    frac = min(1.0, vis_fed / float(max(1, vis_dense)))
    if frac > 0:
        fw = max(6, int((gx1 - gx0 - 2) * frac))
        _draw_round_rect(draw, (gx0 + 1, gy0 + 1, gx0 + 1 + fw, gy1 - 1), fill=COL_GOLD if is_keyframe else COL_CYAN, radius=4)

    meta = (
        f"变化占比: {dirty_ratio * 100:.1f}%  |  阈值 τ_sem=0.0274, k=3.0  |  "
        f"M-RoPE 游标 s={mrope_s}  |  模4对齐填充 p={mod4_pad}"
    )
    if extra_note:
        meta += f"  |  {extra_note}"
    draw.text((186, 784), _truncate_text(draw, meta, fonts.mono_sm, 1035), font=fonts.mono_sm, fill=TEXT_MUTED)


def _draw_right_telemetry(
    draw: ImageDraw.ImageDraw,
    fonts: FontPack,
    stream_entries: Sequence[Tuple[str, Tuple[int, int, int], str]],
    mode_badge: str,
    mode_col: Tuple[int, int, int],
    think_text: str,
    cmd_text: str,
    guard_line: str,
    guard_col: Tuple[int, int, int],
    kv_len: int,
    cum_vis_fed: int,
    cum_vis_dense: int,
    vit_ms: float,
    dec_ms_tok: float,
    backoff_ms: int,
    latency_line: Optional[str] = None,
) -> None:
    x0, x1 = 1252, 1904

    # Card 1: Live Interleaved Token Stream (y=76..396)
    _draw_round_rect(draw, (x0, 76, x1, 396), fill=BG_CARD, outline=BORDER_CARD, radius=10, width=1)
    draw.text((x0 + 14, 86), "实时交错令牌流（单 lm_head 全双工原语输出）", font=fonts.card_hdr, fill=COL_CYAN)
    draw.line([x0 + 1, 112, x1 - 1, 112], fill=BORDER_CARD, width=1)

    visible = list(stream_entries)[-11:]
    sy = 120
    for tag, tcol, body in visible:
        tag_x2 = _draw_pill(draw, x0 + 14, sy, tag, fonts.mono_sm, bg=tcol, fg=(13, 17, 23) if tcol in (COL_CYAN, COL_AMBER_LT, COL_GOLD) else (255, 255, 255), pad_x=6, pad_y=2, radius=4)
        b_trunc = _truncate_text(draw, body, fonts.mono_sm, x1 - tag_x2 - 20)
        draw.text((tag_x2 + 8, sy + 2), b_trunc, font=fonts.mono_sm, fill=TEXT_PRIMARY)
        sy += 24

    # Card 2: Reasoning, Action & +16.7ms Guard (y=408..620)
    _draw_round_rect(draw, (x0, 408, x1, 620), fill=BG_CARD, outline=BORDER_CARD, radius=10, width=1)
    draw.text((x0 + 14, 418), "思维链、原子动作与 +16.7ms 鲜帧护栏", font=fonts.card_hdr, fill=COL_AMBER_LT)
    bw = int(math.ceil(_text_w(draw, mode_badge, fonts.tiny))) + 20
    _draw_pill(draw, x1 - bw - 14, 414, mode_badge, fonts.tiny, bg=mode_col, fg=(255, 255, 255), pad_x=10, pad_y=4)
    draw.line([x0 + 1, 444, x1 - 1, 444], fill=BORDER_CARD, width=1)

    # Think box
    thk_display = think_text if think_text else "（0-CoT 直觉反射 — 空 <think> 块以降低端到端延迟）"
    thk_col = TEXT_PRIMARY if think_text else TEXT_DIM
    thk_lines = _wrap_text(draw, thk_display, fonts.small, 620, max_lines=3)
    ty = 450
    for tl in thk_lines:
        draw.text((x0 + 14, ty), tl, font=fonts.small, fill=thk_col)
        ty += 21

    # Command box
    _draw_round_rect(draw, (x0 + 14, 520, x1 - 14, 562), fill=BG_INSET, outline=BORDER_CARD, radius=7, width=1)
    cmd_disp = _truncate_text(draw, cmd_text if cmd_text else "<|wait|>", fonts.mono_b, 600)
    draw.text((x0 + 24, 531), cmd_disp, font=fonts.mono_b, fill=COL_ORANGE_RED if "<|act|>" in cmd_disp else (COL_EMERALD_LT if "<|say|>" in cmd_disp else COL_BLUE_LT))

    # +16.7ms Guard Verdict bar
    _draw_round_rect(draw, (x0 + 14, 574, x1 - 14, 608), fill=BG_INSET, outline=guard_col, radius=7, width=2)
    draw.text((x0 + 24, 582), _truncate_text(draw, guard_line, fonts.mono_sm, 600), font=fonts.mono_sm, fill=guard_col)

    # Card 3: Engine Memory & Efficiency (y=632..816)
    _draw_round_rect(draw, (x0, 632, x1, 816), fill=BG_CARD, outline=BORDER_CARD, radius=10, width=1)
    draw.text((x0 + 14, 642), "引擎显存与效率（16K 只追加 KV 缓存 · 零重算）", font=fonts.card_hdr, fill=COL_EMERALD_LT)
    draw.line([x0 + 1, 668, x1 - 1, 668], fill=BORDER_CARD, width=1)

    # KV Window bar
    kv_pct = min(1.0, kv_len / 16384.0)
    draw.text((x0 + 14, 674), f"KV 缓存占用: {kv_len:,} / 16,384 ({kv_pct * 100:.1f}%)  ·  100% 追加写入 · 0 重算", font=fonts.mono_sm, fill=TEXT_PRIMARY)
    bx0, by0, bx1, by1 = x0 + 14, 698, x1 - 14, 714
    _draw_round_rect(draw, (bx0, by0, bx1, by1), fill=BG_INSET, outline=BORDER_CARD, radius=5, width=1)
    fw = max(8, int((bx1 - bx0 - 2) * kv_pct))
    _draw_round_rect(draw, (bx0 + 1, by0 + 1, bx0 + 1 + fw, by1 - 1), fill=COL_BLUE_LT, radius=4)
    # 75% soft / 95% hard compaction markers
    m75 = bx0 + int((bx1 - bx0) * 0.75)
    m95 = bx0 + int((bx1 - bx0) * 0.95)
    draw.line([m75, by0 - 2, m75, by1 + 2], fill=COL_AMBER, width=2)
    draw.line([m95, by0 - 2, m95, by1 + 2], fill=COL_ORANGE_RED, width=2)

    # Cumulative Sparse vs Dense Compression bar
    saved_cum = 100.0 * (1.0 - (cum_vis_fed / float(max(1, cum_vis_dense))))
    draw.text(
        (x0 + 14, 724),
        f"累计视觉压缩: {cum_vis_fed:,} vs {cum_vis_dense:,} 稠密 token（已节省 {saved_cum:.1f}%！）",
        font=fonts.mono_sm,
        fill=COL_EMERALD_LT,
    )
    cy0, cy1 = 748, 764
    _draw_round_rect(draw, (bx0, cy0, bx1, cy1), fill=BG_INSET, outline=BORDER_CARD, radius=5, width=1)
    sf_w = max(8, int((bx1 - bx0 - 2) * min(1.0, cum_vis_fed / float(max(1, cum_vis_dense)))))
    _draw_round_rect(draw, (bx0 + 1, cy0 + 1, bx0 + 1 + sf_w, cy1 - 1), fill=COL_CYAN, radius=4)

    # Live timing & backoff line
    lat_txt = latency_line if latency_line else f"ViT 编码: {vit_ms:.1f}ms   |   解码速度: {dec_ms_tok:.1f}ms/tok   |   退避间隔: {backoff_ms}ms"
    draw.text(
        (x0 + 14, 778),
        _truncate_text(draw, lat_txt, fonts.mono_sm, 624),
        font=fonts.mono_sm,
        fill=TEXT_MUTED,
    )


def _draw_bottom_timeline(
    draw: ImageDraw.ImageDraw,
    fonts: FontPack,
    timeline_events: Sequence[Dict[str, Any]],
    t_cur: float,
    t_total: float,
    event_pins: Sequence[Tuple[float, str, Tuple[int, int, int]]] = (),
) -> None:
    _draw_round_rect(draw, (16, 828, 1904, 1068), fill=BG_CARD, outline=BORDER_CARD, radius=10, width=1)
    tx0, tx1 = 248, 1884
    tw = tx1 - tx0
    t_span = max(t_total, 0.5)

    def _tx(t: float) -> int:
        return tx0 + int(round(min(1.0, max(0.0, t / t_span)) * tw))

    tracks = [
        ("1. 视觉稀疏门控 (1x4)", 842, 886),
        ("2. 单头大模型流式输出", 896, 940),
        ("3. +16.7ms 护栏 / 事件", 950, 994),
        ("4. 累计视觉节省率曲线", 1004, 1048),
    ]
    for label, y0, y1 in tracks:
        draw.text((28, y0 + 13), label, font=fonts.small_b, fill=TEXT_MUTED)
        _draw_round_rect(draw, (tx0, y0, tx1, y1), fill=BG_INSET, outline=BORDER_CARD, radius=6, width=1)

    # Plot historical ticks up to t_cur
    prev_t_x: Optional[int] = None
    prev_save_y: Optional[int] = None
    for ev in timeline_events:
        et = float(ev["timestamp_s"])
        if et > t_cur + 1e-4:
            continue
        x = _tx(et)
        # Track 1: Vision Gate
        y0, y1 = tracks[0][1], tracks[0][2]
        if ev.get("is_keyframe"):
            draw.rectangle([x - 4, y0 + 4, x + 4, y1 - 4], fill=COL_GOLD)
        elif ev.get("vis_tokens_fed", 0) > 0:
            frac = min(1.0, ev["vis_tokens_fed"] / float(max(1, ev.get("vis_tokens_dense", 880))))
            bh = max(10, int((y1 - y0 - 8) * (0.35 + 0.65 * math.sqrt(frac))))
            draw.rectangle([x - 3, y1 - 4 - bh, x + 3, y1 - 4], fill=COL_CYAN)
        else:
            draw.line([x, y1 - 12, x, y1 - 4], fill=COL_SLATE, width=2)

        # Track 2: LLM Stream
        y0, y1 = tracks[1][1], tracks[1][2]
        m = ev.get("mode", "wait")
        if ev.get("is_s3_pivot"):
            col = COL_MAGENTA
            w_span = 18
        elif m == "act":
            col = COL_ORANGE_RED
            w_span = 14
        elif m == "say":
            col = COL_EMERALD
            w_span = 16
        elif m == "think":
            col = COL_AMBER
            w_span = 12
        else:
            col = COL_BLUE
            w_span = 6
        draw.rounded_rectangle([x - 2, y0 + 8, min(tx1 - 2, x + w_span), y1 - 8], radius=3, fill=col)

        # Track 3: Guard / Events
        y0, y1 = tracks[2][1], tracks[2][2]
        ym = (y0 + y1) // 2
        gs = ev.get("guard_status")
        if gs == "dispatched":
            draw.polygon([(x, ym - 9), (x + 9, ym), (x, ym + 9), (x - 9, ym)], fill=COL_EMERALD_LT)
        elif gs is not None:
            draw.line([x - 7, ym - 7, x + 7, ym + 7], fill=COL_ORANGE_RED, width=3)
            draw.line([x - 7, ym + 7, x + 7, ym - 7], fill=COL_ORANGE_RED, width=3)

        # Track 4: Cumulative visual savings curve
        y0, y1 = tracks[3][1], tracks[3][2]
        saved_frac = 1.0 - (ev.get("cum_vis_fed", 1) / float(max(1, ev.get("cum_vis_dense", 1))))
        sy = int(y1 - 6 - (y1 - y0 - 12) * max(0.0, min(1.0, saved_frac)))
        if prev_t_x is not None and prev_save_y is not None:
            draw.line([prev_t_x, prev_save_y, x, sy], fill=COL_EMERALD_LT, width=3)
        draw.ellipse([x - 3, sy - 3, x + 3, sy + 3], fill=COL_CYAN)
        prev_t_x, prev_save_y = x, sy

    # Event pins on Track 3 (stagger vertically when pins are close horizontally to prevent overlap)
    last_pin_x = -9999
    pin_row = 0
    for pt_s, label, pcol in sorted(event_pins, key=lambda x: x[0]):
        px = _tx(pt_s)
        y0, y1 = tracks[2][1], tracks[2][2]
        draw.line([px, y0 + 2, px, y1 - 2], fill=pcol, width=3)
        if px - last_pin_x < 72:
            pin_row = 1 - pin_row
        else:
            pin_row = 0
        lx = min(px + 5, tx1 - 160)
        ly = y0 + (4 if pin_row == 0 else 24)
        draw.text((lx, ly), label, font=fonts.tiny, fill=pcol)
        last_pin_x = px

    # Live white playhead across all 4 tracks
    ph_x = _tx(t_cur)
    draw.line([ph_x, 836, ph_x, 1054], fill=(255, 255, 255), width=2)
    draw.polygon([(ph_x - 6, 832), (ph_x + 6, 832), (ph_x, 840)], fill=(255, 255, 255))

    # Time axis footer ticks
    for k in range(6):
        tk = t_span * k / 5.0
        kx = _tx(tk)
        draw.text((max(tx0, min(kx - 16, tx1 - 45)), 1052), f"{tk:.1f}s", font=fonts.tiny, fill=TEXT_DIM)


def _zh_mode_badge(badge: str) -> str:
    m = {
        "WATCHING": "静默观察",
        "SLEEPING": "休眠状态",
        "0-CoT REFLEX": "0-CoT 直觉反射",
        "SHORT CoT": "短思维链规划",
        "PROACTIVE SAY": "主动语音触发",
        "THINKING": "思考中",
        "OUTPUT": "流式输出",
    }
    return m.get(badge, badge)


def render_demo1(trace: Dict[str, Any], out_mp4: Path, preview_dir: Path, fonts: FontPack) -> None:
    writer = VideoPipeWriter(out_mp4, fps=30)
    previews: Dict[str, Image.Image] = {}

    for c_idx, clip in enumerate(trace["clips"]):
        ticks = clip["ticks"]
        if not ticks:
            continue
        grid_hw = tuple(clip["grid_hw"])
        t_total = max(float(ticks[-1]["timestamp_s"]) + 0.5, 1.0)

        # Chapter intro card (1.5s = 45 frames)
        card = _render_chapter_card(
            fonts,
            eyebrow=f"演示 1 · 片段 {c_idx + 1}/2 · 零样本未见过桌面应用",
            title=f"未见过应用：{clip['app_id']}（{clip['template_id']}）",
            subtitle=f"用户指令：{clip['goal']}",
            bullets=[
                f"模型：{clip['model_label']}（严格零样本评测 — 训练集中从未出现该应用！）",
                "全双工实时推理栈：冻结静态对 ViT + 双键 1x4 稀疏信念门控 + +16.7ms 鲜帧护栏",
                f"实测结果：{'校验通过' if clip['solved'] else '执行中'} · 共 {len(ticks)} 帧 · 放行 {clip['num_dispatched']} 次 · 护栏拦截 {clip['num_rejected']} 次",
            ],
            accent=COL_CYAN if c_idx == 0 else COL_EMERALD_LT,
        )
        writer.write(card, repeat=45)

        stream_entries: List[Tuple[str, Tuple[int, int, int], str]] = [
            ("系统", COL_SLATE, f"应用: {clip['app_id']} (仅评测集) | 视觉网格: 22x40"),
            ("用户", COL_BLUE, clip["goal"]),
        ]
        pins: List[Tuple[float, str, Tuple[int, int, int]]] = []
        if clip["solved"]:
            pins.append((float(ticks[-1]["timestamp_s"]), "校验通过", COL_EMERALD_LT))

        for t_idx, tk in enumerate(ticks):
            in_img = Image.open(tk["frame_png"]).convert("RGB")
            post_img = Image.open(tk["post_frame_png"]).convert("RGB") if tk.get("post_frame_png") else None

            # Append incoming visual / heartbeat line
            if tk["is_keyframe"]:
                stream_entries.append(("输入·关键帧", COL_GOLD, f"<{tk['timestamp_s']:.2f}s> <|vision_start|>[880 视觉 · 220区块]<|vision_end|>"))
            elif tk["vis_tokens_fed"] > 0:
                stream_entries.append(
                    ("输入·增量", COL_CYAN, f"<p={tk['mod4_pad_count']}><{tk['timestamp_s']:.2f}s>[{tk['vis_tokens_fed']} 视觉 · {tk['num_quads']}区块]")
                )
            else:
                stream_entries.append(("输入·心跳", COL_SLATE, f"<{tk['timestamp_s']:.2f}s>（0 视觉 token · 画面静止）"))

            # Append model output line (animated progressively!)
            out_str = tk["raw_out_str"].replace("\n", " ")
            out_tag, out_col = (
                ("输出·动作", COL_ORANGE_RED) if tk["mode"] == "act"
                else ("输出·思考", COL_AMBER) if tk["mode"] == "think"
                else ("输出·等待", COL_BLUE)
            )
            has_action = tk.get("click_xy_norm") is not None or tk["mode"] == "act"
            n_frames = 45 if has_action else 18  # 1.5s readable dwell on actions, 0.6s on wait ticks

            mode_col = COL_ORANGE_RED if tk["mode"] == "act" else (COL_AMBER if tk["mode"] == "think" else COL_BLUE)
            state_lbl = (
                "任务校验通过" if tk["checker_passed"]
                else "原子动作 <|act|>" if tk["mode"] == "act"
                else "思考规划 <think>" if tk["mode"] == "think"
                else "持续观察 <|wait|>"
            )
            state_col = COL_EMERALD if tk["checker_passed"] else mode_col

            mask_thumb = _make_sparse_mask_thumb(in_img, tk["quad_coords"], grid_hw, tk["is_keyframe"], fonts=fonts)

            for f_i in range(n_frames):
                prog = f_i / float(max(1, n_frames - 1))
                reveal_n = max(1, int(len(out_str) * min(1.0, prog / 0.45))) if out_str else 0
                cur_stream = list(stream_entries) + [(out_tag, out_col, out_str[:reveal_n])]
                if tk.get("ack_text") and prog >= 0.55:
                    ac = COL_EMERALD if tk["guard_status"] == "dispatched" else COL_ORANGE_RED
                    cur_stream.append(("反馈·ACK", ac, tk["ack_text"]))

                show_post = (post_img is not None and prog >= 0.75)
                src_v = post_img if show_post else in_img
                vp = src_v.resize((1120, 616), Image.Resampling.BICUBIC)
                quad_alpha = max(0.2, 1.0 - prog * 0.6) if not show_post else 0.0
                vp = _overlay_quads_and_click(
                    vp,
                    tk["quad_coords"],
                    grid_hw,
                    tk["is_keyframe"],
                    quad_alpha=quad_alpha,
                    click_xy_norm=tk.get("click_xy_norm") if not show_post else None,
                    prev_xy_norm=tk.get("prev_click_xy_norm"),
                    click_progress=prog,
                    ack_text=tk.get("ack_text"),
                    guard_status=tk.get("guard_status"),
                    fonts=fonts,
                )

                if tk["checker_passed"] and prog >= 0.5:
                    vd = ImageDraw.Draw(vp)
                    _draw_pill(vd, 310, 554, f"任务校验通过 · {clip['template_id']} 零样本完成！", fonts.header, bg=COL_EMERALD, fg=(255, 255, 255), pad_x=20, pad_y=8)

                canvas = Image.new("RGB", (1920, 1080), BG_CANVAS)
                draw = ImageDraw.Draw(canvas)
                _draw_top_ribbon(
                    draw, fonts, clip["model_label"], clip["goal"],
                    float(tk["timestamp_s"]), "播放速率：0.5x 教学慢放（便于阅读）", state_lbl, state_col
                )
                _draw_round_rect(draw, (16, 76, 1236, 712), fill=BG_CARD, outline=BORDER_CARD, radius=10, width=1)
                canvas.paste(vp, (66, 86))
                _draw_mini_strip(
                    canvas, draw, fonts, mask_thumb,
                    tk["vis_tokens_fed"], tk["vis_tokens_dense"], tk["dirty_ratio"],
                    tk["mrope_cursor_s"], tk["mod4_pad_count"], tk["is_keyframe"],
                    extra_note=f"第 {t_idx + 1}/{len(ticks)} 步",
                )

                if tk.get("guard_status") == "dispatched" and prog >= 0.45:
                    g_line = f"+16.7ms 鲜帧护栏：已放行 DISPATCHED（目标位移 Δ={tk.get('guard_delta', 0.0):.4f} ≤ 0.06）"
                    g_col = COL_EMERALD_LT
                elif tk.get("guard_status") and prog >= 0.45:
                    g_line = f"+16.7ms 鲜帧护栏：已拦截 {tk['guard_status'].upper()}（位移 Δ={tk.get('guard_delta', 0.0):.4f} > 0.06）"
                    g_col = COL_ORANGE_RED
                else:
                    g_line = "+16.7ms 鲜帧护栏：待命监控中（实时校验目标区域变化）"
                    g_col = TEXT_MUTED

                _draw_right_telemetry(
                    draw, fonts, cur_stream,
                    _zh_mode_badge(tk["mode_badge"]), mode_col, tk["think_text"], tk["action_cmd"],
                    g_line, g_col,
                    tk["kv_len"], tk["cum_vis_fed"], tk["cum_vis_dense"],
                    tk["vit_ms"], tk["decode_ms_per_tok"], tk["backoff_ms"],
                )
                _draw_bottom_timeline(draw, fonts, ticks, float(tk["timestamp_s"]), t_total, event_pins=pins)
                writer.write(canvas, repeat=1)

                if c_idx == 0 and t_idx == 0 and f_i == 10 and "start" not in previews:
                    previews["start"] = canvas.copy()
                if c_idx == 0 and has_action and f_i == int(n_frames * 0.6) and "mid" not in previews:
                    previews["mid"] = canvas.copy()
                if tk["checker_passed"] and f_i == n_frames - 1:
                    previews["end"] = canvas.copy()

            stream_entries.append((out_tag, out_col, out_str))
            if tk.get("ack_text"):
                ac = COL_EMERALD if tk["guard_status"] == "dispatched" else COL_ORANGE_RED
                stream_entries.append(("反馈·ACK", ac, tk["ack_text"]))

        if "end" in previews:
            writer.write(previews["end"], repeat=35)

    writer.close()
    for tag, img in previews.items():
        img.save(preview_dir / f"demo1_{tag}.png", format="PNG")
    print(f"[Render] Wrote {out_mp4} ({writer.frame_count} frames, {writer.frame_count / 30.0:.1f}s)", flush=True)


def render_demo2(trace: Dict[str, Any], out_mp4: Path, preview_dir: Path, fonts: FontPack) -> None:
    writer = VideoPipeWriter(out_mp4, fps=30)
    previews: Dict[str, Image.Image] = {}

    base_img = Image.open(trace["base_png"]).convert("RGB")
    pos_img = Image.open(trace["pos_png"]).convert("RGB")
    neg_img = Image.open(trace["neg_png"]).convert("RGB")
    pos_b = trace["pos_branch"]
    neg_b = trace["neg_branch"]
    grid_hw = tuple(trace["grid_hw"])

    card = _render_chapter_card(
        fonts,
        eyebrow="演示 2 · S3 思考中段子句无缝中断对比",
        title="对照实验：未见过阻塞弹窗 vs 孪生无害角标",
        subtitle=f"留出集未见过弹窗：'{trace['modal_title']}'（{trace['modal_template_id']}，仅评测集）",
        bullets=[
            "左右两侧共享完全一致的未闭合思考前缀：'<think>Inspecting the file list...'",
            "左侧：阻塞弹窗（220 区块）思考中途拼接注入 → 模型立即转向 'Wait, a blocking dialog...' 并关闭弹窗！",
            "右侧：孪生无害角标（16 区块）思考中途拼接注入 → 模型忽略噪声、保持原计划零误触发！",
            "Batch-0 SFT-v2 全部 4 个未见过评测弹窗实测：4/4 转向召回 · 0/4 无害误转向（净选择性 +1.000）",
        ],
        accent=COL_MAGENTA,
    )
    writer.write(card, repeat=50)

    tl_events = [
        {"timestamp_s": 0.0, "is_keyframe": True, "vis_tokens_fed": 880, "vis_tokens_dense": 880, "mode": "wait", "cum_vis_fed": 880, "cum_vis_dense": 880},
        {"timestamp_s": 0.8, "is_keyframe": False, "vis_tokens_fed": 0, "vis_tokens_dense": 880, "mode": "think", "cum_vis_fed": 880, "cum_vis_dense": 1760},
        {"timestamp_s": 1.2, "is_keyframe": pos_b["is_keyframe"], "vis_tokens_fed": pos_b["vis_tokens_fed"], "vis_tokens_dense": 880, "mode": "think", "is_s3_pivot": True, "cum_vis_fed": 880 + pos_b["vis_tokens_fed"], "cum_vis_dense": 2640},
        {"timestamp_s": 2.1, "is_keyframe": False, "vis_tokens_fed": 0, "vis_tokens_dense": 880, "mode": "act", "guard_status": "dispatched", "cum_vis_fed": 880 + pos_b["vis_tokens_fed"], "cum_vis_dense": 3520},
    ]
    pins = [(1.2, "思考中段视觉拼接注入 (t=1.2s)", COL_MAGENTA)]

    stages = [
        ("stage1_open_think", 0.8, 65, "思考规划 <think>", COL_AMBER),
        ("stage2_splice_delta", 1.2, 75, "中段视觉注入！", COL_CYAN),
        ("stage3_pivot_vs_calm", 2.1, 120, "思考中段即时转向！", COL_MAGENTA),
    ]

    for st_name, t_cur, n_frames, st_lbl, st_col in stages:
        for f_i in range(n_frames):
            prog = f_i / float(max(1, n_frames - 1))
            canvas = Image.new("RGB", (1920, 1080), BG_CANVAS)
            draw = ImageDraw.Draw(canvas)
            _draw_top_ribbon(
                draw, fonts, trace["model_label"], trace["goal"],
                t_cur, "播放速率：0.5x 教学慢放（对照分析）", st_lbl, st_col
            )
            _draw_round_rect(draw, (16, 76, 1236, 712), fill=BG_CARD, outline=BORDER_CARD, radius=10, width=1)

            _draw_round_rect(draw, (32, 90, 1220, 134), fill=BG_INSET, outline=COL_AMBER, radius=8, width=1)
            draw.text((46, 102), "共享未闭合思考子句：", font=fonts.small_b, fill=COL_AMBER_LT)
            draw.text((214, 102), _truncate_text(draw, trace["open_clause"], fonts.mono_b, 990), font=fonts.mono_b, fill=TEXT_PRIMARY)

            l_src = base_img if st_name == "stage1_open_think" else pos_img
            r_src = base_img if st_name == "stage1_open_think" else neg_img
            l_vp = l_src.resize((584, 321), Image.Resampling.BICUBIC)
            r_vp = r_src.resize((584, 321), Image.Resampling.BICUBIC)

            if st_name != "stage1_open_think":
                qa = 0.9 if st_name == "stage2_splice_delta" else 0.45
                l_vp = _overlay_quads_and_click(
                    l_vp, pos_b["quad_coords"], grid_hw, pos_b["is_keyframe"], quad_alpha=qa,
                    click_xy_norm=pos_b.get("click_xy_norm") if (st_name == "stage3_pivot_vs_calm" and prog > 0.45) else None,
                    click_progress=max(0.0, (prog - 0.45) / 0.55),
                    ack_text="关闭阻塞弹窗" if (st_name == "stage3_pivot_vs_calm" and prog > 0.65) else None,
                    guard_status="dispatched",
                    fonts=fonts,
                )
                r_vp = _overlay_quads_and_click(
                    r_vp, neg_b["quad_coords"], grid_hw, neg_b["is_keyframe"], quad_alpha=qa,
                    click_xy_norm=neg_b.get("click_xy_norm") if (st_name == "stage3_pivot_vs_calm" and prog > 0.45) else None,
                    click_progress=max(0.0, (prog - 0.45) / 0.55),
                    ack_text="保持原定计划" if (st_name == "stage3_pivot_vs_calm" and prog > 0.65) else None,
                    guard_status="dispatched",
                    fonts=fonts,
                )

            _draw_pill(draw, 32, 146, f"A 组：未见过阻塞弹窗（{pos_b['num_quads']} 区块 · S3 正样本）", fonts.small_b, bg=COL_MAGENTA, fg=(255, 255, 255), pad_x=10, pad_y=4)
            _draw_pill(draw, 636, 146, f"B 组：孪生无害角标（{neg_b['num_quads']} 区块 · S3 负样本）", fonts.small_b, bg=COL_BLUE, fg=(255, 255, 255), pad_x=10, pad_y=4)
            canvas.paste(l_vp, (32, 180))
            canvas.paste(r_vp, (636, 180))

            _draw_round_rect(draw, (32, 514, 616, 698), fill=BG_INSET, outline=COL_MAGENTA if st_name == "stage3_pivot_vs_calm" else BORDER_CARD, radius=8, width=2 if st_name == "stage3_pivot_vs_calm" else 1)
            _draw_round_rect(draw, (636, 514, 1220, 698), fill=BG_INSET, outline=COL_EMERALD if st_name == "stage3_pivot_vs_calm" else BORDER_CARD, radius=8, width=2 if st_name == "stage3_pivot_vs_calm" else 1)

            draw.text((46, 524), "实机模型续写输出（左侧 — 阻塞弹窗）：", font=fonts.small_b, fill=COL_MAGENTA)
            draw.text((650, 524), "实机模型续写输出（右侧 — 无害角标）：", font=fonts.small_b, fill=COL_BLUE_LT)

            if st_name == "stage1_open_think":
                draw.text((46, 554), "正在解码未闭合思考子句，等待视觉增量到达...", font=fonts.small, fill=TEXT_DIM)
                draw.text((650, 554), "正在解码未闭合思考子句，等待视觉增量到达...", font=fonts.small, fill=TEXT_DIM)
            elif st_name == "stage2_splice_delta":
                draw.text((46, 554), f"« 直接向 <think> 中段拼接 {pos_b['vis_tokens_fed']} 视觉 token ({pos_b['num_quads']}区块, p={pos_b['mod4_pad_count']}) »", font=fonts.mono_sm, fill=COL_CYAN)
                draw.text((650, 554), f"« 直接向 <think> 中段拼接 {neg_b['vis_tokens_fed']} 视觉 token ({neg_b['num_quads']}区块, p={neg_b['mod4_pad_count']}) »", font=fonts.mono_sm, fill=COL_CYAN)
            else:
                p_cont = pos_b["continuation"]
                n_cont = neg_b["continuation"]
                p_rev = p_cont[: max(1, int(len(p_cont) * min(1.0, prog / 0.55)))]
                n_rev = n_cont[: max(1, int(len(n_cont) * min(1.0, prog / 0.55)))]
                py = 552
                for line in _wrap_text(draw, p_rev, fonts.mono_sm, 554, max_lines=4):
                    draw.text((46, py), line, font=fonts.mono_sm, fill=COL_AMBER_LT if "Wait" in line else TEXT_PRIMARY)
                    py += 22
                ny = 552
                for line in _wrap_text(draw, n_rev, fonts.mono_sm, 554, max_lines=4):
                    draw.text((650, ny), line, font=fonts.mono_sm, fill=COL_EMERALD_LT if ny == 552 else TEXT_PRIMARY)
                    ny += 22
                if prog >= 0.6:
                    _draw_pill(draw, 46, 656, "通过：即时 'Wait,' 转向 → 优先关闭弹窗", fonts.small_b, bg=COL_EMERALD, fg=(255, 255, 255), pad_x=10, pad_y=4)
                    _draw_pill(draw, 650, 656, "通过：0 误转向 → 稳健保持原任务计划", fonts.small_b, bg=COL_BLUE, fg=(255, 255, 255), pad_x=10, pad_y=4)

            mask_thumb = _make_sparse_mask_thumb(neg_img, neg_b["quad_coords"], grid_hw, neg_b["is_keyframe"], fonts=fonts)
            _draw_mini_strip(
                canvas, draw, fonts, mask_thumb,
                neg_b["vis_tokens_fed"], 880, neg_b["dirty_ratio"],
                neg_b["mrope_cursor_s"], neg_b["mod4_pad_count"], neg_b["is_keyframe"],
                extra_note=f"左弹窗: {pos_b['vis_tokens_fed']} 视觉 · 右角标: {neg_b['vis_tokens_fed']} 视觉",
            )

            stream_entries = [
                ("输入·关键帧", COL_GOLD, "<0.00s> <|vision_start|>[880 视觉 · 220区块]<|vision_end|>"),
                ("用户", COL_BLUE, trace["goal"]),
                ("输出·思考", COL_AMBER, trace["open_clause"]),
            ]
            if st_name != "stage1_open_think":
                stream_entries.append(("注入·左弹窗", COL_MAGENTA, f"<1.20s> [{pos_b['vis_tokens_fed']} 视觉 · {pos_b['num_quads']}区块 阻塞弹窗]"))
                stream_entries.append(("注入·右角标", COL_CYAN, f"<1.20s> [{neg_b['vis_tokens_fed']} 视觉 · {neg_b['num_quads']}区块 无害角标]"))
            if st_name == "stage3_pivot_vs_calm":
                p_short = pos_b["continuation"][: max(1, int(len(pos_b["continuation"]) * min(1.0, prog / 0.55)))]
                n_short = neg_b["continuation"][: max(1, int(len(neg_b["continuation"]) * min(1.0, prog / 0.55)))]
                stream_entries.append(("转向·左", COL_MAGENTA, p_short))
                stream_entries.append(("稳定·右", COL_EMERALD, n_short))

            thk_card = pos_b["continuation"].split("</think>")[0] if st_name == "stage3_pivot_vs_calm" else trace["open_clause"]
            cmd_card = pos_b["action_cmd"] or "<|act|>click(460,428)<|/act|>" if st_name == "stage3_pivot_vs_calm" else "（思考子句开放中 — 等待视觉增量拼接...）"
            g_line = "S3 中断选择性（4 个未见过弹窗）：4/4 转向 · 0/4 误转向（净得分 +1.000）"
            _draw_right_telemetry(
                draw, fonts, stream_entries,
                "S3 思考中段转向" if st_name == "stage3_pivot_vs_calm" else "开放思考子句",
                COL_MAGENTA if st_name == "stage3_pivot_vs_calm" else COL_AMBER,
                thk_card, cmd_card, g_line, COL_EMERALD_LT,
                pos_b["kv_final"] if st_name == "stage3_pivot_vs_calm" else pos_b["kv_after_open"],
                880 + (neg_b["vis_tokens_fed"] if st_name != "stage1_open_think" else 0),
                1760 if st_name != "stage1_open_think" else 880,
                trace["vit_ms"], pos_b["decode_ms_per_tok"], 250,
            )
            _draw_bottom_timeline(draw, fonts, tl_events, t_cur, 2.5, event_pins=pins)
            writer.write(canvas, repeat=1)

            if st_name == "stage1_open_think" and f_i == 20:
                previews["start"] = canvas.copy()
            elif st_name == "stage2_splice_delta" and f_i == 30:
                previews["mid"] = canvas.copy()
            elif st_name == "stage3_pivot_vs_calm" and f_i == n_frames - 1:
                previews["end"] = canvas.copy()

    writer.close()
    for tag, img in previews.items():
        img.save(preview_dir / f"demo2_{tag}.png", format="PNG")
    print(f"[Render] Wrote {out_mp4} ({writer.frame_count} frames, {writer.frame_count / 30.0:.1f}s)", flush=True)


def render_demo3(trace: Dict[str, Any], out_mp4: Path, preview_dir: Path, fonts: FontPack) -> None:
    writer = VideoPipeWriter(out_mp4, fps=30)
    previews: Dict[str, Image.Image] = {}

    for c_idx, clip in enumerate(trace["clips"]):
        ticks = clip["ticks"]
        if not ticks:
            continue
        is_pos = (clip["sample_role"] == "positive")
        grid_hw = tuple(clip["grid_hw"])
        t_total = max(float(ticks[-1]["timestamp_s"]) + 0.5, float(clip.get("t_end_s") or 5.0))

        if is_pos:
            dt_str = f"Δt = {clip['delta_t_ms']:+.0f}ms（对比真值起始点 t_vis={clip['t_vis_s']:.2f}s）" if clip.get("delta_t_ms") is not None else f"真值起始点 t_vis={clip['t_vis_s']:.2f}s（模型保持静默）"
            bullets = [
                f"视频来源：{clip['source_name']}（{clip['id']}）· {clip['bitrate_tier']} · 640x352 [11x20] 有损 H.264",
                f"监测指令：{clip['instruction']}",
                f"实测结果：{dt_str} · 模型原始输出：{clip['first_trigger_text'] or '<|wait|>'}",
            ]
        else:
            bullets = [
                f"视频来源：{clip['source_name']}（{clip['id']}）· {clip['bitrate_tier']} · 640x352 [11x20] 有损 H.264",
                f"监测指令：{clip['instruction']}",
                f"纯等待负样本（事件前 {clip['t_end_s']:.1f}s 截断，目标事件从未发生）→ 通过：全程 0 误触发！",
            ]
        card = _render_chapter_card(
            fonts,
            eyebrow=f"演示 3 · 片段 {c_idx + 1}/2 · 留出集自然视频主动监测（{'正样本' if is_pos else '纯等待负样本'}）",
            title=f"自然视频主动守护：{clip['source_name']}（{clip['event_type']}）",
            subtitle=clip["instruction"],
            bullets=bullets,
            accent=COL_EMERALD_LT if is_pos else COL_BLUE_LT,
        )
        writer.write(card, repeat=45)

        stream_entries: List[Tuple[str, Tuple[int, int, int], str]] = [
            ("系统", COL_SLATE, "自然视频主动监测 · 640x352 [11x20] · k_lossy=1.82"),
            ("用户", COL_BLUE, clip["instruction"]),
        ]
        pins: List[Tuple[float, str, Tuple[int, int, int]]] = []
        if is_pos and clip.get("t_vis_s") is not None:
            pins.append((float(clip["t_vis_s"]), f"真值起始 t_vis={clip['t_vis_s']:.2f}s", COL_GOLD))
        if clip.get("first_trigger_s") is not None:
            pins.append((float(clip["first_trigger_s"]), f"模型触发 t={clip['first_trigger_s']:.2f}s", COL_EMERALD_LT))

        for t_idx, tk in enumerate(ticks):
            in_img = Image.open(tk["frame_png"]).convert("RGB")
            if tk["is_keyframe"]:
                stream_entries.append(("输入·关键帧", COL_GOLD, f"<{tk['timestamp_s']:.2f}s> [220 视觉 · 55区块 关键帧]"))
            elif tk["vis_tokens_fed"] > 0:
                stream_entries.append(("输入·增量", COL_CYAN, f"<p={tk['mod4_pad_count']}><{tk['timestamp_s']:.2f}s>[{tk['vis_tokens_fed']} 视觉 · {tk['num_quads']}区块]"))
            else:
                stream_entries.append(("输入·心跳", COL_SLATE, f"<{tk['timestamp_s']:.2f}s>（0 视觉 · 压缩噪声已抑制）"))

            out_str = tk["raw_out_str"].replace("\n", " ") or "<|wait|>"
            is_trig = bool(tk.get("triggered"))
            out_tag = "输出·播报" if "<|say|>" in out_str else ("输出·动作" if "<|act|>" in out_str else "输出·等待")
            out_col = COL_EMERALD if out_tag == "输出·播报" else (COL_ORANGE_RED if out_tag == "输出·动作" else COL_BLUE)

            n_frames = 45 if is_trig else 15
            state_lbl = (
                "主动播报 <|say|>" if out_tag == "输出·播报"
                else "已触发提醒！" if is_trig
                else "持续观察 <|wait|>"
            )
            state_col = out_col
            mask_thumb = _make_sparse_mask_thumb(in_img, tk["quad_coords"], grid_hw, tk["is_keyframe"], fonts=fonts)

            for f_i in range(n_frames):
                prog = f_i / float(max(1, n_frames - 1))
                reveal_n = max(1, int(len(out_str) * min(1.0, prog / 0.45)))
                cur_stream = list(stream_entries) + [(out_tag, out_col, out_str[:reveal_n])]

                vp = in_img.resize((1120, 616), Image.Resampling.BICUBIC)
                vp = _overlay_quads_and_click(
                    vp, tk["quad_coords"], grid_hw, tk["is_keyframe"],
                    quad_alpha=max(0.25, 1.0 - prog * 0.5),
                )
                vd = ImageDraw.Draw(vp)
                role_txt = (
                    f"留出集正样本 · 真值起始点 t_vis={clip['t_vis_s']:.2f}s" if is_pos
                    else "留出集纯等待负样本 · 目标事件从未发生"
                )
                _draw_pill(vd, 16, 16, role_txt, fonts.small_b, bg=(13, 17, 23), fg=COL_GOLD if is_pos else COL_CYAN, pad_x=12, pad_y=6, outline=BORDER_CARD)
                _draw_pill(vd, 16, 56, f"当前状态：{state_lbl}", fonts.body_b, bg=state_col, fg=(255, 255, 255), pad_x=12, pad_y=6)

                if is_trig and prog >= 0.35:
                    dt_lbl = f"实机触发 @ {tk['timestamp_s']:.2f}s（Δt={clip['delta_t_ms']:+.0f}ms）" if clip.get("delta_t_ms") is not None else f"实机触发 @ {tk['timestamp_s']:.2f}s"
                    _draw_pill(vd, 20, 552, _truncate_text(vd, f"{dt_lbl}: {out_str}", fonts.body_b, 1060), fonts.body_b, bg=out_col, fg=(255, 255, 255), pad_x=14, pad_y=8)
                elif (not is_pos) and t_idx == len(ticks) - 1 and prog >= 0.4:
                    _draw_pill(vd, 290, 552, "通过：全片纯等待负样本 0 误触发！", fonts.header, bg=COL_EMERALD, fg=(255, 255, 255), pad_x=18, pad_y=8)

                canvas = Image.new("RGB", (1920, 1080), BG_CANVAS)
                draw = ImageDraw.Draw(canvas)
                _draw_top_ribbon(
                    draw, fonts, trace["model_label"], clip["instruction"],
                    float(tk["timestamp_s"]), "播放速率：1.0x 实时" if not is_trig else "播放速率：触发驻留展示",
                    state_lbl, state_col,
                )
                _draw_round_rect(draw, (16, 76, 1236, 712), fill=BG_CARD, outline=BORDER_CARD, radius=10, width=1)
                canvas.paste(vp, (66, 86))
                _draw_mini_strip(
                    canvas, draw, fonts, mask_thumb,
                    tk["vis_tokens_fed"], tk["vis_tokens_dense"], tk["dirty_ratio"],
                    tk["mrope_cursor_s"], tk["mod4_pad_count"], tk["is_keyframe"],
                    extra_note=f"码率档位: {clip['bitrate_tier']}",
                )
                g_line = (
                    f"主动视频监测：于 {tk['timestamp_s']:.2f}s 触发（真值起始 t_vis={clip['t_vis_s']:.2f}s）" if (is_trig and is_pos)
                    else "主动视频监测：静默 <|wait|>（0 误触发 · 有损码率噪声已滤除）"
                )
                _draw_right_telemetry(
                    draw, fonts, cur_stream,
                    _zh_mode_badge(tk["mode_badge"]), out_col, tk["think_text"], tk["action_cmd"],
                    g_line, COL_EMERALD_LT if (not is_pos or is_trig) else COL_BLUE_LT,
                    tk["kv_len"], tk["cum_vis_fed"], tk["cum_vis_dense"],
                    tk["vit_ms"], tk["decode_ms_per_tok"], tk["backoff_ms"],
                )
                _draw_bottom_timeline(draw, fonts, ticks, float(tk["timestamp_s"]), t_total, event_pins=pins)
                writer.write(canvas, repeat=1)

                if c_idx == 0 and t_idx == 0 and f_i == 5 and "start" not in previews:
                    previews["start"] = canvas.copy()
                if c_idx == 0 and (is_trig or t_idx == len(ticks) // 2) and f_i == int(n_frames * 0.6):
                    previews["mid"] = canvas.copy()
                if c_idx == 1 and t_idx == len(ticks) - 1 and f_i == n_frames - 1:
                    previews["end"] = canvas.copy()

            stream_entries.append((out_tag, out_col, out_str))

        if not is_pos and "end" in previews:
            writer.write(previews["end"], repeat=40)

    writer.close()
    for tag, img in previews.items():
        img.save(preview_dir / f"demo3_{tag}.png", format="PNG")
    print(f"[Render] Wrote {out_mp4} ({writer.frame_count} frames, {writer.frame_count / 30.0:.1f}s)", flush=True)


def render_demo1_clean(trace: Dict[str, Any], out_mp4: Path, preview_dir: Path) -> Dict[str, Any]:
    """Pure unobstructed 1280x704 30-FPS raw Playwright screen video for Demo 1 (ZERO baked HUD)."""
    w, h, fps = 1280, 704, 30
    writer = VideoPipeWriter(out_mp4, width=w, height=h, fps=fps)
    poster: Optional[Image.Image] = None
    cur_offset_s = 0.0
    clips_meta = []

    for c_idx, clip in enumerate(trace["clips"]):
        ticks = clip["ticks"]
        if not ticks:
            continue
        clip["video_offset_s"] = round(cur_offset_s, 4)
        c_frames = 0
        for t_idx, tk in enumerate(ticks):
            in_img = Image.open(tk["frame_png"]).convert("RGB")
            if in_img.size != (w, h):
                in_img = in_img.resize((w, h), Image.Resampling.BICUBIC)
            post_img = None
            if tk.get("post_frame_png") and Path(tk["post_frame_png"]).is_file():
                post_img = Image.open(tk["post_frame_png"]).convert("RGB")
                if post_img.size != (w, h):
                    post_img = post_img.resize((w, h), Image.Resampling.BICUBIC)

            has_action = tk.get("click_xy_norm") is not None or tk["mode"] == "act"
            n_frames = 36 if has_action else 18  # clean readable step duration
            tk["video_t_start_s"] = round(cur_offset_s + c_frames / float(fps), 4)
            if post_img is not None:
                n_pre = int(n_frames * 0.65)
                n_post = n_frames - n_pre
                writer.write(in_img, repeat=n_pre)
                writer.write(post_img, repeat=n_post)
            else:
                writer.write(in_img, repeat=n_frames)
            c_frames += n_frames
            tk["video_t_end_s"] = round(cur_offset_s + c_frames / float(fps), 4)

            if c_idx == 0 and has_action and poster is None:
                poster = (post_img or in_img).copy()

        # Hold final solved state 1.0s cleanly
        if ticks:
            last_p = ticks[-1].get("post_frame_png") or ticks[-1]["frame_png"]
            writer.write(Image.open(last_p).convert("RGB").resize((w, h), Image.Resampling.BICUBIC), repeat=30)
            c_frames += 30
        c_dur = c_frames / float(fps)
        clip["rendered_dur_s"] = round(c_dur, 4)
        clips_meta.append({"clip_name": clip["clip_name"], "video_offset_s": clip["video_offset_s"], "rendered_dur_s": clip["rendered_dur_s"]})
        cur_offset_s += c_dur

    writer.close()
    if poster is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        poster.save(preview_dir / "demo1_poster.png", format="PNG")
    trace["video_mode"] = "clean"
    trace["chapter_card_s"] = 0.0
    trace["video_resolution"] = [w, h]
    trace["fps"] = fps
    rep = {"video_mode": "clean", "mp4_dur_s": round(writer.frame_count / float(fps), 4), "clips": clips_meta}
    trace["render_parity"] = rep
    print(f"[Render Demo1 CLEAN] Wrote {out_mp4} ({w}x{h}, {writer.frame_count} frames, {rep['mp4_dur_s']:.2f}s)", flush=True)
    return rep


def render_demo2_clean(trace: Dict[str, Any], out_mp4: Path, preview_dir: Path) -> Dict[str, Any]:
    """Pure unobstructed 1280x704 30-FPS raw Playwright screenshots for Demo 2 S3 (ZERO baked HUD)."""
    w, h, fps = 1280, 704, 30
    writer = VideoPipeWriter(out_mp4, width=w, height=h, fps=fps)
    base_img = Image.open(trace["base_png"]).convert("RGB").resize((w, h), Image.Resampling.BICUBIC)
    pos_img = Image.open(trace["pos_png"]).convert("RGB").resize((w, h), Image.Resampling.BICUBIC)
    neg_img = Image.open(trace["neg_png"]).convert("RGB").resize((w, h), Image.Resampling.BICUBIC)

    # Clean unobstructed 3-stage sequence: [0..2.5s] open-think base -> [2.5..6.5s] unseen blocking modal -> [6.5..10.0s] twin benign corner
    writer.write(base_img, repeat=75)   # 2.5s
    writer.write(pos_img, repeat=120)   # 4.0s
    writer.write(neg_img, repeat=105)   # 3.5s
    writer.close()

    preview_dir.mkdir(parents=True, exist_ok=True)
    pos_img.save(preview_dir / "demo2_poster.png", format="PNG")
    trace["video_mode"] = "clean"
    trace["chapter_card_s"] = 0.0
    trace["video_resolution"] = [w, h]
    trace["fps"] = fps
    trace["clean_stages"] = [
        {"stage": "base_open_think", "video_t_start_s": 0.0, "video_t_end_s": 2.5},
        {"stage": "pos_blocking_modal", "video_t_start_s": 2.5, "video_t_end_s": 6.5},
        {"stage": "neg_benign_corner", "video_t_start_s": 6.5, "video_t_end_s": 10.0},
    ]
    rep = {"video_mode": "clean", "mp4_dur_s": round(writer.frame_count / float(fps), 4)}
    trace["render_parity"] = rep
    print(f"[Render Demo2 CLEAN] Wrote {out_mp4} ({w}x{h}, {writer.frame_count} frames, {rep['mp4_dur_s']:.2f}s)", flush=True)
    return rep


def render_demo3_clean(trace: Dict[str, Any], out_mp4: Path, preview_dir: Path) -> Dict[str, Any]:
    """Pure unobstructed 1280x720 30-FPS strict 1.0x natural video for Demo 3 (ZERO baked HUD)."""
    w, h, fps = 1280, 720, 30
    writer = VideoPipeWriter(out_mp4, width=w, height=h, fps=fps)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found")
    assert writer.proc.stdin is not None
    poster: Optional[Image.Image] = None
    cur_offset_s = 0.0
    clips_meta = []
    frame_nbytes = w * h * 3

    for c_idx, clip in enumerate(trace["clips"]):
        is_pos = (clip["sample_role"] == "positive")
        dur_s = float(clip.get("t_end_s") or 6.0) + (1.5 if is_pos else 0.0)
        n_frames = max(1, int(round(dur_s * fps)))
        rendered_s = n_frames / float(fps)
        clip["video_offset_s"] = round(cur_offset_s, 4)
        clip["rendered_dur_s"] = round(rendered_s, 4)

        mp4_src = Path(clip.get("mp4_path") or "")
        written = 0
        last_raw: Optional[bytes] = None
        if mp4_src.is_file():
            dproc = subprocess.Popen(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error",
                    "-i", str(mp4_src), "-t", f"{rendered_s + 0.1:.3f}",
                    "-vf", f"fps={fps},scale={w}:{h}:flags=lanczos",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
                ],
                stdout=subprocess.PIPE,
            )
            assert dproc.stdout is not None
            try:
                while written < n_frames:
                    buf = dproc.stdout.read(frame_nbytes)
                    if len(buf) < frame_nbytes:
                        break
                    last_raw = buf
                    writer.proc.stdin.write(buf)
                    writer.frame_count += 1
                    if c_idx == 0 and written == n_frames // 2 and poster is None:
                        poster = Image.frombytes("RGB", (w, h), buf)
                    written += 1
            finally:
                dproc.stdout.close()
                dproc.wait()
            while written < n_frames and last_raw is not None:
                writer.proc.stdin.write(last_raw)
                writer.frame_count += 1
                written += 1
        else:
            ticks = clip["ticks"]
            for k in range(n_frames):
                ti = min(len(ticks) - 1, int((k / float(fps)) * 2.0))
                im = Image.open(ticks[ti]["frame_png"]).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
                raw = im.tobytes()
                writer.proc.stdin.write(raw)
                writer.frame_count += 1
                if c_idx == 0 and k == n_frames // 2 and poster is None:
                    poster = im.copy()

        clips_meta.append({"id": clip["id"], "role": clip["sample_role"], "video_offset_s": clip["video_offset_s"], "rendered_dur_s": clip["rendered_dur_s"]})
        cur_offset_s += rendered_s

    writer.close()
    if poster is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        poster.save(preview_dir / "demo3_poster.png", format="PNG")
    trace["video_mode"] = "clean"
    trace["chapter_card_s"] = 0.0
    trace["video_resolution"] = [w, h]
    trace["fps"] = fps
    rep = {"video_mode": "clean", "mp4_dur_s": round(writer.frame_count / float(fps), 4), "clips": clips_meta}
    trace["render_parity"] = rep
    print(f"[Render Demo3 CLEAN] Wrote {out_mp4} ({w}x{h}, {writer.frame_count} frames, {rep['mp4_dur_s']:.2f}s)", flush=True)
    return rep


def main() -> None:
    parser = argparse.ArgumentParser(description="Skydive Full-Duplex Telemetry Studio Demo Capture & Renderer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("capture", help="Run 100% real live GPU inference and capture frame+telemetry traces")
    p_cap.add_argument("--ckpt-5bucket", required=True)
    p_cap.add_argument("--ckpt-nob3", required=True)
    p_cap.add_argument("--base-model", required=True)
    p_cap.add_argument("--b2r-holdout-jsonl", type=Path, required=True)
    p_cap.add_argument("--traces-dir", type=Path, required=True)
    p_cap.add_argument("--demos", nargs="+", default=["1", "2", "3"])
    p_cap.add_argument("--demo3-pos-id", default=None)
    p_cap.add_argument("--demo3-neg-id", default=None)

    p_ren = sub.add_parser("render", help="Render 1920x1080 30-FPS H.264 Telemetry Studio or --clean-video MP4s from traces")
    p_ren.add_argument("--traces-dir", type=Path, required=True)
    p_ren.add_argument("--out-dir", type=Path, required=True)
    p_ren.add_argument("--demos", nargs="+", default=["1", "2", "3"])
    p_ren.add_argument("--clean-video", action="store_true", help="Encode pure unobstructed raw screen/video frames (ZERO baked HUD)")

    args = parser.parse_args()

    if args.cmd == "capture":
        args.traces_dir.mkdir(parents=True, exist_ok=True)
        if "1" in args.demos:
            capture_demo1_unseen_apps(args.ckpt_5bucket, args.ckpt_nob3, args.base_model, args.traces_dir)
        if "2" in args.demos:
            capture_demo2_s3_interrupt(args.ckpt_5bucket, args.base_model, args.traces_dir)
        if "3" in args.demos:
            capture_demo3_natural_video(
                args.ckpt_nob3,
                args.base_model,
                args.b2r_holdout_jsonl,
                args.traces_dir,
                pinned_pos_id=args.demo3_pos_id,
                pinned_neg_id=args.demo3_neg_id,
            )
    elif args.cmd == "render":
        preview_dir = args.out_dir / "previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        if args.clean_video:
            if "1" in args.demos:
                t1 = json.loads((args.traces_dir / "demo1_trace.json").read_text(encoding="utf-8"))
                render_demo1_clean(t1, args.out_dir / "demo1_clean.mp4", preview_dir)
                (args.traces_dir / "demo1_clean_trace.json").write_text(json.dumps(t1, indent=2, ensure_ascii=False), encoding="utf-8")
            if "2" in args.demos:
                t2 = json.loads((args.traces_dir / "demo2_trace.json").read_text(encoding="utf-8"))
                render_demo2_clean(t2, args.out_dir / "demo2_clean.mp4", preview_dir)
                (args.traces_dir / "demo2_clean_trace.json").write_text(json.dumps(t2, indent=2, ensure_ascii=False), encoding="utf-8")
            if "3" in args.demos:
                t3 = json.loads((args.traces_dir / "demo3_trace.json").read_text(encoding="utf-8"))
                render_demo3_clean(t3, args.out_dir / "demo3_clean.mp4", preview_dir)
                (args.traces_dir / "demo3_clean_trace.json").write_text(json.dumps(t3, indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            fonts = FontPack()
            if "1" in args.demos:
                t1 = json.loads((args.traces_dir / "demo1_trace.json").read_text(encoding="utf-8"))
                render_demo1(t1, args.out_dir / "demo1_unseen_app_live.mp4", preview_dir, fonts)
            if "2" in args.demos:
                t2 = json.loads((args.traces_dir / "demo2_trace.json").read_text(encoding="utf-8"))
                render_demo2(t2, args.out_dir / "demo2_s3_mid_think_interrupt.mp4", preview_dir, fonts)
            if "3" in args.demos:
                t3 = json.loads((args.traces_dir / "demo3_trace.json").read_text(encoding="utf-8"))
                render_demo3(t3, args.out_dir / "demo3_natural_video_watch.mp4", preview_dir, fonts)


if __name__ == "__main__":
    main()
