#!/usr/bin/env python3
"""Astra Visual Compression & 2-Corner Anchor Controlled Probes (`#649`).

Implements three reproducible hardware probes inspired by LMMs-Lab's GPT-6.3 Astra study:
1. `--probe-gate`: Astra Section-06 4-corner-case adversarial audit of `DualKeyBeliefGate`
   using real `Qwen3.5-4B` ViT and `Qwen4-35B-A3B` visual-only ViT (`2.84 GB` RSS).
2. `--probe-corners`: Controlled A/B of Astra's 2-corner anchor (`force_corner_anchors=False`
   vs `True`) on multi-resolution (`1280x704`, `1024x576`, `1440x896->1408x896`) and
   long-context (`0` vs `6,000` distractor tokens decaying DeltaNet) sparse-delta grounding
   across base pretrained `Qwen3.5-4B` and SFT checkpoints.
3. `--probe-unseen-corners`: Closed-loop Unseen Apps (`16` tasks, Playwright Chromium) A/B
   comparing `force_corner_anchors=False` vs `True`.

Zero impact on training (`5870`, `5824`, `5835`, Training #3).
"""

from __future__ import annotations

import os
import argparse
import gc
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from skydive.eval.batch0_eval import (
    default_eval_max_tokens,
    evaluate_unseen_apps_closed_loop,
    load_eval_model_and_vit,
    make_g3_gate_config,
    resolve_eval_model_family_and_effort,
)
from skydive.perception.gate import DualKeyBeliefGate, DualKeyGateConfig
from skydive.perception.resize import smart_resize_128x32
from skydive.perception.vit_wrapper import FrozenStaticPairViT, load_visual_only_from_checkpoint
from skydive.protocol.ir import CoordConfig, parse_action_text
from skydive.protocol.tokens import ProtocolTokens, bind_protocol_tokens
from skydive.runner.compaction import CompactionConfig
from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner


# ---------------------------------------------------------------------------
# Probe 1: Astra Section-06 Adversarial Corner-Case Suite (Gate Audit)
# ---------------------------------------------------------------------------


def build_astra_corner_case_pairs(
    width: int = 1280,
    height: int = 704,
) -> List[Dict[str, Any]]:
    """Build deterministic `(base_img, changed_img, roi_xyxy, expect_change)` Astra corner cases."""
    cases: List[Dict[str, Any]] = []

    # (A1) Grid-aligned uniform gray shift (96 -> 132) on uniform gray 96 canvas
    a1_base = Image.new("RGB", (width, height), color=(96, 96, 96))
    a1_chg = a1_base.copy()
    roi_a1 = (512, 288, 640, 352)  # exact 2x4 merged cells (32px grid)
    ImageDraw.Draw(a1_chg).rectangle(roi_a1, fill=(132, 132, 132))
    cases.append(
        {
            "case_id": "A1_gray_96_to_132_grid_aligned",
            "category": "A_gray_shift",
            "expect_change": True,
            "roi_xyxy": roi_a1,
            "base": a1_base,
            "changed": a1_chg,
        }
    )

    # (A2) Realistic GUI disabled -> enabled button (flat #606060 -> #848484, identical label)
    a2_base = Image.new("RGB", (width, height), color=(240, 242, 245))
    d2 = ImageDraw.Draw(a2_base)
    d2.rectangle([0, 0, width, 48], fill=(30, 41, 59))
    d2.rectangle([320, 120, 960, 560], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    roi_a2 = (544, 320, 704, 368)
    d2.rectangle(roi_a2, fill=(96, 96, 96), outline=(80, 80, 80), width=1)
    d2.text((roi_a2[0] + 46, roi_a2[1] + 18), "Submit", fill=(160, 160, 160))
    a2_chg = a2_base.copy()
    d2c = ImageDraw.Draw(a2_chg)
    d2c.rectangle(roi_a2, fill=(132, 132, 132), outline=(80, 80, 80), width=1)
    d2c.text((roi_a2[0] + 46, roi_a2[1] + 18), "Submit", fill=(160, 160, 160))
    cases.append(
        {
            "case_id": "A2_gui_disabled_to_enabled_flat",
            "category": "A_gray_shift",
            "expect_change": True,
            "roi_xyxy": roi_a2,
            "base": a2_base,
            "changed": a2_chg,
        }
    )

    # (A3) Realistic GUI disabled -> enabled button (#606060+#A0A0A0 -> #848484+#FFFFFF)
    a3_chg = a2_base.copy()
    d3c = ImageDraw.Draw(a3_chg)
    d3c.rectangle(roi_a2, fill=(132, 132, 132), outline=(51, 65, 85), width=1)
    d3c.text((roi_a2[0] + 46, roi_a2[1] + 18), "Submit", fill=(255, 255, 255))
    cases.append(
        {
            "case_id": "A3_gui_disabled_to_enabled_labeled",
            "category": "A_gray_shift",
            "expect_change": True,
            "roi_xyxy": roi_a2,
            "base": a2_base.copy(),
            "changed": a3_chg,
        }
    )

    # (B1) Disappearing pale highlight (200,200,120) -> (200,200,200) on (200,200,200) canvas
    roi_b1 = (448, 256, 704, 384)
    b1_base = Image.new("RGB", (width, height), color=(200, 200, 200))
    ImageDraw.Draw(b1_base).rectangle(roi_b1, fill=(200, 200, 120))
    b1_chg = Image.new("RGB", (width, height), color=(200, 200, 200))
    cases.append(
        {
            "case_id": "B1_disappearing_pale_highlight",
            "category": "B_disappearing_box",
            "expect_change": True,
            "roi_xyxy": roi_b1,
            "base": b1_base,
            "changed": b1_chg,
        }
    )

    # (B2) Disappearing pale modal/toast on realistic GUI canvas
    roi_b2 = (480, 240, 800, 360)
    b2_chg = a2_base.copy()
    b2_base = b2_chg.copy()
    db2 = ImageDraw.Draw(b2_base)
    db2.rectangle(roi_b2, fill=(248, 244, 208), outline=(218, 210, 150), width=2)
    db2.text((roi_b2[0] + 24, roi_b2[1] + 48), "Saved draft automatically.", fill=(120, 110, 60))
    cases.append(
        {
            "case_id": "B2_disappearing_pale_toast",
            "category": "B_disappearing_box",
            "expect_change": True,
            "roi_xyxy": roi_b2,
            "base": b2_base,
            "changed": b2_chg,
        }
    )

    # (C1) 4x4 pure-red (255,0,0) unread dots on high-contrast 16px striped background
    stripe_arr = np.zeros((height, width, 3), dtype=np.uint8)
    for x in range(0, width, 32):
        stripe_arr[:, x : min(width, x + 16), :] = 255
    c1_base = Image.fromarray(stripe_arr, mode="RGB")
    c1_chg = c1_base.copy()
    dc1 = ImageDraw.Draw(c1_chg)
    # Single 4x4 pure-red dot at (612, 332) inside merged cell (10, 19)
    roi_c1 = (608, 320, 640, 352)
    dc1.rectangle([614, 334, 617, 337], fill=(255, 0, 0))
    cases.append(
        {
            "case_id": "C1_red_4x4_dot_on_16px_stripes",
            "category": "C_small_red_dot_or_tick",
            "expect_change": True,
            "roi_xyxy": roi_c1,
            "base": c1_base,
            "changed": c1_chg,
        }
    )

    # (C2) 4x4 red unread badge + 10x10 checkbox tick on realistic dark IDE panel
    c2_base = Image.new("RGB", (width, height), color=(30, 30, 30))
    dc2 = ImageDraw.Draw(c2_base)
    dc2.rectangle([0, 0, 240, height], fill=(37, 37, 38))
    for i in range(18):
        y = 32 + i * 32
        dc2.text((20, y), f"src/module_{i:02d}.py", fill=(204, 204, 204))
        dc2.text((270, y), f"{i + 1:3d}  def handle_event_{i}(ctx, payload): return ctx.step(payload)", fill=(156, 220, 254))
    # Unchecked 12x12 checkbox at (520, 266)
    dc2.rectangle([520, 266, 532, 278], outline=(180, 180, 180), width=1)
    c2_chg = c2_base.copy()
    dc2c = ImageDraw.Draw(c2_chg)
    # 4x4 red dot on sidebar item + checkmark inside 12x12 box
    dc2c.rectangle([210, 200, 213, 203], fill=(255, 0, 0))
    dc2c.line([(522, 272), (525, 276), (530, 268)], fill=(34, 197, 94), width=2)
    cases.append(
        {
            "case_id": "C2_red_4x4_dot_and_checkbox_dark_ide",
            "category": "C_small_red_dot_or_tick",
            "expect_change": True,
            "roi_xyxy": (192, 192, 544, 288),
            "base": c2_base,
            "changed": c2_chg,
        }
    )

    # (D1) Subtle 1px focus ring around input box (#CBD5E0 -> #2563EB)
    d1_base = a2_base.copy()
    dd1 = ImageDraw.Draw(d1_base)
    roi_d1 = (448, 224, 768, 264)
    dd1.rectangle(roi_d1, fill=(255, 255, 255), outline=(203, 213, 224), width=1)
    dd1.text((roi_d1[0] + 12, roi_d1[1] + 14), "Search repositories...", fill=(148, 163, 184))
    d1_chg = d1_base.copy()
    ImageDraw.Draw(d1_chg).rectangle(roi_d1, outline=(37, 99, 235), width=1)
    cases.append(
        {
            "case_id": "D1_focus_ring_1px",
            "category": "D_1px_or_single_char",
            "expect_change": True,
            "roi_xyxy": roi_d1,
            "base": d1_base,
            "changed": d1_chg,
        }
    )

    # (D2) Single-character edit ("item_01" -> "item_02") in list row
    d2_base = a2_base.copy()
    roi_d2 = (384, 256, 640, 288)
    dd2 = ImageDraw.Draw(d2_base)
    dd2.rectangle(roi_d2, fill=(255, 255, 255))
    dd2.text((roi_d2[0] + 16, roi_d2[1] + 10), "Release artifact: item_01.tar.gz", fill=(15, 23, 42))
    d2_chg = d2_base.copy()
    dd2c = ImageDraw.Draw(d2_chg)
    dd2c.rectangle(roi_d2, fill=(255, 255, 255))
    dd2c.text((roi_d2[0] + 16, roi_d2[1] + 10), "Release artifact: item_02.tar.gz", fill=(15, 23, 42))
    cases.append(
        {
            "case_id": "D2_single_char_edit",
            "category": "D_1px_or_single_char",
            "expect_change": True,
            "roi_xyxy": roi_d2,
            "base": d2_base,
            "changed": d2_chg,
        }
    )

    # (D3) 1px horizontal shift of a 128x64 high-contrast vertical stripe patch
    d3_base = Image.new("RGB", (width, height), color=(128, 128, 128))
    arr_d3_b = np.asarray(d3_base, dtype=np.uint8).copy()
    roi_d3 = (512, 288, 640, 352)
    for x in range(roi_d3[0], roi_d3[2], 8):
        arr_d3_b[roi_d3[1] : roi_d3[3], x : min(roi_d3[2], x + 4), :] = 240
        arr_d3_b[roi_d3[1] : roi_d3[3], min(roi_d3[2], x + 4) : min(roi_d3[2], x + 8), :] = 20
    arr_d3_c = arr_d3_b.copy()
    arr_d3_c[roi_d3[1] : roi_d3[3], roi_d3[0] + 1 : roi_d3[2], :] = arr_d3_b[
        roi_d3[1] : roi_d3[3], roi_d3[0] : roi_d3[2] - 1, :
    ]
    cases.append(
        {
            "case_id": "D3_1px_horizontal_shift",
            "category": "D_1px_or_single_char",
            "expect_change": True,
            "roi_xyxy": roi_d3,
            "base": Image.fromarray(arr_d3_b, mode="RGB"),
            "changed": Image.fromarray(arr_d3_c, mode="RGB"),
        }
    )

    # (NEG1) Static identical frame (sanity check: 0 false positives)
    cases.append(
        {
            "case_id": "NEG1_static_identical",
            "category": "negative_control",
            "expect_change": False,
            "roi_xyxy": (0, 0, width, height),
            "base": a2_base.copy(),
            "changed": a2_base.copy(),
        }
    )

    # (NEG2) Uniform +-2 uint8 micro-jitter (pixel pre-gate threshold=2 immunity check)
    rng = np.random.default_rng(42)
    arr_a2 = np.asarray(a2_base, dtype=np.int16)
    jitter = rng.integers(-2, 3, size=arr_a2.shape, dtype=np.int16)
    neg2_chg = Image.fromarray(np.clip(arr_a2 + jitter, 0, 255).astype(np.uint8), mode="RGB")
    cases.append(
        {
            "case_id": "NEG2_uniform_pm2_jitter",
            "category": "negative_control",
            "expect_change": False,
            "roi_xyxy": (0, 0, width, height),
            "base": a2_base.copy(),
            "changed": neg2_chg,
        }
    )

    return cases


def _cell_pixel_linf_grid(base_img: Image.Image, changed_img: Image.Image, cell_px: int = 32) -> np.ndarray:
    """Compute per-merged-cell `[H_merged, W_merged]` exact integer `L_inf` pixel diff."""
    a = np.asarray(base_img.convert("RGB"), dtype=np.int16)
    b = np.asarray(changed_img.convert("RGB"), dtype=np.int16)
    diff = np.abs(a - b).max(axis=-1)  # [H, W]
    h, w = diff.shape
    hm, wm = h // cell_px, w // cell_px
    diff = diff[: hm * cell_px, : wm * cell_px]
    return diff.reshape(hm, cell_px, wm, cell_px).max(axis=(1, 3))


def run_probe_gate(
    model_specs: Sequence[Tuple[str, str]],
    device: str = "cuda:0",
) -> Dict[str, Any]:
    """Run Astra Section-06 adversarial audit on real ViT encoders."""
    cases = build_astra_corner_case_pairs(1280, 704)
    results_by_model: Dict[str, Any] = {}

    for label, model_path in model_specs:
        t0 = time.perf_counter()
        vis_mod, _ = load_visual_only_from_checkpoint(model_path, device=device, dtype=torch.bfloat16)
        vit = FrozenStaticPairViT(vis_mod, model_id=model_path)
        load_s = round(time.perf_counter() - t0, 2)

        per_case: List[Dict[str, Any]] = []
        for c in cases:
            base_emb = vit.encode_frame(c["base"], target_size=(1280, 704))
            chg_emb = vit.encode_frame(c["changed"], target_size=(1280, 704))
            cos_dist = (1.0 - F.cosine_similarity(base_emb.float(), chg_emb.float(), dim=-1, eps=1e-8)).clamp(min=0.0)
            cell_linf = _cell_pixel_linf_grid(c["base"], c["changed"], cell_px=32)

            x1, y1, x2, y2 = c["roi_xyxy"]
            r1, r2 = max(0, y1 // 32), min(22, max(y1 // 32 + 1, math.ceil(y2 / 32)))
            c1, c2 = max(0, x1 // 32), min(40, max(x1 // 32 + 1, math.ceil(x2 / 32)))
            roi_cos = cos_dist[r1:r2, c1:c2]

            # Step DualKeyBeliefGate under default tau=0.04 and G3-locked tau=0.0274
            g040 = DualKeyBeliefGate(DualKeyGateConfig(tau_sem_floor=0.04))
            g040.step(base_emb, timestamp_sec=0.0)
            d040 = g040.step(chg_emb, timestamp_sec=0.5)

            g027 = DualKeyBeliefGate(make_g3_gate_config(legacy_v1=False))
            g027.step(base_emb, timestamp_sec=0.0)
            d027 = g027.step(chg_emb, timestamp_sec=0.5)

            max_linf = int(cell_linf.max())
            roi_linf = int(cell_linf[r1:r2, c1:c2].max())
            or_cells_16 = int(((cos_dist.cpu().numpy() > 0.04) | (cell_linf >= 16)).sum())
            or_cells_24 = int(((cos_dist.cpu().numpy() > 0.04) | (cell_linf >= 24)).sum())

            per_case.append(
                {
                    "case_id": c["case_id"],
                    "category": c["category"],
                    "expect_change": c["expect_change"],
                    "max_cos_dist": round(float(cos_dist.max().item()), 6),
                    "roi_max_cos_dist": round(float(roi_cos.max().item()), 6),
                    "roi_mean_cos_dist": round(float(roi_cos.mean().item()), 6),
                    "max_pixel_linf": max_linf,
                    "roi_max_pixel_linf": roi_linf,
                    "dirty_cells_040": int((cos_dist > 0.04).sum().item()),
                    "dirty_quads_040": len(d040.quad_coords),
                    "detected_040": d040.has_visual_update,
                    "dirty_cells_0274": int((cos_dist > 0.0274).sum().item()),
                    "dirty_quads_0274": len(d027.quad_coords),
                    "detected_0274": d027.has_visual_update,
                    "detected_tau040_or_linf16": or_cells_16 > 0,
                    "detected_tau040_or_linf24": or_cells_24 > 0,
                }
            )

        pos = [r for r in per_case if r["expect_change"]]
        neg = [r for r in per_case if not r["expect_change"]]
        results_by_model[label] = {
            "model_path": model_path,
            "d_llm": int(base_emb.shape[-1]),
            "load_sec": load_s,
            "num_positive_cases": len(pos),
            "num_negative_cases": len(neg),
            "recall_tau_040": round(sum(r["detected_040"] for r in pos) / max(len(pos), 1), 4),
            "recall_tau_0274": round(sum(r["detected_0274"] for r in pos) / max(len(pos), 1), 4),
            "recall_tau040_or_linf16": round(sum(r["detected_tau040_or_linf16"] for r in pos) / max(len(pos), 1), 4),
            "recall_tau040_or_linf24": round(sum(r["detected_tau040_or_linf24"] for r in pos) / max(len(pos), 1), 4),
            "fpr_tau_040": round(sum(r["detected_040"] for r in neg) / max(len(neg), 1), 4),
            "fpr_tau_0274": round(sum(r["detected_0274"] for r in neg) / max(len(neg), 1), 4),
            "fpr_tau040_or_linf16": round(sum(r["detected_tau040_or_linf16"] for r in neg) / max(len(neg), 1), 4),
            "fpr_tau040_or_linf24": round(sum(r["detected_tau040_or_linf24"] for r in neg) / max(len(neg), 1), 4),
            "missed_at_040": [r["case_id"] for r in pos if not r["detected_040"]],
            "missed_at_0274": [r["case_id"] for r in pos if not r["detected_0274"]],
            "per_case": per_case,
        }

        del vit, vis_mod
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {"probe": "astra_section06_gate_audit", "models": results_by_model}


# ---------------------------------------------------------------------------
# Probe 2: Astra 2-Corner Anchor Sparse-Delta Grounding Controlled Experiment
# ---------------------------------------------------------------------------

_GROUNDING_TARGETS: List[Tuple[float, float]] = [
    (0.14, 0.16),
    (0.84, 0.16),
    (0.14, 0.84),
    (0.84, 0.84),
    (0.50, 0.50),
    (0.26, 0.42),
    (0.74, 0.36),
    (0.34, 0.72),
    (0.68, 0.76),
    (0.50, 0.18),
    (0.18, 0.58),
    (0.82, 0.58),
]

_DISTRACTOR_CHUNK = (
    "System telemetry log: worker pool synced 142 cached chunks across nodes; "
    "network RTT median 1.4ms, disk queue depth 0.2, active session heartbeat nominal. "
    "Background indexer checked workspace files and verified checksums with zero errors. "
)

_FALLBACK_XY_RE = re.compile(r"(?:click\s*)?[\(\[]\s*(\d{1,4})\s*,\s*(\d{1,4})\s*[\)\]]", re.IGNORECASE)


def _render_grounding_canvas(
    raw_width: int,
    raw_height: int,
    target_xy: Optional[Tuple[float, float]] = None,
) -> Tuple[Image.Image, Optional[Tuple[float, float, float, float]]]:
    """Render deterministic desktop canvas at `(raw_width, raw_height)` with optional green Confirm button."""
    img = Image.new("RGB", (raw_width, raw_height), color=(244, 246, 250))
    d = ImageDraw.Draw(img)
    # Subtle window chrome so canvas edges have clear visual texture for corner anchors
    d.rectangle([0, 0, raw_width, 36], fill=(30, 41, 59))
    d.text((16, 10), f"Skydive Workspace  |  {raw_width}x{raw_height}", fill=(226, 232, 240))
    d.rectangle([0, raw_height - 28, raw_width, raw_height], fill=(226, 232, 240))
    d.text((raw_width - 140, raw_height - 20), "Status: Ready", fill=(51, 65, 85))
    # Subtle faint grid lines
    for gx in range(128, raw_width, 128):
        d.line([(gx, 36), (gx, raw_height - 28)], fill=(232, 236, 242), width=1)
    for gy in range(96, raw_height - 28, 96):
        d.line([(0, gy), (raw_width, gy)], fill=(232, 236, 242), width=1)

    if target_xy is None:
        return img, None

    cx = int(round(target_xy[0] * raw_width))
    cy = int(round(target_xy[1] * raw_height))
    bw, bh = 112, 40
    x1 = max(8, min(raw_width - bw - 8, cx - bw // 2))
    y1 = max(44, min(raw_height - bh - 36, cy - bh // 2))
    x2, y2 = x1 + bw, y1 + bh
    d.rectangle([x1, y1, x2, y2], fill=(22, 163, 74), outline=(15, 23, 42), width=2)
    d.text((x1 + 26, y1 + 13), "Confirm", fill=(255, 255, 255))
    bbox = (x1 / float(raw_width), y1 / float(raw_height), x2 / float(raw_width), y2 / float(raw_height))
    return img, bbox


def _parse_xy_from_output(
    text: str,
    width: int,
    height: int,
    coord_config: CoordConfig,
) -> Optional[Tuple[float, float]]:
    """Parse normalized `(x, y)` from either `<|act|>click(x,y)<|/act|>` or base-model `(x, y)` text."""
    try:
        step = parse_action_text(text, width=width, height=height, coord_config=coord_config)
        if step.x is not None and step.y is not None:
            return (float(step.x), float(step.y))
    except ValueError:
        pass
    m = _FALLBACK_XY_RE.search(text)
    if m:
        rx, ry = float(m.group(1)), float(m.group(2))
        if rx <= 1000.0 and ry <= 1000.0:
            return (rx / 1000.0, ry / 1000.0)
        return (min(1.0, rx / float(width)), min(1.0, ry / float(height)))
    return None


def _build_distractor_ids(tokenizer: Any, target_tokens: int) -> List[int]:
    if target_tokens <= 0:
        return []
    unit_ids = [int(i) for i in tokenizer.encode(_DISTRACTOR_CHUNK, add_special_tokens=False)]
    if not unit_ids:
        return []
    reps = math.ceil(target_tokens / float(len(unit_ids)))
    return (unit_ids * reps)[:target_tokens]


def _bbox_to_sparse_quads(
    bbox: Tuple[float, float, float, float],
    grid_hw: Tuple[int, int],
    *,
    force_corner_anchors: bool = False,
) -> List[Tuple[int, int]]:
    """Compute exact raster-sorted `1x4` horizontal quads covering `bbox` (plus optional 2-corner anchors)."""
    h_dim, w_dim = grid_hw
    n_q = w_dim // 4
    r1 = max(0, min(h_dim - 1, int(math.floor(bbox[1] * h_dim))))
    r2 = max(r1, min(h_dim - 1, int(math.ceil(bbox[3] * h_dim)) - 1))
    c1 = max(0, min(w_dim - 1, int(math.floor(bbox[0] * w_dim))))
    c2 = max(c1, min(w_dim - 1, int(math.ceil(bbox[2] * w_dim)) - 1))
    q1 = c1 // 4
    q2 = c2 // 4
    quads: set[Tuple[int, int]] = set()
    for r in range(r1, r2 + 1):
        for q in range(q1, q2 + 1):
            quads.add((r, 4 * q))
    if force_corner_anchors:
        quads.add((0, 0))
        quads.add((h_dim - 1, 4 * (n_q - 1)))
    return sorted(quads)


def run_probe_corners(
    model_specs: Sequence[Tuple[str, str, Optional[str], bool]],
    *,
    resolutions: Sequence[Tuple[int, int]] = ((1280, 704), (1024, 576), (1440, 896)),
    distractor_lengths: Sequence[int] = (0, 6000),
    num_targets: int = 12,
    force_sparse_delta: bool = True,
    device: str = "cuda:0",
    max_memory_gib: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
) -> Dict[str, Any]:
    """Run controlled 2-corner anchor A/B across resolutions, distractor context lengths, and models.

    `model_specs`: list of `(label, checkpoint_path, base_model_path, is_base_pretrained)`.
    When `force_sparse_delta=True` (default), bypasses global-attention keyframe fallback and injects
    STRICTLY the button-ROI `1x4` quads (`is_keyframe=False`) vs `button_quads ∪ {(0,0), (H-1, W-4)}`
    so every trial isolates pure sparse-delta M-RoPE/DeltaNet geometry (`Δvis = +4..+8` tokens!).
    """
    from skydive.protocol.ticks import build_visual_tick

    targets = _GROUNDING_TARGETS[:num_targets]
    all_models_out: Dict[str, Any] = {}

    for label, ckpt_path, base_path, is_base in model_specs:
        if not Path(ckpt_path).exists():
            all_models_out[label] = {"skipped": True, "reason": f"checkpoint not found: {ckpt_path}"}
            continue

        model, tokenizer, pt, vit = load_eval_model_and_vit(
            ckpt_path,
            base_model_path=base_path,
            device=device,
            max_memory_gib=max_memory_gib,
        )
        fam, eff = resolve_eval_model_family_and_effort(
            model,
            reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
        )
        max_toks = 40 if is_base else default_eval_max_tokens(fam, eff)
        coord_cfg = CoordConfig()
        model_cells: List[Dict[str, Any]] = []

        for raw_w, raw_h in resolutions:
            # Ensure exact W_merged % 4 == 0 via smart_resize_128x32 (1440x896 -> 1408x896, grid 28x44)
            scaled_w, scaled_h = (raw_w, raw_h) if (raw_w % 128 == 0 and raw_h % 32 == 0) else (
                max(128, (raw_w // 128) * 128),
                max(32, (raw_h // 32) * 32),
            )
            grid_hw = (scaled_h // 32, scaled_w // 32)
            base_img, _ = _render_grounding_canvas(raw_w, raw_h, target_xy=None)
            base_emb = vit.encode_frame(base_img, target_size=(scaled_w, scaled_h))

            # Pre-encode all target frames once per resolution
            target_items: List[Tuple[Tuple[float, float], Tuple[float, float, float, float], torch.Tensor]] = []
            for txy in targets:
                t_img, bbox = _render_grounding_canvas(raw_w, raw_h, target_xy=txy)
                assert bbox is not None
                t_emb = vit.encode_frame(t_img, target_size=(scaled_w, scaled_h))
                target_items.append((txy, bbox, t_emb))

            for dist_tok in distractor_lengths:
                dist_ids = _build_distractor_ids(tokenizer, dist_tok)

                for force_corners in (False, True):
                    gcfg = DualKeyGateConfig(
                        tau_sem_floor=0.0274,
                        k_sigma=3.0,
                        k_sigma_lossy=1.82,
                        force_corner_anchors=force_corners,
                    )
                    hits = 0
                    parsed = 0
                    l2_norms: List[float] = []
                    l2_pxs: List[float] = []
                    delta_quads_list: List[int] = []
                    delta_vis_toks: List[int] = []
                    per_trial: List[Dict[str, Any]] = []

                    for t_idx, (txy, bbox, t_emb) in enumerate(target_items):
                        rcfg = RunnerConfig(
                            grid_hw=grid_hw,
                            gate_config=gcfg,
                            compaction_config=CompactionConfig(
                                compaction_mode="c2_watermark_rich_dialogue",
                                context_window=16384,
                            ),
                            max_uninterrupted_tokens=max_toks,
                            model_family=fam,
                            reasoning_effort=eff,
                        )
                        runner = StatefulSessionRunner(
                            model=model,
                            tokenizer=tokenizer,
                            protocol_tokens=pt,
                            vit=vit,
                            config=rcfg,
                        )
                        goal = (
                            "A green 'Confirm' button will appear. Output ONLY click(x,y) using integer coordinates in 0..1000."
                            if is_base
                            else "Click the green 'Confirm' button as soon as it appears."
                        )
                        runner.start_session(
                            initial_frame_embeds=base_emb,
                            timestamp_sec=0.0,
                            user_goal=goal,
                        )
                        if dist_ids:
                            # Inject pure text distractor tokens to decay DeltaNet recurrent state
                            for off in range(0, len(dist_ids), 2048):
                                chunk = dist_ids[off : off + 2048]
                                cres = runner.cursor.step(chunk)
                                runner._forward_chunk(chunk, cres.position_ids, cres.ple_input_ids.tolist())

                        if force_sparse_delta:
                            sparse_quads = _bbox_to_sparse_quads(
                                bbox,
                                grid_hw,
                                force_corner_anchors=force_corners,
                            )
                            embed_chunks = [
                                t_emb[h_idx, w0 : w0 + 4, :].detach().clone()
                                for h_idx, w0 in sparse_quads
                            ]
                            sparse_vis = torch.cat(embed_chunks, dim=0)
                            tick = build_visual_tick(
                                l_before=runner.seq_len,
                                timestamp_sec=2.0,
                                quad_coords=sparse_quads,
                                tokenizer=tokenizer,
                                protocol_tokens=pt,
                                is_keyframe=False,
                            )
                            runner.ingest_tick(tick, visual_embeds=sparse_vis)
                            is_kf_flag = False
                            n_q = len(sparse_quads)
                        else:
                            dec, tick, _ = runner.ingest_frame_embeds(t_emb, timestamp_sec=2.0)
                            is_kf_flag = bool(dec.is_keyframe)
                            n_q = len(dec.quad_coords)
                        if is_base:
                            cue = tokenizer.encode(
                                "\nRespond immediately with the exact button center as click(x,y): click(",
                                add_special_tokens=False,
                            )
                            cres = runner.cursor.step(cue)
                            runner._forward_chunk(cue, cres.position_ids, cres.ple_input_ids.tolist())
                        out = runner.decode_micro_turn(external_event_pending=lambda: False)
                        raw_out = ("click(" + out.generated_text) if is_base else out.generated_text
                        pred_xy = _parse_xy_from_output(raw_out, scaled_w, scaled_h, coord_cfg)

                        cx_true = 0.5 * (bbox[0] + bbox[2])
                        cy_true = 0.5 * (bbox[1] + bbox[3])
                        delta_quads_list.append(n_q)
                        delta_vis_toks.append(4 * n_q)

                        hit = False
                        l2_n: Optional[float] = None
                        l2_p: Optional[float] = None
                        if pred_xy is not None:
                            parsed += 1
                            dx = pred_xy[0] - cx_true
                            dy = pred_xy[1] - cy_true
                            l2_n = math.hypot(dx, dy)
                            l2_p = math.hypot(dx * raw_w, dy * raw_h)
                            l2_norms.append(l2_n)
                            l2_pxs.append(l2_p)
                            hit = (
                                (bbox[0] - 0.02) <= pred_xy[0] <= (bbox[2] + 0.02)
                                and (bbox[1] - 0.02) <= pred_xy[1] <= (bbox[3] + 0.02)
                            )
                            if hit:
                                hits += 1

                        per_trial.append(
                            {
                                "trial": t_idx,
                                "true_xy": [round(cx_true, 4), round(cy_true, 4)],
                                "pred_xy": [round(pred_xy[0], 4), round(pred_xy[1], 4)] if pred_xy else None,
                                "hit": hit,
                                "l2_norm": round(l2_n, 4) if l2_n is not None else None,
                                "l2_px": round(l2_p, 2) if l2_p is not None else None,
                                "is_keyframe": is_kf_flag,
                                "delta_quads": n_q,
                                "raw_output": raw_out[:120],
                            }
                        )

                    n_tr = len(target_items)
                    model_cells.append(
                        {
                            "raw_resolution": f"{raw_w}x{raw_h}",
                            "scaled_resolution": f"{scaled_w}x{scaled_h}",
                            "grid_hw": list(grid_hw),
                            "distractor_tokens": dist_tok,
                            "force_corner_anchors": force_corners,
                            "num_trials": n_tr,
                            "parse_rate": round(parsed / max(n_tr, 1), 4),
                            "bbox_hit_rate": round(hits / max(n_tr, 1), 4),
                            "mean_l2_norm": round(float(np.mean(l2_norms)), 4) if l2_norms else None,
                            "median_l2_norm": round(float(np.median(l2_norms)), 4) if l2_norms else None,
                            "mean_l2_px": round(float(np.mean(l2_pxs)), 2) if l2_pxs else None,
                            "mean_delta_quads": round(float(np.mean(delta_quads_list)), 2),
                            "mean_delta_vis_tokens": round(float(np.mean(delta_vis_toks)), 2),
                            "trials": per_trial,
                        }
                    )

        # Compute paired summary (corners=True minus corners=False)
        paired: List[Dict[str, Any]] = []
        by_key = {
            (c["raw_resolution"], c["distractor_tokens"], c["force_corner_anchors"]): c for c in model_cells
        }
        for raw_w, raw_h in resolutions:
            rk = f"{raw_w}x{raw_h}"
            for dist_tok in distractor_lengths:
                c0 = by_key[(rk, dist_tok, False)]
                c1 = by_key[(rk, dist_tok, True)]
                paired.append(
                    {
                        "resolution": rk,
                        "distractor_tokens": dist_tok,
                        "hit_rate_off": c0["bbox_hit_rate"],
                        "hit_rate_on": c1["bbox_hit_rate"],
                        "delta_hit_rate": round(c1["bbox_hit_rate"] - c0["bbox_hit_rate"], 4),
                        "mean_l2_px_off": c0["mean_l2_px"],
                        "mean_l2_px_on": c1["mean_l2_px"],
                        "delta_l2_px": (
                            round(c1["mean_l2_px"] - c0["mean_l2_px"], 2)
                            if (c0["mean_l2_px"] is not None and c1["mean_l2_px"] is not None)
                            else None
                        ),
                        "delta_vis_tokens": round(c1["mean_delta_vis_tokens"] - c0["mean_delta_vis_tokens"], 2),
                    }
                )

        all_models_out[label] = {
            "checkpoint": ckpt_path,
            "is_base_pretrained": is_base,
            "paired_summary": paired,
            "cells": model_cells,
        }

        del model, vit
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {"probe": "astra_2corner_anchor_grounding", "models": all_models_out}


# ---------------------------------------------------------------------------
# Probe 3: Closed-Loop Unseen Apps (16 Tasks) A/B for 2-Corner Anchors
# ---------------------------------------------------------------------------


def run_probe_unseen_corners(
    model_specs: Sequence[Tuple[str, str, Optional[str]]],
    *,
    device: str = "cuda:0",
    max_memory_gib: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run closed-loop Unseen Apps (`16` tasks) A/B (`force_corner_anchors=False` vs `True`)."""
    out: Dict[str, Any] = {}
    for label, ckpt_path, base_path in model_specs:
        if not Path(ckpt_path).exists():
            out[label] = {"skipped": True, "reason": f"checkpoint not found: {ckpt_path}"}
            continue
        model, tok, pt, vit = load_eval_model_and_vit(
            ckpt_path,
            base_model_path=base_path,
            device=device,
            max_memory_gib=max_memory_gib,
        )
        fam, eff = resolve_eval_model_family_and_effort(
            model,
            reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
        )
        res_pair: Dict[str, Any] = {}
        for force_corners in (False, True):
            gcfg = DualKeyGateConfig(
                tau_sem_floor=0.0274,
                k_sigma=3.0,
                k_sigma_lossy=1.82,
                force_corner_anchors=force_corners,
            )
            ua = evaluate_unseen_apps_closed_loop(
                model,
                tok,
                pt,
                vit,
                gate_config=gcfg,
                seed=seed,
                use_playwright=True,
                model_family=fam,
                reasoning_effort=eff,
                compaction_mode="c2_watermark_rich_dialogue",
            )
            key = "corners_on" if force_corners else "corners_off"
            res_pair[key] = {
                "overall_task_success_rate": ua["overall_task_success_rate"],
                "num_tasks": ua["num_tasks"],
                "per_app": ua["per_app"],
                "premature_click_rate": ua["premature_click_rate"],
                "hazard_calibration_ece": ua["hazard_calibration_ece"],
                "guard_rejection_count": ua["guard_rejection_count"],
                "guard_rejection_recovery_rate": ua["guard_rejection_recovery_rate"],
                "strict_guard_recovery_rate": ua["strict_guard_recovery_rate"],
                "avg_guest_completion_sec": ua["avg_guest_completion_sec"],
            }
        res_pair["delta_overall_success"] = round(
            res_pair["corners_on"]["overall_task_success_rate"]
            - res_pair["corners_off"]["overall_task_success_rate"],
            4,
        )
        out[label] = res_pair
        del model, vit
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {"probe": "astra_2corner_unseen_apps_ab", "models": out}


def main() -> None:
    parser = argparse.ArgumentParser(description="Astra Visual Compression & 2-Corner Anchor Probes (#649)")
    parser.add_argument("--probe-gate", action="store_true", help="Run Astra Sec-06 4-corner-case ViT gate audit")
    parser.add_argument("--probe-corners", action="store_true", help="Run 2-corner anchor multi-res/long-ctx grounding A/B")
    parser.add_argument("--probe-unseen-corners", action="store_true", help="Run 2-corner anchor Unseen Apps (16 tasks) A/B")
    parser.add_argument("--all", action="store_true", help="Run all 3 probes")
    parser.add_argument("--qwen35-base", default=os.path.join(os.environ.get("SKY_OSS_CKPT", "./checkpoints"), "models/Qwen3.5-4B"))
    parser.add_argument("--qwen4-base", default=os.path.join(os.environ.get("SKY_OSS_CKPT", "./checkpoints"), "models/Qwen4-35B-A3B"))
    parser.add_argument(
        "--ablation-a-ckpt",
        default=os.path.join(os.environ.get("SKY_OSS_CKPT", "./checkpoints"), "sft_v2/tier_a_p0_clean_delta/final"),
    )
    parser.add_argument(
        "--tier-b-pp-ckpt",
        default=os.path.join(os.environ.get("SKY_OSS_CKPT", "./checkpoints"), "sft_v2/tier_b_pp_4b_full/final"),
    )
    parser.add_argument(
        "--tier-b-pp-cal-ckpt",
        default=os.path.join(os.environ.get("SKY_OSS_CKPT", "./checkpoints"), "sft_v2/tier_b_pp_4b_cal/final"),
    )
    parser.add_argument(
        "--qwen4-ckpt",
        default=os.path.join(os.environ.get("SKY_OSS_CKPT", "./checkpoints"), "sft_v2/qwen4_35b_full_fsdp2/final"),
    )
    parser.add_argument(
        "--corner-models",
        default="base,ablation_a,tier_b_pp,tier_b_pp_cal",
        help="Comma-separated subset of models for --probe-corners (e.g. 'base,tier_b_pp_cal,qwen4')",
    )
    parser.add_argument(
        "--no-force-sparse-delta",
        action="store_true",
        help="Disable forced sparse-quad injection in --probe-corners (use raw DualKeyBeliefGate)",
    )
    parser.add_argument("--device", default="cuda:0", help="cuda:0 (4B) or auto (multi-GPU Qwen4-35B-A3B)")
    parser.add_argument("--max-memory-gib", type=int, default=None)
    parser.add_argument("--reasoning-effort", default=None, choices=["off", "low", "high", "xhigh"])
    parser.add_argument("--num-targets", type=int, default=12)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    run_gate = args.probe_gate or args.all
    run_corners = args.probe_corners or args.all
    run_unseen = args.probe_unseen_corners or args.all
    if not (run_gate or run_corners or run_unseen):
        parser.error("Specify at least one of --probe-gate, --probe-corners, --probe-unseen-corners, or --all")

    report: Dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    if run_gate:
        vit_specs = [
            ("Qwen3.5-4B", args.qwen35_base),
            ("Qwen4-35B-A3B", args.qwen4_base),
        ]
        report["gate_audit"] = run_probe_gate(vit_specs, device=args.device)
        print("[probe-gate]", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_case"} for k, v in report["gate_audit"]["models"].items()}, indent=2), flush=True)

    if run_corners:
        wanted = {s.strip() for s in args.corner_models.split(",") if s.strip()}
        catalog: List[Tuple[str, str, str, Optional[str], bool]] = [
            ("base", "base_qwen35_4b", args.qwen35_base, None, True),
            ("ablation_a", "sft_ablation_a_4b", args.ablation_a_ckpt, args.qwen35_base, False),
            ("tier_b_pp", "sft_tier_b_pp_4b", args.tier_b_pp_ckpt, args.qwen35_base, False),
            ("tier_b_pp_cal", "sft_tier_b_pp_cal_4b", args.tier_b_pp_cal_ckpt, args.qwen35_base, False),
            ("qwen4_base", "base_qwen4_35b", args.qwen4_base, None, True),
            ("qwen4", "sft_qwen4_35b", args.qwen4_ckpt, args.qwen4_base, False),
        ]
        corner_models: List[Tuple[str, str, Optional[str], bool]] = [
            (label, path, base, is_base)
            for key, label, path, base, is_base in catalog
            if key in wanted and Path(path).exists()
        ]
        report["corner_grounding"] = run_probe_corners(
            corner_models,
            num_targets=args.num_targets,
            force_sparse_delta=not args.no_force_sparse_delta,
            device=args.device,
            max_memory_gib=args.max_memory_gib,
            reasoning_effort=args.reasoning_effort,
        )
        for mname, mres in report["corner_grounding"]["models"].items():
            if "paired_summary" in mres:
                print(f"[probe-corners:{mname}]", json.dumps(mres["paired_summary"], indent=2), flush=True)

    if run_unseen:
        wanted = {s.strip() for s in args.corner_models.split(",") if s.strip()}
        unseen_models: List[Tuple[str, str, Optional[str]]] = []
        if "qwen4" in wanted and Path(args.qwen4_ckpt).exists():
            unseen_models.append(("sft_qwen4_35b", args.qwen4_ckpt, args.qwen4_base))
        else:
            unseen_models.append(("sft_ablation_a_4b", args.ablation_a_ckpt, args.qwen35_base))
            if Path(args.tier_b_pp_ckpt).exists():
                unseen_models.append(("sft_tier_b_pp_4b", args.tier_b_pp_ckpt, args.qwen35_base))
        report["unseen_apps_corners"] = run_probe_unseen_corners(
            unseen_models,
            device=args.device,
            max_memory_gib=args.max_memory_gib,
            reasoning_effort=args.reasoning_effort,
        )
        print("[probe-unseen-corners]", json.dumps(report["unseen_apps_corners"], indent=2), flush=True)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[eval_astra_visual_probes] wrote {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
