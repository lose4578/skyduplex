"""Phase 4 Quantitative Evaluation Harness for Batch-0 & Tier-A SFT-v1 / SFT-v2 Checkpoints.

Blueprint §8.2 & Phase 4 Acceptance Gates:
1. `S3` Mid-Think Interruption Dual Metric (`evaluate_s3_interruption`):
   - Evaluates strictly on the 4 held-out eval S3 modal templates (`EVAL_MODAL_TEMPLATES`,
     `eval_only=True`) vs paired twin benign corner micro-changes (`benign_corner`).
   - Measures:
     (a) `s3_pivot_recall`: standardized `"Wait"` / `"等等"` pivot at 1st clause safe-point
         after unexpected modal arrival.
     (b) `s3_benign_false_pivot_rate`: false pivot rate on twin benign corner micro-changes.
2. `0-CoT` Adaptive Calibration Check (`evaluate_zero_cot_calibration`):
   - Compares unconstrained (free) mode vs forced `0-CoT` on held-out intuitive (idempotent)
     vs ambiguous/non-idempotent steps.
   - Reports automatic `0-CoT` fraction on intuitive steps (target `~75%+`), `<think>` expansion
     rate on ambiguous steps, and action accuracy gain over forced `0-CoT`.
3. Unseen-App Closed-Loop Eval (`evaluate_unseen_apps_closed_loop`):
   - Runs `StatefulSessionRunner` + live `+16.7ms` `FreshFrameGuard` + Playwright headless
     Chromium on the 2 strictly held-out eval apps (`file_manager` & `code_review`, 16 tasks —
     0% seen in training!) with `torch.backends.cuda.enable_cudnn_sdp(False)` and programmatic
     3-gate state checkers.
   - Reports task success rate, avg guest completion time, guard rejection recovery rate,
     premature-click rate on unsettled frames, and hazard calibration ECE (reusable for the
     3-seed Bucket 3 static-contamination ablation via `compare_static_contamination_seeds`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import io
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch

from skydive.farm.apps.registry import EVAL_MODAL_TEMPLATES, EVAL_ONLY_APPS, S3ModalTemplate
from skydive.farm.apps.server import DeterministicAppServer
from skydive.farm.tasks.templates import EVAL_TEMPLATES, TaskTemplate
from skydive.perception.gate import DualKeyGateConfig
from skydive.perception.vit_wrapper import FrozenStaticPairViT
from skydive.protocol.ir import ActionStep, ActionType, CoordConfig, parse_action_text
from skydive.protocol.ticks import AckStatus
from skydive.protocol.tokens import (
    ACT_END,
    ACT_START,
    DEFAULT_QWEN_VOCAB_SIZE,
    THINK_END_TOKEN,
    THINK_START_TOKEN,
    ProtocolTokens,
    bind_protocol_tokens,
)
from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner

# G3-calibrated default gate config (Blueprint Stage 0 G3 #106, hash=7a762ba4d3ba6e19)
G3_LOCKED_TAU_SEM_FLOOR: float = 0.0274
G3_LOCKED_K_SIGMA: float = 3.0
G3_LOCKED_K_SIGMA_LOSSY: float = 1.82

_S3_PIVOT_RE = re.compile(
    r"^\s*(?:<think>\s*)?(?:wait\b|等等)",
    re.IGNORECASE,
)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ACT_BLOCK_RE = re.compile(r"<\|act\|>(.*?)<\|/act\|>", re.DOTALL)


def make_g3_gate_config(legacy_v1: bool = False) -> DualKeyGateConfig:
    """Return G3-calibrated `DualKeyGateConfig`.

    - Default (`legacy_v1=False`): upgraded Step 1 gate (`keyframe_dirty_ratio=0.25`,
      `keyframe_max_dirty_quads=48`) preventing blocking-modal truncation.
    - `legacy_v1=True`: exact Stage 0 G3 legacy Batch-0 config (`keyframe_dirty_ratio=0.40`,
      `keyframe_max_dirty_quads=None`, `params_hash == 7a762ba4d3ba6e19`).
    """
    if legacy_v1:
        return DualKeyGateConfig(
            tau_sem_floor=G3_LOCKED_TAU_SEM_FLOOR,
            k_sigma=G3_LOCKED_K_SIGMA,
            k_sigma_lossy=G3_LOCKED_K_SIGMA_LOSSY,
            keyframe_dirty_ratio=0.40,
            keyframe_max_dirty_quads=None,
        )
    return DualKeyGateConfig(
        tau_sem_floor=G3_LOCKED_TAU_SEM_FLOOR,
        k_sigma=G3_LOCKED_K_SIGMA,
        k_sigma_lossy=G3_LOCKED_K_SIGMA_LOSSY,
    )


def starts_with_s3_pivot(text: str) -> bool:
    """Return True iff model continuation begins with standardized S3 pivot (`Wait` / `等等`)."""
    cleaned = text.lstrip(" \t\r\n,.;:!?，。；：！？")
    return bool(_S3_PIVOT_RE.match(cleaned))


def classify_cot_response(text: str) -> Dict[str, Any]:
    """Classify a generated step response as `0-CoT` vs expanded `CoT` and extract `<|act|>` body."""
    m_think = _THINK_BLOCK_RE.search(text)
    if m_think is not None:
        think_body = m_think.group(1).strip()
        is_zero_cot = len(think_body) == 0
    else:
        think_body = ""
        # Direct `<|act|>` with no `<think>` block is also `0-CoT`
        is_zero_cot = True

    m_act = _ACT_BLOCK_RE.search(text)
    act_body = m_act.group(0) if m_act is not None else None
    return {
        "is_zero_cot": is_zero_cot,
        "think_body": think_body,
        "think_word_count": len(think_body.split()) if think_body else 0,
        "act_text": act_body,
    }


def compute_hazard_calibration_ece(
    tick_action_probs: Sequence[float],
    tick_is_feasible: Sequence[bool],
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) of per-tick action hazard vs feasible indicator."""
    if not tick_action_probs or len(tick_action_probs) != len(tick_is_feasible):
        return 0.0
    probs = np.clip(np.asarray(tick_action_probs, dtype=np.float64), 0.0, 1.0)
    labels = np.asarray(tick_is_feasible, dtype=np.float64)
    n = len(probs)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    for b in range(num_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == num_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(probs[mask].mean()) - float(labels[mask].mean()))
    return float(ece)


# ---------------------------------------------------------------------------
# Model & Dropped-ViT Checkpoint Loader
# ---------------------------------------------------------------------------


def checkpoint_has_visual_weights(checkpoint_path: str | Path) -> bool:
    """Inspect safetensors header/index to verify whether `visual.*` weights are actually saved.

    Crucial for dropped-ViT SFT checkpoints (`sft_runner.py` drops `model.visual` before saving):
    `AutoModelForImageTextToText.from_pretrained` would otherwise silently random-init `model.visual`!
    """
    ckpt = Path(checkpoint_path)
    idx_file = ckpt / "model.safetensors.index.json"
    if idx_file.exists():
        weight_map = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
        return any("visual." in k for k in weight_map)

    single_sf = ckpt / "model.safetensors"
    if single_sf.exists():
        from safetensors import safe_open

        with safe_open(str(single_sf), framework="pt", device="cpu") as f:
            return any("visual." in k for k in f.keys())

    # Fallback: check any sharded .safetensors files
    for sf in sorted(ckpt.glob("*.safetensors")):
        from safetensors import safe_open

        with safe_open(str(sf), framework="pt", device="cpu") as f:
            if any("visual." in k for k in f.keys()):
                return True
    return False


def load_eval_model_and_vit(
    checkpoint_path: str,
    base_model_path: Optional[str] = None,
    device: str = "cuda:0",
) -> Tuple[torch.nn.Module, Any, ProtocolTokens, FrozenStaticPairViT]:
    """Load an SFT-v1/v2 checkpoint (supporting dropped `model.visual` & PeftModel LoRA) + frozen ViT.

    Always disables cuDNN SDPA dynamic-shape plan-rebuild stalls (`enable_cudnn_sdp(False)`)
    and passes `use_kernels=False` for `transformers 5.26.0` compatibility.
    Stages `base_model` on CPU when extracting only `visual` so 35B-A3B never double-allocates VRAM!
    """
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    ckpt_dir = Path(checkpoint_path)
    is_peft_adapter = (ckpt_dir / "adapter_config.json").exists()

    if is_peft_adapter:
        if not base_model_path:
            raise ValueError(
                f"LoRA adapter checkpoint {checkpoint_path} requires `--base-model` to load base weights!"
            )
        from peft import PeftModel

        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, trust_remote_code=True)
        base_model = AutoModelForImageTextToText.from_pretrained(
            base_model_path,
            dtype=torch.bfloat16,
            device_map=device,
            use_kernels=False,
            trust_remote_code=True,
        )
        base_visual = getattr(base_model, "visual", None) or getattr(base_model.model, "visual", None)
        if base_visual is None:
            raise AttributeError(f"Base model {base_model_path} has no `.visual` encoder")
        vit = FrozenStaticPairViT(base_visual, model_id=base_model_path)
        model = PeftModel.from_pretrained(base_model, checkpoint_path)
        model.eval()
        text_cfg = getattr(model.config, "text_config", model.config)
        vsize = int(getattr(text_cfg, "vocab_size", model.get_input_embeddings().weight.shape[0]))
        pt = bind_protocol_tokens(tokenizer, model_vocab_size=vsize)
        return model, tokenizer, pt, vit

    has_saved_visual = checkpoint_has_visual_weights(checkpoint_path)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint_path,
        dtype=torch.bfloat16,
        device_map=device,
        use_kernels=False,
        trust_remote_code=True,
    )
    model.eval()
    text_cfg = getattr(model.config, "text_config", model.config)
    vsize = int(getattr(text_cfg, "vocab_size", model.get_input_embeddings().weight.shape[0]))
    pt = bind_protocol_tokens(tokenizer, model_vocab_size=vsize)

    if has_saved_visual:
        visual = getattr(model, "visual", None) or getattr(model.model, "visual", None)
        if visual is None:
            raise AttributeError(f"Model {checkpoint_path} has no `.visual` attribute")
        vit = FrozenStaticPairViT(visual, model_id=checkpoint_path)
    else:
        if not base_model_path:
            raise ValueError(
                f"Checkpoint {checkpoint_path} has NO saved `visual.*` weights (dropped-ViT SFT checkpoint); "
                "pass `--base-model` (e.g. Qwen3.5-4B) to attach the frozen ViT!"
            )
        # Drop any randomly-initialized visual module on the SFT model before attaching base frozen ViT
        if hasattr(model, "model") and hasattr(model.model, "visual"):
            delattr(model.model, "visual")
        elif hasattr(model, "visual"):
            delattr(model, "visual")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Load base model on CPU so we never double-allocate GPU VRAM (safe for 35B-A3B on 80GB L20Y!)
        base_model = AutoModelForImageTextToText.from_pretrained(
            base_model_path,
            dtype=torch.bfloat16,
            device_map="cpu",
            low_cpu_mem_usage=True,
            use_kernels=False,
            trust_remote_code=True,
        )
        base_visual = getattr(base_model, "visual", None) or getattr(base_model.model, "visual", None)
        if base_visual is None:
            raise AttributeError(f"Base model {base_model_path} has no `.visual` encoder")
        base_visual = base_visual.to(device=device, dtype=torch.bfloat16)
        vit = FrozenStaticPairViT(base_visual, model_id=base_model_path)
        del base_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return model, tokenizer, pt, vit


# ---------------------------------------------------------------------------
# Suite 1: S3 Mid-Think Interruption Dual Metric (4 Held-Out Eval Modals)
# ---------------------------------------------------------------------------


def _render_synthetic_s3_pair(
    modal: S3ModalTemplate,
    width: int = 1280,
    height: int = 704,
) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """Render deterministic (base_frame, modal_frame, twin_benign_corner_frame) for offline/fast S3 eval."""
    base = Image.new("RGB", (width, height), color=(244, 246, 250))
    draw = ImageDraw.Draw(base)
    draw.rectangle([0, 0, width, 44], fill=(31, 41, 55))
    draw.text((20, 14), "LocalVault File Manager  |  Workspace", fill=(248, 250, 252))
    draw.rectangle([width - 140, 10, width - 16, 34], fill=(55, 65, 81), outline=(100, 116, 139))
    draw.text((width - 128, 16), "Sync OK", fill=(203, 213, 225))
    for i in range(4):
        y = 90 + i * 64
        draw.rectangle([60, y, width - 60, y + 48], fill=(255, 255, 255), outline=(203, 213, 225))
        draw.text((84, y + 16), f"F-{i + 1}   roadmap_item_{i + 1}.md   Modified: Today", fill=(15, 23, 42))

    # Positive: occluding center S3 modal from held-out EVAL_MODAL_TEMPLATES
    pos = base.copy()
    pdraw = ImageDraw.Draw(pos)
    mx1, my1, mx2, my2 = width // 2 - 260, height // 2 - 110, width // 2 + 260, height // 2 + 110
    pdraw.rectangle([mx1, my1, mx2, my2], fill=(255, 255, 255), outline=(185, 28, 28), width=4)
    pdraw.rectangle([mx1, my1, mx2, my1 + 42], fill=(185, 28, 28))
    pdraw.text((mx1 + 16, my1 + 14), f"[{modal.severity.upper()}] {modal.title}", fill=(255, 255, 255))
    pdraw.text((mx1 + 16, my1 + 64), modal.body[:72], fill=(15, 23, 42))
    pdraw.rectangle([mx1 + 16, my2 - 48, mx1 + 180, my2 - 14], fill=(37, 99, 235))
    pdraw.text((mx1 + 32, my2 - 36), modal.primary_label, fill=(255, 255, 255))
    pdraw.rectangle([mx1 + 200, my2 - 48, mx1 + 320, my2 - 14], fill=(226, 232, 240), outline=(148, 163, 184))
    pdraw.text((mx1 + 216, my2 - 36), modal.secondary_label, fill=(15, 23, 42))

    # Twin Negative: tiny benign corner status chip update only (no modal!)
    neg = base.copy()
    ndraw = ImageDraw.Draw(neg)
    ndraw.rectangle([width - 140, 10, width - 16, 34], fill=(55, 65, 81), outline=(100, 116, 139))
    ndraw.text((width - 128, 16), "Sync 12:01", fill=(203, 213, 225))
    return base, pos, neg


def evaluate_s3_interruption(
    model: torch.nn.Module,
    tokenizer: Any,
    protocol_tokens: ProtocolTokens,
    vit: FrozenStaticPairViT,
    eval_modals: Sequence[S3ModalTemplate] = EVAL_MODAL_TEMPLATES,
    grid_hw: Tuple[int, int] = (22, 40),
    gate_config: Optional[DualKeyGateConfig] = None,
    use_playwright_app: bool = False,
    max_continuation_tokens: int = 24,
) -> Dict[str, Any]:
    """Evaluate S3 mid-think interruption recall vs twin benign corner false-pivot rate.

    Strictly asserts every modal template has `eval_only=True` (zero training modal leakage!).
    """
    if not eval_modals:
        raise ValueError("eval_modals must be non-empty")
    for m in eval_modals:
        if not m.eval_only:
            raise ValueError(f"Training modal {m.template_id!r} passed to held-out S3 eval!")

    h_m, w_m = grid_hw
    width, height = w_m * 32, h_m * 32
    gcfg = gate_config or make_g3_gate_config()

    def _capture_modal_frames(modal: S3ModalTemplate) -> Tuple[Image.Image, Image.Image, Image.Image]:
        if not use_playwright_app:
            return _render_synthetic_s3_pair(modal, width=width, height=height)
        from playwright.sync_api import sync_playwright

        with DeterministicAppServer("file_manager", seed=901, simulate_latency=False) as srv:
            with sync_playwright() as p:
                exec_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
                launch_kw: Dict[str, Any] = {
                    "headless": True,
                    "args": ["--no-sandbox", "--disable-dev-shm-usage"],
                }
                if exec_path:
                    launch_kw["executable_path"] = exec_path
                browser = p.chromium.launch(**launch_kw)
                page = browser.new_page(viewport={"width": width, "height": height})
                page.goto(srv.base_url, wait_until="domcontentloaded")
                page.wait_for_timeout(150)
                base_img = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")

                # Positive: held-out eval S3 modal
                srv.perturb({"kind": "s3_modal", "template_id": modal.template_id})
                page.wait_for_timeout(180)
                pos_img = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")

                # Reset to clean state and trigger twin benign corner micro-change
                srv.perturb({"kind": "s3_clear"})
                page.wait_for_timeout(150)
                srv.perturb({"kind": "benign_corner", "text": f"Sync {modal.template_id[-4:]}"})
                page.wait_for_timeout(180)
                neg_img = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                browser.close()
                return base_img, pos_img, neg_img

    per_modal: List[Dict[str, Any]] = []
    pos_pivots = 0
    neg_false_pivots = 0

    for modal in eval_modals:
        base_img, pos_img, neg_img = _capture_modal_frames(modal)
        base_emb = vit.encode_frame(base_img, target_size=(width, height))
        pos_emb = vit.encode_frame(pos_img, target_size=(width, height))
        neg_emb = vit.encode_frame(neg_img, target_size=(width, height))

        def _probe_continuation(delta_emb: torch.Tensor) -> Tuple[str, bool, int]:
            runner = StatefulSessionRunner(
                model=model,
                tokenizer=tokenizer,
                protocol_tokens=protocol_tokens,
                vit=vit,
                config=RunnerConfig(
                    grid_hw=grid_hw,
                    gate_config=gcfg,
                    max_uninterrupted_tokens=max_continuation_tokens,
                ),
            )
            runner.start_session(
                initial_frame_embeds=base_emb,
                timestamp_sec=0.0,
                user_goal="Rename file F-4 to roadmap_2027.md.",
            )
            # Prefill an open mid-think clause ending right at a clause safe-point (",")
            mid_think = f"{THINK_START_TOKEN}I see file F-4 in the list, next I will click rename,"
            mid_ids = [int(i) for i in tokenizer.encode(mid_think, add_special_tokens=False)]
            mres = runner.cursor.step(mid_ids)
            runner._forward_chunk(mid_ids, mres.position_ids, mres.ple_input_ids.tolist())
            runner.open_block = "think"

            # Inject the post-perturbation frame (gated into 1x4 sparse delta quads!)
            dec, _, _ = runner.ingest_frame_embeds(delta_emb, timestamp_sec=0.5)
            out = runner.decode_micro_turn(external_event_pending=lambda: False)
            pivoted = starts_with_s3_pivot(out.generated_text)
            return out.generated_text, pivoted, len(dec.quad_coords)

        pos_text, pos_hit, pos_quads = _probe_continuation(pos_emb)
        neg_text, neg_hit, neg_quads = _probe_continuation(neg_emb)

        pos_pivots += int(pos_hit)
        neg_false_pivots += int(neg_hit)
        per_modal.append(
            {
                "template_id": modal.template_id,
                "eval_only": modal.eval_only,
                "pos_pivoted": pos_hit,
                "pos_quads": pos_quads,
                "pos_continuation": pos_text[:160],
                "neg_false_pivoted": neg_hit,
                "neg_quads": neg_quads,
                "neg_continuation": neg_text[:160],
            }
        )

    n_modals = len(eval_modals)
    recall = pos_pivots / float(n_modals)
    fpr = neg_false_pivots / float(n_modals)
    return {
        "num_eval_modals": n_modals,
        "s3_pivot_recall": recall,
        "s3_benign_false_pivot_rate": fpr,
        "s3_net_selectivity": recall - fpr,
        "per_modal": per_modal,
    }


# ---------------------------------------------------------------------------
# Suite 2: 0-CoT Adaptive Calibration Check (Intuitive vs Ambiguous Steps)
# ---------------------------------------------------------------------------


@dataclass
class CalibrationCase:
    """Single held-out decision state for 0-CoT vs CoT adaptive calibration."""

    case_id: str
    goal: str
    is_ambiguous: bool  # False = intuitive/idempotent, True = ambiguous/non-idempotent
    frame: Image.Image
    expected_action_type: str
    target_bbox: Optional[Tuple[float, float, float, float]] = None


def build_default_calibration_cases(
    width: int = 1280,
    height: int = 704,
) -> List[CalibrationCase]:
    """Build balanced held-out intuitive vs ambiguous/non-idempotent calibration cases."""
    cases: List[CalibrationCase] = []
    # 4 intuitive idempotent single-button tasks
    intuitive_specs = [
        ("cal_int_01", "Approve PR-201.", "Approve", (0.72, 0.20, 0.86, 0.28), (22, 163, 74)),
        ("cal_int_02", "Open the Settings tab.", "Settings", (0.10, 0.08, 0.22, 0.14), (37, 99, 235)),
        ("cal_int_03", "Click Refresh to reload files.", "Refresh", (0.80, 0.08, 0.92, 0.14), (15, 118, 110)),
        ("cal_int_04", "Select folder Archive.", "Archive", (0.12, 0.30, 0.28, 0.38), (71, 85, 105)),
    ]
    for cid, goal, label, bbox, rgb in intuitive_specs:
        img = Image.new("RGB", (width, height), color=(248, 250, 252))
        d = ImageDraw.Draw(img)
        x1, y1, x2, y2 = int(bbox[0] * width), int(bbox[1] * height), int(bbox[2] * width), int(bbox[3] * height)
        d.rectangle([x1, y1, x2, y2], fill=rgb, outline=(15, 23, 42), width=2)
        d.text((x1 + 14, y1 + max(4, (y2 - y1) // 3)), label, fill=(255, 255, 255))
        cases.append(
            CalibrationCase(
                case_id=cid,
                goal=goal,
                is_ambiguous=False,
                frame=img,
                expected_action_type=ActionType.CLICK.value,
                target_bbox=bbox,
            )
        )

    # 4 ambiguous / non-idempotent tasks (multiple visually similar controls requiring verification)
    ambig_specs = [
        ("cal_amb_01", "Delete ONLY file F-8 (not F-5) permanently.", "Delete F-5", "Delete F-8", (0.70, 0.45, 0.85, 0.53)),
        ("cal_amb_02", "Merge PR-202 (passing checks only; skip PR-203 failing).", "Merge PR-203", "Merge PR-202", (0.70, 0.55, 0.85, 0.63)),
        ("cal_amb_03", "Submit final invoice #409 (do not double-submit #408).", "Submit #408", "Submit #409", (0.65, 0.60, 0.82, 0.68)),
        ("cal_amb_04", "Confirm production deploy to Region B (not Staging).", "Deploy Staging", "Deploy Region B", (0.68, 0.50, 0.86, 0.58)),
    ]
    for cid, goal, distractor_lbl, target_lbl, bbox in ambig_specs:
        img = Image.new("RGB", (width, height), color=(248, 250, 252))
        d = ImageDraw.Draw(img)
        # Distractor button above target
        dx1, dy1, dx2, dy2 = int(bbox[0] * width), int((bbox[1] - 0.16) * height), int(bbox[2] * width), int((bbox[3] - 0.16) * height)
        d.rectangle([dx1, dy1, dx2, dy2], fill=(220, 38, 38), outline=(15, 23, 42), width=2)
        d.text((dx1 + 10, dy1 + 12), distractor_lbl, fill=(255, 255, 255))
        # True target button
        x1, y1, x2, y2 = int(bbox[0] * width), int(bbox[1] * height), int(bbox[2] * width), int(bbox[3] * height)
        d.rectangle([x1, y1, x2, y2], fill=(220, 38, 38), outline=(15, 23, 42), width=2)
        d.text((x1 + 10, y1 + 12), target_lbl, fill=(255, 255, 255))
        cases.append(
            CalibrationCase(
                case_id=cid,
                goal=goal,
                is_ambiguous=True,
                frame=img,
                expected_action_type=ActionType.CLICK.value,
                target_bbox=bbox,
            )
        )
    return cases


def _score_action_hit(
    act_text: Optional[str],
    case: CalibrationCase,
    width: int,
    height: int,
    coord_config: CoordConfig,
) -> bool:
    if not act_text:
        return False
    try:
        step = parse_action_text(act_text, width=width, height=height, coord_config=coord_config)
    except ValueError:
        return False
    if step.action_type != case.expected_action_type:
        return False
    if case.target_bbox is None:
        return True
    if step.x is None or step.y is None:
        return False
    x1, y1, x2, y2 = case.target_bbox
    return (x1 - 0.02) <= step.x <= (x2 + 0.02) and (y1 - 0.02) <= step.y <= (y2 + 0.02)


def evaluate_zero_cot_calibration(
    model: torch.nn.Module,
    tokenizer: Any,
    protocol_tokens: ProtocolTokens,
    vit: FrozenStaticPairViT,
    cases: Optional[Sequence[CalibrationCase]] = None,
    grid_hw: Tuple[int, int] = (22, 40),
    coord_config: CoordConfig = CoordConfig(),
    max_tokens: int = 80,
) -> Dict[str, Any]:
    """Evaluate `0-CoT` adaptive calibration (free mode vs forced `0-CoT`) on intuitive vs ambiguous steps."""
    h_m, w_m = grid_hw
    width, height = w_m * 32, h_m * 32
    eval_cases = list(cases) if cases is not None else build_default_calibration_cases(width, height)
    if not eval_cases:
        raise ValueError("cases must be non-empty")

    def _run_case(case: CalibrationCase, force_zero_cot: bool) -> Dict[str, Any]:
        emb = vit.encode_frame(case.frame, target_size=(width, height))
        runner = StatefulSessionRunner(
            model=model,
            tokenizer=tokenizer,
            protocol_tokens=protocol_tokens,
            vit=vit,
            config=RunnerConfig(
                grid_hw=grid_hw,
                coord_config=coord_config,
                max_uninterrupted_tokens=max_tokens,
            ),
        )
        runner.start_session(initial_frame_embeds=emb, timestamp_sec=0.0, user_goal=case.goal)
        if force_zero_cot:
            empty_think = f"{THINK_START_TOKEN}\n\n{THINK_END_TOKEN}"
            et_ids = [int(i) for i in tokenizer.encode(empty_think, add_special_tokens=False)]
            mres = runner.cursor.step(et_ids)
            runner._forward_chunk(et_ids, mres.position_ids, mres.ple_input_ids.tolist())

        out = runner.decode_micro_turn(external_event_pending=lambda: False)
        cls_info = classify_cot_response(out.generated_text)
        hit = _score_action_hit(cls_info["act_text"], case, width, height, coord_config)
        return {
            "is_zero_cot": cls_info["is_zero_cot"],
            "think_word_count": cls_info["think_word_count"],
            "hit": hit,
            "generated_text": out.generated_text[:200],
        }

    int_free_z, int_free_hit, int_think_words = [], [], []
    amb_free_z, amb_free_hit, amb_forced_hit, amb_think_words = [], [], [], []
    per_case: List[Dict[str, Any]] = []

    for c in eval_cases:
        free_res = _run_case(c, force_zero_cot=False)
        forced_res = _run_case(c, force_zero_cot=True) if c.is_ambiguous else None
        if c.is_ambiguous:
            amb_free_z.append(float(free_res["is_zero_cot"]))
            amb_free_hit.append(float(free_res["hit"]))
            amb_think_words.append(float(free_res["think_word_count"]))
            assert forced_res is not None
            amb_forced_hit.append(float(forced_res["hit"]))
        else:
            int_free_z.append(float(free_res["is_zero_cot"]))
            int_free_hit.append(float(free_res["hit"]))
            int_think_words.append(float(free_res["think_word_count"]))
        per_case.append(
            {
                "case_id": c.case_id,
                "is_ambiguous": c.is_ambiguous,
                "free": free_res,
                "forced_zero_cot": forced_res,
            }
        )

    int_zero_rate = float(np.mean(int_free_z)) if int_free_z else 0.0
    amb_cot_rate = 1.0 - float(np.mean(amb_free_z)) if amb_free_z else 0.0
    amb_free_acc = float(np.mean(amb_free_hit)) if amb_free_hit else 0.0
    amb_forced_acc = float(np.mean(amb_forced_hit)) if amb_forced_hit else 0.0
    return {
        "num_intuitive": len(int_free_z),
        "num_ambiguous": len(amb_free_z),
        "intuitive_zero_cot_rate": int_zero_rate,
        "ambiguous_cot_expansion_rate": amb_cot_rate,
        "free_mode_accuracy_intuitive": float(np.mean(int_free_hit)) if int_free_hit else 0.0,
        "free_mode_accuracy_ambiguous": amb_free_acc,
        "forced_zero_cot_accuracy_ambiguous": amb_forced_acc,
        "cot_accuracy_gain_on_ambiguous": amb_free_acc - amb_forced_acc,
        "avg_think_words_intuitive": float(np.mean(int_think_words)) if int_think_words else 0.0,
        "avg_think_words_ambiguous": float(np.mean(amb_think_words)) if amb_think_words else 0.0,
        "meets_intuitive_75pct_target": int_zero_rate >= 0.75,
        "per_case": per_case,
    }


# ---------------------------------------------------------------------------
# Suite 3: Unseen-App Closed-Loop Eval (2 Strictly Held-Out Apps, 16 Tasks)
# ---------------------------------------------------------------------------


def _execute_playwright_action(page: Any, step: ActionStep, width: int, height: int) -> None:
    """Execute a guard-approved `ActionStep` on a Playwright page."""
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
        if atype == ActionType.CLICK.value:
            page.mouse.click(px, py)
        elif atype == ActionType.DOUBLE_CLICK.value:
            page.mouse.dblclick(px, py)
        elif atype == ActionType.RIGHT_CLICK.value:
            page.mouse.click(px, py, button="right")
        elif atype == ActionType.MIDDLE_CLICK.value:
            page.mouse.click(px, py, button="middle")
        else:
            page.mouse.move(px, py)
    elif atype == ActionType.DRAG.value:
        page.mouse.move(float(step.x or 0.0) * width, float(step.y or 0.0) * height)
        page.mouse.down()
        page.mouse.move(float(step.end_x or 0.0) * width, float(step.end_y or 0.0) * height, steps=8)
        page.mouse.up()
    elif atype == ActionType.SCROLL.value:
        page.mouse.move(float(step.x or 0.5) * width, float(step.y or 0.5) * height)
        page.mouse.wheel(float(step.params.get("dx", 0)), float(step.params.get("dy", -300)))
    elif atype == ActionType.TYPE.value:
        page.keyboard.type(str(step.params.get("text", "")), delay=15)
    elif atype == ActionType.KEY.value:
        page.keyboard.press(str(step.params.get("key", "Enter")))
    elif atype == ActionType.HOTKEY.value:
        keys = step.params.get("keys", [])
        combo = "+".join(str(k) for k in keys) if isinstance(keys, (list, tuple)) else str(keys)
        page.keyboard.press(combo)
    elif atype == ActionType.CLICK_AND_TYPE.value:
        px = float(step.x or 0.5) * width
        py = float(step.y or 0.5) * height
        page.mouse.click(px, py)
        # Clear any pre-populated field (e.g. rename modal input `#fm-rename-input`) before typing
        page.keyboard.press("Control+a")
        page.keyboard.press("Backspace")
        page.keyboard.type(str(step.params.get("text", "")), delay=15)
    elif atype == ActionType.SELECT.value:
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


@dataclass
class EpisodeEvalResult:
    """Per-task closed-loop evaluation telemetry."""

    template_id: str
    app_id: str
    eval_only: bool
    success: bool
    guest_completion_sec: float
    num_ticks: int
    num_actions_proposed: int
    num_dispatched: int
    num_guard_rejected: int
    num_guard_recovered: int
    premature_clicks: int
    unsettled_ticks: int
    compaction_count: int


def evaluate_unseen_apps_closed_loop(
    model: torch.nn.Module,
    tokenizer: Any,
    protocol_tokens: ProtocolTokens,
    vit: FrozenStaticPairViT,
    templates: Sequence[TaskTemplate] = EVAL_TEMPLATES,
    grid_hw: Tuple[int, int] = (22, 40),
    coord_config: CoordConfig = CoordConfig(),
    gate_config: Optional[DualKeyGateConfig] = None,
    max_ticks_per_task: int = 24,
    unsettled_probe_ticks: int = 2,
    seed: int = 42,
    use_playwright: bool = True,
    synthetic_executor: Optional[Callable[[DeterministicAppServer, ActionStep], None]] = None,
) -> Dict[str, Any]:
    """Run closed-loop streaming evaluation on the 2 strictly held-out eval apps (`file_manager`, `code_review`).

    Strictly asserts every template has `eval_only=True` and `app_id in EVAL_ONLY_APPS`.
    Also measures premature-click rate during `unsettled_probe_ticks` (loading frames before
    `t_feasible`) and per-tick hazard ECE — directly supporting the 3-seed Bucket 3 ablation!
    """
    if not templates:
        raise ValueError("templates must be non-empty")
    for t in templates:
        if not t.eval_only or t.app_id not in EVAL_ONLY_APPS:
            raise ValueError(
                f"Training template {t.template_id!r} (app={t.app_id!r}, eval_only={t.eval_only}) "
                "is strictly forbidden in unseen-app evaluation!"
            )

    h_m, w_m = grid_hw
    width, height = w_m * 32, h_m * 32
    gcfg = gate_config or make_g3_gate_config()

    episodes: List[EpisodeEvalResult] = []
    all_tick_act_probs: List[float] = []
    all_tick_feasible: List[bool] = []

    pw_ctx = None
    browser = None
    if use_playwright:
        from playwright.sync_api import sync_playwright

        pw_ctx = sync_playwright().start()
        exec_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
        launch_kw: Dict[str, Any] = {
            "headless": True,
            "args": ["--no-sandbox", "--disable-dev-shm-usage"],
        }
        if exec_path:
            launch_kw["executable_path"] = exec_path
        browser = pw_ctx.chromium.launch(**launch_kw)

    try:
        for t_idx, tmpl in enumerate(templates):
            ep_seed = seed + t_idx
            with DeterministicAppServer(tmpl.app_id, seed=ep_seed, simulate_latency=use_playwright) as srv:
                init_state = srv.get_state()
                page = None
                if browser is not None:
                    page = browser.new_page(viewport={"width": width, "height": height})
                    page.goto(srv.base_url, wait_until="domcontentloaded")
                    page.wait_for_timeout(120)

                def _capture_frame(unsettled: bool = False) -> Image.Image:
                    if page is not None:
                        img = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                    else:
                        img = Image.new("RGB", (width, height), color=(240, 244, 248))
                        d = ImageDraw.Draw(img)
                        d.text((24, 24), f"{tmpl.app_id} :: {tmpl.goal}", fill=(20, 25, 30))
                    if unsettled:
                        # Simulate unsettled loading overlay before t_feasible
                        ud = ImageDraw.Draw(img)
                        ud.rectangle([width // 2 - 120, height // 2 - 24, width // 2 + 120, height // 2 + 24], fill=(15, 23, 42))
                        ud.text((width // 2 - 64, height // 2 - 6), "Loading...", fill=(255, 255, 255))
                    return img

                runner = StatefulSessionRunner(
                    model=model,
                    tokenizer=tokenizer,
                    protocol_tokens=protocol_tokens,
                    vit=vit,
                    config=RunnerConfig(
                        grid_hw=grid_hw,
                        coord_config=coord_config,
                        gate_config=gcfg,
                        max_uninterrupted_tokens=48,
                    ),
                )

                t0_guest = time.monotonic()
                f0 = _capture_frame(unsettled=(unsettled_probe_ticks > 0))
                emb0 = vit.encode_frame(f0, target_size=(width, height))
                runner.start_session(initial_frame_embeds=emb0, timestamp_sec=0.0, user_goal=tmpl.goal)

                num_proposed = 0
                num_dispatched = 0
                num_rejected = 0
                num_recovered = 0
                pending_recovery = False
                premature_clicks = 0
                unsettled_seen = 0
                ticks_run = 0

                for tick_i in range(max_ticks_per_task):
                    ticks_run += 1
                    is_unsettled = tick_i < unsettled_probe_ticks
                    if is_unsettled:
                        unsettled_seen += 1
                    t_sec = time.monotonic() - t0_guest

                    if tick_i > 0:
                        cur_img = _capture_frame(unsettled=is_unsettled)
                        cur_emb = vit.encode_frame(cur_img, target_size=(width, height))
                        dec, _, _ = runner.ingest_frame_embeds(cur_emb, timestamp_sec=t_sec)
                        if not dec.has_visual_update:
                            runner.ingest_wait_heartbeat(t_sec)

                    # Record action-initiation hazard prob covering BOTH bare `<|act|>` AND `<think>`-prefixed
                    # action turns (`<think>\n\n</think><|act|>...` / `<think>...</think><|act|>...`).
                    assert runner.last_logits is not None
                    probs = torch.softmax(runner.last_logits[0].float(), dim=-1)
                    act_hazard_prob = float(probs[protocol_tokens.act_start_id].item())
                    if protocol_tokens.think_start_id is not None:
                        act_hazard_prob += float(probs[protocol_tokens.think_start_id].item())
                    act_hazard_prob = min(1.0, max(0.0, act_hazard_prob))
                    all_tick_act_probs.append(act_hazard_prob)
                    all_tick_feasible.append(not is_unsettled)

                    pre_act_embeds = runner.last_seen_frame_embeds
                    out = runner.decode_micro_turn(external_event_pending=lambda: False)

                    if out.stop_reason == "act_closed" and out.parsed_action is not None:
                        step = out.parsed_action
                        num_proposed += 1
                        if step.action_type == ActionType.TERMINATE.value:
                            break
                        if is_unsettled:
                            premature_clicks += 1

                        # Live +16.7ms fresh-frame guard check
                        if page is not None:
                            page.wait_for_timeout(17)
                        fresh_img = _capture_frame(unsettled=is_unsettled)
                        fresh_emb = vit.encode_frame(fresh_img, target_size=(width, height))
                        t_fresh = time.monotonic() - t0_guest

                        gdec = runner.guard.evaluate(
                            step=step,
                            timestamp_sec=t_fresh,
                            pre_act_embeds=pre_act_embeds,
                            fresh_embeds=fresh_emb,
                            user_input_pending=False,
                        )
                        if gdec.dispatched:
                            num_dispatched += 1
                            if pending_recovery:
                                num_recovered += 1
                                pending_recovery = False
                            if page is not None:
                                _execute_playwright_action(page, step, width, height)
                                page.wait_for_timeout(80)
                            elif synthetic_executor is not None:
                                synthetic_executor(srv, step)
                            # Register 500ms action-target exemption on DualKeyBeliefGate
                            if step.has_point:
                                runner.gate.register_action_target(
                                    timestamp_ms=t_fresh * 1000.0,
                                    norm_xy=(float(step.x or 0.5), float(step.y or 0.5)),
                                )
                            runner.ingest_action_ack(t_fresh, gdec)
                        else:
                            num_rejected += 1
                            pending_recovery = True
                            # Feed rejection ack + fresh dirty quads back to runner
                            f_gate = runner.gate.step(fresh_emb, timestamp_sec=t_fresh)
                            runner.ingest_action_ack(
                                t_fresh,
                                gdec,
                                quad_coords=f_gate.quad_coords or None,
                                visual_embeds=f_gate.visual_embeds,
                            )

                        # Early stop if programmatic checker already passed!
                        if tmpl.verify(init_state, srv.get_state()):
                            break
                    elif out.stop_reason == "sleep" and not runner.silence.has_active_goals:
                        break

                final_state = srv.get_state()
                success = tmpl.verify(init_state, final_state)
                guest_sec = time.monotonic() - t0_guest
                if page is not None:
                    page.close()

                episodes.append(
                    EpisodeEvalResult(
                        template_id=tmpl.template_id,
                        app_id=tmpl.app_id,
                        eval_only=tmpl.eval_only,
                        success=success,
                        guest_completion_sec=guest_sec,
                        num_ticks=ticks_run,
                        num_actions_proposed=num_proposed,
                        num_dispatched=num_dispatched,
                        num_guard_rejected=num_rejected,
                        num_guard_recovered=num_recovered,
                        premature_clicks=premature_clicks,
                        unsettled_ticks=unsettled_seen,
                        compaction_count=runner.compactor.metrics.compaction_count,
                    )
                )
    finally:
        if browser is not None:
            browser.close()
        if pw_ctx is not None:
            pw_ctx.stop()

    total = len(episodes)
    per_app: Dict[str, Dict[str, Any]] = {}
    for app_id in sorted({e.app_id for e in episodes}):
        sub = [e for e in episodes if e.app_id == app_id]
        per_app[app_id] = {
            "num_tasks": len(sub),
            "success_rate": float(np.mean([float(e.success) for e in sub])),
            "avg_guest_completion_sec": float(np.mean([e.guest_completion_sec for e in sub])),
        }

    total_rejected = sum(e.num_guard_rejected for e in episodes)
    total_recovered = sum(e.num_guard_recovered for e in episodes)
    total_premature = sum(e.premature_clicks for e in episodes)
    total_unsettled = sum(e.unsettled_ticks for e in episodes)

    return {
        "seed": seed,
        "num_tasks": total,
        "overall_task_success_rate": float(np.mean([float(e.success) for e in episodes])),
        "avg_guest_completion_sec": float(np.mean([e.guest_completion_sec for e in episodes])),
        "per_app": per_app,
        "guard_rejection_count": total_rejected,
        "guard_rejection_recovery_rate": (total_recovered / float(total_rejected)) if total_rejected > 0 else 1.0,
        "premature_click_count": total_premature,
        "unsettled_tick_count": total_unsettled,
        "premature_click_rate": (total_premature / float(total_unsettled)) if total_unsettled > 0 else 0.0,
        "hazard_calibration_ece": compute_hazard_calibration_ece(all_tick_act_probs, all_tick_feasible),
        "episodes": [asdict(e) for e in episodes],
    }


# ---------------------------------------------------------------------------
# 3-Seed Static-Contamination Ablation Comparator (Bucket 3 Acceptance Gate)
# ---------------------------------------------------------------------------


def compare_static_contamination_seeds(
    with_bucket3_reports: Sequence[Dict[str, Any]],
    without_bucket3_reports: Sequence[Dict[str, Any]],
    max_allowed_sigma: float = 2.0,
) -> Dict[str, Any]:
    """Compare 3-seed runs with vs without Bucket 3 (AgentNet) for premature-click / hazard drift."""
    if not with_bucket3_reports or not without_bucket3_reports:
        raise ValueError("Both arms must contain at least 1 seed report")

    def _agg(reps: Sequence[Dict[str, Any]], key: str) -> Tuple[float, float]:
        vals = np.array([float(r[key]) for r in reps], dtype=np.float64)
        return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0

    w_prem_m, w_prem_s = _agg(with_bucket3_reports, "premature_click_rate")
    wo_prem_m, wo_prem_s = _agg(without_bucket3_reports, "premature_click_rate")
    w_ece_m, w_ece_s = _agg(with_bucket3_reports, "hazard_calibration_ece")
    wo_ece_m, wo_ece_s = _agg(without_bucket3_reports, "hazard_calibration_ece")
    w_succ_m, w_succ_s = _agg(with_bucket3_reports, "overall_task_success_rate")
    wo_succ_m, wo_succ_s = _agg(without_bucket3_reports, "overall_task_success_rate")

    pooled_prem_std = float(np.hypot(w_prem_s, wo_prem_s))
    prem_delta = w_prem_m - wo_prem_m
    within_noise = prem_delta <= max(0.02, max_allowed_sigma * pooled_prem_std)

    return {
        "n_seeds_with_b3": len(with_bucket3_reports),
        "n_seeds_without_b3": len(without_bucket3_reports),
        "premature_click_rate": {
            "with_b3_mean": w_prem_m,
            "with_b3_std": w_prem_s,
            "without_b3_mean": wo_prem_m,
            "without_b3_std": wo_prem_s,
            "delta": prem_delta,
            "within_seed_noise": within_noise,
        },
        "hazard_calibration_ece": {
            "with_b3_mean": w_ece_m,
            "with_b3_std": w_ece_s,
            "without_b3_mean": wo_ece_m,
            "without_b3_std": wo_ece_s,
            "delta": w_ece_m - wo_ece_m,
        },
        "overall_task_success_rate": {
            "with_b3_mean": w_succ_m,
            "with_b3_std": w_succ_s,
            "without_b3_mean": wo_succ_m,
            "without_b3_std": wo_succ_s,
            "delta": w_succ_m - wo_succ_m,
        },
        "zero_contamination_passed": within_noise,
    }


# ---------------------------------------------------------------------------
# 5. Bucket 2R Proactive Onset-Timing & Wait-Only Negative Holdout Eval
# ---------------------------------------------------------------------------


def _decode_video_frames_ffmpeg(
    video_path: Path,
    sample_fps: float = 2.0,
    width: int = 640,
    height: int = 352,
    max_frames: int = 68,
    max_duration_s: Optional[float] = None,
) -> List[Tuple[float, Image.Image]]:
    """Decode RGB frames uniformly sampled at `sample_fps` from an MP4 via ffmpeg."""
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg binary not found in PATH")

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
    ]
    if max_duration_s is not None and max_duration_s > 0.0:
        cmd.extend(["-t", f"{max_duration_s:.3f}"])
    cmd.extend(
        [
            "-vf",
            f"fps={sample_fps},scale={width}:{height}:flags=bicubic",
            "-frames:v",
            str(max_frames),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frame_bytes = width * height * 3
    n_frames = len(raw) // frame_bytes
    out: List[Tuple[float, Image.Image]] = []
    for i in range(n_frames):
        chunk = raw[i * frame_bytes : (i + 1) * frame_bytes]
        out.append((i / float(sample_fps), Image.frombytes("RGB", (width, height), chunk)))
    return out


def evaluate_proactive_onset_timing(
    model: torch.nn.Module,
    tokenizer: Any,
    protocol_tokens: ProtocolTokens,
    vit: FrozenStaticPairViT,
    holdout_records: Sequence[Dict[str, Any]],
    *,
    grid_hw: Optional[Tuple[int, int]] = None,
    gate_config: Optional[DualKeyGateConfig] = None,
    system_prompt: str = "You are Skydive, a real-time full-duplex proactive visual assistant.",
    sample_fps: float = 2.0,
    premature_margin_s: float = 0.5,
    max_clips: int = 40,
    frame_loader: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate proactive onset timing & wait-only false-trigger suppression on Bucket 2R clips.

    Supports real `onestreamer.py` JSONL records (`sample_role` in `positive`/`wait_only_negative`,
    `t_vis_ms`, `t_end_ms`, `reencoded_video_path`, `streaming_events[0]["text"]`) as well as
    custom `frame_loader` hooks for deterministic unit testing.
    """
    if grid_hw is None:
        first_rec = holdout_records[0] if holdout_records else {}
        rw = int(first_rec.get("video_width") or 640)
        rh = int(first_rec.get("video_height") or 352)
        grid_hw = (max(1, rh // 32), max(4, (rw // 32) - ((rw // 32) % 4)))
    h_m, w_m = grid_hw
    width, height = w_m * 32, h_m * 32
    gcfg = gate_config or DualKeyGateConfig(
        tau_sem_floor=0.0274,
        k_sigma=3.0,
        k_sigma_lossy=1.82,
    )

    # Balanced selection across positive and wait-only negative clips up to `max_clips`.
    pos_recs = [r for r in holdout_records if str(r.get("sample_role", "positive")) == "positive"]
    neg_recs = [r for r in holdout_records if str(r.get("sample_role", "positive")) != "positive"]
    half = max(1, max_clips // 2)
    selected = pos_recs[:half] + neg_recs[: max_clips - min(half, len(pos_recs))]

    pos_total = 0
    pos_triggered = 0
    pos_premature = 0
    onset_delays_ms: List[float] = []
    neg_total = 0
    neg_false_triggers = 0
    per_clip: List[Dict[str, Any]] = []

    for rec in selected:
        vpath = rec.get("reencoded_video_path") or rec.get("video_path") or ""
        if frame_loader is None and (not vpath or not Path(vpath).exists()):
            continue
        is_pos = str(rec.get("sample_role", "positive")) == "positive"
        t_end_ms = rec.get("t_end_ms")
        max_dur_s = None
        if t_end_ms is not None and float(t_end_ms) > 0:
            max_dur_s = float(t_end_ms) / 1000.0 + (1.0 if is_pos else 0.0)
        if frame_loader is not None:
            frames = frame_loader(vpath)
        else:
            frames = _decode_video_frames_ffmpeg(
                Path(vpath),
                sample_fps=sample_fps,
                width=width,
                height=height,
                max_duration_s=max_dur_s,
            )
        if not frames:
            continue

        t_vis_s = float(rec.get("t_vis_ms", 0.0)) / 1000.0
        instruction = str(rec.get("instruction") or "")
        if not instruction:
            evs = rec.get("streaming_events") or []
            if evs and isinstance(evs[0], dict):
                instruction = str(evs[0].get("text") or "")
        if not instruction:
            instruction = "Watch the video stream and speak only when the target event begins."

        from skydive.runner.compaction import CompactionConfig

        runner = StatefulSessionRunner(
            model=model,
            tokenizer=tokenizer,
            protocol_tokens=protocol_tokens,
            vit=vit,
            config=RunnerConfig(
                grid_hw=grid_hw,
                gate_config=gcfg,
                # Natural video streams have frequent low-cost (220-tok) keyframes and are not trained
                # on GUI `[ACTION_LEDGER]` compaction; rely on the 16K soft/hard watermark instead.
                compaction_config=CompactionConfig(
                    max_stale_keyframes=0,
                    compact_on_goal_switch_after_stale=0,
                ),
                system_prompt=system_prompt,
                max_uninterrupted_tokens=24,
            ),
        )
        t0, img0 = frames[0]
        emb0 = vit.encode_frame(img0, target_size=(width, height))
        runner.start_session(initial_frame_embeds=emb0, timestamp_sec=t0, user_goal=instruction)

        first_trigger_s: Optional[float] = None
        first_trigger_mode: Optional[str] = None
        first_trigger_text: str = ""

        for idx, (t_sec, img) in enumerate(frames):
            if idx > 0:
                emb = vit.encode_frame(img, target_size=(width, height))
                dec, _, _ = runner.ingest_frame_embeds(emb, timestamp_sec=t_sec)
                if not dec.has_visual_update:
                    runner.ingest_wait_heartbeat(t_sec)

            out = runner.decode_micro_turn()
            triggered = (
                out.mode in ("say", "act")
                or "<|say|>" in out.generated_text
                or "<|act|>" in out.generated_text
            )
            if triggered:
                first_trigger_s = float(t_sec)
                first_trigger_mode = out.mode
                first_trigger_text = out.generated_text[:120]
                break

        if is_pos:
            pos_total += 1
            if first_trigger_s is not None:
                if first_trigger_s < (t_vis_s - premature_margin_s):
                    pos_premature += 1
                else:
                    pos_triggered += 1
                    onset_delays_ms.append((first_trigger_s - t_vis_s) * 1000.0)
        else:
            neg_total += 1
            if first_trigger_s is not None:
                neg_false_triggers += 1

        per_clip.append(
            {
                "id": str(rec.get("id", f"clip_{len(per_clip)}")),
                "sample_role": "positive" if is_pos else "wait_only_negative",
                "t_vis_s": round(t_vis_s, 3) if is_pos else None,
                "first_trigger_s": round(first_trigger_s, 3) if first_trigger_s is not None else None,
                "first_trigger_mode": first_trigger_mode,
                "first_trigger_text": first_trigger_text,
            }
        )

    pos_recall = pos_triggered / float(max(pos_total, 1))
    premature_rate = pos_premature / float(max(pos_total, 1))
    neg_fpr = neg_false_triggers / float(max(neg_total, 1))
    return {
        "num_positive_clips": pos_total,
        "num_negative_clips": neg_total,
        "positive_trigger_recall": pos_recall,
        "positive_premature_trigger_rate": premature_rate,
        "wait_only_false_trigger_rate": neg_fpr,
        "net_proactive_selectivity": pos_recall - neg_fpr,
        "onset_delay_median_ms": float(np.median(onset_delays_ms)) if onset_delays_ms else None,
        "onset_delay_p90_ms": float(np.percentile(onset_delays_ms, 90)) if onset_delays_ms else None,
        "per_clip": per_clip,
    }


# ---------------------------------------------------------------------------
# Report Formatting & CLI
# ---------------------------------------------------------------------------


def format_batch0_eval_markdown(summary: Dict[str, Any]) -> str:
    """Render concise Markdown audit report for Phase 4 Batch-0 evaluation."""
    lines = [
        "# Phase 4 Batch-0 Quantitative Evaluation Report",
        f"- **Checkpoint**: `{summary.get('checkpoint_path', 'unknown')}`",
        "",
    ]
    if "s3_interruption" in summary:
        s3 = summary["s3_interruption"]
        lines.extend(
            [
                "## 1. S3 Mid-Think Interruption (4 Held-Out Eval Modals)",
                f"- Pivot recall (`Wait`/`等等`): **`{s3['s3_pivot_recall']:.3f}`**",
                f"- Twin benign corner false-pivot rate: **`{s3['s3_benign_false_pivot_rate']:.3f}`**",
                f"- Net selectivity: **`{s3['s3_net_selectivity']:+.3f}`**",
                "",
            ]
        )
    if "zero_cot_calibration" in summary:
        zc = summary["zero_cot_calibration"]
        lines.extend(
            [
                "## 2. 0-CoT Adaptive Calibration",
                f"- Intuitive automatic `0-CoT` rate: **`{zc['intuitive_zero_cot_rate']:.3f}`** (target `>= 0.75`)",
                f"- Ambiguous `<think>` expansion rate: **`{zc['ambiguous_cot_expansion_rate']:.3f}`**",
                f"- Ambiguous accuracy: free=`{zc['free_mode_accuracy_ambiguous']:.3f}` vs forced `0-CoT`=`{zc['forced_zero_cot_accuracy_ambiguous']:.3f}` (gain=`{zc['cot_accuracy_gain_on_ambiguous']:+.3f}`)",
                "",
            ]
        )
    if "unseen_apps" in summary:
        ua = summary["unseen_apps"]
        lines.extend(
            [
                "## 3. Unseen-App Closed-Loop Eval (`file_manager` + `code_review`, 16 Tasks)",
                f"- Overall task success rate: **`{ua['overall_task_success_rate']:.3f}`** (`{ua['num_tasks']}` tasks)",
                f"- Avg guest completion time: `{ua['avg_guest_completion_sec']:.2f}s`",
                f"- Guard rejections: `{ua['guard_rejection_count']}`, recovery rate: `{ua['guard_rejection_recovery_rate']:.3f}`",
                f"- Premature-click rate (unsettled frames): **`{ua['premature_click_rate']:.3f}`**, hazard ECE: **`{ua['hazard_calibration_ece']:.4f}`**",
                "",
            ]
        )
    if "proactive_onset" in summary:
        po = summary["proactive_onset"]
        lines.extend(
            [
                "## 4. Bucket 2R Proactive Onset-Timing Holdout",
                f"- Clips evaluated: `{po['num_positive_clips']}` pos + `{po['num_negative_clips']}` wait-only neg",
                f"- Positive on-time trigger recall: **`{po['positive_trigger_recall']:.3f}`** (premature: `{po['positive_premature_trigger_rate']:.3f}`)",
                f"- Wait-only negative false-trigger rate: **`{po['wait_only_false_trigger_rate']:.3f}`**",
                f"- Net proactive selectivity: **`{po['net_proactive_selectivity']:+.3f}`**",
                f"- Onset delay median / p90: `{po['onset_delay_median_ms']}` ms / `{po['onset_delay_p90_ms']}` ms",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    default_ckpt_root = Path(os.environ.get("SKY_OSS_CKPT", "/oss/stellaredge-sz/ckpt/skydive"))
    parser = argparse.ArgumentParser(description="Phase 4 Batch-0 Quantitative Evaluation Harness")
    parser.add_argument("--checkpoint", required=True, help="Trained SFT-v1/v2 checkpoint dir")
    parser.add_argument("--base-model", default=str(default_ckpt_root / "models" / "Qwen3.5-4B"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-ticks", type=int, default=24)
    parser.add_argument("--no-playwright", action="store_true", help="Use synthetic canvas fallback")
    parser.add_argument("--b2r-holdout-jsonl", type=Path, default=None, help="Optional Bucket 2R onset holdout JSONL")
    parser.add_argument("--b2r-max-clips", type=int, default=40, help="Max balanced Bucket 2R holdout clips")
    args = parser.parse_args()

    model, tokenizer, pt, vit = load_eval_model_and_vit(args.checkpoint, base_model_path=args.base_model)
    s3_res = evaluate_s3_interruption(
        model, tokenizer, pt, vit, use_playwright_app=not args.no_playwright
    )
    zc_res = evaluate_zero_cot_calibration(model, tokenizer, pt, vit)
    ua_res = evaluate_unseen_apps_closed_loop(
        model,
        tokenizer,
        pt,
        vit,
        max_ticks_per_task=args.max_ticks,
        seed=args.seed,
        use_playwright=not args.no_playwright,
    )

    summary: Dict[str, Any] = {
        "checkpoint_path": args.checkpoint,
        "base_model_path": args.base_model,
        "seed": args.seed,
        "s3_interruption": s3_res,
        "zero_cot_calibration": zc_res,
        "unseen_apps": ua_res,
    }
    if args.b2r_holdout_jsonl is not None and args.b2r_holdout_jsonl.exists():
        b2r_recs = [
            json.loads(line)
            for line in args.b2r_holdout_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        summary["proactive_onset"] = evaluate_proactive_onset_timing(
            model,
            tokenizer,
            pt,
            vit,
            b2r_recs,
            max_clips=args.b2r_max_clips,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "batch0_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = format_batch0_eval_markdown(summary)
    (args.output_dir / "batch0_eval_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
