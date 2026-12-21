"""Stage 0 Gate G5: Zero-shot UI coordinate format selection & Qwen4 vs Qwen3.5-35B-A3B gate.

Blueprint §8.2 (G5):
- Evaluates `Qwen3.5-4B`, `Qwen3.5-35B-A3B-FP8` (baseline anchor), and `Qwen4-35B-A3B-FP8`
  on 500 holdout UI grounding frames across native coordinate formats:
    `0-1000` (xy), `0-999` (xy), `pixel` (xy), `0-1` (xy), `0-1000` (yx).
- Hard Gate: If `Qwen4_best_acc < 0.90 * Qwen35_35B_best_acc`, disqualify Qwen4 and lock
  flagship slot to `Qwen3.5-35B-A3B`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch

from skydive.perception.resize import smart_resize_128x32
from skydive.protocol.ir import CoordConfig, CoordFormat, CoordOrder

CANDIDATE_COORD_CONFIGS: Tuple[CoordConfig, ...] = (
    CoordConfig(CoordFormat.NORM_1000, CoordOrder.XY),
    CoordConfig(CoordFormat.NORM_999, CoordOrder.XY),
    CoordConfig(CoordFormat.PIXEL, CoordOrder.XY),
    CoordConfig(CoordFormat.FLOAT_01, CoordOrder.XY),
    CoordConfig(CoordFormat.NORM_1000, CoordOrder.YX),
)

_PAIR_RE = re.compile(r"[\(\[\s](-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)[\)\]\s]?")


@dataclass
class GroundingSample:
    """Single UI grounding evaluation frame with normalized `[0, 1]` target bbox."""

    sample_id: str
    instruction: str
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2) normalized [0, 1]
    image_path: Optional[str] = None
    image: Optional[Image.Image] = None


def generate_synthetic_grounding_samples(
    n_samples: int = 100,
    width: int = 1280,
    height: int = 704,
    seed: int = 42,
) -> List[GroundingSample]:
    """Generate clean synthetic UI button screenshots (fallback before AgentNet 500 holdout lands)."""
    rng = np.random.RandomState(seed)
    colors = [
        ("red", (220, 45, 45)),
        ("blue", (45, 105, 220)),
        ("green", (40, 175, 85)),
        ("orange", (235, 140, 35)),
        ("purple", (150, 60, 210)),
    ]
    labels = ["Submit", "Save", "Cancel", "Settings", "Delete", "Search", "Export", "Apply"]
    samples: List[GroundingSample] = []

    for i in range(n_samples):
        img = Image.new("RGB", (width, height), color=(244, 246, 250))
        draw = ImageDraw.Draw(img)
        # Draw 4 non-overlapping buttons; pick one as target
        target_idx = int(rng.randint(0, 4))
        used_colors = rng.choice(len(colors), size=4, replace=False)
        used_labels = rng.choice(len(labels), size=4, replace=False)
        target_bbox = (0.0, 0.0, 0.1, 0.1)
        target_desc = ""

        # Place in 4 quadrants with random jitter so corners and centers are evenly tested
        quads = [(0.05, 0.05, 0.45, 0.45), (0.55, 0.05, 0.95, 0.45), (0.05, 0.55, 0.45, 0.95), (0.55, 0.55, 0.95, 0.95)]
        for q_idx, (qx1, qy1, qx2, qy2) in enumerate(quads):
            bw = float(rng.uniform(0.08, 0.14))
            bh = float(rng.uniform(0.05, 0.09))
            x1 = float(rng.uniform(qx1, qx2 - bw))
            y1 = float(rng.uniform(qy1, qy2 - bh))
            x2, y2 = x1 + bw, y1 + bh
            cname, rgb = colors[int(used_colors[q_idx])]
            lbl = labels[int(used_labels[q_idx])]
            px1, py1, px2, py2 = int(x1 * width), int(y1 * height), int(x2 * width), int(y2 * height)
            draw.rectangle([px1, py1, px2, py2], fill=rgb, outline=(30, 30, 30), width=2)
            draw.text((px1 + 10, py1 + max(4, (py2 - py1) // 3)), lbl, fill=(255, 255, 255))
            if q_idx == target_idx:
                target_bbox = (x1, y1, x2, y2)
                target_desc = f"the {cname} '{lbl}' button"

        samples.append(
            GroundingSample(
                sample_id=f"synth_g5_{i:04d}",
                instruction=f"Locate the center of {target_desc}.",
                bbox=target_bbox,
                image=img,
            )
        )
    return samples


def load_agentnet_holdout(
    jsonl_path: Path,
    max_samples: int = 500,
    images_root: Optional[Path] = None,
) -> List[GroundingSample]:
    """Load AgentNet G5 holdout JSONL (supports both flat schema and `open-datasets/agentnet.py` schema)."""
    samples: List[GroundingSample] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if len(samples) >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ir = row.get("ir") if isinstance(row.get("ir"), dict) else {}

            # Resolve bbox or (x, y) point from either flat or nested `ir` schema
            bbox = row.get("bbox") or ir.get("bbox")
            if bbox is None:
                raw_x = row.get("x") if row.get("x") is not None else ir.get("norm_x")
                raw_y = row.get("y") if row.get("y") is not None else ir.get("norm_y")
                if raw_x is None or raw_y is None:
                    # Skip non-coordinate steps (e.g. key/type)
                    continue
                x, y = float(raw_x), float(raw_y)
                margin = 0.025
                bbox = [
                    max(0.0, x - margin),
                    max(0.0, y - margin),
                    min(1.0, x + margin),
                    min(1.0, y + margin),
                ]

            # Resolve instruction from top-level field or `messages[0]["content"]`
            instruction = row.get("instruction")
            if not instruction and isinstance(row.get("messages"), list) and row["messages"]:
                content = str(row["messages"][0].get("content", ""))
                marker = "<|vision_end|>"
                if marker in content:
                    content = content.split(marker, 1)[1]
                instruction = content.strip()
            if not instruction:
                continue

            sample_id = str(row.get("sample_id") or row.get("id") or f"agentnet_{idx:04d}")
            img_path = row.get("image_path")
            if img_path is not None:
                p = Path(img_path)
                if not p.is_absolute() and images_root is not None:
                    p = images_root / p
                img_path = str(p)

            samples.append(
                GroundingSample(
                    sample_id=sample_id,
                    instruction=str(instruction),
                    bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                    image_path=img_path,
                )
            )
    return samples


def build_g5_prompt(instruction: str, coord_cfg: CoordConfig, width: int, height: int) -> str:
    """Build zero-shot coordinate localization prompt for a candidate coordinate format."""
    if coord_cfg.coord_format == CoordFormat.NORM_1000:
        scale_desc = "integers normalized to [0, 1000]"
    elif coord_cfg.coord_format == CoordFormat.NORM_999:
        scale_desc = "integers normalized to [0, 999]"
    elif coord_cfg.coord_format == CoordFormat.PIXEL:
        scale_desc = f"pixel integers within width={width}, height={height}"
    else:
        scale_desc = "floats normalized to [0.0, 1.0]"

    order_desc = "(x, y)" if coord_cfg.coord_order == CoordOrder.XY else "(y, x)"
    return (
        f"UI Grounding Task: {instruction}\n"
        f"Output ONLY the target center point as {order_desc} using {scale_desc}. "
        f"Example format: (500, 300)."
    )


def parse_predicted_point(
    response_text: str,
    width: int,
    height: int,
    coord_cfg: CoordConfig,
) -> Optional[Tuple[float, float]]:
    """Extract first numeric coordinate pair from model text and convert to normalized `[0, 1]`."""
    m = _PAIR_RE.search(response_text)
    if not m:
        return None
    try:
        a, b = float(m.group(1)), float(m.group(2))
        return coord_cfg.parse_point(a, b, width, height)
    except ValueError:
        return None


def _load_processor_compat(model_path: str) -> Any:
    from transformers import AutoImageProcessor, AutoProcessor, AutoTokenizer, Qwen3VLProcessor

    try:
        return AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    except ImportError as exc:
        compat_dir = Path(model_path) / "tokenizer-compat"
        if "xgrammar" in str(exc) and compat_dir.is_dir():
            img_proc = AutoImageProcessor.from_pretrained(model_path, trust_remote_code=True)
            tok = AutoTokenizer.from_pretrained(str(compat_dir))
            return Qwen3VLProcessor(image_processor=img_proc, tokenizer=tok)
        raise


def evaluate_model_g5(
    model_path: str,
    samples: Sequence[GroundingSample],
    coord_configs: Sequence[CoordConfig] = CANDIDATE_COORD_CONFIGS,
    device: str = "cuda",
    max_new_tokens: int = 24,
) -> Dict[str, Any]:
    """Run zero-shot G5 coordinate sweep on a real HuggingFace Qwen3.5 / Qwen4 model."""
    from transformers import AutoModelForImageTextToText

    if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    processor = _load_processor_compat(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype="auto",
        device_map="auto" if device == "cuda" else None,
        use_kernels=False,
        trust_remote_code=True,
    )
    model.eval()
    embed_layer = model.get_input_embeddings()
    input_device = next(embed_layer.parameters()).device
    is_qwen4_proc = type(processor).__name__ == "Qwen4VLProcessor"

    # Pre-load and 128x32-resize images once across all candidate coordinate formats
    prepared: List[Tuple[GroundingSample, Image.Image, int, int]] = []
    for sample in samples:
        img = sample.image
        if img is None:
            if not sample.image_path:
                continue
            img = Image.open(sample.image_path).convert("RGB")
        ow, oh = smart_resize_128x32(*img.size, preset="default")
        if img.size != (ow, oh):
            img = img.resize((ow, oh), resample=Image.Resampling.BICUBIC)
        prepared.append((sample, img, ow, oh))

    format_results: List[Dict[str, Any]] = []
    for cfg in coord_configs:
        hits = 0
        hits_5pct = 0
        hits_10pct = 0
        parsed_count = 0
        l2_errors: List[float] = []

        for idx, (sample, img, ow, oh) in enumerate(prepared):
            prompt = build_g5_prompt(sample.instruction, cfg, ow, oh)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            if is_qwen4_proc:
                inputs = processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    enable_thinking=False,
                ).to(input_device)
            else:
                try:
                    text = processor.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                except TypeError:
                    text = processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                inputs = processor(text=[text], images=[img], return_tensors="pt").to(input_device)

            with torch.inference_mode():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            gen_ids = out_ids[0, inputs["input_ids"].shape[1] :]
            resp = processor.decode(gen_ids, skip_special_tokens=True)
            pred = parse_predicted_point(resp, ow, oh, cfg)
            if pred is not None:
                parsed_count += 1
                px, py = pred
                x1, y1, x2, y2 = sample.bbox
                if x1 <= px <= x2 and y1 <= py <= y2:
                    hits += 1
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                dist = float(np.hypot(px - cx, py - cy))
                l2_errors.append(dist)
                if dist <= 0.05:
                    hits_5pct += 1
                if dist <= 0.10:
                    hits_10pct += 1
            if (idx + 1) % 100 == 0:
                print(
                    f"[G5] {Path(model_path).name} {cfg.coord_format.value}/{cfg.coord_order.value} "
                    f"progress {idx + 1}/{len(prepared)}: hits={hits} h5={hits_5pct} parse={parsed_count}",
                    flush=True,
                )

        total = max(len(prepared), 1)
        acc = hits / float(total)
        format_results.append(
            {
                "coord_config": cfg.to_dict(),
                "accuracy": acc,
                "hits": hits,
                "hit_rate_5pct": hits_5pct / float(total),
                "hit_rate_10pct": hits_10pct / float(total),
                "total": len(prepared),
                "parse_rate": parsed_count / float(total),
                "mean_center_l2": float(np.mean(l2_errors)) if l2_errors else 1.0,
            }
        )
        print(
            f"[G5] {Path(model_path).name} {cfg.coord_format.value}/{cfg.coord_order.value}: "
            f"acc={acc:.4f} ({hits}/{len(prepared)}), h5={hits_5pct / float(total):.4f}, "
            f"h10={hits_10pct / float(total):.4f}, parse={parsed_count / float(total):.4f}",
            flush=True,
        )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best = max(format_results, key=lambda r: (r["accuracy"], -r["mean_center_l2"]))
    return {
        "model_path": model_path,
        "best_coord_config": best["coord_config"],
        "best_accuracy": best["accuracy"],
        "all_formats": format_results,
    }


def evaluate_g5_gate_decision(
    qwen35_35b_acc: float,
    qwen4_35b_acc: float,
    min_ratio: float = 0.90,
) -> Dict[str, Any]:
    """Apply Blueprint §8.2 hard G5 decision rule (`Qwen4 >= 0.90 * Qwen3.5-35B-A3B`)."""
    ratio = qwen4_35b_acc / max(qwen35_35b_acc, 1e-8)
    passed = qwen4_35b_acc >= min_ratio * qwen35_35b_acc
    return {
        "qwen35_35b_best_acc": qwen35_35b_acc,
        "qwen4_35b_best_acc": qwen4_35b_acc,
        "ratio": ratio,
        "threshold": min_ratio,
        "qwen4_passed_g5": passed,
        "selected_flagship": "Qwen/Qwen4-35B-A3B" if passed else "Qwen/Qwen3.5-35B-A3B",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 Gate G5: Coordinate Format & Qwen4 Grounding Gate")
    parser.add_argument("--models", nargs="+", required=True, help="Local model paths to evaluate")
    parser.add_argument("--holdout-jsonl", type=Path, default=None, help="AgentNet 500 holdout JSONL")
    parser.add_argument("--images-root", type=Path, default=None, help="Base dir for relative AgentNet image_path")
    parser.add_argument("--num-samples", type=int, default=500)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    if args.holdout_jsonl and args.holdout_jsonl.exists():
        samples = load_agentnet_holdout(
            args.holdout_jsonl, max_samples=args.num_samples, images_root=args.images_root
        )
        dataset_source = str(args.holdout_jsonl)
    else:
        samples = generate_synthetic_grounding_samples(n_samples=args.num_samples)
        dataset_source = "synthetic_ui_buttons"

    results: Dict[str, Any] = {"dataset_source": dataset_source, "num_samples": len(samples), "models": {}}
    for mp in args.models:
        results["models"][mp] = evaluate_model_g5(mp, samples)

    # Check Qwen4 vs Qwen3.5-35B-A3B gate if both are present
    q35_key = next((k for k in results["models"] if "3.5-35B" in k), None)
    q4_key = next((k for k in results["models"] if "Qwen4" in k), None)
    if q35_key and q4_key:
        results["gate_decision"] = evaluate_g5_gate_decision(
            results["models"][q35_key]["best_accuracy"],
            results["models"][q4_key]["best_accuracy"],
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[G5] Wrote results to {args.output_json}")


if __name__ == "__main__":
    main()
