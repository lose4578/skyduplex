#!/usr/bin/env python3
"""Empirical Native Reasoning-Effort Distribution Probe (`#426`).

Evaluates official base Qwen models completely UNCONSTRAINED (ZERO word/token-count instructions!)
on `$SKY_OSS_DATA/clean/deep_think_pack_v1/probe_60.jsonl`:
  - `Qwen/Qwen4-35B-A3B-FP8` @ `reasoning_effort` in `("off", "low", "high", "xhigh")`
    via native `Qwen4VLProcessor.apply_chat_template(..., reasoning_effort=effort)` (`encoding_qwen4.py`)
  - `Qwen/Qwen3.5-4B` @ `enable_thinking` in `(True, False)`
"""

from __future__ import annotations

import os
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skydive.perception.resize import smart_resize_128x32  # noqa: E402


SYSTEM_PROMPT = (
    "You are a desktop GUI agent. Given the screenshot(s), user goal, and any recent step history "
    "or execution receipts, output the next atomic GUI action as a single JSON object:\n"
    '- Click: {"action": "click", "point": [x, y]}\n'
    '- Type: {"action": "type", "point": [x, y], "text": "..."}\n'
    '- Select: {"action": "select", "point": [x, y], "text": "..."}\n'
    '- Refuse (ONLY if the requested UI element is genuinely absent or impossible on screen): '
    '{"action": "refuse", "reason": "target_not_found"}\n'
    "Coordinates [x, y] must be integers normalized to [0, 1000] where (0, 0) is top-left and (1000, 1000) is bottom-right."
)


_JSON_OBJ_RE = re.compile(r"\{[^{}]*\"action\"[^{}]*\}", re.DOTALL)
_PAIR_RE = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]|\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")


def _parse_action_answer(answer_text: str) -> Tuple[Optional[str], Optional[Tuple[float, float]], Optional[str]]:
    """Extract (action_type, point_norm_[0,1], text) from model answer text."""
    txt = answer_text.strip()
    m = _JSON_OBJ_RE.search(txt)
    if m:
        try:
            obj = json.loads(m.group(0))
            act = str(obj.get("action", "")).strip().lower()
            pt = obj.get("point")
            pnorm: Optional[Tuple[float, float]] = None
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                x, y = float(pt[0]), float(pt[1])
                if x > 1.5 or y > 1.5:
                    x, y = x / 1000.0, y / 1000.0
                pnorm = (max(0.0, min(1.0, x)), max(0.0, min(1.0, y)))
            return (act or None, pnorm, str(obj["text"]) if obj.get("text") is not None else None)
        except Exception:
            pass
    low = txt.lower()
    if "refuse" in low or "target_not_found" in low or "not found" in low or "not visible" in low:
        return ("refuse", None, None)
    pm = _PAIR_RE.search(txt)
    if pm:
        a = float(pm.group(1) or pm.group(3))
        b = float(pm.group(2) or pm.group(4))
        if a > 1.5 or b > 1.5:
            a, b = a / 1000.0, b / 1000.0
        return ("click", (max(0.0, min(1.0, a)), max(0.0, min(1.0, b))), None)
    return (None, None, None)


def _load_resized(path: str) -> Image.Image:
    im = Image.open(path).convert("RGB")
    ow, oh = smart_resize_128x32(*im.size, preset="default")
    if im.size != (ow, oh):
        im = im.resize((ow, oh), resample=Image.Resampling.BICUBIC)
    return im


def _build_user_content(row: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Image.Image]]:
    content: List[Dict[str, Any]] = []
    images: List[Image.Image] = []

    prev_p = row.get("prev_image_path")
    if prev_p and Path(prev_p).is_file():
        im_prev = _load_resized(prev_p)
        images.append(im_prev)
        content.append({"type": "text", "text": "Previous screen:"})
        content.append({"type": "image", "image": im_prev})

    im_curr = _load_resized(row["image_path"])
    images.append(im_curr)
    if prev_p:
        content.append({"type": "text", "text": "Current screen:"})
    content.append({"type": "image", "image": im_curr})

    parts = [f"User goal: {row['goal']}"]
    if row.get("history"):
        hist = "\n".join(f"- {h}" for h in row["history"])
        parts.append(f"Recent history:\n{hist}")
    if row.get("receipts"):
        recs = "\n".join(f"- {r}" for r in row["receipts"])
        parts.append(f"Execution receipts:\n{recs}")
    if row.get("extra_context"):
        parts.append(f"Context: {row['extra_context']}")
    parts.append("Determine the next action and output the JSON action object.")
    content.append({"type": "text", "text": "\n".join(parts)})
    return content, images


def _split_think_and_answer(raw_gen: str, prefilled_think_open: bool, prefilled_think_closed: bool) -> Tuple[str, str, bool]:
    """Return (think_text, answer_text, truncated_in_think)."""
    # Strip trailing <|im_end|> / <|endoftext|>
    cleaned = re.sub(r"(<\|im_end\|>|<\|endoftext\|>)\s*$", "", raw_gen)
    if prefilled_think_closed:
        return ("", cleaned.strip(), False)
    if "</think>" in cleaned:
        before, after = cleaned.split("</think>", 1)
        if "<think>" in before:
            before = before.split("<think>", 1)[1]
        return (before.strip(), after.strip(), False)
    if prefilled_think_open or "<think>" in cleaned:
        body = cleaned.split("<think>", 1)[1] if "<think>" in cleaned else cleaned
        return (body.strip(), "", True)
    return ("", cleaned.strip(), False)


def _percentiles(vals: List[int]) -> Dict[str, float]:
    if not vals:
        return {"n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(vals)),
        "mean": round(float(arr.mean()), 1),
        "min": int(arr.min()),
        "p25": round(float(np.percentile(arr, 25)), 1),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p75": round(float(np.percentile(arr, 75)), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "max": int(arr.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--regime-name", required=True)
    parser.add_argument("--model-family", choices=["qwen4", "qwen3_5"], required=True)
    parser.add_argument("--reasoning-effort", choices=["off", "low", "high", "xhigh"], default=None)
    parser.add_argument("--enable-thinking", choices=["true", "false"], default=None)
    parser.add_argument("--probe-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=None)
    args = parser.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    all_rows = [json.loads(l) for l in args.probe_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = all_rows[args.start_idx : args.end_idx]
    print(f"[{args.regime_name}] Loading {args.model_path} ({args.model_family}) for {len(rows)} samples ({args.start_idx}:{args.end_idx})...", flush=True)
    t_load = time.perf_counter()

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype="auto",
        device_map="auto",
        use_kernels=False,
        trust_remote_code=True,
    )
    model.eval()
    embed_layer = model.get_input_embeddings()
    input_device = next(embed_layer.parameters()).device
    print(f"[{args.regime_name}] Loaded in {time.perf_counter() - t_load:.1f}s (proc={type(processor).__name__})", flush=True)

    enable_thinking_bool: Optional[bool] = None
    if args.enable_thinking is not None:
        enable_thinking_bool = (args.enable_thinking == "true")

    results: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    for idx, row in enumerate(rows):
        user_content, images = _build_user_content(row)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        if args.model_family == "qwen4":
            effort = args.reasoning_effort or "high"
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                reasoning_effort=effort,
            ).to(input_device)
            prefilled_think_open = (effort != "off")
            prefilled_think_closed = (effort == "off")
        else:
            et = True if enable_thinking_bool is None else enable_thinking_bool
            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=et,
            )
            inputs = processor(text=[text], images=images, return_tensors="pt").to(input_device)
            prefilled_think_open = et
            prefilled_think_closed = (not et)

        ts0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
        gen_ids = out_ids[0, inputs["input_ids"].shape[1] :]
        lat_s = time.perf_counter() - ts0
        raw_gen = tokenizer.decode(gen_ids, skip_special_tokens=False)

        think_text, answer_text, truncated = _split_think_and_answer(
            raw_gen, prefilled_think_open, prefilled_think_closed
        )
        think_tok = len(tokenizer.encode(think_text, add_special_tokens=False)) if think_text else 0
        think_words = len(think_text.split()) if think_text else 0
        ans_tok = len(tokenizer.encode(answer_text, add_special_tokens=False)) if answer_text else 0

        pred_act, pred_pt, pred_txt = _parse_action_answer(answer_text)
        gt_act = str(row.get("gt_action", "")).strip().lower()
        gt_pt = row.get("gt_point_norm")

        l2_err: Optional[float] = None
        hit_06 = False
        hit_08 = False
        if gt_act == "refuse":
            hit_06 = (pred_act == "refuse")
            hit_08 = hit_06
        elif gt_pt is not None and pred_pt is not None and pred_act != "refuse":
            l2_err = float(math.hypot(pred_pt[0] - float(gt_pt[0]), pred_pt[1] - float(gt_pt[1])))
            hit_06 = (l2_err <= 0.06)
            hit_08 = (l2_err <= 0.08)

        rec = {
            "sample_id": row["sample_id"],
            "stratum": row["stratum"],
            "gt_action": gt_act,
            "gt_point_norm": gt_pt,
            "pred_action": pred_act,
            "pred_point_norm": list(pred_pt) if pred_pt else None,
            "l2_err": round(l2_err, 4) if l2_err is not None else None,
            "hit_06": hit_06,
            "hit_08": hit_08,
            "think_tokens": think_tok,
            "think_words": think_words,
            "answer_tokens": ans_tok,
            "total_gen_tokens": int(len(gen_ids)),
            "is_zero_cot": (think_tok == 0),
            "truncated_in_think": truncated,
            "latency_s": round(lat_s, 2),
            "think_text": think_text,
            "answer_text": answer_text,
        }
        results.append(rec)
        if (idx + 1) % 10 == 0 or idx == 0:
            print(
                f"[{args.regime_name}] {idx+1:2d}/{len(rows)} {row['stratum']:14s} "
                f"think_tok={think_tok:4d} trunc={int(truncated)} hit06={int(hit_06)} lat={lat_s:.1f}s",
                flush=True,
            )

    # Aggregate overall & per-stratum
    strata = sorted(set(r["stratum"] for r in results))
    per_stratum: Dict[str, Any] = {}
    for st in strata:
        sub = [r for r in results if r["stratum"] == st]
        per_stratum[st] = {
            "n": len(sub),
            "zero_cot_rate": round(sum(1 for r in sub if r["is_zero_cot"]) / float(len(sub)), 3),
            "trunc_rate": round(sum(1 for r in sub if r["truncated_in_think"]) / float(len(sub)), 3),
            "acc_06": round(sum(1 for r in sub if r["hit_06"]) / float(len(sub)), 3),
            "acc_08": round(sum(1 for r in sub if r["hit_08"]) / float(len(sub)), 3),
            "think_tokens": _percentiles([r["think_tokens"] for r in sub]),
            "think_tokens_nonzero": _percentiles([r["think_tokens"] for r in sub if r["think_tokens"] > 0]),
            "think_words": _percentiles([r["think_words"] for r in sub]),
        }

    summary = {
        "regime_name": args.regime_name,
        "model_path": args.model_path,
        "model_family": args.model_family,
        "reasoning_effort": args.reasoning_effort,
        "enable_thinking": enable_thinking_bool,
        "max_new_tokens": args.max_new_tokens,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "overall": {
            "n": len(results),
            "zero_cot_rate": round(sum(1 for r in results if r["is_zero_cot"]) / float(len(results)), 3),
            "trunc_rate": round(sum(1 for r in results if r["truncated_in_think"]) / float(len(results)), 3),
            "acc_06": round(sum(1 for r in results if r["hit_06"]) / float(len(results)), 3),
            "acc_08": round(sum(1 for r in results if r["hit_08"]) / float(len(results)), 3),
            "think_tokens": _percentiles([r["think_tokens"] for r in results]),
            "think_words": _percentiles([r["think_words"] for r in results]),
        },
        "per_stratum": per_stratum,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.regime_name}_samples.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / f"{args.regime_name}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[{args.regime_name}] DONE in {summary['elapsed_s']}s | overall={json.dumps(summary['overall'])}", flush=True)


if __name__ == "__main__":
    main()
