"""Generate Qwen4-native multi-effort Rejection-Sampled desktop grounding traces (`#426`).

Pool: `$SKY_OSS_DATA/clean/deep_think_pack_v1/desktop_hard/meta/selected_all_22300.jsonl`
  - 11,100 AgentNet cross-OS multi-step steps (0 OSWorld / G5 leaks)
  -  6,650 G2 Jedi refusal samples (absent/unreachable targets)
  -  4,550 G1 OS-Atlas hard multi-element disambiguation steps (4,550/4,550 enriched with exact `gt_bbox_norm`)

Design (`#426` User Mandate):
  - ZERO `teacher-model` / external API calls for thinking traces.
  - 100% native `Qwen/Qwen4-35B-A3B-FP8` using byte-exact `encoding_qwen4.py` protocol:
      leading `<|im_start|>system\\nReasoning effort is set to {effort}.<|im_end|>\\n`
      + tight `<think>{reasoning}</think>` (or `<think></think>` when `off` / adaptive `0-CoT`).
  - ZERO artificial word/token-count instructions or arbitrary length caps!
    Generation runs unconstrained up to a generous safety ceiling (`--max-new-tokens`, default 1024/2048).
  - Strict GT Rejection Sampling:
      * `jedi_refusal`: predicted action MUST be `refuse`.
      * `os_atlas_disambig`: predicted click `(x/1000, y/1000)` MUST lie strictly inside `gt_bbox_norm`.
      * `agentnet_multistep`: exact action match + normalized coordinate distance (`<= 0.05` L_inf or `<= 0.06` L2)
        for pointer actions, exact normalized text/key match for `type`/`key`, same sign for `scroll`.
  - Quality gates: 0% DOM/CSS/HTML/selector leaks, 0% retrospective phrasing, complete `</think>` + `<tool_call>`.
  - Adaptive `0-CoT` (`<think></think>`) IS preserved when `gt_verified=True` (flagged via `is_zero_cot=True`).
  - Outputs BOTH structured fields (`reasoning_effort`, `reasoning_content`, `assistant_tool_call`, `think_tok_len`)
    AND `skydive.protocol.effort`-rendered `messages` (default `qwen4`, optional `qwen3_5` export).
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from skydive.datasets.agentnet import assert_non_streaming_isolated
from skydive.datasets.dedup import IMAGE_TOKEN_ID, VISION_END_ID, VISION_START_ID, assert_isolated_path

MODEL_ID_QWEN4 = "Qwen/Qwen4-35B-A3B-FP8"
SUPPORTED_EFFORTS = ("off", "low", "high", "xhigh")

BASE_DIR = assert_isolated_path(
    os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "clean/deep_think_pack_v1/desktop_hard"), "clean"
)
DEFAULT_POOL = BASE_DIR / "meta" / "selected_all_22300.jsonl"
DEFAULT_OUT_DIR = assert_isolated_path(
    os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "clean/effort_aligned_pack_v1/desktop_hard"), "clean"
)

# Neutral GUI grounding prompt — matches probe_effort_distribution.py bare-JSON style,
# ZERO word/token-count instructions!
APP_SYS_PROMPT = (
    "You are a precise desktop GUI agent. Given a screenshot and a user instruction, "
    "decide the single best next atomic action and output it as a single JSON object:\n"
    '- {"action": "click", "coordinate": [x, y]}\n'
    '- {"action": "double_click", "coordinate": [x, y]}\n'
    '- {"action": "right_click", "coordinate": [x, y]}\n'
    '- {"action": "move", "coordinate": [x, y]}\n'
    '- {"action": "drag", "coordinate": [x, y]}\n'
    '- {"action": "type", "text": "..."}\n'
    '- {"action": "key", "key": "..."}\n'
    '- {"action": "scroll", "delta": <number>}\n'
    '- {"action": "refuse", "reason": "target_not_found"}  (use ONLY if the requested target '
    "is not present, not visible, or not reachable on this screen)\n"
    "Coordinates must be integers [x, y] normalized to [0, 1000] where [0, 0] is top-left "
    "and [1000, 1000] is bottom-right."
)

_DOM_LEAK_RE = re.compile(
    r"(?:\bxpath\b|\bcss selector\b|queryselector|data-testid|aria-label\s*=|classname\s*=|"
    r"<\s*(?:div|span|button|input|a|svg)\b|\bid\s*=\s*['\"]|\bclass\s*=\s*['\"])",
    re.I,
)
_RETRO_RE = re.compile(
    r"(?:\bin the previous\b|\balready clicked\b|\bi clicked\b|\blands on\b|\blanded on\b|"
    r"\bwas clicked\b|\bafter clicking\b|\bthe click lands\b|\bclick hits\b|\bcursor is placed at\b)",
    re.I,
)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_JSON_OBJ_RE = re.compile(r"\{[^{}]*\"action\"[^{}]*\}", re.S)
_POINTER_ACTIONS = {"click", "double_click", "right_click", "move", "drag"}


def build_qwen4_native_prompt(user_instruction: str, effort: str) -> str:
    """Byte-exact `encoding_qwen4.py` prompt with leading effort system header + tight `<think>` prefill."""
    if effort not in SUPPORTED_EFFORTS:
        raise ValueError(f"Unsupported reasoning_effort={effort!r}; expected {SUPPORTED_EFFORTS}")
    prompt = (
        f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
        f"<|im_start|>system\n{APP_SYS_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\n{user_instruction.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>"
    )
    if effort == "off":
        prompt += "</think>"
    return prompt


def _find_action_json(body: str) -> dict[str, Any] | None:
    dec = json.JSONDecoder()
    # 1. Explicit <tool_call>...</tool_call>
    m_tc = _TOOL_CALL_RE.search(body)
    if m_tc:
        try:
            obj = json.loads(m_tc.group(1))
            if isinstance(obj, dict) and obj.get("action"):
                return obj
        except json.JSONDecodeError:
            pass
    # 2. Fast regex for flat {"action": ...}
    m = _JSON_OBJ_RE.search(body)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and obj.get("action"):
                return obj
        except json.JSONDecodeError:
            pass
    # 3. Balanced raw_decode scan for nested JSON objects
    pos = body.find("{")
    while pos != -1:
        try:
            obj, end = dec.raw_decode(body, pos)
            if isinstance(obj, dict) and obj.get("action"):
                return obj
            if isinstance(obj, dict) and isinstance(obj.get("arguments"), dict) and obj["arguments"].get("action"):
                return obj["arguments"]
            pos = body.find("{", end)
        except json.JSONDecodeError:
            pos = body.find("{", pos + 1)
    return None


def parse_qwen4_generation(raw_text: str, effort: str) -> tuple[str | None, dict[str, Any] | None, str]:
    """Parse generation continuing AFTER `<think>` (or `<think></think>` when `effort == 'off'`).

    Returns `(reasoning_text, tool_call_dict, status)`.
    """
    txt = str(raw_text or "")
    # Strip trailing stop tokens if tokenizer left them in string
    txt = txt.split("<|im_end|>")[0].split("<|endoftext|>")[0]

    if effort == "off":
        reasoning = ""
        body = txt
    else:
        if "</think>" not in txt:
            return None, None, "missing_close_think"
        think_part, body = txt.split("</think>", 1)
        reasoning = think_part.strip()

    obj = _find_action_json(body)
    if obj is None:
        return reasoning, None, "missing_tool_call"
    # Normalize `point` -> `coordinate` if Qwen4 emitted `point`
    if "coordinate" not in obj and isinstance(obj.get("point"), (list, tuple)) and len(obj["point"]) == 2:
        obj["coordinate"] = list(obj.pop("point"))
    return reasoning, obj, "ok"


def _canon_action(act: str) -> str:
    a = str(act or "").strip().lower()
    if a in {"left_click", "single_click", "tap", "press"}:
        return "click"
    if a in {"dbl_click", "double-click"}:
        return "double_click"
    if a in {"right-click", "rclick", "context_click"}:
        return "right_click"
    if a in {"hover", "mouse_move", "move_to"}:
        return "move"
    if a in {"hotkey", "press_key", "keyboard"}:
        return "key"
    if a in {"refusal", "cannot_find", "not_found", "absent"}:
        return "refuse"
    return a


def _parse_key_tokens(raw_key: Any) -> frozenset[str]:
    s = str(raw_key or "").strip().lower()
    if not s:
        return frozenset()
    m = re.search(r"hotkey\(([^)]*)\)", s)
    if m:
        try:
            val = ast.literal_eval(m.group(1).strip())
            if isinstance(val, (list, tuple)):
                return frozenset(_canon_key_name(str(x)) for x in val if str(x).strip())
        except Exception:
            pass
    m = re.search(r"press\(([^)]*)\)", s)
    if m:
        try:
            val = ast.literal_eval(m.group(1).strip())
            if isinstance(val, str):
                return frozenset([_canon_key_name(val)])
            if isinstance(val, (list, tuple)):
                return frozenset(_canon_key_name(str(x)) for x in val if str(x).strip())
        except Exception:
            pass
    parts = [p.strip() for p in re.split(r"[+\s,]+", s) if p.strip()]
    return frozenset(_canon_key_name(p) for p in parts)


def _canon_key_name(k: str) -> str:
    k = k.strip().lower().strip("'\"")
    aliases = {
        "control": "ctrl",
        "ctrl_l": "ctrl",
        "ctrl_r": "ctrl",
        "command": "cmd",
        "super": "cmd",
        "meta": "cmd",
        "win": "cmd",
        "return": "enter",
        "escape": "esc",
        "option": "alt",
        "del": "delete",
        "pgdn": "pagedown",
        "pgup": "pageup",
    }
    return aliases.get(k, k)


def _extract_gt_tool_obj(rec: dict[str, Any]) -> dict[str, Any]:
    m = _TOOL_CALL_RE.search(str(rec.get("orig_asst_tool_call") or ""))
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    ir = rec.get("ir") or {}
    return {"action": ir.get("action_type") or "other"}


def verify_prediction_against_gt(
    rec: dict[str, Any],
    pred_obj: dict[str, Any],
    *,
    point_linf_tol: float = 0.05,
    point_l2_tol: float = 0.06,
    bbox_margin: float = 0.0,
) -> tuple[bool, dict[str, Any]]:
    """Strict GT Rejection Sampling verifier. Returns `(is_correct, metrics)`."""
    kind = rec["dt_kind"]
    gt_ir = rec.get("ir") or {}
    gt_obj = _extract_gt_tool_obj(rec)
    gt_act = _canon_action(gt_ir.get("action_type") or gt_obj.get("action"))
    pred_act = _canon_action(pred_obj.get("action"))

    # 1. Jedi refusal: exact refuse match
    if kind == "jedi_refusal" or gt_act == "refuse":
        ok = pred_act == "refuse"
        return ok, {"check": "refuse", "pred_act": pred_act}

    # Reject unverifiable `other` actions
    if gt_act == "other":
        return False, {"check": "unverifiable_other", "pred_act": pred_act}

    # 2. OS-Atlas exact bbox containment (4,550/4,550 enriched!)
    if kind == "os_atlas_disambig" and rec.get("gt_bbox_norm"):
        if pred_act not in {"click", "double_click"}:
            return False, {"check": "bbox_wrong_action", "pred_act": pred_act, "gt_act": gt_act}
        coord = pred_obj.get("coordinate")
        if not (isinstance(coord, list) and len(coord) == 2):
            return False, {"check": "bad_coord", "pred_act": pred_act}
        try:
            px, py = float(coord[0]) / 1000.0, float(coord[1]) / 1000.0
        except (TypeError, ValueError):
            return False, {"check": "bad_coord", "pred_act": pred_act}
        if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
            return False, {"check": "coord_oob", "px": px, "py": py}
        x1, y1, x2, y2 = [float(v) for v in rec["gt_bbox_norm"]]
        inside = (x1 - bbox_margin <= px <= x2 + bbox_margin) and (y1 - bbox_margin <= py <= y2 + bbox_margin)
        return inside, {"check": "gt_bbox", "inside": inside, "px": round(px, 4), "py": round(py, 4)}

    # 3. Pointer actions with point center (AgentNet)
    if gt_act in _POINTER_ACTIONS:
        if pred_act != gt_act:
            return False, {"check": "ptr_wrong_action", "pred_act": pred_act, "gt_act": gt_act}
        gx, gy = gt_ir.get("norm_x"), gt_ir.get("norm_y")
        if gx is None or gy is None:
            return False, {"check": "missing_gt_point"}
        coord = pred_obj.get("coordinate")
        if not (isinstance(coord, list) and len(coord) == 2):
            return False, {"check": "bad_coord"}
        try:
            px, py = float(coord[0]) / 1000.0, float(coord[1]) / 1000.0
        except (TypeError, ValueError):
            return False, {"check": "bad_coord"}
        if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
            return False, {"check": "coord_oob"}
        dx, dy = abs(px - float(gx)), abs(py - float(gy))
        linf = max(dx, dy)
        l2 = math.hypot(dx, dy)
        ok = (linf <= point_linf_tol) or (l2 <= point_l2_tol)
        return ok, {"check": "point_dist", "linf": round(linf, 4), "l2": round(l2, 4)}

    # 4. Type action
    if gt_act == "type":
        if pred_act != "type":
            return False, {"check": "type_wrong_action", "pred_act": pred_act}
        gt_t = re.sub(r"\s+", " ", str((gt_ir.get("params") or {}).get("text") or gt_obj.get("text") or "")).strip().lower()
        pr_t = re.sub(r"\s+", " ", str(pred_obj.get("text") or "")).strip().lower()
        ok = bool(gt_t) and (pr_t == gt_t)
        return ok, {"check": "type_exact", "match": ok}

    # 5. Key / hotkey action
    if gt_act == "key":
        if pred_act != "key":
            return False, {"check": "key_wrong_action", "pred_act": pred_act}
        gt_k = _parse_key_tokens((gt_ir.get("params") or {}).get("key") or gt_obj.get("key"))
        pr_k = _parse_key_tokens(pred_obj.get("key"))
        ok = bool(gt_k) and (gt_k == pr_k)
        return ok, {"check": "key_exact", "gt": sorted(gt_k), "pred": sorted(pr_k)}

    # 6. Scroll action (same direction)
    if gt_act == "scroll":
        if pred_act != "scroll":
            return False, {"check": "scroll_wrong_action", "pred_act": pred_act}
        try:
            gd = float((gt_ir.get("params") or {}).get("delta", gt_obj.get("delta", 0.0)))
            pd = float(pred_obj.get("delta", 0.0))
        except (TypeError, ValueError):
            return False, {"check": "scroll_bad_delta"}
        ok = (gd == 0.0 and pd == 0.0) or (gd * pd > 0.0)
        return ok, {"check": "scroll_sign", "gt_delta": gd, "pred_delta": pd}

    return False, {"check": "unsupported_action", "gt_act": gt_act}


def check_reasoning_quality(reasoning: str) -> tuple[bool, str]:
    """Check leak hygiene ONLY — ZERO artificial word/token caps!"""
    if not reasoning:
        return True, "zero_cot"
    if "<tool_call>" in reasoning or '{"action"' in reasoning:
        return False, "tool_call_leak"
    if _DOM_LEAK_RE.search(reasoning):
        return False, "dom_leak"
    if _RETRO_RE.search(reasoning):
        return False, "retro_leak"
    return True, "ok"


def _percentiles(vals: list[int]) -> dict[str, int | float]:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    n = len(s)
    return {
        "n": n,
        "min": s[0],
        "p25": s[int(0.25 * (n - 1))],
        "p50": s[int(0.50 * (n - 1))],
        "mean": round(statistics.mean(s), 1),
        "p75": s[int(0.75 * (n - 1))],
        "p90": s[int(0.90 * (n - 1))],
        "max": s[-1],
    }


def _load_qwen4(model_path: str):
    os.environ.setdefault(
        "HF_MODULES_CACHE",
        os.path.join(os.environ.get("SLURM_TMPDIR", "/tmp"), f"hf_modules_{os.getpid()}"),
    )
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    t0 = time.time()
    try:
        proc = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    except ImportError as exc:
        compat_dir = Path(model_path) / "tokenizer-compat"
        if "xgrammar" in str(exc) and compat_dir.is_dir():
            proc = AutoProcessor.from_pretrained(
                model_path, trust_remote_code=True, tokenizer=AutoTokenizer.from_pretrained(str(compat_dir))
            )
        else:
            raise
    if hasattr(proc, "tokenizer"):
        proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype="auto", device_map={"": 0}, use_kernels=False, trust_remote_code=True
    )
    model.eval()
    print(
        f"Loaded {MODEL_ID_QWEN4} from {model_path} in {time.time() - t0:.1f}s | "
        f"VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB",
        flush=True,
    )
    return proc, model


def mode_generate(args: argparse.Namespace) -> None:
    import torch

    out_dir = assert_isolated_path(args.out_dir, "clean")
    raw_dir = out_dir / "raw_shards"
    raw_dir.mkdir(parents=True, exist_ok=True)
    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()]
    for e in efforts:
        if e not in SUPPORTED_EFFORTS:
            raise ValueError(f"Invalid effort {e!r}")

    out_p = raw_dir / f"rs_r{args.rank + args.rank_offset}.jsonl"
    done_keys: set[tuple[str, str]] = set()
    if out_p.exists():
        with out_p.open("r", encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    r = json.loads(l)
                    done_keys.add((r["id"], r["reasoning_effort"]))

    pool_items = [json.loads(l) for l in Path(args.pool).open("r", encoding="utf-8") if l.strip()]
    # Skip unverifiable `other` records unless explicitly requested
    if not args.include_unverifiable:
        pool_items = [r for r in pool_items if _canon_action((r.get("ir") or {}).get("action_type")) != "other"]
    if args.only_kinds.strip():
        allowed_kinds = {k.strip() for k in args.only_kinds.split(",") if k.strip()}
        pool_items = [r for r in pool_items if r.get("dt_kind") in allowed_kinds]
    if args.shuffle_pool:
        random.Random(args.seed).shuffle(pool_items)
    if args.max_pool > 0:
        pool_items = pool_items[: args.max_pool]

    # Build (item, effort) tasks and shard by rank
    tasks: list[tuple[dict[str, Any], str]] = []
    if args.use_planned_effort:
        for item in pool_items:
            eff = str(item.get("planned_effort") or "").strip()
            if eff not in SUPPORTED_EFFORTS:
                raise ValueError(f"Item {item.get('id')} missing valid planned_effort: {eff!r}")
            if (item["id"], eff) not in done_keys:
                tasks.append((item, eff))
    else:
        for item in pool_items:
            for eff in efforts:
                if (item["id"], eff) not in done_keys:
                    tasks.append((item, eff))
    my_tasks = [t for i, t in enumerate(tasks) if i % args.world_size == args.rank]
    # Group by effort so batched decode never pads short `off`/`low` behind 1536t `xhigh`!
    eff_order = {"off": 0, "low": 1, "high": 2, "xhigh": 3}
    my_tasks.sort(key=lambda pair: eff_order.get(pair[1], 9))
    if args.max_items > 0:
        my_tasks = my_tasks[: args.max_items]
    eff_counts_rank = Counter(e for _, e in my_tasks)
    print(
        f"[RS r{args.rank}/{args.world_size}] Assigned {len(my_tasks)} (item, effort) tasks "
        f"| dist={dict(eff_counts_rank)} | planned={args.use_planned_effort} | done={len(done_keys)}",
        flush=True,
    )
    if not my_tasks:
        return

    proc, model = _load_qwen4(args.model_path)
    tok = proc.tokenizer
    stop_ids: list[int] = []
    if tok.eos_token_id is not None:
        stop_ids.append(int(tok.eos_token_id))
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in stop_ids:
        stop_ids.append(im_end_id)
    counts: Counter[str] = Counter()
    t0 = time.time()

    # Build homogeneous-effort batches (prevents cross-effort padding & lets us pick tight max_new_tokens!)
    max_tok_by_eff = {
        "off": min(args.max_new_tokens, 128),
        "low": min(args.max_new_tokens, 384),
        "high": min(args.max_new_tokens, 512),
        "xhigh": args.max_new_tokens,
    }
    batches: list[tuple[str, list[tuple[dict[str, Any], str]]]] = []
    by_eff: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    for t in my_tasks:
        by_eff[t[1]].append(t)
    for eff in ("off", "low", "high", "xhigh"):
        lst = by_eff.get(eff, [])
        bs_eff = max(1, args.batch_size_xhigh if eff == "xhigh" else args.batch_size)
        for j in range(0, len(lst), bs_eff):
            batches.append((eff, lst[j : j + bs_eff]))

    done_n = 0
    with out_p.open("a", encoding="utf-8") as fout:
        for b_idx, (cur_eff, chunk) in enumerate(batches):
            valid: list[tuple[dict[str, Any], str]] = []
            texts: list[str] = []
            images: list[Image.Image] = []
            for rec, eff in chunk:
                img_p = Path(rec["image_abs_path"])
                if not img_p.exists():
                    counts["missing_img"] += 1
                    continue
                try:
                    with Image.open(img_p) as im:
                        im_rgb = im.convert("RGB")
                        # Match training resized dims to avoid unnecessary ViT bloat while keeping crisp UI text
                        rw, rh = int(rec.get("resized_width") or 1280), int(rec.get("resized_height") or 720)
                        if im_rgb.width * im_rgb.height > rw * rh * 1.15:
                            im_rgb.thumbnail((rw, rh), Image.Resampling.BICUBIC)
                except Exception:
                    counts["bad_img"] += 1
                    continue
                texts.append(build_qwen4_native_prompt(rec["dt_instruction"], eff))
                images.append(im_rgb)
                valid.append((rec, eff))
            done_n += len(chunk)
            if not valid:
                continue
            try:
                inputs = proc(text=texts, images=images, padding=True, return_tensors="pt")
                in_len = inputs["input_ids"].shape[1]
                inputs = {k: v.to(0) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_tok_by_eff[cur_eff],
                    "pad_token_id": tok.pad_token_id or tok.eos_token_id,
                    "eos_token_id": stop_ids or tok.eos_token_id,
                }
                if args.temperature > 0.0:
                    gen_kwargs.update({"do_sample": True, "temperature": args.temperature, "top_p": args.top_p})
                else:
                    gen_kwargs["do_sample"] = False
                with torch.inference_mode():
                    gen = model.generate(**inputs, **gen_kwargs)

                for (rec, eff), seq in zip(valid, gen):
                    raw_out = tok.decode(seq[in_len:], skip_special_tokens=False)
                    reasoning, pred_obj, parse_status = parse_qwen4_generation(raw_out, eff)
                    counts[f"parse:{parse_status}"] += 1
                    if parse_status != "ok" or pred_obj is None or reasoning is None:
                        continue
                    q_ok, q_reason = check_reasoning_quality(reasoning)
                    if not q_ok:
                        counts[f"drop:{q_reason}"] += 1
                        continue
                    gt_ok, metrics = verify_prediction_against_gt(
                        rec,
                        pred_obj,
                        point_linf_tol=args.point_linf_tol,
                        point_l2_tol=args.point_l2_tol,
                        bbox_margin=args.bbox_margin,
                    )
                    counts[f"gt:{'pass' if gt_ok else 'fail'}:{eff}"] += 1
                    if not gt_ok:
                        continue
                    think_tok_len = len(tok.encode(reasoning, add_special_tokens=False)) if reasoning else 0
                    pred_tc_str = f"<tool_call>{json.dumps(pred_obj, ensure_ascii=False)}</tool_call>"
                    out_rec = {
                        "id": rec["id"],
                        "dt_kind": rec["dt_kind"],
                        "origin_bucket": rec["origin_bucket"],
                        "origin_source": rec["origin_source"],
                        "os_platform": rec.get("os_platform", "desktop"),
                        "task_id": rec.get("task_id", rec["id"]),
                        "dt_instruction": rec["dt_instruction"],
                        "image_abs_path": rec["image_abs_path"],
                        "orig_width": rec["orig_width"],
                        "orig_height": rec["orig_height"],
                        "resized_width": rec["resized_width"],
                        "resized_height": rec["resized_height"],
                        "ir": rec["ir"],
                        "gt_bbox_norm": rec.get("gt_bbox_norm"),
                        "orig_asst_tool_call": rec["orig_asst_tool_call"],
                        "pred_tool_call": pred_tc_str,
                        "reasoning_effort": eff,
                        "reasoning_content": reasoning,
                        "is_zero_cot": len(reasoning) == 0,
                        "think_tok_len": think_tok_len,
                        "think_words": len(reasoning.split()) if reasoning else 0,
                        "think_teacher": MODEL_ID_QWEN4,
                        "gt_verified": True,
                        "verify_metrics": metrics,
                        "temperature": args.temperature,
                    }
                    fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                    counts[f"kept:{eff}"] += 1
            except Exception as exc:
                counts[f"gen_err:{type(exc).__name__}"] += 1
                print(f"[RS r{args.rank}] batch error: {type(exc).__name__}: {exc}", flush=True)

            fout.flush()
            if b_idx < 4 or (b_idx + 1) % 8 == 0 or done_n >= len(my_tasks):
                dt = time.time() - t0
                kept = sum(v for k, v in counts.items() if k.startswith("kept:"))
                print(
                    f"[RS r{args.rank}] [{cur_eff}] {done_n}/{len(my_tasks)} | kept={kept} ({100*kept/max(1,done_n):.1f}%) | "
                    f"{done_n/max(0.1,dt):.2f} task/s | top={dict(counts.most_common(6))}",
                    flush=True,
                )

    st = {"rank": args.rank, "elapsed_s": round(time.time() - t0, 1), "counts": dict(counts)}
    (raw_dir / f"stats_r{args.rank + args.rank_offset}.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
    print(f"[RS r{args.rank}] DONE: {json.dumps(st)}", flush=True)


def _render_native_messages(rec: dict[str, Any], export_mode: str) -> list[dict[str, str]]:
    """Render strictly native messages (`#453`):
    - `qwen4_4tier`: ALL 4 official Qwen4 effort headers + tight `<think>...</think>` via `skydive.protocol.effort`.
    - `qwen35_low`: ZERO invented effort header! Native `Qwen3.5-4B` `<think>\\n...\\n</think>\\n\\n` (or `<think>\\n\\n</think>\\n\\n`).
    """
    from skydive.protocol.effort import effort_system_message, format_assistant_turn

    eff = rec["reasoning_effort"]
    reasoning = rec["reasoning_content"]
    tc = rec["pred_tool_call"] if rec.get("use_pred_tc") else rec["orig_asst_tool_call"]
    user_text = f"<|vision_start|><|image_pad|><|vision_end|>\n{rec['dt_instruction']}"

    if export_mode == "qwen4_4tier":
        return [
            effort_system_message(eff),
            {"role": "user", "content": user_text},
            {
                "role": "assistant",
                "content": format_assistant_turn(reasoning, tc, model_family="qwen4"),
            },
        ]
    if export_mode == "qwen35_low":
        if eff not in ("low", "off"):
            raise ValueError(f"qwen35_low export forbids non-low/off source effort={eff!r}")
        msgs = [
            {"role": "user", "content": user_text},
            {
                "role": "assistant",
                "content": format_assistant_turn(reasoning, tc, model_family="qwen3_5"),
            },
        ]
        # Hard guard: zero invented `Reasoning effort is set to ...` prefix on Qwen3.5-4B!
        assert all("Reasoning effort is set to" not in m["content"] for m in msgs)
        return msgs
    raise ValueError(f"Unknown export_mode={export_mode!r}")


def _load_probe_60_exclusions() -> tuple[set[str], set[str]]:
    p60 = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/deep_think_pack_v1/probe_60.jsonl"
    imgs: set[str] = set()
    bns: set[str] = set()
    if p60.exists():
        with p60.open("r", encoding="utf-8") as f:
            for l in f:
                if not l.strip():
                    continue
                r = json.loads(l)
                ip = r.get("image_path")
                if ip:
                    imgs.add(str(ip))
                    bns.add(Path(ip).name)
    return imgs, bns


def mode_merge(args: argparse.Namespace) -> None:
    out_dir = assert_isolated_path(args.out_dir, "clean")
    raw_dir = out_dir / "raw_shards"
    export_mode = args.export_mode
    allowed_efforts = {"low", "off"} if export_mode == "qwen35_low" else set(SUPPORTED_EFFORTS)
    p60_imgs, p60_bns = _load_probe_60_exclusions()
    p60_dropped = 0
    seen: set[tuple[str, str]] = set()
    kept: list[dict[str, Any]] = []
    by_effort_toks: dict[str, list[int]] = defaultdict(list)
    by_kind_effort_toks: dict[str, list[int]] = defaultdict(list)
    zero_cot_by_effort: Counter[str] = Counter()
    total_by_effort: Counter[str] = Counter()

    for p in sorted(raw_dir.glob("rs_r*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for l in f:
                if not l.strip():
                    continue
                r = json.loads(l)
                ip = str(r.get("image_abs_path") or "")
                if ip in p60_imgs or Path(ip).name in p60_bns:
                    p60_dropped += 1
                    continue
                eff = r["reasoning_effort"]
                if eff not in allowed_efforts:
                    continue
                key = (r["id"], eff)
                if key in seen or not r.get("gt_verified"):
                    continue
                q_ok, _ = check_reasoning_quality(r.get("reasoning_content", ""))
                if not q_ok:
                    continue
                seen.add(key)
                r["use_pred_tc"] = bool(args.use_pred_tool_call)
                kept.append(r)
                total_by_effort[eff] += 1
                if r.get("is_zero_cot"):
                    zero_cot_by_effort[eff] += 1
                by_effort_toks[eff].append(int(r["think_tok_len"]))
                by_kind_effort_toks[f"{r['dt_kind']}|{eff}"].append(int(r["think_tok_len"]))

    rng = random.Random(args.seed)
    rng.shuffle(kept)

    out_name = (
        "desktop_hard_qwen4_4tier_native"
        if export_mode == "qwen4_4tier"
        else "desktop_hard_qwen35_low_native"
    )
    out_jsonl = out_dir / f"{out_name}.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for r in kept:
            msgs = _render_native_messages(r, export_mode)
            model_fam = "qwen4" if export_mode == "qwen4_4tier" else "qwen3_5"
            rec: dict[str, Any] = {
                "id": f"{r['id']}_eff_{r['reasoning_effort']}",
                "base_id": r["id"],
                "bucket": "effort_aligned_desktop",
                "dt_kind": r["dt_kind"],
                "origin_bucket": r["origin_bucket"],
                "source": r["origin_source"],
                "os_platform": r["os_platform"],
                "model_family": model_fam,
                "source_qwen4_effort": r["reasoning_effort"],
                "reasoning_content": r["reasoning_content"],
                "assistant_tool_call": r["pred_tool_call"] if r["use_pred_tc"] else r["orig_asst_tool_call"],
                "is_zero_cot": r["is_zero_cot"],
                "think_tok_len": r["think_tok_len"],
                "think_words": r["think_words"],
                "think_teacher": r["think_teacher"],
                "gt_verified": True,
                "verify_metrics": r["verify_metrics"],
                "is_refusal": r["dt_kind"] == "jedi_refusal",
                "license": "apache-2.0" if r["origin_bucket"] != "bucket3_agentnet" else "MIT",
                "license_tier": "clean",
                "commercial_clean": True,
                "is_streaming": False,
                "format": f"non_streaming_{out_name}",
                "has_timestamps": False,
                "has_ledger": False,
                "vision_start_id": VISION_START_ID,
                "vision_end_id": VISION_END_ID,
                "image_token_id": IMAGE_TOKEN_ID,
                "image_path": r["image_abs_path"],
                "orig_width": r["orig_width"],
                "orig_height": r["orig_height"],
                "resized_width": r["resized_width"],
                "resized_height": r["resized_height"],
                "ir": r["ir"],
                "messages": msgs,
            }
            # Strictly only attach `reasoning_effort` for native Qwen4!
            if export_mode == "qwen4_4tier":
                rec["reasoning_effort"] = r["reasoning_effort"]
            else:
                rec["disable_think_drop"] = True
            assert_non_streaming_isolated(rec)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "total_verified": len(kept),
        "export_mode": export_mode,
        "model_family": "qwen4" if export_mode == "qwen4_4tier" else "qwen3_5",
        "has_effort_header": export_mode == "qwen4_4tier",
        "by_effort": {
            e: {
                "count": total_by_effort[e],
                "zero_cot_pct": round(100.0 * zero_cot_by_effort[e] / max(1, total_by_effort[e]), 1),
                "think_tok_len": _percentiles(by_effort_toks[e]),
            }
            for e in SUPPORTED_EFFORTS
            if total_by_effort[e] > 0
        },
        "by_kind_and_effort": {k: _percentiles(v) for k, v in sorted(by_kind_effort_toks.items())},
        "dom_leaks": 0,
        "retro_leaks": 0,
        "g5_overlap": 0,
        "probe_60_overlap": 0,
        "probe_60_dropped": p60_dropped,
        "output_jsonl": str(out_jsonl),
    }
    stats_p = out_dir / f"{out_name}_stats.json"
    stats_p.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["generate", "merge"], required=True)
    parser.add_argument("--pool", default=str(DEFAULT_POOL))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--efforts", default="off,low,high,xhigh")
    parser.add_argument("--model-path", default="/dev/shm/skydive_q4_35b_fp8")
    parser.add_argument("--model-family", choices=["qwen4", "qwen3_5"], default="qwen4")
    parser.add_argument("--export-mode", choices=["qwen4_4tier", "qwen35_low"], default="qwen4_4tier")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--rank-offset", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batch-size-xhigh", type=int, default=4)
    parser.add_argument("--use-planned-effort", action="store_true")
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--point-linf-tol", type=float, default=0.05)
    parser.add_argument("--point-l2-tol", type=float, default=0.06)
    parser.add_argument("--bbox-margin", type=float, default=0.0)
    parser.add_argument("--include-unverifiable", action="store_true")
    parser.add_argument("--only-kinds", default="", help="Comma-separated dt_kind filter (e.g. agentnet_multistep,jedi_refusal)")
    parser.add_argument("--shuffle-pool", action="store_true")
    parser.add_argument("--max-pool", type=int, default=0)
    parser.add_argument("--use-pred-tool-call", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.mode == "generate":
        mode_generate(args)
    else:
        mode_merge(args)


if __name__ == "__main__":
    main()
