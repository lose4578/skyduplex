#!/usr/bin/env python3
"""Native `Qwen/Qwen4-35B-A3B-FP8` multi-effort Rejection Sampling on Bucket 1 (`#426`/`#448`).

Uses the verified `transformers` backend from `scripts/probe_effort_distribution.py`
(`AutoProcessor` + `AutoModelForImageTextToText`, `use_kernels=False`, `HF_MODULES_CACHE` isolated).
ZERO `teacher-model` API calls ($0.00 cost), ZERO artificial word/token caps!

Empirically locked native effort mix (`#447`/`#453`):
  - `low`  (~50%): p50=40.5t, 0% trunc, highest overall Acc@0.06=68.3% (primary Qwen3.5-4B thinking dist!)
  - `high` (~30%): p50=89.5t, 0% trunc, 100% Jedi refusal
  - `xhigh` (~10%, HARD strata ONLY: r1/r2/r3/s3/s1): strict </think> closure + GT verification
  - `off`  (~10%): direct GT-verified 0-CoT anchors
Dual-exports strictly separated native files on merge (`#453`):
  - `effort_aligned_b1_qwen4_4tier_native.jsonl`: all 4 tiers in exact `encoding_qwen4.py` format
  - `effort_aligned_b1_qwen35_low_native.jsonl`: ONLY `low` (+ `off` 0-CoT anchors) in 100% native
    `Qwen3.5-4B` format (ZERO `Reasoning effort is set to ...` header!)
Adaptive 0-CoT (empty `<think></think>` emitted natively at `low`/`high` passing GT) is KEPT!
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from skydive.farm.apps.registry import EVAL_MODAL_TEMPLATES
from skydive.teacher.deep_think_prompts import FORBIDDEN_BOILERPLATE_RE

MODEL_PATH = os.path.join(os.environ.get("SKY_OSS_CKPT", "./checkpoints"), "models/Qwen4-35B-A3B-FP8")
EXTRA_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket1_farm/tier_a_extra_4500"
REC_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket1_farm/tier_a_recovery_pack"
OUT_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/effort_aligned_pack_v1/b1_streaming"
PROBE_60_JSONL = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/deep_think_pack_v1/probe_60.jsonl"

EVAL_APPS = {"file_manager", "code_review"}
EVAL_MODALS = {t.template_id for t in EVAL_MODAL_TEMPLATES}
HARD_STRATA = {"r1_modal_first", "r2_backdrop_noop", "r3_chained", "s3_interrupt", "s1_guard_shift"}

SYSTEM_PROMPT = (
    "You are a real-time full-duplex GUI agent operating a desktop web application. "
    "Inspect the screenshot(s), user goal, recent history, and execution receipts, "
    "then output the single next action as JSON: "
    '{"action": "click|type|select|key|scroll|wait", "coordinate": [x, y], "text": "..."} '
    "where coordinate is normalized to [0, 1000] integers."
)

JSON_OBJ_RE = re.compile(r"\{[^{}]*\"action\"[^{}]*\}", re.DOTALL)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _smart_resize(im: Image.Image, max_w: int = 1280) -> Image.Image:
    w, h = im.size
    if w > max_w:
        nh = max(32, int(round(h * (max_w / w) / 32.0)) * 32)
        nw = max(32, int(round(max_w / 32.0)) * 32)
        return im.resize((nw, nh), Image.Resampling.BICUBIC)
    nw = max(32, int(round(w / 32.0)) * 32)
    nh = max(32, int(round(h / 32.0)) * 32)
    return im if (nw, nh) == (w, h) else im.resize((nw, nh), Image.Resampling.BICUBIC)


def _extract_pil(video_path: str, t_ms: float) -> Image.Image | None:
    t_s = max(0.0, float(t_ms) / 1000.0)
    cmd = [
        "ffmpeg", "-loglevel", "error", "-ss", f"{t_s:.3f}", "-i", video_path,
        "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=25, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return None
    return _smart_resize(Image.open(io.BytesIO(proc.stdout)).convert("RGB"))


def _darkest_ms(video_path: str, dur_ms: float) -> float:
    best_ms = dur_ms * 0.5
    best_lum = 1e9
    for frac in (0.18, 0.30, 0.42, 0.54, 0.66, 0.78, 0.88):
        t_ms = max(150.0, min(dur_ms - 150.0, dur_ms * frac))
        cmd = ["ffmpeg", "-loglevel", "error", "-ss", f"{t_ms/1000.0:.3f}", "-i", video_path, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"]
        proc = subprocess.run(cmd, capture_output=True, timeout=20, check=False)
        if proc.returncode == 0 and proc.stdout:
            lum = float(np.asarray(Image.open(io.BytesIO(proc.stdout)).convert("L"), dtype=np.float32).mean())
            if lum < best_lum:
                best_lum = lum
                best_ms = t_ms
    return best_ms


def _assign_efforts(cands: list[dict[str, Any]], seed: int = 42) -> list[dict[str, Any]]:
    """Assign exact `#453` mix: `low=50%`, `high=30%`, `xhigh=10%` (hard strata ONLY), `off=10%`."""
    rng = random.Random(f"assign_eff:{seed}")
    n = len(cands)
    n_xhigh = int(round(n * 0.10))
    n_off = int(round(n * 0.10))
    n_low = int(round(n * 0.50))

    hard_idxs = [i for i, c in enumerate(cands) if c["stratum"] in HARD_STRATA]
    rng.shuffle(hard_idxs)
    xhigh_set = set(hard_idxs[: min(n_xhigh, len(hard_idxs))])

    rem_idxs = [i for i in range(n) if i not in xhigh_set]
    rng.shuffle(rem_idxs)
    off_set = set(rem_idxs[:n_off])
    low_set = set(rem_idxs[n_off : n_off + n_low])

    out = []
    for i, c in enumerate(cands):
        d = dict(c)
        if i in xhigh_set:
            d["target_effort"] = "xhigh"
        elif i in off_set:
            d["target_effort"] = "off"
        elif i in low_set:
            d["target_effort"] = "low"
        else:
            d["target_effort"] = "high"
        out.append(d)
    return out


def _split_think_and_answer(raw_gen: str, prefilled_open: bool, prefilled_closed: bool) -> tuple[str, str, bool]:
    cleaned = re.sub(r"(<\|im_end\|>|<\|endoftext\|>)\s*$", "", raw_gen)
    if prefilled_closed:
        return ("", cleaned.strip(), False)
    if "</think>" in cleaned:
        before, after = cleaned.split("</think>", 1)
        if "<think>" in before:
            before = before.split("<think>", 1)[1]
        return (before.strip(), after.strip(), False)
    if prefilled_open or "<think>" in cleaned:
        body = cleaned.split("<think>", 1)[1] if "<think>" in cleaned else cleaned
        return (body.strip(), "", True)
    return ("", cleaned.strip(), False)


# Strict DOM/code/numeric-coord leak regex (`P0-12`):
# Rejects DOM/CSS/selectors/API paths AND numeric coord tuples inside <think>, while allowing visible ticket IDs like #ISS-101!
TRUE_DOM_LEAK_RE = re.compile(
    r"(?i)("
    r"data-testid|a11y_id|aria-label|queryselector|getelementbyid|xpath|outerhtml|innerhtml|"
    r"point_norm|bbox_norm|css\s+selector|dom\s+tree|dom\s+element|dom\s+node|accessibility\s+tree|"
    r"(?<!\w)/api/[a-z0-9_/-]+|"
    r"[\(\[]\s*\d{2,4}\s*,\s*\d{2,4}\s*[\)\]]|"
    r"\b0\.\d{2,}\s*,\s*0\.\d{2,}\b|"
    r"\b[xy]\s*=\s*\d{2,4}\b"
    r")"
)


def _load_probe_exclusions() -> tuple[set[str], set[tuple[str, float, float]]]:
    """Load exact script_ids AND (normalized B1 goal, rounded gt_point_norm) from probe_60.jsonl (`P0-12`)."""
    sids: set[str] = set()
    goal_pts: set[tuple[str, float, float]] = set()
    if not PROBE_60_JSONL.exists():
        return sids, goal_pts
    for line in PROBE_60_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            if d.get("script_id"):
                sids.add(str(d["script_id"]))
            if str(d.get("stratum") or "").startswith("b1_") and d.get("goal"):
                g = re.sub(r"\s+", " ", str(d["goal"]).strip().lower())
                pt = d.get("gt_point_norm")
                if isinstance(pt, list) and len(pt) == 2:
                    goal_pts.add((g, round(float(pt[0]), 2), round(float(pt[1]), 2)))
                else:
                    goal_pts.add((g, -1.0, -1.0))
        except Exception:
            pass
    return sids, goal_pts


def _verify_rollout(raw_gen: str, item: dict[str, Any], effort: str) -> tuple[bool, str, dict[str, Any] | None, str]:
    think_text, answer_text, truncated = _split_think_and_answer(
        raw_gen,
        prefilled_open=(effort != "off"),
        prefilled_closed=(effort == "off"),
    )
    if truncated:
        return False, think_text, None, "truncated_in_think"

    if think_text:
        if TRUE_DOM_LEAK_RE.search(think_text):
            return False, think_text, None, "dom_leak"
        if FORBIDDEN_BOILERPLATE_RE.search(think_text):
            return False, think_text, None, "boilerplate"

    m = TOOL_CALL_RE.search(answer_text) or JSON_OBJ_RE.search(answer_text)
    if not m:
        return False, think_text, None, "missing_json"
    try:
        act = json.loads(m.group(1) if m.re is TOOL_CALL_RE else m.group(0))
    except Exception:
        return False, think_text, None, "bad_json"

    pred_act = str(act.get("action") or "").lower()
    gt_act = str(item.get("gt_action") or "").lower()
    if pred_act != gt_act:
        return False, think_text, act, f"action_mismatch:{pred_act}!={gt_act}"

    if gt_act == "click":
        coord = act.get("coordinate")
        if not (isinstance(coord, list) and len(coord) == 2):
            return False, think_text, act, "missing_coord"
        px, py = float(coord[0]), float(coord[1])
        if max(px, py) > 1.5:
            px, py = px / 1000.0, py / 1000.0
        bbox = item.get("gt_bbox_norm")
        pt = item.get("gt_point_norm")
        # P0-12 strict GT verification: teacher click MUST match the supervised GT button bbox or <= 0.05!
        if isinstance(bbox, dict) and {"x1", "y1", "x2", "y2"} <= bbox.keys():
            pad = 0.015
            inside = (bbox["x1"] - pad <= px <= bbox["x2"] + pad) and (bbox["y1"] - pad <= py <= bbox["y2"] + pad)
            if not inside:
                return False, think_text, act, "outside_gt_bbox"
        elif isinstance(pt, list) and len(pt) == 2:
            dist = math.hypot(px - float(pt[0]), py - float(pt[1]))
            if dist > 0.05:
                return False, think_text, act, f"dist_gt_005:{dist:.3f}"
        elif item.get("is_modal_dismiss"):
            # Unanchored legacy s3_interrupt without saved GT button bbox: require strict dialog region
            if not (0.12 <= px <= 0.88 and 0.22 <= py <= 0.82):
                return False, think_text, act, "modal_oob"
    elif gt_act in ("type", "select") and item.get("gt_text"):
        ptxt = str(act.get("text") or "").strip().lower()
        gtxt = str(item["gt_text"]).strip().lower()
        if gtxt and gtxt not in ptxt and ptxt not in gtxt:
            return False, think_text, act, "text_mismatch"

    return True, think_text, act, "ok"


def _merge(out_dir: Path, num_shards: int) -> None:
    rows: list[dict[str, Any]] = []
    for k in range(num_shards):
        sp = out_dir / f"effort_aligned_b1_shard{k}.jsonl"
        if sp.exists():
            for l in sp.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    rows.append(json.loads(l))
    dedup = {r["sample_id"]: r for r in rows}
    all_r = [dedup[k] for k in sorted(dedup)]
    out_p = out_dir / "effort_aligned_b1.jsonl"
    out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_r) + ("\n" if all_r else ""), encoding="utf-8")

    # Dual native exports per `#453` (STRICT NATIVE-ONLY RULE!)
    q4_p = out_dir / "effort_aligned_b1_qwen4_4tier_native.jsonl"
    q4_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_r) + ("\n" if all_r else ""), encoding="utf-8")

    q35_rows: list[dict[str, Any]] = []
    for r in all_r:
        if r["reasoning_effort"] not in ("low", "off"):
            continue
        t_txt = (r.get("think_text") or "").strip()
        q35_think_block = f"<think>\n{t_txt}\n</think>\n\n" if t_txt else "<think>\n\n</think>\n\n"
        q35_rows.append({
            **{k: v for k, v in r.items() if k not in ("reasoning_effort",)},
            "sample_id": f"{r['base_sample_id']}_q35_{r['reasoning_effort']}",
            "source_qwen4_effort": r["reasoning_effort"],
            "reasoning_effort": None,  # STRICTLY None for Qwen3.5-4B (zero non-native effort header!)
            "model_family": "qwen3_5",
            "enable_thinking": (r["reasoning_effort"] == "low"),
            "think_block_native": q35_think_block,
        })
    q35_p = out_dir / "effort_aligned_b1_qwen35_low_native.jsonl"
    q35_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in q35_rows) + ("\n" if q35_rows else ""), encoding="utf-8")

    by_eff: dict[str, dict[str, list[int]]] = {}
    by_str: dict[str, list[int]] = {}
    for r in all_r:
        e = r["reasoning_effort"]
        tk = int(r["think_tokens"])
        by_eff.setdefault(e, {"toks": [], "zero": []})
        by_eff[e]["toks"].append(tk)
        by_eff[e]["zero"].append(1 if tk == 0 else 0)
        by_str.setdefault(f"{r['stratum']}|{e}", []).append(tk)

    summ = {
        "total_accepted": len(all_r),
        "qwen4_4tier_count": len(all_r),
        "qwen35_low_native_count": len(q35_rows),
        "qwen35_low_source_counts": dict(Counter(x["source_qwen4_effort"] for x in q35_rows)),
        "effort_counts": dict(Counter(r["reasoning_effort"] for r in all_r)),
        "stratum_counts": dict(Counter(r["stratum"] for r in all_r)),
        "app_counts": dict(Counter(r["app_id"] for r in all_r)),
        "by_effort": {
            e: {
                "n": len(v["toks"]),
                "zero_cot_pct": round(float(np.mean(v["zero"])) * 100.0, 1),
                "p25": round(float(np.percentile(v["toks"], 25)), 1),
                "p50": round(float(np.percentile(v["toks"], 50)), 1),
                "p75": round(float(np.percentile(v["toks"], 75)), 1),
                "p90": round(float(np.percentile(v["toks"], 90)), 1),
                "max": int(max(v["toks"])),
            }
            for e, v in sorted(by_eff.items())
        },
        "by_stratum_effort_p50": {k: round(float(np.percentile(v, 50)), 1) for k, v in sorted(by_str.items())},
        "output_jsonl": str(out_p),
        "qwen4_4tier_jsonl": str(q4_p),
        "qwen35_low_native_jsonl": str(q35_p),
    }
    (out_dir / "effort_aligned_b1_summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[effort-b1 MERGE]", json.dumps(summ, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--manifest", type=Path, default=OUT_DIR / "candidates_4200.jsonl")
    ap.add_argument("--model-path", default=MODEL_PATH)
    ap.add_argument("--n-retry", type=int, default=1, help="Extra sampled RS attempts if greedy fails GT")
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        _merge(args.out_dir, args.num_shards)
        return

    import concurrent.futures
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from skydive.protocol.effort import build_generation_prompt_suffix, format_effort_system_header

    if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    cands = [json.loads(l) for l in args.manifest.open(encoding="utf-8") if l.strip()]
    # P0-12: strictly exclude any candidate overlapping probe_60.jsonl (by script_id OR exact (goal, pt_norm)!)
    probe_sids, probe_goal_pts = _load_probe_exclusions()
    if probe_sids or probe_goal_pts:
        before_n = len(cands)
        def _is_probe(c: dict[str, Any]) -> bool:
            if str(c.get("script_id") or "") in probe_sids:
                return True
            g = re.sub(r"\s+", " ", str(c.get("goal") or "").strip().lower())
            pt = c.get("gt_point_norm")
            if isinstance(pt, list) and len(pt) == 2:
                return (g, round(float(pt[0]), 2), round(float(pt[1]), 2)) in probe_goal_pts
            return (g, -1.0, -1.0) in probe_goal_pts
        cands = [c for c in cands if not _is_probe(c)]
        if len(cands) != before_n:
            print(f"[effort-b1] excluded {before_n - len(cands)} probe_60 overlapping candidates (sids={len(probe_sids)}, goal_pts={len(probe_goal_pts)})", flush=True)
    cands = _assign_efforts(cands, seed=42)
    if args.limit > 0:
        cands = cands[: args.limit]
    shard_cands = [c for idx, c in enumerate(cands) if idx % args.num_shards == args.shard_id]

    out_jsonl = args.out_dir / f"effort_aligned_b1_shard{args.shard_id}.jsonl"
    done_ids: set[str] = set()
    if out_jsonl.exists():
        for l in out_jsonl.open(encoding="utf-8"):
            if l.strip():
                try:
                    done_ids.add(json.loads(l)["base_sample_id"])
                except Exception:
                    pass
    todo = [c for c in shard_cands if c["sample_id"] not in done_ids]
    print(f"[effort-b1 s{args.shard_id}/{args.num_shards}] total={len(shard_cands)} done={len(done_ids)} todo={len(todo)} mix={dict(Counter(c['target_effort'] for c in todo))}", flush=True)
    if not todo:
        return

    t_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype="auto",
        device_map="auto",
        use_kernels=False,
        trust_remote_code=True,
    )
    model.eval()
    input_device = next(model.get_input_embeddings().parameters()).device
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_ids = sorted({x for x in (im_end_id, tokenizer.eos_token_id) if isinstance(x, int) and x >= 0})
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
    print(f"[effort-b1 s{args.shard_id}] model loaded in {time.perf_counter() - t_load:.1f}s | eos_ids={eos_ids} | batched mode!", flush=True)

    max_nt_map = {"off": 128, "low": 384, "high": 512, "xhigh": min(args.max_new_tokens, 1280)}
    bs_map = {"off": 8, "low": 6, "high": 4, "xhigh": 2}

    def _build_prompt_and_imgs(it: dict[str, Any]) -> tuple[str, list[Image.Image], float] | None:
        effort = it["target_effort"]
        f_ms = float(it["frame_ms"])
        if it["stratum"] == "s3_interrupt" and it["source_pack"] == "tier_a_extra_4500":
            f_ms = _darkest_ms(it["video_path"], float(it["dur_ms"]))
        imgs: list[Image.Image] = []
        txt_parts: list[str] = []
        if it.get("prev_frame_ms") is not None:
            im_prev = _extract_pil(it["video_path"], float(it["prev_frame_ms"]))
            if im_prev is not None:
                imgs.append(im_prev)
                txt_parts.append("Previous screen:<|vision_start|><|image_pad|><|vision_end|>\nCurrent screen:<|vision_start|><|image_pad|><|vision_end|>")
        im_curr = _extract_pil(it["video_path"], f_ms)
        if im_curr is None:
            return None
        imgs.append(im_curr)
        if not txt_parts:
            txt_parts.append("<|vision_start|><|image_pad|><|vision_end|>")
        body_parts = [f"User goal: {it['goal']}"]
        if it.get("history"):
            body_parts.append("Recent history:\n" + "\n".join(f"- {h}" for h in it["history"]))
        if it.get("receipts"):
            body_parts.append("Execution receipts:\n" + "\n".join(f"- {r}" for r in it["receipts"]))
        body_parts.append("Determine the next action and output the JSON action object.")
        user_txt = txt_parts[0] + "\n" + "\n".join(body_parts)
        prompt = (
            format_effort_system_header(effort)
            + f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            + f"<|im_start|>user\n{user_txt}<|im_end|>\n"
            + build_generation_prompt_suffix(effort, model_family="qwen4")
        )
        return prompt, imgs, f_ms

    # Group todo by (effort, expected_has_prev) for fast homogeneous batching (zero shape mismatches!)
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for it in todo:
        n_img_key = 2 if it.get("prev_frame_ms") is not None else 1
        groups.setdefault((it["target_effort"], n_img_key), []).append(it)
    # Process fastest high-value groups first: low -> high -> off -> xhigh
    order_eff = {"low": 0, "high": 1, "off": 2, "xhigh": 3}
    batches: list[tuple[str, list[dict[str, Any]]]] = []
    for (eff, n_ik) in sorted(groups.keys(), key=lambda k: (order_eff.get(k[0], 9), k[1])):
        items = groups[(eff, n_ik)]
        bsz = bs_map.get(eff, 4)
        for j in range(0, len(items), bsz):
            batches.append((eff, items[j : j + bsz]))

    ok_cnt = 0
    done_cnt = 0
    zero_cot_kept = 0
    fail_reasons = Counter()
    t0 = time.perf_counter()

    def _run_batch(eff: str, prepared: list[tuple[dict[str, Any], str, list[Image.Image], float]], do_sample: bool) -> list[tuple[dict[str, Any], float, str]]:
        texts = [p[1] for p in prepared]
        flat_imgs: list[Image.Image] = []
        for p in prepared:
            flat_imgs.extend(p[2])
        inputs = processor(text=texts, images=flat_imgs, padding=True, return_tensors="pt")
        in_len = int(inputs["input_ids"].shape[1])
        inputs = {k: v.to(input_device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        gen_kw: dict[str, Any] = {
            "max_new_tokens": max_nt_map.get(eff, 512),
            "eos_token_id": eos_ids,
            "pad_token_id": pad_id,
        }
        if do_sample:
            gen_kw.update({"do_sample": True, "temperature": 0.6, "top_p": 0.95})
        else:
            gen_kw["do_sample"] = False
        with torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kw)
        outs = []
        for (it, _pr, _im, f_ms), seq in zip(prepared, out_ids):
            raw_gen = tokenizer.decode(seq[in_len:], skip_special_tokens=False)
            outs.append((it, f_ms, raw_gen))
        return outs

    def _prep_chunk(ch: list[dict[str, Any]]) -> list[tuple[dict[str, Any], str, list[Image.Image], float]]:
        out_p = []
        for it in ch:
            res = _build_prompt_and_imgs(it)
            if res is not None:
                out_p.append((it, res[0], res[1], res[2]))
        return out_p

    with out_jsonl.open("a", encoding="utf-8") as fh, concurrent.futures.ThreadPoolExecutor(max_workers=4) as pre_ex:
        pref_fut = pre_ex.submit(_prep_chunk, batches[0][1]) if batches else None
        for bi, (eff, chunk) in enumerate(batches):
            assert pref_fut is not None
            prepared = pref_fut.result()
            pref_fut = pre_ex.submit(_prep_chunk, batches[bi + 1][1]) if (bi + 1 < len(batches)) else None
            done_cnt += len(chunk)
            if not prepared:
                continue
            retry_list = []
            paired_outs: list[tuple[dict[str, Any], float, str, tuple[dict[str, Any], str, list[Image.Image], float]]] = []
            try:
                outs = _run_batch(eff, prepared, do_sample=False)
                paired_outs = [(it, f_ms, raw_gen, p_ref) for (it, f_ms, raw_gen), p_ref in zip(outs, prepared)]
            except Exception as exc:
                # Fallback 1-by-1 keeping EXACT 1:1 pairing with p_ref (fixes P2 misalignment bug!)
                for p1 in prepared:
                    try:
                        sub_out = _run_batch(eff, [p1], do_sample=False)
                        if sub_out:
                            it1, f1, rg1 = sub_out[0]
                            paired_outs.append((it1, f1, rg1, p1))
                    except Exception:
                        fail_reasons[f"gen_err:{type(exc).__name__}"] += 1

            for it, f_ms, raw_gen, p_ref in paired_outs:
                ok, think_txt, act, reason = _verify_rollout(raw_gen, it, eff)
                if ok:
                    qtoks = len(tokenizer.encode(think_txt, add_special_tokens=False)) if think_txt else 0
                    ok_cnt += 1
                    if qtoks == 0:
                        zero_cot_kept += 1
                    rec = {
                        "sample_id": f"{it['sample_id']}_{eff}",
                        "base_sample_id": it["sample_id"],
                        "source_pack": it["source_pack"],
                        "stratum": it["stratum"],
                        "reasoning_effort": eff,
                        "status": "kept_cot" if qtoks > 0 else "downgraded_0cot",
                        "model_family": "qwen4",
                        "generator_model": args.model_path,
                        "script_id": it["script_id"],
                        "variant_id": it["variant_id"],
                        "app_id": it["app_id"],
                        "scenario": it["scenario"],
                        "video_path": it["video_path"],
                        "frame_ms": round(f_ms, 1),
                        "prev_frame_ms": it["prev_frame_ms"],
                        "step_idx": it["step_idx"],
                        "goal": it["goal"],
                        "goal_events": it["goal_events"],
                        "is_s3_interrupt": it["is_s3_interrupt"],
                        "think_text": think_txt,
                        "think_tokens": qtoks,
                        "action": act,
                        "attempt_idx": 0,
                        "gt_verified": True,
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                else:
                    if args.n_retry > 0:
                        retry_list.append(p_ref)
                    else:
                        fail_reasons[reason] += 1

            # Optional batched RS retry ONLY for failed items
            if retry_list and args.n_retry > 0:
                try:
                    r_outs = _run_batch(eff, retry_list, do_sample=True)
                except Exception:
                    r_outs = []
                for it, f_ms, raw_gen in r_outs:
                    ok, think_txt, act, reason = _verify_rollout(raw_gen, it, eff)
                    if ok:
                        qtoks = len(tokenizer.encode(think_txt, add_special_tokens=False)) if think_txt else 0
                        ok_cnt += 1
                        if qtoks == 0:
                            zero_cot_kept += 1
                        rec = {
                            "sample_id": f"{it['sample_id']}_{eff}",
                            "base_sample_id": it["sample_id"],
                            "source_pack": it["source_pack"],
                            "stratum": it["stratum"],
                            "reasoning_effort": eff,
                            "status": "kept_cot" if qtoks > 0 else "downgraded_0cot",
                            "model_family": "qwen4",
                            "generator_model": args.model_path,
                            "script_id": it["script_id"],
                            "variant_id": it["variant_id"],
                            "app_id": it["app_id"],
                            "scenario": it["scenario"],
                            "video_path": it["video_path"],
                            "frame_ms": round(f_ms, 1),
                            "prev_frame_ms": it["prev_frame_ms"],
                            "step_idx": it["step_idx"],
                            "goal": it["goal"],
                            "goal_events": it["goal_events"],
                            "is_s3_interrupt": it["is_s3_interrupt"],
                            "think_text": think_txt,
                            "think_tokens": qtoks,
                            "action": act,
                            "attempt_idx": 1,
                            "gt_verified": True,
                        }
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    else:
                        fail_reasons[reason] += 1
            fh.flush()

            if bi < 3 or (bi + 1) % 8 == 0 or done_cnt >= len(todo):
                el = time.perf_counter() - t0
                print(f"[effort-b1 s{args.shard_id}] [{eff}] {done_cnt}/{len(todo)} | ok={ok_cnt} ({ok_cnt/max(done_cnt,1)*100:.1f}%) | 0cot={zero_cot_kept} | {done_cnt/max(el,0.1)*60:.1f}/min | el={el:.0f}s | fails={dict(fail_reasons.most_common(4))}", flush=True)


if __name__ == "__main__":
    main()
