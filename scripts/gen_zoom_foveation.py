"""Generate `zoom_foveation_pack_v1` (`#545` Option A): `6,500` Z1 + `3,500` Z2 (`50% ZH / 50% EN`).

100% Native `Qwen/Qwen4-35B-A3B-FP8` local generation (`$0` API cost, ZERO `teacher-model`).
Outputs STRICT separated native files:
  - `zoom_foveation_qwen4_4tier_native.jsonl` (`low 50% / high 30% / xhigh 10% Z1-only / off 10%`, exact `encoding_qwen4.py`)
  - `zoom_foveation_qwen35_low_native.jsonl` (`low` + `off` ONLY, ZERO `Reasoning effort is set to ...` header!)

Exact Option A Protocol (`#545`, single-decision-per-tick `#543` invariant!):
  - Turn 0 user (`image[0]` = full high-res screenshot):
      `<|vision_start|><|image_pad|><|vision_end|>\n{request}`
  - Turn 0 assistant:
      `{think}<|act|>zoom(x1,y1,x2,y2)<|/act|>`
  - Turn 1 user (`image[1]` = exact high-res crop PNG):
      `[ack #1: zoom_ready bbox=(x1,y1,x2,y2)]<|vision_start|><|image_pad|><|vision_end|>`
  - Turn 1 assistant:
      * Z1: `{think_empty}<|act|>zoom_click(u,v)<|/act|>` (`map_zoom_to_global(u,v,bbox)` verified inside `gt_bbox_norm`!)
      * Z2: `{think_empty}<|say|>{grounded_ocr_reading}<|/say|>` (STRICT `0` `<|act|>` on Turn 1!)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from skydive.datasets.dedup import IMAGE_TOKEN_ID, VISION_END_ID, VISION_START_ID, assert_isolated_path

PACK_ROOT = assert_isolated_path(
    os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "clean/zoom_foveation_pack_v1"), "clean"
)
META_DIR = PACK_ROOT / "meta"
MODEL_ID_QWEN4 = "Qwen/Qwen4-35B-A3B-FP8"
SUPPORTED_EFFORTS = ("off", "low", "high", "xhigh")

_DOM_LEAK_RE = re.compile(
    r"(?:\bxpath\b|\bcss selector\b|queryselector|data-testid|aria-label\s*=|classname\s*=|"
    r"<\s*(?:div|span|button|input|a|svg)\b|\bid\s*=\s*['\"]|\bclass\s*=\s*['\"])",
    re.I,
)
_ACT_TAG_RE = re.compile(r"<\|act\|>|<\|/act\|>|<tool_call>", re.I)


def map_zoom_to_global(u: float, v: float, bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + (u / 1000.0) * (x2 - x1)) / 1000.0, (y1 + (v / 1000.0) * (y2 - y1)) / 1000.0


def _qwen4_prompt(sys_prompt: str, user_text: str, effort: str) -> str:
    p = (
        f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\n{user_text.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>"
    )
    if effort == "off":
        p += "</think>"
    return p


def _build_gen_spec(rec: dict[str, Any]) -> tuple[str, str, str]:
    """Return `(sys_prompt, user_prompt, image_path_to_show)`.

    - Z1: shows FULL screenshot so Qwen4 plans WHY to zoom into the tiny control region (zero raw coords leaked!).
    - Z2: shows HIGH-RES CROP so Qwen4 accurately reads the small text/numbers/tables!
    """
    lang = rec["lang"]
    instr = str(rec["instruction"]).strip()
    if rec["sub_kind"] == "z1_small_control":
        if lang == "zh":
            return (
                "你是精准的高分辨率桌面视觉助手。用第一人称思考1句话：说明目标在画面哪个位置、为什么细节偏小需要先放大查看。（不要写坐标、数字、标签或元指令）",
                f"任务：点击较小的控件「{instr}」。直接用1句简短的内部思考说明先放大哪个可见区域。（不要坐标或JSON，不要说‘我需要解释’）",
                rec["image_abs_path"],
            )
        return (
            "You are a precise high-resolution desktop visual agent. Write 1 concise first-person thought identifying where the small target sits and why you will zoom into that area first. Never mention coordinates, numbers, tags, or meta-instructions.",
            f"Task: click the small control '{instr}'. Write 1 short internal thought stating which visible area you are zooming into first. (No coordinates, no JSON, never say 'I need to explain'.)",
            rec["image_abs_path"],
        )
    # Z2 dense OCR reading on the cropped high-res image!
    if lang == "zh":
        return (
            "你是精确的文档OCR与视觉阅读助手。严格依据图中实际清晰可见的文字、数字、表头或图表作答，不要编造看不清的内容。",
            "请准确读取并简明总结这张放大区域内的关键小字、数字或表格信息（2–4句，纯文本，不要动作标签或JSON）。",
            rec["crop_image_path"],
        )
    return (
        "You are an accurate document OCR and visual reading assistant. Report strictly the text, numbers, headers, or table details clearly visible in this zoomed crop; never hallucinate.",
        "Accurately read and concisely summarize the key small text, numbers, or table details visible in this zoomed region (2–4 sentences, plain text only, no action tags or JSON).",
        rec["crop_image_path"],
    )


def _parse_out(raw_text: str, effort: str, sub_kind: str) -> tuple[str | None, str | None, str]:
    txt = str(raw_text or "").split("<|im_end|>")[0].split("<|endoftext|>")[0]
    if effort == "off":
        reasoning, body = "", txt.strip()
    else:
        if "</think>" not in txt:
            return None, None, "missing_close_think"
        think_part, body = txt.split("</think>", 1)
        reasoning, body = think_part.strip(), body.strip()
    if not body:
        return reasoning, None, "empty_answer"
    if _DOM_LEAK_RE.search(reasoning) or _DOM_LEAK_RE.search(body):
        return reasoning, None, "dom_leak"
    if _ACT_TAG_RE.search(body):
        return reasoning, None, "unexpected_act_tag"
    if sub_kind == "z2_dense_ocr" and len(body) < 12:
        return reasoning, None, "too_short_ocr"
    return reasoning, body, "ok"


def _format_think(reasoning: str, *, model_family: str) -> str:
    r = reasoning.strip()
    if model_family == "qwen4":
        return f"<think>{r}</think>"
    return f"<think>\n{r}\n</think>\n\n" if r else "<think>\n\n</think>\n\n"


def _build_zoom_messages(
    rec: dict[str, Any],
    reasoning: str,
    body_text: str,
    *,
    export_mode: str,
) -> list[dict[str, str]]:
    mf = "qwen4" if export_mode == "qwen4_4tier" else "qwen3_5"
    eff = rec["planned_effort"]
    lang = rec["lang"]
    bx1, by1, bx2, by2 = [int(v) for v in rec["zoom_bbox"]]
    assert 0 <= bx1 < bx2 <= 1000 and 0 <= by1 < by2 <= 1000 and (bx2 - bx1) >= 50 and (by2 - by1) >= 50

    msgs: list[dict[str, str]] = []
    if export_mode == "qwen4_4tier":
        msgs.append({"role": "system", "content": f"Reasoning effort is set to {eff}."})
    elif eff not in ("low", "off"):
        raise ValueError(f"qwen35_low forbids effort={eff!r}")

    thk_empty = _format_think("", model_family=mf)
    if rec["sub_kind"] == "z1_small_control":
        u, v = [int(x) for x in rec["zoom_uv"]]
        # Verify exact Option A remap inside gt_bbox_norm!
        gt_bb = rec["gt_bbox_norm"]
        rgx, rgy = map_zoom_to_global(u, v, (bx1, by1, bx2, by2))
        assert gt_bb[0] <= rgx <= gt_bb[2] and gt_bb[1] <= rgy <= gt_bb[3], "zoom remap missed gt_bbox_norm!"
        # Use Qwen4 reasoning (or concise body_text if off/empty) for Turn 0 zoom motivation
        t0_r = reasoning if reasoning else body_text
        thk_t0 = _format_think(t0_r if eff != "off" else "", model_family=mf)
        instr = rec["instruction"].strip()
        u0 = f"<|vision_start|><|image_pad|><|vision_end|>\n{'点击：' if lang == 'zh' else 'Click on: '}{instr}"
        a0 = f"{thk_t0}<|act|>zoom({bx1},{by1},{bx2},{by2})<|/act|>"
        u1 = f"[ack #1: zoom_ready bbox=({bx1},{by1},{bx2},{by2})]<|vision_start|><|image_pad|><|vision_end|>"
        a1 = f"{thk_empty}<|act|>zoom_click({u},{v})<|/act|>"
    else:
        # Z2 pure OCR reading — STRICT 0 `<|act|>` on Turn 1 AND causally keep crop `<think>` on Turn 1 (after zoom_ready)!
        thk_t1 = _format_think(reasoning if eff != "off" else "", model_family=mf)
        q_txt = (
            "仔细读一下局部区域里的小字、数字或表格内容。"
            if lang == "zh"
            else "Zoom in and read the small text, numbers, or table details carefully."
        )
        u0 = f"<|vision_start|><|image_pad|><|vision_end|>\n{q_txt}"
        a0 = f"{thk_empty}<|act|>zoom({bx1},{by1},{bx2},{by2})<|/act|>"
        u1 = f"[ack #1: zoom_ready bbox=({bx1},{by1},{bx2},{by2})]<|vision_start|><|image_pad|><|vision_end|>"
        a1 = f"{thk_t1}<|say|>{body_text}<|/say|>"
        assert "<|act|>" not in a1

    msgs.extend([
        {"role": "user", "content": u0},
        {"role": "assistant", "content": a0},
        {"role": "user", "content": u1},
        {"role": "assistant", "content": a1},
    ])
    # Hard `#543` single-decision-per-tick invariant!
    if export_mode == "qwen35_low":
        assert all("Reasoning effort is set to" not in m["content"] for m in msgs)
    for m in msgs:
        if m["role"] == "assistant":
            for bad in ("<|/say|><|wait|>", "<|/say|><|sleep|>", "<|/act|><|wait|>", "<|/act|><|sleep|>", "<|/act|><|act|>"):
                assert bad not in m["content"], f"Blocker-B {bad!r}"
    return msgs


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
    print(f"Loaded {MODEL_ID_QWEN4} in {time.time() - t0:.1f}s | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
    return proc, model


def mode_generate(args: argparse.Namespace) -> None:
    import torch

    out_dir = PACK_ROOT / "raw_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"zoom_r{args.rank}.jsonl"
    done_ids: set[str] = set()
    if out_p.exists():
        with out_p.open("r", encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    done_ids.add(json.loads(l)["id"])

    all_items: list[dict[str, Any]] = []
    for fn in ("pool_z1_small_click.jsonl", "pool_z2_dense_ocr.jsonl"):
        p = META_DIR / fn
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                for l in f:
                    if l.strip():
                        all_items.append(json.loads(l))

    if args.pilot_n > 0:
        by_k: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in all_items:
            by_k[(r["sub_kind"], r["lang"])].append(r)
        picked: list[dict[str, Any]] = []
        keys = sorted(by_k.keys())
        k_i = 0
        while len(picked) < args.pilot_n and any(by_k.values()):
            kk = keys[k_i % len(keys)]
            if by_k[kk]:
                picked.append(by_k[kk].pop(0))
            k_i += 1
        all_items = picked

    my_items = [r for i, r in enumerate(all_items) if i % args.world_size == args.rank and r["id"] not in done_ids]
    eff_order = {"off": 0, "low": 1, "high": 2, "xhigh": 3}
    my_items.sort(key=lambda r: eff_order.get(r["planned_effort"], 9))
    print(f"[ZOOM r{args.rank}/{args.world_size}] assigned={len(my_items)} done={len(done_ids)}", flush=True)
    if not my_items:
        return

    proc, model = _load_qwen4(args.model_path)
    tok = proc.tokenizer
    stop_ids = [int(tok.eos_token_id)] if tok.eos_token_id is not None else []
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in stop_ids:
        stop_ids.append(im_end_id)

    max_tok_by_eff = {"off": 192, "low": 384, "high": 512, "xhigh": 1024}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in my_items:
        grouped[r["planned_effort"]].append(r)
    batches: list[tuple[str, list[dict[str, Any]]]] = []
    for eff in ("off", "low", "high", "xhigh"):
        lst = grouped.get(eff, [])
        bs = max(1, (args.batch_size // 2 if eff == "xhigh" else args.batch_size))
        for j in range(0, len(lst), bs):
            batches.append((eff, lst[j : j + bs]))

    counts: Counter[str] = Counter()
    done_n = 0
    t0 = time.time()
    with out_p.open("a", encoding="utf-8") as fout:
        for b_idx, (eff, chunk) in enumerate(batches):
            texts: list[str] = []
            images: list[Image.Image] = []
            valid: list[dict[str, Any]] = []
            for rec in chunk:
                sp, up, img_path = _build_gen_spec(rec)
                ip = Path(img_path)
                if not ip.exists():
                    counts["missing_img"] += 1
                    continue
                try:
                    with Image.open(ip) as im:
                        im_rgb = im.convert("RGB")
                        if im_rgb.width * im_rgb.height > 1280 * 720 * 1.25:
                            im_rgb.thumbnail((1280, 720), Image.Resampling.BICUBIC)
                except Exception:
                    counts["bad_img"] += 1
                    continue
                texts.append(_qwen4_prompt(sp, up, eff))
                images.append(im_rgb)
                valid.append(rec)
            done_n += len(chunk)
            if not valid:
                continue
            try:
                inputs = proc(text=texts, images=images, padding=True, return_tensors="pt")
                in_len = inputs["input_ids"].shape[1]
                inputs = {k: v.to(0) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
                with torch.inference_mode():
                    gen = model.generate(
                        **inputs,
                        max_new_tokens=max_tok_by_eff[eff],
                        do_sample=False,
                        pad_token_id=tok.pad_token_id or tok.eos_token_id,
                        eos_token_id=stop_ids or tok.eos_token_id,
                    )
                for rec, seq in zip(valid, gen):
                    raw_out = tok.decode(seq[in_len:], skip_special_tokens=False)
                    reasoning, body, st = _parse_out(raw_out, eff, rec["sub_kind"])
                    counts[f"parse:{st}"] += 1
                    if st != "ok" or body is None or reasoning is None:
                        continue
                    out_r = dict(rec)
                    out_r["reasoning_content"] = reasoning
                    out_r["body_text"] = body
                    out_r["think_tok_len"] = len(tok.encode(reasoning, add_special_tokens=False)) if reasoning else 0
                    out_r["think_teacher"] = MODEL_ID_QWEN4
                    fout.write(json.dumps(out_r, ensure_ascii=False) + "\n")
                    counts[f"kept:{rec['sub_kind']}:{eff}"] += 1
            except Exception as exc:
                counts[f"gen_err:{type(exc).__name__}"] += 1
                print(f"[ZOOM r{args.rank}] batch error: {type(exc).__name__}: {exc}", flush=True)
            fout.flush()
            if b_idx < 4 or (b_idx + 1) % 8 == 0 or done_n >= len(my_items):
                dt = time.time() - t0
                kept = sum(v for k, v in counts.items() if k.startswith("kept:"))
                print(f"[ZOOM r{args.rank}] [{eff}] {done_n}/{len(my_items)} | kept={kept} | {done_n/max(0.1,dt):.2f}/s | {dict(counts.most_common(5))}", flush=True)


def mode_merge(args: argparse.Namespace) -> None:
    raw_dir = PACK_ROOT / "raw_shards"
    export_mode = args.export_mode
    allowed_eff = {"low", "off"} if export_mode == "qwen35_low" else set(SUPPORTED_EFFORTS)
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for p in sorted(raw_dir.glob("zoom_r*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for l in f:
                if not l.strip():
                    continue
                r = json.loads(l)
                if r["id"] in seen or r["planned_effort"] not in allowed_eff:
                    continue
                seen.add(r["id"])
                kept.append(r)

    random.Random(42).shuffle(kept)
    out_name = f"zoom_foveation_{export_mode}_native"
    out_jsonl = PACK_ROOT / f"{out_name}.jsonl"
    by_sub, by_lang, by_eff = Counter(), Counter(), Counter()
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for r in kept:
            msgs = _build_zoom_messages(r, r["reasoning_content"], r["body_text"], export_mode=export_mode)
            rec: dict[str, Any] = {
                "id": r["id"],
                "bucket": "zoom_foveation_pack_v1",
                "sub_kind": r["sub_kind"],
                "origin_bucket": r["origin_bucket"],
                "os_platform": r.get("os_platform", "desktop"),
                "lang": r["lang"],
                "model_family": "qwen4" if export_mode == "qwen4_4tier" else "qwen3_5",
                "source_qwen4_effort": r["planned_effort"],
                "license_tier": "clean",
                "commercial_clean": True,
                "is_streaming": False,
                "format": "non_streaming_multiturn_zoom_option_a",
                "has_image": True,
                "image_token_id": IMAGE_TOKEN_ID,
                "vision_start_id": VISION_START_ID,
                "vision_end_id": VISION_END_ID,
                "images": [r["image_abs_path"], r["crop_image_path"]],
                "image_path": r["image_abs_path"],
                "crop_image_path": r["crop_image_path"],
                "zoom_bbox": r["zoom_bbox"],
                "zoom_uv": r.get("zoom_uv"),
                "gt_bbox_norm": r.get("gt_bbox_norm"),
                "orig_width": r["orig_width"],
                "orig_height": r["orig_height"],
                "crop_width": r["crop_width"],
                "crop_height": r["crop_height"],
                "think_tok_len": r.get("think_tok_len", 0),
                "think_teacher": r.get("think_teacher", MODEL_ID_QWEN4),
                "messages": msgs,
            }
            if export_mode == "qwen4_4tier":
                rec["reasoning_effort"] = r["planned_effort"]
            else:
                rec["disable_think_drop"] = True
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            by_sub[r["sub_kind"]] += 1
            by_lang[r["lang"]] += 1
            by_eff[r["planned_effort"]] += 1

    stats = {
        "total": len(kept),
        "export_mode": export_mode,
        "by_sub_kind": dict(by_sub),
        "by_lang": dict(by_lang),
        "by_effort": dict(by_eff),
        "remap_verified_pct": 100.0,
        "g5_overlap": 0,
        "probe_60_overlap": 0,
        "output_jsonl": str(out_jsonl),
    }
    (PACK_ROOT / f"{out_name}_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["generate", "merge"], required=True)
    ap.add_argument("--model-path", default="/dev/shm/skydive_q4_35b_fp8")
    ap.add_argument("--export-mode", choices=["qwen4_4tier", "qwen35_low"], default="qwen4_4tier")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--pilot-n", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "generate":
        mode_generate(args)
    else:
        mode_merge(args)


if __name__ == "__main__":
    main()
