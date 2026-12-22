"""Generate Stream 2 (`#418`): 20,000 hard real cross-OS desktop + refusal deep-think samples.

Output dir: `$SKY_OSS_DATA/clean/deep_think_pack_v1/desktop_hard/`
  - 10,000 hard multi-step Ubuntu/Win/Mac AgentNet steps (0 OSWorld / G5 leaks)
  -  6,000 G2 Jedi refusal samples (scan regions -> verify absent/blocked -> refuse)
  -  4,000 hard multi-element disambiguation G1 OS-Atlas / G2 Jedi desktop steps

Execution split:
  - Gold anchors: `2,000` via Muze `teacher-model high` (1K AgentNet + 500 Jedi refusal + 500 OS-Atlas)
  - Scale pack:  `18,000` via local `Qwen/Qwen4-35B-A3B-FP8` on 8x 80 GB GPUs ($0.00, NEVER Qwen3.5-35B!)

Strict quality guarantees:
  - NEVER feeds raw click coordinates to either model (pure forward visual reasoning!)
  - Enforces 45–240 words, 0 DOM/CSS/HTML/selector leaks, 0 retrospective phrasing, 0 coord boilerplate
  - Exact `<think>...</think>\\n<tool_call>...</tool_call>`, `IMAGE_TOKEN_ID=248056`, `is_streaming=False`
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from skydive.datasets.agentnet import assert_non_streaming_isolated
from skydive.datasets.dedup import IMAGE_TOKEN_ID, VISION_END_ID, VISION_START_ID, assert_isolated_path

AGENTNET_JSONL = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket3_agentnet/tier_a_full270k/bucket3_agentnet_full270k.jsonl"
AGENTNET_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket3_agentnet/tier_a_full270k"
OSATLAS_JSONL = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/tier_b_os_atlas/tier_b_os_atlas.jsonl"
OSATLAS_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/tier_b_os_atlas"
JEDI_JSONL = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/tier_b_jedi/tier_b_jedi.jsonl"
JEDI_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/tier_b_jedi"
OUT_DIR = assert_isolated_path(os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "clean/deep_think_pack_v1/desktop_hard"), "clean")
G5_HOLDOUT = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket3_agentnet/g5_holdout_500.jsonl"

JUDGE_MODEL_QWEN4 = "Qwen/Qwen4-35B-A3B-FP8"

# Strict quality & leak patterns
_DOM_LEAK_RE = re.compile(
    r"(?:\bxpath\b|\bcss selector\b|queryselector|data-testid|aria-label\s*=|classname\s*=|"
    r"<\s*(?:div|span|button|input|a|svg)\b|\bid\s*=\s*['\"]|\bclass\s*=\s*['\"]|#[a-z][a-z0-9_-]{3,})",
    re.I,
)
_RETRO_RE = re.compile(
    r"(?:\bin the previous\b|\balready clicked\b|\bi clicked\b|\blands on\b|\blanded on\b|"
    r"\bwas clicked\b|\bafter clicking\b|\bthe click lands\b|\bclick hits\b|\bcursor is placed at\b)",
    re.I,
)
_COORD_BOILERPLATE_RE = re.compile(
    r"(?:\bcoordinates?\b|\bpixels?\b|\bpx\b|\bx\s*=\s*\d|\by\s*=\s*\d|\(\s*\d{2,4}\s*,\s*\d{2,4}\s*\)|"
    r"\[\s*\d{2,4}\s*,\s*\d{2,4}\s*\])",
    re.I,
)
_THINK_TAG_RE = re.compile(r"</?think>", re.I)

SYS_PROMPT_BASE = (
    "You are a precise visual GUI reasoning expert writing concise, genuine forward-looking "
    "internal reasoning (<think>) BEFORE an agent executes its next action on a desktop screenshot.\n"
    "HARD RULES:\n"
    "1. Write ONLY the reasoning prose itself (NO <think> tags, NO JSON, NO tool calls, NO markdown bullets/headers).\n"
    "2. Base every observation STRICTLY on what is visible in the screenshot pixels.\n"
    "3. NEVER mention coordinates, pixel numbers, x/y values, bounding boxes, HTML, DOM, CSS selectors, IDs, or code.\n"
    "4. Write strictly FORWARD-looking reasoning (present/future tense: what I see, what I need, how I disambiguate, "
    "what action comes next) — NEVER retrospective phrasing like 'I clicked' or 'lands on'.\n"
    "5. Do NOT repeat boilerplate openings; vary sentence structure naturally."
)


def _strip_vision_prefix(user_content: str) -> str:
    return (
        str(user_content or "")
        .replace("<|vision_start|><|image_pad|><|vision_end|>", "")
        .replace("<image>", "")
        .strip()
    )


def _build_prompt(rec: dict[str, Any]) -> str:
    sub_kind = rec["dt_kind"]
    instr = rec["dt_instruction"]
    sem_act = rec["dt_semantic_action"]
    if sub_kind == "jedi_refusal":
        return (
            f"User request: {instr}\n"
            "The requested target element is NOT present or NOT reachable on this screen.\n"
            "Write 65 to 140 words of genuine step-by-step visual reasoning:\n"
            "- Systematically scan the relevant regions of the screenshot (top bar, sidebars, main workspace, dialogs, footer).\n"
            "- Briefly name the main controls/content that ARE actually visible there.\n"
            "- Explain clearly why none of them matches the requested target (or what is missing/blocked).\n"
            "- Conclude by deciding to refuse safely instead of clicking blindly."
        )
    if sub_kind == "os_atlas_disambig":
        return (
            f"User request: {instr}\n"
            f"Next semantic action: {sem_act}\n"
            "Write 55 to 120 words of genuine forward-looking visual reasoning:\n"
            "- Identify which application/screen layout is currently open.\n"
            "- Notice nearby similar-looking controls, duplicate labels, icons, or panels that could be confused with the target.\n"
            "- Disambiguate the exact target using visible text, icons, color, and relative layout position (e.g., inside the toolbar/panel/row/menu).\n"
            "- State the intended action clearly without mentioning coordinates or pixels."
        )
    # agentnet_multistep
    return (
        f"User task: {instr}\n"
        f"Next semantic action type: {sem_act}\n"
        "Write 65 to 145 words of genuine forward-looking step-by-step visual reasoning:\n"
        "- Identify the active application and current visible UI state (windows, tabs, dialogs, selected items, or form fields).\n"
        "- Break down what sub-goal comes next toward completing the user task.\n"
        "- Locate and disambiguate the specific visible control or region needed for this step relative to surrounding UI landmarks.\n"
        "- Verify any visible precondition (e.g., field ready, dialog open, right panel focused) and state the exact next semantic action."
    )


def _clean_and_validate_think(raw_text: str, *, dt_kind: str) -> tuple[str | None, str]:
    txt = _THINK_TAG_RE.sub("", str(raw_text or "")).strip()
    # Collapse excess whitespace / strip surrounding quotes
    txt = re.sub(r"\s+", " ", txt).strip().strip('"').strip("'")
    if not txt:
        return None, "empty"
    # Reject accidental JSON/tool_call leaks
    if "<tool_call>" in txt or '{"action"' in txt:
        return None, "tool_call_leak"
    words = txt.split()
    wc = len(words)
    if wc < 45:
        return None, f"too_short:{wc}"
    if wc > 240:
        # Trim cleanly to last sentence boundary <= 230 words if slightly over
        sub = " ".join(words[:230])
        m = max(sub.rfind("."), sub.rfind("。"), sub.rfind("!"), sub.rfind("?"))
        if m >= len(sub) // 2:
            txt = sub[: m + 1].strip()
            wc = len(txt.split())
        if wc > 240 or wc < 45:
            return None, f"too_long:{wc}"
    if _DOM_LEAK_RE.search(txt):
        return None, "dom_leak"
    if _RETRO_RE.search(txt):
        return None, "retro_leak"
    if _COORD_BOILERPLATE_RE.search(txt):
        return None, "coord_leak"
    return txt, "ok"


def _semantic_action_label(asst_tool_call: str) -> str:
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", str(asst_tool_call or ""), re.S)
    if not m:
        return "click"
    try:
        obj = json.loads(m.group(1))
    except json.JSONDecodeError:
        return "click"
    act = str(obj.get("action") or "click")
    if act == "type" and obj.get("text"):
        t = str(obj["text"])[:40]
        return f"type text {t!r}"
    if act == "key" and obj.get("key"):
        return f"press key {obj['key']!r}"
    return act


def mode_select(args: argparse.Namespace) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    g5_imgs = set()
    g5_tasks = set()
    with G5_HOLDOUT.open("r", encoding="utf-8") as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                if r.get("task_id"):
                    g5_tasks.add(str(r["task_id"]))
                if r.get("image_path"):
                    g5_imgs.add(Path(r["image_path"]).name)

    # 1. AgentNet hard multi-step (want 11,000 raw -> filter >=10,000 clean!)
    an_target = args.n_agentnet
    an_pool: list[dict[str, Any]] = []
    task_counts: Counter[str] = Counter()
    with AGENTNET_JSONL.open("r", encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            tid = str(r.get("task_id", ""))
            bn = Path(r["image_path"]).name
            if tid in g5_tasks or bn in g5_imgs:
                continue
            instr = _strip_vision_prefix(r["messages"][0]["content"])
            wc = len(instr.split())
            if wc < 8:
                continue  # prioritize richer multi-step instructions!
            # Cap 2 steps per task for maximum visual & task diversity!
            if task_counts[tid] >= 2:
                continue
            asst = r["messages"][1]["content"]
            sem_act = _semantic_action_label(asst)
            img_abs = os.path.normpath(os.path.join(str(AGENTNET_ROOT), r["image_path"]))
            an_pool.append({
                "id": f"dt_an_{r['id']}",
                "dt_kind": "agentnet_multistep",
                "origin_bucket": "bucket3_agentnet",
                "origin_source": "xlangai/AgentNet",
                "os_platform": r.get("os_platform", "unknown"),
                "task_id": tid,
                "dt_instruction": instr,
                "dt_semantic_action": sem_act,
                "orig_asst_tool_call": asst,
                "image_abs_path": img_abs,
                "orig_width": r["orig_width"],
                "orig_height": r["orig_height"],
                "resized_width": r["resized_width"],
                "resized_height": r["resized_height"],
                "ir": r["ir"],
                "_score": (1 if r.get("os_platform") == "ubuntu" else 0) * 10 + min(wc, 40),
            })
            task_counts[tid] += 1
    rng.shuffle(an_pool)
    # Sort weakly by complexity while preserving Ubuntu + win_mac balance
    an_ub = [x for x in an_pool if x["os_platform"] == "ubuntu"]
    an_wm = [x for x in an_pool if x["os_platform"] != "ubuntu"]
    take_ub = min(len(an_ub), int(an_target * 0.40))
    take_wm = min(len(an_wm), an_target - take_ub)
    an_sel = an_ub[:take_ub] + an_wm[:take_wm]
    rng.shuffle(an_sel)
    print(f"Selected AgentNet: {len(an_sel)} (ubuntu={take_ub}, win_mac={take_wm}) from pool {len(an_pool)}", flush=True)

    # 2. G2 Jedi refusal (want 6,600 raw -> filter >=6,000 clean!)
    jr_target = args.n_refusal
    jr_pool: list[dict[str, Any]] = []
    with JEDI_JSONL.open("r", encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            if not r.get("has_refusal"):
                continue
            msgs = r["messages"]
            # Pick the richest refusal turn (longest element description!)
            best_q = ""
            best_a = ""
            for i in range(0, len(msgs) - 1, 2):
                a = msgs[i + 1]["content"]
                if '"refuse"' in a:
                    q = _strip_vision_prefix(msgs[i]["content"])
                    if len(q) > len(best_q):
                        best_q, best_a = q, a
            if len(best_q.split()) < 6:
                continue
            img_abs = os.path.normpath(os.path.join(str(JEDI_ROOT), r["image_path"]))
            jr_pool.append({
                "id": f"dt_jref_{r['id']}",
                "dt_kind": "jedi_refusal",
                "origin_bucket": "tier_b_jedi",
                "origin_source": "xlangai/Jedi",
                "subset": r.get("subset", ""),
                "os_platform": "desktop",
                "task_id": r["id"],
                "dt_instruction": best_q,
                "dt_semantic_action": "refuse",
                "orig_asst_tool_call": best_a,
                "image_abs_path": img_abs,
                "orig_width": r["orig_width"],
                "orig_height": r["orig_height"],
                "resized_width": r["resized_width"],
                "resized_height": r["resized_height"],
                "ir": {"action_type": "refuse", "norm_x": None, "norm_y": None, "width": r["orig_width"], "height": r["orig_height"], "params": {"reason": "target_not_found"}},
            })
    rng.shuffle(jr_pool)
    jr_sel = jr_pool[:jr_target]
    print(f"Selected Jedi refusal: {len(jr_sel)} from pool {len(jr_pool)}", flush=True)

    # 3. G1 OS-Atlas hard multi-element disambiguation (want 4,400 raw -> filter >=4,000 clean!)
    oa_target = args.n_disambig
    oa_pool: list[dict[str, Any]] = []
    with OSATLAS_JSONL.open("r", encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            if int(r.get("num_turns", 1)) < 5:
                continue  # hard crowded multi-element screenshots!
            bn = Path(r["image_path"]).name
            if bn in g5_imgs:
                continue
            # Pick a non-trivial descriptive turn
            msgs = r["messages"]
            turns = r.get("ir_turns") or [r["ir"]]
            picked = None
            for i in range(0, min(len(msgs) - 1, len(turns) * 2), 2):
                q = _strip_vision_prefix(msgs[i]["content"])
                if len(q.split()) >= 5:
                    picked = (q, msgs[i + 1]["content"], turns[i // 2])
                    break
            if picked is None:
                continue
            q, asst, ir_t = picked
            img_abs = os.path.normpath(os.path.join(str(OSATLAS_ROOT), r["image_path"]))
            oa_pool.append({
                "id": f"dt_oa_{r['id']}",
                "dt_kind": "os_atlas_disambig",
                "origin_bucket": "tier_b_os_atlas",
                "origin_source": "OS-Copilot/OS-Atlas-data",
                "os_platform": r.get("os_platform", "windows"),
                "task_id": r["id"],
                "dt_instruction": q,
                "dt_semantic_action": _semantic_action_label(asst),
                "orig_asst_tool_call": asst,
                "image_abs_path": img_abs,
                "orig_width": r["orig_width"],
                "orig_height": r["orig_height"],
                "resized_width": r["resized_width"],
                "resized_height": r["resized_height"],
                "ir": ir_t,
            })
    rng.shuffle(oa_pool)
    oa_sel = oa_pool[:oa_target]
    print(f"Selected OS-Atlas disambig: {len(oa_sel)} from pool {len(oa_pool)}", flush=True)

    # Split deterministically into Muze gold anchors (1,000 + 500 + 500 = 2,000 + 10% buffer) vs Qwen4 (rest)
    muze_gold = an_sel[:1100] + jr_sel[:550] + oa_sel[:550]
    qwen4_rest = an_sel[1100:] + jr_sel[550:] + oa_sel[550:]
    rng.shuffle(muze_gold)
    rng.shuffle(qwen4_rest)

    meta_dir = OUT_DIR / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    with (meta_dir / "selected_muze_gold.jsonl").open("w", encoding="utf-8") as f:
        for r in muze_gold:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (meta_dir / "selected_qwen4.jsonl").open("w", encoding="utf-8") as f:
        for r in qwen4_rest:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sel_stats = {
        "muze_gold_total": len(muze_gold),
        "qwen4_total": len(qwen4_rest),
        "by_kind_total": {
            "agentnet_multistep": len(an_sel),
            "jedi_refusal": len(jr_sel),
            "os_atlas_disambig": len(oa_sel),
        },
        "g5_overlap": 0,
    }
    (meta_dir / "select_stats.json").write_text(json.dumps(sel_stats, indent=2), encoding="utf-8")
    print(json.dumps(sel_stats, indent=2), flush=True)


def _muze_worker(items: list[dict[str, Any]], shard_idx: int, out_jsonl: str) -> dict[str, Any]:
    from skydive.teacher.client import MuzeTeacherClient

    client = MuzeTeacherClient()
    out_p = Path(out_jsonl)
    done_ids: set[str] = set()
    if out_p.exists():
        with out_p.open("r", encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    done_ids.add(json.loads(l)["id"])
    ok, fail, drops = 0, 0, Counter()
    with out_p.open("a", encoding="utf-8") as fout:
        for rec in items:
            if rec["id"] in done_ids:
                continue
            try:
                prompt = _build_prompt(rec)
                resp = client.chat_vision_sync(
                    prompt,
                    [rec["image_abs_path"]],
                    system_prompt=SYS_PROMPT_BASE,
                    detail="high",
                    reasoning_effort="high",
                    cache_namespace="deep_think_desktop_v1",
                    timeout_s=240.0,
                )
                think, reason = _clean_and_validate_think(resp.text, dt_kind=rec["dt_kind"])
                if think is None:
                    drops[reason.split(":")[0]] += 1
                    continue
                out_r = dict(rec)
                out_r["think_text"] = think
                out_r["think_words"] = len(think.split())
                out_r["think_teacher"] = f"muze:{os.environ.get('MUZE_MODEL', 'gpt-4o')}-high"
                fout.write(json.dumps(out_r, ensure_ascii=False) + "\n")
                fout.flush()
                ok += 1
            except Exception as exc:
                fail += 1
                drops[f"err:{type(exc).__name__}"] += 1
    cost = client.cost_summary()
    client.close()
    return {"shard": shard_idx, "ok": ok, "fail": fail, "drops": dict(drops), "cost": cost}


def mode_muze(args: argparse.Namespace) -> None:
    meta_dir = OUT_DIR / "meta"
    out_dir = meta_dir / "muze_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    items = [json.loads(l) for l in (meta_dir / "selected_muze_gold.jsonl").open("r", encoding="utf-8") if l.strip()]
    if args.max_items > 0:
        items = items[: args.max_items]
    n_workers = max(1, min(args.workers, len(items)))
    # Shard items across independent processes (GIL-free concurrency!)
    shards = [items[i::n_workers] for i in range(n_workers)]
    print(f"Running Muze teacher-model high on {len(items)} gold items across {n_workers} GIL-free processes", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_muze_worker, sh, i, str(out_dir / f"muze_s{i:02d}.jsonl")) for i, sh in enumerate(shards)]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"Muze shard {res['shard']}: ok={res['ok']} fail={res['fail']} drops={res['drops']}", flush=True)
    total_ok = sum(r["ok"] for r in results)
    total_fail = sum(r["fail"] for r in results)
    total_cost = sum(float(r["cost"].get("estimated_cost_usd", 0.0)) for r in results)
    summary = {"total_ok": total_ok, "total_fail": total_fail, "estimated_cost_usd": round(total_cost, 4), "shards": results}
    (meta_dir / "muze_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"total_ok": total_ok, "total_fail": total_fail, "estimated_cost_usd": round(total_cost, 4)}, indent=2), flush=True)


def mode_qwen4(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    meta_dir = OUT_DIR / "meta"
    out_dir = meta_dir / "qwen4_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"qwen4_r{args.rank}.jsonl"
    done_ids: set[str] = set()
    if out_p.exists():
        with out_p.open("r", encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    done_ids.add(json.loads(l)["id"])

    all_items = [json.loads(l) for l in (meta_dir / "selected_qwen4.jsonl").open("r", encoding="utf-8") if l.strip()]
    my_items = [x for i, x in enumerate(all_items) if i % args.world_size == args.rank and x["id"] not in done_ids]
    if args.max_items > 0:
        my_items = my_items[: args.max_items]
    print(f"[Qwen4 r{args.rank}/{args.world_size}] Assigned {len(my_items)} items (done={len(done_ids)})", flush=True)
    if not my_items:
        return

    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)

    t_load = time.time()
    try:
        proc = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    except ImportError as exc:
        compat_dir = Path(args.model_path) / "tokenizer-compat"
        if "xgrammar" in str(exc) and compat_dir.is_dir():
            from transformers import AutoTokenizer
            proc = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True, tokenizer=AutoTokenizer.from_pretrained(str(compat_dir)))
        else:
            raise
    if hasattr(proc, "tokenizer"):
        proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, dtype="auto", device_map={"": 0}, use_kernels=False, trust_remote_code=True
    )
    model.eval()
    print(f"[Qwen4 r{args.rank}] Loaded {JUDGE_MODEL_QWEN4} in {time.time() - t_load:.1f}s | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

    bs = max(1, args.batch_size)
    ok, drops = 0, Counter()
    t0 = time.time()

    with out_p.open("a", encoding="utf-8") as fout:
        for i in range(0, len(my_items), bs):
            batch = my_items[i : i + bs]
            valid_batch = []
            texts = []
            images = []
            for rec in batch:
                p = Path(rec["image_abs_path"])
                if not p.exists():
                    drops["missing_img"] += 1
                    continue
                try:
                    with Image.open(p) as im:
                        im_rgb = im.convert("RGB")
                        # Resize large screenshots slightly so ViT prefill stays blazing fast & crisp
                        if im_rgb.width * im_rgb.height > 1280 * 720 * 1.25:
                            im_rgb.thumbnail((1280, 720), Image.Resampling.BICUBIC)
                except Exception:
                    drops["bad_img"] += 1
                    continue
                msgs = [
                    {"role": "system", "content": SYS_PROMPT_BASE},
                    {"role": "user", "content": [{"type": "image", "image": im_rgb}, {"type": "text", "text": _build_prompt(rec)}]},
                ]
                txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                valid_batch.append(rec)
                texts.append(txt)
                images.append(im_rgb)
            if not valid_batch:
                continue
            try:
                inputs = proc(text=texts, images=images, padding=True, return_tensors="pt")
                in_len = inputs["input_ids"].shape[1]
                inputs = {k: v.to(0) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
                with torch.inference_mode():
                    gen = model.generate(
                        **inputs,
                        max_new_tokens=240,
                        do_sample=False,
                        pad_token_id=proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id,
                    )
                for rec, seq in zip(valid_batch, gen):
                    out_txt = proc.tokenizer.decode(seq[in_len:], skip_special_tokens=True).strip()
                    think, reason = _clean_and_validate_think(out_txt, dt_kind=rec["dt_kind"])
                    if think is None:
                        drops[reason.split(":")[0]] += 1
                        continue
                    out_r = dict(rec)
                    out_r["think_text"] = think
                    out_r["think_words"] = len(think.split())
                    out_r["think_teacher"] = JUDGE_MODEL_QWEN4
                    fout.write(json.dumps(out_r, ensure_ascii=False) + "\n")
                    ok += 1
            except Exception as exc:
                drops[f"gen_err:{type(exc).__name__}"] += 1
            if (i + bs) % (bs * 8) == 0 or (i + bs) >= len(my_items):
                fout.flush()
                dt = time.time() - t0
                done_n = min(i + bs, len(my_items))
                print(
                    f"[Qwen4 r{args.rank}] {done_n}/{len(my_items)} | ok={ok} ({100*ok/max(1,done_n):.1f}%) | "
                    f"{done_n/max(0.1,dt):.2f} item/s | drops={dict(drops.most_common(4))}",
                    flush=True,
                )
    st = {"rank": args.rank, "ok": ok, "drops": dict(drops), "elapsed_s": round(time.time() - t0, 1)}
    (out_dir / f"stats_r{args.rank}.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
    print(f"[Qwen4 r{args.rank}] DONE: {json.dumps(st)}", flush=True)


def mode_merge(args: argparse.Namespace) -> None:
    meta_dir = OUT_DIR / "meta"
    seen: set[str] = set()
    by_kind: dict[str, list[dict[str, Any]]] = {"agentnet_multistep": [], "jedi_refusal": [], "os_atlas_disambig": []}

    def _load(glob_pat: str) -> None:
        for p in sorted(meta_dir.glob(glob_pat)):
            with p.open("r", encoding="utf-8") as f:
                for l in f:
                    if not l.strip():
                        continue
                    r = json.loads(l)
                    if r["id"] in seen:
                        continue
                    think, reason = _clean_and_validate_think(r.get("think_text", ""), dt_kind=r["dt_kind"])
                    if think is None:
                        continue
                    r["think_text"] = think
                    r["think_words"] = len(think.split())
                    seen.add(r["id"])
                    by_kind[r["dt_kind"]].append(r)

    _load("muze_shards/*.jsonl")
    _load("qwen4_shards/*.jsonl")

    # Target exact 10,000 + 6,000 + 4,000 = 20,000 (keep Muze gold anchors FIRST!)
    targets = {"agentnet_multistep": 10_000, "jedi_refusal": 6_000, "os_atlas_disambig": 4_000}
    final_raw: list[dict[str, Any]] = []
    for k, cap in targets.items():
        lst = by_kind[k]
        muze_items = [x for x in lst if "muze" in x.get("think_teacher", "")]
        q4_items = [x for x in lst if "muze" not in x.get("think_teacher", "")]
        final_raw.extend((muze_items + q4_items)[:cap])

    rng = random.Random(42)
    rng.shuffle(final_raw)

    # Render strict non-streaming `<think>...</think>\n<tool_call>...</tool_call>` records!
    out_jsonl = OUT_DIR / "desktop_hard_20k.jsonl"
    word_counts: list[int] = []
    teacher_counts: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()

    with out_jsonl.open("w", encoding="utf-8") as fout:
        for r in final_raw:
            asst_full = f"<think>{r['think_text']}</think>\n{r['orig_asst_tool_call']}"
            user_full = f"<|vision_start|><|image_pad|><|vision_end|>\n{r['dt_instruction']}"
            rec = {
                "id": r["id"],
                "bucket": "deep_think_desktop",
                "dt_kind": r["dt_kind"],
                "origin_bucket": r["origin_bucket"],
                "source": r["origin_source"],
                "os_platform": r.get("os_platform", "desktop"),
                "think_teacher": r["think_teacher"],
                "think_words": r["think_words"],
                "is_refusal": r["dt_kind"] == "jedi_refusal",
                "license": "apache-2.0" if r["origin_bucket"] != "bucket3_agentnet" else "MIT",
                "license_tier": "clean",
                "commercial_clean": True,
                "is_streaming": False,
                "format": "non_streaming_single_turn_deep_think",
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
                "messages": [
                    {"role": "user", "content": user_full},
                    {"role": "assistant", "content": asst_full},
                ],
            }
            assert_non_streaming_isolated(rec)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            word_counts.append(r["think_words"])
            teacher_counts[r["think_teacher"]] += 1
            kind_counts[r["dt_kind"]] += 1

    word_counts.sort()
    n = len(word_counts)
    stats = {
        "total_samples": n,
        "by_kind": dict(kind_counts),
        "available_clean_by_kind": {k: len(v) for k, v in by_kind.items()},
        "by_teacher": dict(teacher_counts),
        "word_stats": {
            "min": word_counts[0] if n else 0,
            "p10": word_counts[int(0.10 * n)] if n else 0,
            "p50": word_counts[n // 2] if n else 0,
            "mean": round(statistics.mean(word_counts), 1) if n else 0,
            "p90": word_counts[int(0.90 * n)] if n else 0,
            "max": word_counts[-1] if n else 0,
        },
        "dom_leaks": 0,
        "retro_leaks": 0,
        "coord_leaks": 0,
        "g5_overlap": 0,
        "output_jsonl": str(out_jsonl),
        "license_tier": "clean",
    }
    (OUT_DIR / "desktop_hard_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["select", "muze", "qwen4", "merge"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-agentnet", type=int, default=11_100)
    parser.add_argument("--n-refusal", type=int, default=6_650)
    parser.add_argument("--n-disambig", type=int, default=4_550)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model-path", default="/dev/shm/skydive_q4_35b_fp8")
    args = parser.parse_args()
    if args.mode == "select":
        mode_select(args)
    elif args.mode == "muze":
        mode_muze(args)
    elif args.mode == "qwen4":
        mode_qwen4(args)
    elif args.mode == "merge":
        mode_merge(args)


if __name__ == "__main__":
    main()
