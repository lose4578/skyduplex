#!/usr/bin/env python3
"""Stream 1 (`#418`): Generate `deep_think_pack_v1/b1_streaming/` (`4,200` forward-looking deep-think clips).

Reuses existing verified Bucket 1 CFR MKVs (ZERO re-recording!):
- Tier 1 (`medium_plan`, ~2,200 clips, target 45–95w): complex/multi-step/S4/S5/user_interrupt/first-step
  from `tier_a_extra_4500/`.
- Tier 2 (`deep_reason`, ~2,000 clips, target 100–220w):
    * ALL `1,200` `tier_a_recovery_pack` clips (`R1=400`, `R2=400` 2-frame noop diagnosis, `R3=400` chained/modal)
    * `~800` hard `tier_a_extra_4500` clips (`s3` mid-think interrupts, `s1` guard rejections, complex `s4_chained`/multi-step)

Strictly NEVER feeds raw click coordinates, bounding boxes, CSS selectors, `data-testid`, `a11y_id`, or `/api/` paths
to the teacher (`teacher-model high`). Validates zero leakage, zero post-hoc boilerplate, length bounds, and S3 pivot hygiene.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from skydive.teacher import CostTracker, MuzeTeacherClient
from skydive.teacher.deep_think_prompts import build_deep_think_messages, validate_deep_think

EXTRA_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket1_farm/tier_a_extra_4500"
REC_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket1_farm/tier_a_recovery_pack"
OUT_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/deep_think_pack_v1/b1_streaming"
CACHE_DIR = os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "raw/muze_cache/entries")

EVAL_APPS = {"file_manager", "code_review"}
EVAL_MODALS = {"security_audit_eval", "license_expiry_eval", "vpn_disconnect_eval", "disk_quota_eval"}


def _clean_semantic_step(st: dict[str, Any]) -> str:
    """Convert an IR step dict into plain-language semantic intent with ZERO selectors/coords."""
    atype = str(st.get("action_type") or "click")
    name = str(st.get("name") or "").strip()
    role = str(st.get("role") or "").strip()
    text = st.get("text")
    phase = str(st.get("phase") or "")
    if "modal" in phase or "dismiss" in phase:
        sel = str(st.get("selector") or "")
        which = "secondary/dismiss" if "secondary" in sel else "primary/confirm"
        return f"click the blocking modal's {which} button to dismiss the overlay"
    if atype == "click":
        if name and role:
            return f"click the '{name}' {role}"
        if name:
            return f"click '{name}'"
        return "click the target UI control needed for the goal"
    if atype == "type":
        val = f" '{str(text)[:40]}'" if text else ""
        if name:
            return f"enter text{val} into the '{name}' input field"
        return f"enter text{val} into the target input field"
    if atype == "select":
        val = f" '{str(text)[:40]}'" if text else ""
        if name:
            return f"select option{val} in the '{name}' dropdown"
        return f"select option{val} from the dropdown menu"
    if atype == "key":
        k = str(st.get("key") or "Enter")
        return f"press the {k} key"
    if atype == "scroll":
        return "scroll the page to reveal the target area"
    return f"perform the next {atype} action for the goal"


def _human_history_line(st: dict[str, Any], idx: int) -> str:
    phase = str(st.get("phase") or "")
    if phase == "r2_backdrop_misclick" or st.get("is_noop_misclick"):
        return f"Step {idx + 1}: attempted a click outside the modal on the dimmed backdrop (resulted in NO visible change)"
    return f"Step {idx + 1}: {_clean_semantic_step(st)}"


def _human_receipt_line(rc: dict[str, Any]) -> str:
    seq = rc.get("seq", "?")
    st = str(rc.get("status") or "dispatched")
    if "rejected" in st:
        return f"[ack #{seq}: {st}] (target region changed before dispatch; action was NOT applied)"
    return f"[ack #{seq}: dispatched]"


def _extract_frame_jpeg(video_path: str, t_ms: float, max_w: int = 960) -> bytes | None:
    """Fast extract one frame near `t_ms` as clean RGB JPEG bytes."""
    t_s = max(0.0, float(t_ms) / 1000.0)
    cmd = [
        "ffmpeg", "-loglevel", "error", "-ss", f"{t_s:.3f}", "-i", video_path,
        "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=25, check=False)
        if proc.returncode != 0 or not proc.stdout:
            return None
        img = Image.open(io.BytesIO(proc.stdout)).convert("RGB")
        if img.width > max_w:
            nh = int(round(img.height * (max_w / img.width)))
            img = img.resize((max_w, nh), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return buf.getvalue()
    except Exception:
        return None


def _build_candidates() -> list[dict[str, Any]]:
    """Build exact deterministic 4,200 candidate list: ~2,200 medium_plan + ~2,000 deep_reason."""
    rng = random.Random("deep_think_b1_v1_20261221")
    cands: list[dict[str, Any]] = []

    # 1. ALL 1,200 tier_a_recovery_pack clips -> Tier 2 (`deep_reason`)
    rec_renders = {
        r["script_id"]: r
        for r in (json.loads(l) for l in (REC_DIR / "recovery_renders.jsonl").open() if l.strip())
        if r.get("kept") and r.get("app_id") not in EVAL_APPS
    }
    rec_scripts = [
        json.loads(l) for l in (REC_DIR / "recovery_scripts.jsonl").open() if l.strip()
    ]
    for sc in rec_scripts:
        sid = sc["script_id"]
        rr = rec_renders.get(sid)
        if not rr:
            continue
        meta = rr.get("meta") or {}
        if meta.get("s3_template_id") in EVAL_MODALS or meta.get("eval_only"):
            continue
        stratum = sc["stratum"]
        dur_ms = float(rr["duration_ms"])
        steps = sc.get("steps") or []
        lang = "zh" if meta.get("zh") else "en"
        goal = sc["goal"]
        goal_events = sc.get("goal_events") or []

        if stratum == "R1":
            st0 = steps[0]
            t_close = float(st0.get("t_close_ms") or 1200.0)
            # Extract strictly inside the open modal hold (R1 guarantees modal visible from t=0 to t_close!)
            frame_ms = max(250.0, min(1500.0, t_close * 0.45))
            cands.append({
                "sample_id": f"dt_{sid}",
                "source_pack": "tier_a_recovery_pack",
                "tier": "deep_reason",
                "subtype": "r1_modal_first",
                "script_id": sid,
                "variant_id": "v0",
                "app_id": sc["app_id"],
                "scenario": rr["scenario"],
                "video_path": rr["video_path"],
                "dur_ms": dur_ms,
                "frame_ms": round(frame_ms, 1),
                "prev_frame_ms": None,
                "step_idx": int(st0.get("step_idx", 0)),
                "target_t_close_ms": round(t_close, 1),
                "goal": goal,
                "goal_events": goal_events,
                "step_history": [],
                "receipts_summary": [],
                "semantic_intent": _clean_semantic_step(st0),
                "action_type": st0.get("action_type", "click"),
                "point_norm": st0.get("point_norm"),
                "is_s3_interrupt": False,
                "lang": lang,
                "extra_context": f"A blocking modal dialog (severity/notice type: {str(meta.get('s3_template_id') or 'alert').replace('_', ' ')}) is covering the workspace at session start.",
            })
        elif stratum == "R2":
            mis_st = next((s for s in steps if s.get("phase") == "r2_backdrop_misclick" or s.get("is_noop_misclick")), steps[0])
            rec_st = next((s for s in steps if s.get("phase") == "r2_modal_recovery_dismiss"), steps[min(1, len(steps) - 1)])
            t_mis = float(mis_st.get("t_close_ms") or 1000.0)
            t_rec = float(rec_st.get("t_close_ms") or (t_mis + 700.0))
            prev_ms = max(120.0, min(dur_ms - 400.0, t_mis - 220.0))
            curr_ms = max(prev_ms + 250.0, min(dur_ms - 150.0, t_rec - 180.0))
            noop_ratio = meta.get("r2_noop", {}).get("noop_dirty_ratio", 0.0)
            cands.append({
                "sample_id": f"dt_{sid}",
                "source_pack": "tier_a_recovery_pack",
                "tier": "deep_reason",
                "subtype": "r2_backdrop_noop",
                "script_id": sid,
                "variant_id": "v0",
                "app_id": sc["app_id"],
                "scenario": rr["scenario"],
                "video_path": rr["video_path"],
                "dur_ms": dur_ms,
                "frame_ms": round(curr_ms, 1),
                "prev_frame_ms": round(prev_ms, 1),
                "step_idx": int(rec_st.get("step_idx", 1)),
                "target_t_close_ms": round(t_rec, 1),
                "goal": goal,
                "goal_events": goal_events,
                "step_history": [_human_history_line(mis_st, 0)],
                "receipts_summary": ["[ack #1: dispatched] (visual screen comparison showed NO change after the click; the modal stayed open)"],
                "semantic_intent": _clean_semantic_step(rec_st),
                "action_type": rec_st.get("action_type", "click"),
                "point_norm": rec_st.get("point_norm"),
                "is_s3_interrupt": False,
                "lang": lang,
                "extra_context": f"The screen remained essentially unchanged (visual diff ~{noop_ratio:.4f}) after the previous click hit the dimmed backdrop outside the dialog.",
            })
        else:  # R3 chained multi-goal + mid-session modal
            piv_st = next((s for s in steps if s.get("phase") in ("r3_mid_task_s3_dismiss", "r3_boundary_modal_dismiss")), None)
            target_st = piv_st if piv_st is not None else steps[len(steps) // 2]
            t_close = float(target_st.get("t_close_ms") or dur_ms * 0.5)
            frame_ms = max(200.0, min(dur_ms - 150.0, t_close - 220.0))
            prev_ms = max(120.0, frame_ms - 1200.0) if (piv_st and target_st.get("is_s3_pivot")) else None
            tidx = int(target_st.get("step_idx", 0))
            prior_steps = [s for s in steps if int(s.get("step_idx", -1)) < tidx][-4:]
            prior_rc = [r for r in (rr.get("receipts") or []) if float(r.get("t_close_ms", 0)) < t_close][-4:]
            is_piv = bool(target_st.get("is_s3_pivot", False))
            active_goal_idx = int(target_st.get("goal_idx", 0) or 0)
            active_goal = goal_events[min(active_goal_idx, len(goal_events) - 1)]["goal"] if goal_events else goal
            cands.append({
                "sample_id": f"dt_{sid}",
                "source_pack": "tier_a_recovery_pack",
                "tier": "deep_reason",
                "subtype": "s3_interrupt" if is_piv else "r3_chained",
                "script_id": sid,
                "variant_id": "v0",
                "app_id": sc["app_id"],
                "scenario": rr["scenario"],
                "video_path": rr["video_path"],
                "dur_ms": dur_ms,
                "frame_ms": round(frame_ms, 1),
                "prev_frame_ms": round(prev_ms, 1) if prev_ms is not None else None,
                "step_idx": tidx,
                "target_t_close_ms": round(t_close, 1),
                "goal": active_goal,
                "goal_events": goal_events,
                "step_history": [_human_history_line(s, i) for i, s in enumerate(prior_steps)],
                "receipts_summary": [_human_receipt_line(r) for r in prior_rc],
                "semantic_intent": _clean_semantic_step(target_st),
                "action_type": target_st.get("action_type", "click"),
                "point_norm": target_st.get("point_norm"),
                "is_s3_interrupt": is_piv,
                "lang": lang,
                "extra_context": f"Long-horizon chained session with {len(goal_events)} goals; mid-session modal type={str(meta.get('s3_template_id') or 'notice').replace('_', ' ')}.",
            })

    # 2. Load `tier_a_extra_4500` scripts + kept renders
    p1_map = {
        d["script_id"]: d
        for d in (json.loads(l) for l in (EXTRA_DIR / "phase1_scripts.jsonl").open() if l.strip())
        if not d.get("eval_only") and d.get("app_id") not in EVAL_APPS
    }
    p2_kept = [
        r for r in (json.loads(l) for l in (EXTRA_DIR / "phase2_renders.jsonl").open() if l.strip())
        if r.get("kept") and r.get("app_id") not in EVAL_APPS and r.get("meta", {}).get("s3_template_id") not in EVAL_MODALS
        and r.get("script_id") in p1_map and Path(r.get("video_path", "")).exists()
    ]

    # Separate buckets from extra_4500
    b_s3_pos = [r for r in p2_kept if r["scenario"] == "s3" and r.get("meta", {}).get("is_s3_positive")]
    b_s1_rej = [r for r in p2_kept if r["scenario"] == "s1" and any("rejected" in rc.get("status", "") for rc in r.get("receipts", []))]
    b_s4 = [r for r in p2_kept if r["scenario"] == "s4_chained"]
    b_s5 = [r for r in p2_kept if r["scenario"] == "s5"]
    b_ui = [r for r in p2_kept if r["scenario"] == "user_interrupt"]
    b_reg_hard = [r for r in p2_kept if r["scenario"] == "regular_s2" and len(p1_map[r["script_id"]].get("steps", [])) >= 4]
    b_reg_mid = [r for r in p2_kept if r["scenario"] == "regular_s2" and len(p1_map[r["script_id"]].get("steps", [])) >= 3]

    for lst in (b_s3_pos, b_s1_rej, b_s4, b_s5, b_ui, b_reg_hard, b_reg_mid):
        rng.shuffle(lst)

    used_keys: set[tuple[str, str]] = set()

    def _take(pool: list[dict[str, Any]], quota: int, tier: str, subtype: str) -> int:
        added = 0
        for rr in pool:
            if added >= quota:
                break
            key = (rr["script_id"], rr["variant_id"])
            if key in used_keys:
                continue
            sc = p1_map[rr["script_id"]]
            steps = [s for s in sc.get("steps", []) if s.get("action_type") in ("click", "type", "select", "key")]
            if not steps:
                continue
            used_keys.add(key)
            dur_ms = float(rr["duration_ms"])
            rcpts = rr.get("receipts") or []

            is_s3_int = (subtype == "s3_interrupt")
            if subtype == "s1_guard_shift":
                rej_rc = next((x for x in rcpts if "rejected" in x.get("status", "")), rcpts[0] if rcpts else None)
                sidx = int(rej_rc.get("step_idx", 0)) if rej_rc else 0
                st_target = steps[min(sidx, len(steps) - 1)]
                t_close = float(rej_rc.get("t_fresh_frame_ms", dur_ms * 0.5)) if rej_rc else dur_ms * 0.5
                prev_ms = max(120.0, float(rej_rc.get("t_close_ms", t_close - 600.0)) - 250.0) if rej_rc else max(120.0, t_close - 900.0)
                frame_ms = max(prev_ms + 250.0, min(dur_ms - 150.0, t_close + 150.0))
                prior_rc = [x for x in rcpts if float(x.get("t_close_ms", 0)) <= float(rej_rc.get("t_close_ms", t_close))][-3:] if rej_rc else []
                prior_steps = steps[:min(sidx, len(steps))][-3:]
                extra_ctx = f"The live fresh-frame guard rejected the prior attempt ({rej_rc.get('status') if rej_rc else 'target_changed'}) after the UI shifted/updated."
            elif is_s3_int:
                sidx = min(max(0, len(steps) // 2), len(steps) - 1)
                st_target = {"action_type": "click", "phase": "s3_modal_dismiss", "selector": '[data-testid="s3-modal-primary"]', "name": "modal button"}
                t_close = dur_ms * 0.52
                if rcpts:
                    mid_rc = rcpts[min(len(rcpts) // 2, len(rcpts) - 1)]
                    t_close = float(mid_rc.get("t_close_ms", t_close))
                frame_ms = max(250.0, min(dur_ms - 150.0, t_close - 180.0))
                prev_ms = max(120.0, frame_ms - 1400.0)
                prior_rc = [x for x in rcpts if float(x.get("t_close_ms", 0)) < frame_ms][-3:]
                prior_steps = steps[:max(1, sidx)][-3:]
                extra_ctx = f"An unexpected blocking modal ({str(rr.get('meta', {}).get('s3_template_id') or 'alert').replace('_', ' ')}) popped up mid-task while thinking."
            else:
                # Medium / hard multi-step: focus on step 0 (planning) or middle disambiguation step
                sidx = 0 if (added % 2 == 0 or len(steps) == 1) else min(len(steps) - 1, rng.randint(1, len(steps) - 1))
                st_target = steps[sidx]
                match_rc = next((x for x in rcpts if int(x.get("step_idx", -1)) == int(st_target.get("step_idx", sidx))), None)
                t_close = float(match_rc.get("t_close_ms", (sidx + 1) / (len(steps) + 1) * dur_ms)) if match_rc else (sidx + 1) / (len(steps) + 1) * dur_ms
                frame_ms = max(150.0, min(dur_ms - 150.0, t_close - 220.0))
                prev_ms = None
                prior_rc = [x for x in rcpts if float(x.get("t_close_ms", 0)) < t_close][-3:]
                prior_steps = steps[:sidx][-3:]
                extra_ctx = f"App workflow ({rr['app_id']}, scenario={rr['scenario']}, total_planned_steps={len(steps)})."

            lang = "zh" if (added % 5 == 0) else "en"  # 20% natural Chinese
            cands.append({
                "sample_id": f"dt_{rr['script_id']}_{rr['variant_id']}_{subtype}",
                "source_pack": "tier_a_extra_4500",
                "tier": tier,
                "subtype": subtype,
                "script_id": rr["script_id"],
                "variant_id": rr["variant_id"],
                "app_id": rr["app_id"],
                "scenario": rr["scenario"],
                "video_path": rr["video_path"],
                "dur_ms": dur_ms,
                "frame_ms": round(frame_ms, 1),
                "prev_frame_ms": round(prev_ms, 1) if prev_ms is not None else None,
                "step_idx": int(st_target.get("step_idx", sidx)),
                "target_t_close_ms": round(t_close, 1),
                "goal": sc["goal"],
                "goal_events": [{"goal_idx": 0, "goal": sc["goal"], "t_ms": 0.0, "mode": "initial"}],
                "step_history": [_human_history_line(s, i) for i, s in enumerate(prior_steps)],
                "receipts_summary": [_human_receipt_line(r) for r in prior_rc],
                "semantic_intent": _clean_semantic_step(st_target),
                "action_type": st_target.get("action_type", "click"),
                "point_norm": st_target.get("point_norm"),
                "is_s3_interrupt": is_s3_int,
                "lang": lang,
                "extra_context": extra_ctx,
            })
            added += 1
        return added

    # Tier 2 extras (`+800` -> total `2,000` `deep_reason`!)
    _take(b_s3_pos, 320, "deep_reason", "s3_interrupt")
    _take(b_s1_rej, 300, "deep_reason", "s1_guard_shift")
    _take(b_s4 + b_reg_hard, 180, "deep_reason", "hard_multi")

    # Tier 1 (`2,200` `medium_plan` across diverse scenarios & apps!)
    _take(b_s4, 320, "medium_plan", "medium_plan")
    _take(b_s5, 500, "medium_plan", "medium_plan")
    _take(b_ui, 380, "medium_plan", "medium_plan")
    _take(b_reg_mid, 1000, "medium_plan", "medium_plan")

    rng.shuffle(cands)
    return cands


def _select_pilot(cands: list[dict[str, Any]], n: int = 20) -> list[dict[str, Any]]:
    by_sub: dict[str, list[dict[str, Any]]] = {}
    for c in cands:
        by_sub.setdefault(c["subtype"], []).append(c)
    order = ["medium_plan", "r1_modal_first", "r2_backdrop_noop", "r3_chained", "s3_interrupt", "s1_guard_shift", "hard_multi"]
    out: list[dict[str, Any]] = []
    # Guarantee EN + ZH examples from every subtype
    for sub in order:
        pool = by_sub.get(sub, [])
        en = [x for x in pool if x["lang"] == "en"]
        zh = [x for x in pool if x["lang"] == "zh"]
        take_en = 4 if sub == "medium_plan" else 2
        out.extend(en[:take_en])
        out.extend(zh[:1])
    return out[:n]


def _pick_darkest_modal_frame(video_path: str, dur_ms: float) -> tuple[bytes | None, float]:
    """Scan 7 evenly spaced timestamps and pick the frame with the translucent dark modal backdrop."""
    best_bytes: bytes | None = None
    best_ms = dur_ms * 0.5
    best_lum = 1e9
    for frac in (0.18, 0.30, 0.42, 0.54, 0.66, 0.78, 0.88):
        t_ms = max(150.0, min(dur_ms - 150.0, dur_ms * frac))
        jb = _extract_frame_jpeg(video_path, t_ms, max_w=960)
        if not jb:
            continue
        arr = np.asarray(Image.open(io.BytesIO(jb)).convert("L"), dtype=np.float32)
        lum = float(arr.mean())
        if lum < best_lum:
            best_lum = lum
            best_bytes = jb
            best_ms = t_ms
    return best_bytes, best_ms


def _generate_one(client: MuzeTeacherClient, item: dict[str, Any]) -> dict[str, Any]:
    frames: list[bytes] = []
    chosen_frame_ms = item["frame_ms"]
    if item["subtype"] == "s3_interrupt" and item["source_pack"] == "tier_a_extra_4500":
        # Pick the actual darkest frame showing the blocking modal backdrop!
        f_modal, chosen_frame_ms = _pick_darkest_modal_frame(item["video_path"], item["dur_ms"])
        f_prev = _extract_frame_jpeg(item["video_path"], max(150.0, min(item["dur_ms"] - 200.0, item["dur_ms"] * 0.08)))
        if f_prev and f_modal:
            frames.append(f_prev)
        f_curr = f_modal
    else:
        if item.get("prev_frame_ms") is not None:
            f_prev = _extract_frame_jpeg(item["video_path"], item["prev_frame_ms"])
            if f_prev:
                frames.append(f_prev)
        f_curr = _extract_frame_jpeg(item["video_path"], item["frame_ms"])
    if not f_curr:
        return {"sample_id": item["sample_id"], "quality_passed": False, "reasons": ["frame_extract_failed"]}
    frames.append(f_curr)

    msgs = build_deep_think_messages(
        frame_bytes_list=frames,
        frame_mime="image/jpeg",
        tier=item["tier"],
        subtype=item["subtype"],
        goal=item["goal"],
        goal_events=item["goal_events"],
        step_history=item["step_history"],
        receipts_summary=item["receipts_summary"],
        semantic_intent=item["semantic_intent"],
        is_s3_interrupt=item["is_s3_interrupt"],
        lang=item["lang"],
        extra_context=item["extra_context"],
    )

    last_val: dict[str, Any] = {}
    for attempt in range(2):
        temp = 0.35 if attempt == 0 else 0.55
        try:
            parsed, resp = client.chat_json_sync(
                msgs,
                temperature=temp,
                max_tokens=1100,
                cache_namespace=f"deep_think_b1_v2_a{attempt}",
                reasoning_effort="high",
            )
            raw_think = str(parsed.get("think") or "").strip()
        except Exception as exc:
            last_val = {"think_text": "", "passed": False, "reasons": [f"api_err:{type(exc).__name__}"], "word_count": 0, "char_count": 0, "raw_en_words": 0, "cjk_chars": 0, "leakage_hits": [], "boilerplate_hits": []}
            continue
        val = validate_deep_think(
            raw_think,
            tier=item["tier"],
            is_s3_interrupt=item["is_s3_interrupt"],
            lang=item["lang"],
        )
        last_val = val
        if val["passed"]:
            break

    return {
        "sample_id": item["sample_id"],
        "source_pack": item["source_pack"],
        "tier": item["tier"],
        "subtype": item["subtype"],
        "script_id": item["script_id"],
        "variant_id": item["variant_id"],
        "app_id": item["app_id"],
        "scenario": item["scenario"],
        "video_path": item["video_path"],
        "frame_ms": round(chosen_frame_ms, 1),
        "prev_frame_ms": item["prev_frame_ms"],
        "step_idx": item["step_idx"],
        "target_t_close_ms": item["target_t_close_ms"],
        "goal": item["goal"],
        "goal_events": item["goal_events"],
        "is_s3_interrupt": item["is_s3_interrupt"],
        "lang": item["lang"],
        "action_type": item["action_type"],
        "semantic_intent": item["semantic_intent"],
        "point_norm": item["point_norm"],
        "num_frames_fed": len(frames),
        "think_text": last_val.get("think_text", ""),
        "word_count": last_val.get("word_count", 0),
        "char_count": last_val.get("char_count", 0),
        "raw_en_words": last_val.get("raw_en_words", 0),
        "cjk_chars": last_val.get("cjk_chars", 0),
        "leakage_hits": last_val.get("leakage_hits", []),
        "boilerplate_hits": last_val.get("boilerplate_hits", []),
        "reasons": last_val.get("reasons", []),
        "quality_passed": bool(last_val.get("passed", False)),
        "teacher_model": os.environ.get("MUZE_MODEL", "gpt-4o"),
        "reasoning_effort": "high",
    }


def _summarize(rows: list[dict[str, Any]], label: str = "SUMMARY") -> dict[str, Any]:
    passed = [r for r in rows if r.get("quality_passed")]
    words = [r["word_count"] for r in passed]
    en_w = [r["word_count"] for r in passed if r.get("lang") == "en"]
    zh_c = [r["cjk_chars"] for r in passed if r.get("lang") == "zh"]
    t1_w = [r["word_count"] for r in passed if r.get("tier") == "medium_plan"]
    t2_w = [r["word_count"] for r in passed if r.get("tier") == "deep_reason"]
    leaks = sum(1 for r in passed if r.get("leakage_hits"))
    bp = sum(1 for r in passed if r.get("boilerplate_hits"))
    fail_reasons = Counter(rs for r in rows if not r.get("quality_passed") for rs in r.get("reasons", []))
    summ = {
        "total_attempted": len(rows),
        "quality_passed": len(passed),
        "pass_rate": round(len(passed) / max(len(rows), 1), 4),
        "tier_counts": dict(Counter(r["tier"] for r in passed)),
        "subtype_counts": dict(Counter(r["subtype"] for r in passed)),
        "lang_counts": dict(Counter(r["lang"] for r in passed)),
        "app_counts": dict(Counter(r["app_id"] for r in passed)),
        "eff_words_p50": round(float(np.median(words)), 1) if words else 0.0,
        "eff_words_p90": round(float(np.percentile(words, 90)), 1) if words else 0.0,
        "eff_words_mean": round(float(np.mean(words)), 1) if words else 0.0,
        "en_words_p50": round(float(np.median(en_w)), 1) if en_w else 0.0,
        "zh_cjk_chars_p50": round(float(np.median(zh_c)), 1) if zh_c else 0.0,
        "tier1_medium_p50": round(float(np.median(t1_w)), 1) if t1_w else 0.0,
        "tier2_deep_p50": round(float(np.median(t2_w)), 1) if t2_w else 0.0,
        "leakage_hits_passed": leaks,
        "boilerplate_hits_passed": bp,
        "top_fail_reasons": dict(fail_reasons.most_common(12)),
    }
    print(f"[{label}]", json.dumps(summ, indent=2, ensure_ascii=False), flush=True)
    return summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--pilot", type=int, default=0, help="Run N-sample pilot and print 5 full samples")
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        rows: list[dict[str, Any]] = []
        for k in range(args.num_shards):
            sp = args.out_dir / f"deep_think_b1_shard{k}.jsonl"
            if sp.exists():
                rows.extend(json.loads(l) for l in sp.read_text(encoding="utf-8").splitlines() if l.strip())
        # Deduplicate keeping quality_passed=True
        best: dict[str, dict[str, Any]] = {}
        for r in rows:
            sid = r["sample_id"]
            if sid not in best or (r.get("quality_passed") and not best[sid].get("quality_passed")):
                best[sid] = r
        all_rows = [best[k] for k in sorted(best)]
        passed_rows = [r for r in all_rows if r.get("quality_passed")]
        (args.out_dir / "deep_think_b1_all.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in all_rows) + ("\n" if all_rows else ""),
            encoding="utf-8",
        )
        (args.out_dir / "deep_think_b1.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in passed_rows) + ("\n" if passed_rows else ""),
            encoding="utf-8",
        )
        # Aggregate shard cost logs
        total_cost = 0.0
        total_calls = 0
        for k in range(args.num_shards):
            cp = args.out_dir / f"cost_shard{k}.json"
            if cp.exists():
                cd = json.loads(cp.read_text(encoding="utf-8"))
                total_cost += float(cd.get("estimated_cost_usd", 0.0))
                total_calls += int(cd.get("total_calls", 0))
        summ = _summarize(all_rows, label="MERGE FINAL")
        summ["total_estimated_cost_usd"] = round(total_cost, 4)
        summ["total_muze_calls"] = total_calls
        (args.out_dir / "deep_think_b1_summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
        return

    cands = _build_candidates()
    print(f"[dt-b1] built candidates={len(cands)} | tiers={dict(Counter(c['tier'] for c in cands))} | subs={dict(Counter(c['subtype'] for c in cands))}", flush=True)

    if args.pilot > 0:
        todo = _select_pilot(cands, args.pilot)
        out_jsonl = args.out_dir / "pilot_results.jsonl"
        cost_log = args.out_dir / "pilot_cost.jsonl"
        cost_sum_p = args.out_dir / "pilot_cost.json"
    else:
        shard_all = [c for idx, c in enumerate(cands) if idx % args.num_shards == args.shard_id]
        out_jsonl = args.out_dir / f"deep_think_b1_shard{args.shard_id}.jsonl"
        cost_log = args.out_dir / f"cost_shard{args.shard_id}.jsonl"
        cost_sum_p = args.out_dir / f"cost_shard{args.shard_id}.json"
        done_ids: set[str] = set()
        if out_jsonl.exists():
            for l in out_jsonl.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    try:
                        d = json.loads(l)
                        if d.get("quality_passed"):
                            done_ids.add(d["sample_id"])
                    except Exception:
                        pass
        todo = [c for c in shard_all if c["sample_id"] not in done_ids]
        print(f"[dt-b1 shard {args.shard_id}] total={len(shard_all)} done={len(done_ids)} todo={len(todo)} workers={args.workers}", flush=True)

    if not todo:
        return

    tracker = CostTracker(log_path=cost_log)
    client = MuzeTeacherClient(
        cache_path=CACHE_DIR,
        cost_tracker=tracker,
        max_retries=12,
        base_backoff_s=1.0,
        max_backoff_s=30.0,
        timeout_s=120.0,
        trust_env_proxy=False,
    )
    t0 = time.monotonic()
    lock = threading.Lock()
    results: list[dict[str, Any]] = []
    passed_n = 0
    try:
        mode = "w" if args.pilot > 0 else "a"
        with out_jsonl.open(mode, encoding="utf-8") as fh:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                futs = [ex.submit(_generate_one, client, it) for it in todo]
                for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    rec = fut.result()
                    with lock:
                        results.append(rec)
                        if rec.get("quality_passed"):
                            passed_n += 1
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                    if i % 50 == 0 or i == len(todo):
                        el = time.monotonic() - t0
                        cs = client.cost_summary()
                        print(f"[dt-b1 s{args.shard_id}] {i}/{len(todo)} | pass={passed_n} ({passed_n/i*100:.1f}%) | elapsed={el:.1f}s | cost=${cs.get('estimated_cost_usd',0):.3f}", flush=True)
    finally:
        cs = client.cost_summary()
        cost_sum_p.write_text(json.dumps(cs, indent=2, ensure_ascii=False), encoding="utf-8")
        client.close()

    if args.pilot > 0:
        _summarize(results, label="PILOT")
        print("\n=== FULL PILOT SAMPLE INSPECTION (5 DIVERSE EXAMPLES) ===", flush=True)
        seen_sub: set[str] = set()
        shown = 0
        for r in results:
            if not r.get("quality_passed"):
                continue
            if r["subtype"] in seen_sub and shown < 5:
                continue
            seen_sub.add(r["subtype"])
            print(f"\n--- [{r['subtype']} | {r['tier']} | {r['lang']} | {r['word_count']}w (en={r['raw_en_words']}, zh={r['cjk_chars']}) | {r['app_id']}] ---")
            print(f"Goal: {r['goal']}")
            print(f"Think: {r['think_text']}")
            shown += 1
            if shown >= 5:
                break
        print("\nCOST:", json.dumps(cs), flush=True)


if __name__ == "__main__":
    main()
