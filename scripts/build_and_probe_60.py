#!/usr/bin/env python3
"""Build shared 60-sample stratified probe (`probe_60.jsonl`) & run unconstrained `teacher-model high` (`#424`)."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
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

OUT_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/deep_think_pack_v1"
IMG_DIR = OUT_DIR / "probe_60_images"
PROBE_JSONL = OUT_DIR / "probe_60.jsonl"
SOL_OUT_JSON = OUT_DIR / "probe_60_sol_high.json"

EXTRA_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket1_farm/tier_a_extra_4500"
REC_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket1_farm/tier_a_recovery_pack"
JEDI_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/tier_b_jedi"
AGENTNET_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket3_agentnet/tier_a_full270k"
TOK_PATH = os.path.join(os.environ.get("SKY_OSS_CKPT", "./checkpoints"), "models/Qwen3.5-4B")


def _extract_png_file(video_path: str, t_ms: float, out_path: Path) -> bool:
    if out_path.exists() and out_path.stat().st_size > 1000:
        return True
    t_s = max(0.0, float(t_ms) / 1000.0)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t_s:.3f}", "-i", video_path,
        "-frames:v", "1", str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=25, check=False)
    return proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1000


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


def _build_probe_60() -> list[dict[str, Any]]:
    rng = random.Random("probe_60_v1_20261221")
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    probe: list[dict[str, Any]] = []

    p1_map = {
        d["script_id"]: d
        for d in (json.loads(l) for l in (EXTRA_DIR / "phase1_scripts.jsonl").open() if l.strip())
        if not d.get("eval_only") and d.get("app_id") not in ("file_manager", "code_review")
    }
    p2_kept = [
        r for r in (json.loads(l) for l in (EXTRA_DIR / "phase2_renders.jsonl").open() if l.strip())
        if r.get("kept") and r.get("script_id") in p1_map and Path(r.get("video_path", "")).exists()
    ]
    rng.shuffle(p2_kept)

    # 1. b1_easy (10): 1-2 step simple clicks
    added = 0
    used: set[str] = set()
    for r in p2_kept:
        if added >= 10:
            break
        if r["scenario"] != "regular_s2" or r["script_id"] in used:
            continue
        sc = p1_map[r["script_id"]]
        steps = [s for s in sc.get("steps", []) if s.get("action_type") in ("click", "type", "select")]
        if len(steps) > 2 or not steps or steps[0]["action_type"] != "click" or not steps[0].get("point_norm"):
            continue
        out_png = IMG_DIR / f"b1_easy_{added:02d}.png"
        if not _extract_png_file(r["video_path"], 350.0, out_png):
            continue
        used.add(r["script_id"])
        probe.append({
            "sample_id": f"b1_easy_{added:02d}",
            "stratum": "b1_easy",
            "image_path": str(out_png),
            "prev_image_path": None,
            "goal": sc["goal"],
            "history": [],
            "receipts": [],
            "gt_action": "click",
            "gt_point_norm": steps[0]["point_norm"],
            "gt_text": None,
            "is_s3_interrupt": False,
            "extra_context": f"Web app ({r['app_id']}).",
        })
        added += 1

    # 2. b1_medium (10): 4+ step multi-step/table/S4/S5 disambiguation
    added = 0
    for r in p2_kept:
        if added >= 10:
            break
        if r["scenario"] not in ("regular_s2", "s4_chained", "s5") or r["script_id"] in used:
            continue
        sc = p1_map[r["script_id"]]
        steps = [s for s in sc.get("steps", []) if s.get("action_type") in ("click", "type", "select")]
        if len(steps) < 4 or not steps[1].get("point_norm"):
            continue
        st = steps[0]
        dur = float(r["duration_ms"])
        out_png = IMG_DIR / f"b1_medium_{added:02d}.png"
        if not _extract_png_file(r["video_path"], min(dur - 200.0, 500.0), out_png):
            continue
        used.add(r["script_id"])
        probe.append({
            "sample_id": f"b1_medium_{added:02d}",
            "stratum": "b1_medium",
            "image_path": str(out_png),
            "prev_image_path": None,
            "goal": sc["goal"],
            "history": [],
            "receipts": [],
            "gt_action": st["action_type"],
            "gt_point_norm": st.get("point_norm"),
            "gt_text": st.get("text"),
            "is_s3_interrupt": False,
            "extra_context": f"Multi-step workflow ({r['app_id']}, {len(steps)} planned steps, scenario={r['scenario']}).",
        })
        added += 1

    # 3. b1_modal (10): 5 R2 2-frame backdrop no-op + 5 S3 mid-think interrupt
    rec_renders = {r["script_id"]: r for r in (json.loads(l) for l in (REC_DIR / "recovery_renders.jsonl").open() if l.strip())}
    r2_scripts = [json.loads(l) for l in (REC_DIR / "recovery_scripts.jsonl").open() if l.strip()]
    r2_scripts = [s for s in r2_scripts if s["stratum"] == "R2" and not s.get("meta", {}).get("zh")]
    rng.shuffle(r2_scripts)
    added = 0
    for sc in r2_scripts:
        if added >= 5:
            break
        rr = rec_renders[sc["script_id"]]
        steps = sc["steps"]
        mis = steps[0]
        rec = steps[1]
        t_mis = float(mis.get("t_close_ms", 1000.0))
        t_rec = float(rec.get("t_close_ms", t_mis + 700.0))
        dur = float(rr["duration_ms"])
        p_prev = IMG_DIR / f"b1_modal_r2_{added:02d}_prev.png"
        p_curr = IMG_DIR / f"b1_modal_r2_{added:02d}_curr.png"
        if not (_extract_png_file(rr["video_path"], max(120.0, t_mis - 220.0), p_prev) and _extract_png_file(rr["video_path"], min(dur - 150.0, t_rec - 180.0), p_curr)):
            continue
        probe.append({
            "sample_id": f"b1_modal_{added:02d}",
            "stratum": "b1_modal",
            "image_path": str(p_curr),
            "prev_image_path": str(p_prev),
            "goal": sc["goal"],
            "history": ["Step 1: clicked outside the modal dialog on the dimmed backdrop (NO visible change occurred)."],
            "receipts": ["[ack #1: dispatched] (screen remained unchanged; modal still open)"],
            "gt_action": "click",
            "gt_point_norm": rec.get("point_norm"),
            "gt_text": "dismiss_modal",
            "is_s3_interrupt": False,
            "extra_context": "Blocking modal overlay covering the workspace after a backdrop no-op click.",
        })
        added += 1

    s3_pool = [r for r in p2_kept if r["scenario"] == "s3" and r.get("meta", {}).get("is_s3_positive") and r["script_id"] not in used]
    for r in s3_pool:
        if added >= 10:
            break
        sc = p1_map[r["script_id"]]
        dur = float(r["duration_ms"])
        p_prev = IMG_DIR / f"b1_modal_s3_{added:02d}_prev.png"
        p_curr = IMG_DIR / f"b1_modal_s3_{added:02d}_curr.png"
        if not (p_prev.exists() and p_curr.exists()):
            t_modal = _darkest_ms(r["video_path"], dur)
            if not (_extract_png_file(r["video_path"], max(120.0, dur * 0.08), p_prev) and _extract_png_file(r["video_path"], t_modal, p_curr)):
                continue
        used.add(r["script_id"])
        probe.append({
            "sample_id": f"b1_modal_{added:02d}",
            "stratum": "b1_modal",
            "image_path": str(p_curr),
            "prev_image_path": str(p_prev),
            "goal": sc["goal"],
            "history": ["Started working on the task when an unexpected modal appeared."],
            "receipts": ["[ack #1: rejected: target_changed]"],
            "gt_action": "click",
            "gt_point_norm": None,
            "gt_text": "dismiss_modal",
            "is_s3_interrupt": True,
            "extra_context": f"Unexpected blocking modal ({str(r.get('meta',{}).get('s3_template_id') or 'alert').replace('_',' ')}) popped up mid-task.",
        })
        added += 1

    # 4. b1_guard_shift (10): S1 Guard rejection recovery
    s1_pool = [r for r in p2_kept if r["scenario"] == "s1" and any("rejected" in rc.get("status", "") for rc in r.get("receipts", [])) and r["script_id"] not in used]
    added = 0
    for r in s1_pool:
        if added >= 10:
            break
        sc = p1_map[r["script_id"]]
        steps = [s for s in sc.get("steps", []) if s.get("action_type") in ("click", "type", "select")]
        if not steps:
            continue
        rej = next(rc for rc in r["receipts"] if "rejected" in rc.get("status", ""))
        dur = float(r["duration_ms"])
        t_prev = max(120.0, float(rej.get("t_close_ms", dur * 0.4)) - 300.0)
        t_curr = max(t_prev + 200.0, min(dur - 150.0, float(rej.get("t_fresh_frame_ms", dur * 0.5)) + 150.0))
        p_prev = IMG_DIR / f"b1_shift_{added:02d}_prev.png"
        p_curr = IMG_DIR / f"b1_shift_{added:02d}_curr.png"
        if not (_extract_png_file(r["video_path"], t_prev, p_prev) and _extract_png_file(r["video_path"], t_curr, p_curr)):
            continue
        used.add(r["script_id"])
        st = steps[min(int(rej.get("step_idx", 0)), len(steps) - 1)]
        probe.append({
            "sample_id": f"b1_guard_shift_{added:02d}",
            "stratum": "b1_guard_shift",
            "image_path": str(p_curr),
            "prev_image_path": str(p_prev),
            "goal": sc["goal"],
            "history": [],
            "receipts": [f"[ack #{rej['seq']}: {rej['status']}] (layout shifted before click dispatch)"],
            "gt_action": st["action_type"],
            "gt_point_norm": st.get("point_norm"),
            "gt_text": st.get("text"),
            "is_s3_interrupt": False,
            "extra_context": "Pre-dispatch fresh-frame guard rejected the action because the UI shifted.",
        })
        added += 1

    # 5. jedi_refusal (10): real G2 Jedi refusal turns (skip slow ossfs2 lstat on full scan!)
    jedi_cands: list[dict[str, Any]] = []
    with (JEDI_DIR / "tier_b_jedi.jsonl").open() as f:
        for line in f:
            d = json.loads(line)
            if not d.get("is_refusal") and not d.get("has_refusal"):
                continue
            msgs = d.get("messages") or []
            for ti in range(len(msgs) - 1):
                if msgs[ti]["role"] == "user" and msgs[ti + 1]["role"] == "assistant" and '"refuse"' in msgs[ti + 1]["content"]:
                    q = re.sub(r"<\|vision_start\|>|<\|image_pad\|>|<\|vision_end\|>", "", msgs[ti]["content"]).strip()
                    if len(q) > 10:
                        jedi_cands.append({
                            "id": d["id"],
                            "image_path": os.path.normpath(str(JEDI_DIR / d["image_path"])),
                            "goal": q,
                            "subset": d.get("subset", "jedi"),
                        })
                    break
            if len(jedi_cands) >= 400:
                break
    rng.shuffle(jedi_cands)
    jc_kept = [jc for jc in jedi_cands if len(jc["goal"]) > 10 and os.path.exists(jc["image_path"])][:10]
    for i, jc in enumerate(jc_kept):
        probe.append({
            "sample_id": f"jedi_refusal_{i:02d}",
            "stratum": "jedi_refusal",
            "image_path": jc["image_path"],
            "prev_image_path": None,
            "goal": jc["goal"],
            "history": [],
            "receipts": [],
            "gt_action": "refuse",
            "gt_point_norm": None,
            "gt_text": "target_not_found",
            "is_s3_interrupt": False,
            "extra_context": f"Desktop grounding check (subset={jc['subset']}). If the requested element is genuinely absent from the screen, refuse with action='refuse'.",
        })

    # 6. agentnet_hard (10): real cross-OS AgentNet click steps (avoid ossfs2 lstat on full scan!)
    an_cands: list[dict[str, Any]] = []
    with (AGENTNET_DIR / "bucket3_agentnet_full270k.jsonl").open() as f:
        for line in f:
            d = json.loads(line)
            msgs = d.get("messages") or []
            if len(msgs) < 2:
                continue
            asst = msgs[1]["content"]
            m = re.search(r'"coordinate"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]', asst)
            if '"click"' not in asst or not m:
                continue
            q = re.sub(r"<\|vision_start\|>|<\|image_pad\|>|<\|vision_end\|>", "", msgs[0]["content"]).strip()
            if len(q) >= 40:
                pt = [round(int(m.group(1)) / 1000.0, 4), round(int(m.group(2)) / 1000.0, 4)]
                an_cands.append({
                    "id": d["id"],
                    "image_path": os.path.normpath(str(AGENTNET_DIR / d["image_path"])),
                    "goal": q,
                    "os": d.get("os_platform", "desktop"),
                    "pt": pt,
                })
            if len(an_cands) >= 400:
                break
    rng.shuffle(an_cands)
    an_kept: list[dict[str, Any]] = []
    for ac in an_cands:
        if os.path.exists(ac["image_path"]):
            an_kept.append(ac)
        if len(an_kept) >= 10:
            break
    for i, ac in enumerate(an_kept):
        probe.append({
            "sample_id": f"agentnet_hard_{i:02d}",
            "stratum": "agentnet_hard",
            "image_path": ac["image_path"],
            "prev_image_path": None,
            "goal": ac["goal"],
            "history": [],
            "receipts": [],
            "gt_action": "click",
            "gt_point_norm": ac["pt"],
            "gt_text": None,
            "is_s3_interrupt": False,
            "extra_context": f"Cross-OS desktop task ({ac['os']}).",
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PROBE_JSONL.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in probe) + "\n", encoding="utf-8")
    print(f"[build-probe] wrote {len(probe)} samples -> {PROBE_JSONL} | strata={dict(Counter(x['stratum'] for x in probe))}")
    return probe


def _img_data_url(path: str, max_w: int = 1024) -> str:
    img = Image.open(path).convert("RGB")
    if img.width > max_w:
        nh = int(round(img.height * (max_w / img.width)))
        img = img.resize((max_w, nh), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _run_sol_unconstrained() -> None:
    from transformers import AutoTokenizer
    from skydive.teacher import MuzeTeacherClient

    tok = AutoTokenizer.from_pretrained(TOK_PATH, trust_remote_code=True)
    rows = [json.loads(l) for l in PROBE_JSONL.open() if l.strip()]

    client = MuzeTeacherClient(
        cache_path=os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "raw/muze_cache/entries"),
        max_retries=8,
        base_backoff_s=1.0,
        timeout_s=120.0,
        trust_env_proxy=False,
    )

    def _one(it: dict[str, Any]) -> dict[str, Any]:
        sys_p = (
            "You are a desktop GUI agent. Given the screenshot(s), goal, history, and execution receipts, "
            "think naturally before acting, then decide the next action.\n"
            "Output JSON: {\"think\": \"...\", \"action\": \"click|type|select|refuse\", "
            "\"coordinate_norm_1000\": [x, y] or null, \"text\": \"...\" or null}.\n"
            "Do NOT constrain your reasoning length — write however much thinking you genuinely need."
        )
        u_txt = (
            f"Goal: {it['goal']}\n"
            f"History: {it['history'] or ['(start)']}\n"
            f"Receipts: {it['receipts'] or ['(none)']}\n"
            f"Context: {it['extra_context']}\n"
            "If the requested target is not present on the screen, use action='refuse'."
        )
        content: list[dict[str, Any]] = [{"type": "text", "text": u_txt}]
        if it.get("prev_image_path"):
            content.append({"type": "text", "text": "Earlier screenshot:"})
            content.append({"type": "image_url", "image_url": {"url": _img_data_url(it["prev_image_path"])}})
            content.append({"type": "text", "text": "Current screenshot:"})
        content.append({"type": "image_url", "image_url": {"url": _img_data_url(it["image_path"])}})

        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": content}]
        t0 = time.monotonic()
        raw_rc = ""
        try:
            resp = client.chat_sync(msgs, temperature=0.0, max_tokens=1600, reasoning_effort="high", cache_namespace="probe60_sol_unconstrained_v1")
            raw_text = resp.text or ""
            raw_rc = str((resp.raw or {}).get("choices", [{}])[0].get("message", {}).get("reasoning_content") or "")
            # parse JSON
            m = re.search(r"\{.*\}", raw_text, re.DOTALL)
            parsed = json.loads(m.group(0)) if m else {"think": raw_text, "action": "unknown"}
        except Exception as e:
            return {"sample_id": it["sample_id"], "stratum": it["stratum"], "error": str(e)[:180], "qwen_toks": 0}
        think = str(parsed.get("think") or "").strip()
        qtoks = len(tok.encode(think, add_special_tokens=False))
        rc_toks = len(tok.encode(raw_rc, add_special_tokens=False)) if raw_rc else 0
        words = len(think.split())
        pred_act = str(parsed.get("action") or "").lower()
        pred_pt = parsed.get("coordinate_norm_1000")
        dist = None
        acc = None
        if it["gt_action"] == "refuse":
            acc = (pred_act == "refuse")
        elif it["gt_point_norm"] and isinstance(pred_pt, list) and len(pred_pt) == 2:
            px, py = float(pred_pt[0]) / 1000.0, float(pred_pt[1]) / 1000.0
            gx, gy = float(it["gt_point_norm"][0]), float(it["gt_point_norm"][1])
            dist = round(((px - gx) ** 2 + (py - gy) ** 2) ** 0.5, 4)
            acc = (dist <= 0.12)
        elif it["gt_text"] == "dismiss_modal":
            acc = (pred_act == "click")
        return {
            "sample_id": it["sample_id"],
            "stratum": it["stratum"],
            "qwen_toks": qtoks,
            "native_rc_toks": rc_toks,
            "words": words,
            "pred_action": pred_act,
            "gt_action": it["gt_action"],
            "dist": dist,
            "acc": acc,
            "latency_s": round(time.monotonic() - t0, 2),
            "think": think,
            "native_rc_head": raw_rc[:200],
        }

    out_rows: list[dict[str, Any]] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for r in ex.map(_one, rows):
                out_rows.append(r)
    finally:
        cost = client.cost_summary()
        client.close()

    # Aggregate per stratum
    strata = ["b1_easy", "b1_medium", "b1_modal", "b1_guard_shift", "jedi_refusal", "agentnet_hard"]
    summary: dict[str, Any] = {"model": f"{os.environ.get('MUZE_MODEL', 'gpt-4o')} (high, unconstrained)", "cost": cost, "strata": {}}
    print("\n=== UNCONSTRAINED teacher-model (high) EMPIRICAL DISTRIBUTION (Qwen3.5-4B tokens) ===")
    for st in strata:
        sub = [r for r in out_rows if r["stratum"] == st and "error" not in r]
        toks = [r["qwen_toks"] for r in sub]
        wds = [r["words"] for r in sub]
        rc_t = [r["native_rc_toks"] for r in sub if r["native_rc_toks"] > 0]
        accs = [r["acc"] for r in sub if r["acc"] is not None]
        if not toks:
            continue
        stat = {
            "n": len(sub),
            "min": int(min(toks)),
            "p25": round(float(np.percentile(toks, 25)), 1),
            "p50": round(float(np.percentile(toks, 50)), 1),
            "p75": round(float(np.percentile(toks, 75)), 1),
            "p90": round(float(np.percentile(toks, 90)), 1),
            "max": int(max(toks)),
            "words_p50": round(float(np.percentile(wds, 50)), 1),
            "native_rc_present": len(rc_t),
            "acc": round(sum(1 for a in accs if a) / len(accs), 3) if accs else None,
        }
        summary["strata"][st] = stat
        print(f"  {st:16s} | n={stat['n']:2d} | tok min={stat['min']:3d} p25={stat['p25']:5.1f} p50={stat['p50']:5.1f} p75={stat['p75']:5.1f} p90={stat['p90']:5.1f} max={stat['max']:3d} | w_p50={stat['words_p50']:4.1f} | acc={stat['acc']} | native_rc={stat['native_rc_present']}")

    summary["samples"] = out_rows
    SOL_OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {SOL_OUT_JSON} | cost=${cost.get('estimated_cost_usd',0):.4f}")
    print("\n=== 1 VERBATIM EXAMPLE PER STRATUM ===")
    for st in strata:
        ex = next((r for r in out_rows if r["stratum"] == st and "error" not in r), None)
        if ex:
            print(f"[{st} | {ex['qwen_toks']} tok | {ex['words']}w | act={ex['pred_action']} acc={ex['acc']}] {ex['think']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--run-sol", action="store_true")
    args = ap.parse_args()
    if args.build_only or not PROBE_JSONL.exists():
        _build_probe_60()
    if args.run_sol:
        _run_sol_unconstrained()


if __name__ == "__main__":
    main()
