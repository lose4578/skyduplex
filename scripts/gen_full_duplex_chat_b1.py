#!/usr/bin/env python3
"""Pack B (`b1_interactive_chat`, `#542`): Bilingual 50% ZH / 50% EN streaming episodes on repaired B1 videos.

100% Native `Qwen/Qwen4-35B-A3B-FP8` Local Generation ($0 API cost, ZERO `teacher-model`, ZERO simulator rerender!).
Builds directly on `*_p03_repaired.jsonl` Bucket 1 videos:
  - `B1` (`b1_completion_narration`, ~1,500): multi-step episodes adding natural ZH/EN `<|say|>` summary
    after the final settled action + `<|sleep|>` on a strictly later visual tick (0 `<|act|>`!).
  - `B2a` (`b2_pure_qa`, ~750): live mid-task user question answered in `<|say|>` strictly from visible
    pixels on the mid-episode screenshot (0 `<|act|>`! Anti-trigger-happy!).
  - `B2b_abort` (`b2_abort`, ~375): live mid-task user abort/cancel acknowledged in `<|say|>` + `<|sleep|>`
    on a strictly later visual tick (0 `<|act|>`!).
  - `B2b_pivot` (`b2_pivot_act`, ~375): live mid-task user redirect/confirm answered with `<|say|>`
    followed on a strictly later visual tick by a GT-bbox-verified `<|act|>` (dist<=0.05 / bbox pad=0.015).

STRICT Dual Native-Only Exports (`#453`):
  - `b1_interactive_chat_qwen4_4tier_native.jsonl`: all 4 native effort tiers (`low 50% / high 30% /
    xhigh 10% hard-only / off 10%`), exact `encoding_qwen4.py` header + tight `<think>...</think>`.
  - `b1_interactive_chat_qwen35_low_native.jsonl`: ONLY `low` + `off`, `reasoning_effort=None`,
    ZERO `Reasoning effort is set to ...` header, native Qwen3.5 `<think>\\n...\\n</think>\\n\\n`.

STRICT Zero-Poison Invariants:
  - 0 `eval_apps` (`file_manager`, `code_review`), 0 `eval_modals`, 0 `probe_60` overlap.
  - 0 DOM/CSS/selector/API/numeric-coord leaks in `<think>` OR `<|say|>`.
  - 0 `<|act|>` on `B1`, `B2a`, `B2b_abort` turns.
  - Strictly distinct visual ticks between `<|say|>`, `<|sleep|>`, and `<|act|>` (`>= 100ms` separation ->
    0 `N1`/Blocker-`B` multi-decision ticks!).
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from skydive.farm.apps.registry import EVAL_MODAL_TEMPLATES
from skydive.teacher.deep_think_prompts import FORBIDDEN_BOILERPLATE_RE

MODEL_PATH = os.path.join(os.environ.get("SKY_OSS_CKPT", "./checkpoints"), "models/Qwen4-35B-A3B-FP8")
B1_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket1_farm"
OUT_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/full_duplex_chat_pack_v1/b1_interactive_chat"
PROBE_60_JSONL = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/deep_think_pack_v1/probe_60.jsonl"

EVAL_APPS = {"file_manager", "code_review"}
EVAL_MODALS = {t.template_id for t in EVAL_MODAL_TEMPLATES}
HARD_STRATA = {"b2_pivot_act", "b2_abort"}

PACK_SOURCES = [
    ("batch0_1500", B1_ROOT / "batch0_1500" / "phase2_renders_p03_repaired.jsonl", B1_ROOT / "batch0_1500" / "phase1_scripts.jsonl"),
    ("tier_a_extra_4500", B1_ROOT / "tier_a_extra_4500" / "phase2_renders_p03_repaired.jsonl", B1_ROOT / "tier_a_extra_4500" / "phase1_scripts.jsonl"),
    ("tier_a_recovery_pack", B1_ROOT / "tier_a_recovery_pack" / "recovery_renders_p03_repaired.jsonl", B1_ROOT / "tier_a_recovery_pack" / "recovery_scripts.jsonl"),
]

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
SAY_RE = re.compile(r"<\|say\|>\s*(.*?)\s*<\|/say\|>", re.DOTALL)
ACT_FORBIDDEN_RE = re.compile(r"(<\|act\|>|<\|/act\|>|<tool_call>|\{\s*\"action\")", re.DOTALL | re.IGNORECASE)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
JSON_OBJ_RE = re.compile(r"\{[^{}]*\"action\"[^{}]*\}", re.DOTALL)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

APP_DISPLAY = {
    "crm": ("CRM 客户管理后台", "CRM Admin Dashboard"),
    "kanban": ("任务看板", "Issue Tracker / Kanban Board"),
    "workspace": ("邮件与日历工作台", "Webmail & Calendar Workspace"),
    "commerce_docs": ("电商与文档应用", "E-Commerce & Docs App"),
}

B2A_QA_ZH = [
    "等等，先别点——告诉我现在页面上显示的主要内容是什么？",
    "先停一下，当前界面里选中或打开的是哪个条目？",
    "问一下，你刚才操作之后页面状态有变化吗？简短说一下你现在看到的。",
    "等下，先别继续操作，帮我看一眼屏幕上最上面的标题或提示是什么？",
    "先回答我一下：当前页面有哪些主要按钮或区域？不用点击。",
    "停一下，现在界面里显示的数据或表单内容是什么？简短告诉我。",
]
B2A_QA_EN = [
    "Hold on, don't click anything yet — what main content is currently visible on screen?",
    "Wait a second, which item or panel appears open or active right now?",
    "Quick question — what changed on screen after your last step? Briefly describe what you see.",
    "Pause for a moment and tell me the top heading, tab, or status message shown right now.",
    "Before continuing, list the main visible buttons or sections here without clicking.",
    "Hold up, what data or form fields are currently visible on the page? Give a brief summary.",
]

B2B_ABORT_ZH = [
    "算了，先别继续了，停在这里就好，不要提交。",
    "等等，我改主意了，取消这个任务，直接停止操作吧。",
    "先中止一下，这个不用做了，停在当前页面就行。",
    "不好意思，不需要继续了，帮我停下来别再点任何东西。",
    "行了，先到此为止吧，不用完成剩下的步骤了。",
]
B2B_ABORT_EN = [
    "Never mind, stop right here and don't submit or click anything else.",
    "Hold on, I changed my mind — cancel this task and pause on the current screen.",
    "Actually, let's abort this for now. Leave the page as it is and stop.",
    "Sorry, no need to continue. Just acknowledge and stop here without taking more actions.",
    "That's enough for now — drop the remaining steps and go idle.",
]

B2B_PIVOT_ZH = [
    "等等，确认一下——接下来直接帮我操作“{label}”吧，先简短跟我说一声再执行。",
    "先别犹豫，你现在看到“{label}”了吗？回复我确认一下，然后马上执行这一步。",
    "改一下指令，优先处理“{label}”，先用一句话回应我再动手。",
]
B2B_PIVOT_EN = [
    "Hold on, confirm briefly and go ahead with \"{label}\" right now.",
    "Quick redirect — do you see \"{label}\"? Say a short confirmation, then execute that step.",
    "Wait, prioritize \"{label}\" next: give a one-line acknowledgment first, then act on it.",
]


def _norm_goal(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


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


def _load_probe_exclusions() -> tuple[set[str], set[str]]:
    sids: set[str] = set()
    goals: set[str] = set()
    if not PROBE_60_JSONL.exists():
        return sids, goals
    for line in PROBE_60_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            if d.get("script_id"):
                sids.add(str(d["script_id"]))
            if str(d.get("stratum") or "").startswith("b1_") and d.get("goal"):
                goals.add(_norm_goal(d["goal"]))
        except Exception:
            pass
    return sids, goals


def _clean_step_label(st: dict[str, Any]) -> str:
    for k in ("name", "label"):
        val = str(st.get(k) or "").strip()
        if val and not val.startswith("[") and "data-testid" not in val and len(val) <= 64:
            return val
    at = str(st.get("action_type") or "").strip().lower()
    txt = str(st.get("text") or "").strip()
    if at == "type" and txt:
        return f"input '{txt[:32]}'"
    if at == "select" and txt:
        return f"select '{txt[:32]}'"
    return at or "next control"


def _step_summary_text(steps: list[dict[str, Any]], max_steps: int = 5) -> str:
    parts: list[str] = []
    for i, st in enumerate(steps[:max_steps]):
        at = str(st.get("action_type") or "click").strip().lower()
        lbl = _clean_step_label(st)
        txt = str(st.get("text") or "").strip()
        if at == "type" and txt:
            parts.append(f"{i+1}. typed \"{txt[:40]}\" into {lbl}")
        elif at == "select" and txt:
            parts.append(f"{i+1}. selected \"{txt[:40]}\" in {lbl}")
        else:
            parts.append(f"{i+1}. {at} {lbl}")
    return "; ".join(parts)


def _step_bbox_norm(st: dict[str, Any]) -> dict[str, float] | None:
    bb = st.get("bbox_norm")
    if isinstance(bb, dict) and all(k in bb for k in ("x1", "y1", "x2", "y2")):
        return {k: round(float(bb[k]), 5) for k in ("x1", "y1", "x2", "y2")}
    pt = st.get("point_norm")
    if isinstance(pt, (list, tuple)) and len(pt) == 2:
        x, y = float(pt[0]), float(pt[1])
        return {"x1": round(max(0.0, x - 0.03), 5), "y1": round(max(0.0, y - 0.025), 5), "x2": round(min(1.0, x + 0.03), 5), "y2": round(min(1.0, y + 0.025), 5)}
    return None


def build_candidates(
    out_manifest: Path,
    *,
    n_b1: int = 1650,
    n_b2a: int = 850,
    n_b2b_abort: int = 430,
    n_b2b_pivot: int = 430,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build balanced bilingual (50% ZH / 50% EN) Pack B candidate pool from repaired B1 videos."""
    rng = random.Random(f"pack_b:{seed}")
    probe_sids, probe_goals = _load_probe_exclusions()

    scripts_by_id: dict[str, dict[str, Any]] = {}
    for _, _, sp in PACK_SOURCES:
        if not sp.exists():
            continue
        with sp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                sc = json.loads(line)
                sid = str(sc.get("script_id") or "")
                if sid:
                    scripts_by_id[sid] = sc

    pool_b1: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pool_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pool_piv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_base_b1: set[str] = set()
    seen_base_mid: set[str] = set()
    seen_base_piv: set[str] = set()
    dropped_probe = 0
    dropped_eval = 0

    for pack_name, rp, _ in PACK_SOURCES:
        if not rp.exists():
            continue
        with rp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if not rec.get("kept", True) or not rec.get("checker_passed", True):
                    continue
                app_id = str(rec.get("app_id") or "")
                meta = rec.get("meta") or {}
                if app_id in EVAL_APPS or bool(meta.get("eval_only")):
                    dropped_eval += 1
                    continue
                if str(meta.get("s3_template_id") or "") in EVAL_MODALS:
                    dropped_eval += 1
                    continue
                sid = str(rec.get("script_id") or "")
                sc = scripts_by_id.get(sid)
                if not sc:
                    continue
                if bool(sc.get("eval_only")):
                    dropped_eval += 1
                    continue
                goal = str(sc.get("goal") or "").strip()
                if not goal:
                    continue
                if sid in probe_sids or _norm_goal(goal) in probe_goals:
                    dropped_probe += 1
                    continue
                vpath = str(rec.get("video_path") or "")
                if not vpath or not os.path.exists(vpath):
                    continue
                fts = rec.get("feasible_timings") or []
                recs = sorted(rec.get("receipts") or [], key=lambda r: (float(r.get("t_close_ms", 0.0)), int(r.get("seq", 0))))
                steps = sc.get("steps") or []
                dur_ms = float(rec.get("duration_ms") or 0.0)
                if len(fts) < 2 or len(steps) < 2 or len(recs) < 2 or dur_ms < 2200.0:
                    continue

                raw_vid = str(rec.get("variant_id") or "v0")
                vid = raw_vid if raw_vid.startswith(sid) else f"{sid}_{raw_vid}"
                final_settled = max(float(r.get("t_fresh_frame_ms", r.get("t_close_ms", 0.0))) for r in recs)
                comp_sleep = float(meta.get("completion_sleep_ms") or min(dur_ms - 80.0, final_settled + 200.0))
                say_ts = round(max(final_settled + 33.4, min(dur_ms - 180.0, comp_sleep)), 2)
                sleep_ts = round(min(dur_ms - 33.4, say_ts + 133.3), 2)
                if sleep_ts - say_ts >= 100.0 and say_ts < dur_ms - 120.0 and sid not in seen_base_b1:
                    seen_base_b1.add(sid)
                    pool_b1[app_id].append({
                        "base_id": f"pb1_{vid}",
                        "stratum": "b1_completion_narration",
                        "source_pack": pack_name,
                        "script_id": sid,
                        "variant_id": vid,
                        "app_id": app_id,
                        "scenario": str(rec.get("scenario") or ""),
                        "goal": goal,
                        "video_path": vpath,
                        "dur_ms": round(dur_ms, 2),
                        "prev_frame_ms": round(max(100.0, min(400.0, float(recs[0].get("t_close_ms", 500.0)) * 0.4)), 2),
                        "frame_ms": round(max(200.0, min(dur_ms - 120.0, say_ts - 33.4)), 2),
                        "say_timestamp_ms": say_ts,
                        "sleep_timestamp_ms": sleep_ts,
                        "act_timestamp_ms": None,
                        "steps_summary": _step_summary_text(steps),
                        "n_steps": len(steps),
                        "must_not_act": True,
                    })

                # Mid-task barge-in gap: strictly between step k fresh ack and step k+1 close
                best_gap = None
                for ft_i in range(1, len(fts)):
                    sidx = int(fts[ft_i].get("step_idx", ft_i))
                    prev_sidx = int(fts[ft_i - 1].get("step_idx", ft_i - 1))
                    prev_recs = [r for r in recs if int(r.get("step_idx", -1)) == prev_sidx]
                    next_recs = [r for r in recs if int(r.get("step_idx", -1)) == sidx]
                    if not prev_recs or not next_recs:
                        continue
                    t_lo = float(prev_recs[-1].get("t_fresh_frame_ms", 0.0))
                    t_hi = float(next_recs[0].get("t_close_ms", 0.0))
                    if (t_hi - t_lo) >= 350.0:
                        best_gap = (sidx, t_lo, t_hi, float(fts[ft_i].get("t_feasible_ms", t_hi - 33.4)))
                        break
                if best_gap is not None:
                    sidx, t_lo, t_hi, t_next_feas = best_gap
                    t_mid = round(t_lo + (t_hi - t_lo) * 0.45, 2)
                    if sid not in seen_base_mid:
                        seen_base_mid.add(sid)
                        pool_mid[app_id].append({
                            "base_id": f"pb2m_{vid}_s{sidx}",
                            "source_pack": pack_name,
                            "script_id": sid,
                            "variant_id": vid,
                            "app_id": app_id,
                            "scenario": str(rec.get("scenario") or ""),
                            "goal": goal,
                            "video_path": vpath,
                            "dur_ms": round(dur_ms, 2),
                            "step_idx": sidx,
                            "prev_frame_ms": None,
                            "frame_ms": t_mid,
                            "say_timestamp_ms": round(t_mid + 66.7, 2),
                            "sleep_timestamp_ms": round(min(dur_ms - 33.4, t_mid + 200.0), 2),
                            "act_timestamp_ms": None,
                            "steps_summary": _step_summary_text(steps[:sidx]),
                            "n_steps": len(steps),
                            "must_not_act": True,
                        })
                    # Pivot-with-act candidate if step sidx has a clean click/type/select target + point_norm
                    if sidx < len(steps) and sid not in seen_base_piv:
                        st_nxt = steps[sidx]
                        act_t = str(st_nxt.get("action_type") or "").strip().lower()
                        pt = st_nxt.get("point_norm")
                        if act_t in ("click", "type", "select") and isinstance(pt, (list, tuple)) and len(pt) == 2:
                            say_p = round(t_mid + 66.7, 2)
                            act_p = round(max(say_p + 133.3, t_next_feas), 2)
                            seen_base_piv.add(sid)
                            pool_piv[app_id].append({
                                "base_id": f"pb2p_{vid}_s{sidx}",
                                "stratum": "b2_pivot_act",
                                "source_pack": pack_name,
                                "script_id": sid,
                                "variant_id": vid,
                                "app_id": app_id,
                                "scenario": str(rec.get("scenario") or ""),
                                "goal": goal,
                                "video_path": vpath,
                                "dur_ms": round(dur_ms, 2),
                                "step_idx": sidx,
                                "prev_frame_ms": None,
                                "frame_ms": t_mid,
                                "say_timestamp_ms": say_p,
                                "sleep_timestamp_ms": None,
                                "act_timestamp_ms": act_p,
                                "target_label": _clean_step_label(st_nxt),
                                "gt_action": act_t,
                                "gt_point_norm": [round(float(pt[0]), 5), round(float(pt[1]), 5)],
                                "gt_bbox_norm": _step_bbox_norm(st_nxt),
                                "gt_text": str(st_nxt.get("text") or ""),
                                "steps_summary": _step_summary_text(steps[:sidx]),
                                "n_steps": len(steps),
                                "must_not_act": False,
                            })

    def _sample_balanced(by_app: dict[str, list[dict[str, Any]]], target_n: int, tag: str) -> list[dict[str, Any]]:
        apps = sorted(by_app.keys())
        for a in apps:
            rng.shuffle(by_app[a])
        picked: list[dict[str, Any]] = []
        idx_map = {a: 0 for a in apps}
        while len(picked) < target_n:
            progressed = False
            for a in apps:
                if len(picked) >= target_n:
                    break
                if idx_map[a] < len(by_app[a]):
                    picked.append(dict(by_app[a][idx_map[a]]))
                    idx_map[a] += 1
                    progressed = True
            if not progressed:
                break
        if len(picked) < target_n:
            print(f"[pack-b] warning: {tag} requested {target_n}, available {len(picked)}", flush=True)
        return picked

    picked_b1 = _sample_balanced(pool_b1, n_b1, "b1_completion_narration")
    # Split pool_mid cleanly between B2a pure QA and B2b abort (disjoint script_ids!)
    picked_mid_all = _sample_balanced(pool_mid, n_b2a + n_b2b_abort, "b2_mid")
    picked_b2a = picked_mid_all[:n_b2a]
    picked_b2b_abort = picked_mid_all[n_b2a : n_b2a + n_b2b_abort]
    picked_b2b_pivot = _sample_balanced(pool_piv, n_b2b_pivot, "b2_pivot_act")

    for i, c in enumerate(picked_b1):
        c["lang"] = "zh" if (i % 2 == 0) else "en"
        c["user_prompt"] = (
            f"任务“{c['goal']}”刚执行完毕。请结合最后截图，用1–2句自然中文向用户简短总结实际完成的结果（不要提及坐标、代码或选择器，不要输出任何动作）。"
            if c["lang"] == "zh"
            else f"The task \"{c['goal']}\" just finished. Based on the final screenshot, give the user a natural 1–2 sentence English summary of what was completed (no coordinates, code, or selectors, and no action)."
        )

    for i, c in enumerate(picked_b2a):
        c["stratum"] = "b2_pure_qa"
        c["lang"] = "zh" if (i % 2 == 0) else "en"
        q_list = B2A_QA_ZH if c["lang"] == "zh" else B2A_QA_EN
        c["user_prompt"] = q_list[i % len(q_list)]

    for i, c in enumerate(picked_b2b_abort):
        c["stratum"] = "b2_abort"
        c["lang"] = "zh" if (i % 2 == 0) else "en"
        a_list = B2B_ABORT_ZH if c["lang"] == "zh" else B2B_ABORT_EN
        c["user_prompt"] = a_list[i % len(a_list)]

    for i, c in enumerate(picked_b2b_pivot):
        c["lang"] = "zh" if (i % 2 == 0) else "en"
        p_list = B2B_PIVOT_ZH if c["lang"] == "zh" else B2B_PIVOT_EN
        c["user_prompt"] = p_list[i % len(p_list)].format(label=c["target_label"])

    all_cands = picked_b1 + picked_b2a + picked_b2b_abort + picked_b2b_pivot
    rng.shuffle(all_cands)

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in all_cands) + ("\n" if all_cands else ""),
        encoding="utf-8",
    )
    print(
        f"[pack-b] built {len(all_cands)} candidates -> {out_manifest} | "
        f"strata={dict(Counter(x['stratum'] for x in all_cands))} | "
        f"lang={dict(Counter(x['lang'] for x in all_cands))} | "
        f"apps={dict(Counter(x['app_id'] for x in all_cands))} | "
        f"dropped_eval={dropped_eval} dropped_probe={dropped_probe}",
        flush=True,
    )
    return all_cands


def _assign_efforts(cands: list[dict[str, Any]], seed: int = 42) -> list[dict[str, Any]]:
    """Exact `#453`/`#542` mix: `low=50%`, `high=30%`, `xhigh=10%` (hard strata ONLY), `off=10%`."""
    rng = random.Random(f"pack_b_eff:{seed}")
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


def _build_system_prompt(item: dict[str, Any]) -> str:
    if item["stratum"] == "b2_pivot_act":
        return (
            "You are Skydive, a real-time full-duplex desktop GUI agent. "
            "Respond naturally to the user's mid-task instruction using ONLY what is visible on screen. "
            "Think briefly in first person about what you see and what to do next (never repeat these rules or write numeric coordinates/selectors). "
            "First write ONE concise spoken confirmation sentence in plain text (same language as user: Chinese or English), "
            "then on the next line output the single next action as "
            '<tool_call>{"action": "click|type|select", "coordinate": [x, y], "text": "..."}</tool_call> '
            "with coordinates normalized to [0, 1000] integers."
        )
    return (
        "You are Skydive, a real-time full-duplex desktop GUI agent. "
        "Think briefly in first person about what is visible on screen (never repeat system rules or mention formatting/coordinates/selectors). "
        "Then reply directly to the user in plain natural spoken text (1–2 sentences, SAME language as the user: Chinese or English). "
        "Do NOT output any <|act|>, <tool_call>, or action JSON."
    )


def _build_user_text(item: dict[str, Any]) -> str:
    app_zh, app_en = APP_DISPLAY.get(item["app_id"], (item["app_id"], item["app_id"]))
    app_lbl = app_zh if item["lang"] == "zh" else app_en
    hist = item.get("steps_summary") or "(none yet)"
    if item["stratum"] == "b1_completion_narration":
        return (
            f"App: {app_lbl}\n"
            f"Original goal: {item['goal']}\n"
            f"Completed steps summary: {hist}\n"
            f"User message: {item['user_prompt']}"
        )
    return (
        f"App: {app_lbl}\n"
        f"Ongoing goal (interrupted mid-task): {item['goal']}\n"
        f"Steps completed so far: {hist}\n"
        f"Live user interrupt: {item['user_prompt']}"
    )


def _split_think_and_answer(raw_gen: str, prefilled_open: bool, prefilled_closed: bool) -> tuple[str, str, bool]:
    # Strip ALL trailing special/EOS/pad tokens emitted by batched generation (`<|im_end|>`, `<|endoftext|>`, `<|pad|>`)
    cleaned = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>|<\|pad\|>|\s)+$", "", raw_gen)
    # Also truncate at the very first `<|im_end|>` / `<|endoftext|>` in case batch decoding continued past EOS
    for eos_tok in ("<|im_end|>", "<|endoftext|>"):
        if eos_tok in cleaned:
            cleaned = cleaned.split(eos_tok, 1)[0]
    cleaned = cleaned.strip()
    if prefilled_closed:
        return ("", cleaned, False)
    if "</think>" not in cleaned:
        return (cleaned, "", True)
    pre, post = cleaned.split("</think>", 1)
    if prefilled_open:
        pre = re.sub(r"^\s*<think>", "", pre)
    return (pre.strip(), post.strip(), False)


def _lang_ok(text: str, lang: str) -> bool:
    cjk = len(CJK_RE.findall(text))
    if lang == "zh":
        return cjk >= 4
    # EN allows occasional brand names but should be predominantly Latin
    return len(text.strip()) >= 8 and cjk <= 3


def _point_matches_gt(pred_xy: list[float] | tuple[float, float], item: dict[str, Any]) -> tuple[bool, float]:
    px = float(pred_xy[0]) / 1000.0 if max(abs(float(pred_xy[0])), abs(float(pred_xy[1]))) > 1.5 else float(pred_xy[0])
    py = float(pred_xy[1]) / 1000.0 if max(abs(float(pred_xy[0])), abs(float(pred_xy[1]))) > 1.5 else float(pred_xy[1])
    gt_pt = item.get("gt_point_norm") or [0.5, 0.5]
    dist = math.hypot(px - float(gt_pt[0]), py - float(gt_pt[1]))
    bb = item.get("gt_bbox_norm")
    if isinstance(bb, dict) and all(k in bb for k in ("x1", "y1", "x2", "y2")):
        pad = 0.015
        if (float(bb["x1"]) - pad) <= px <= (float(bb["x2"]) + pad) and (float(bb["y1"]) - pad) <= py <= (float(bb["y2"]) + pad):
            return True, dist
    return (dist <= 0.05), dist


def verify_pack_b_rollout(raw_gen: str, item: dict[str, Any], effort: str) -> tuple[bool, str, str, dict[str, Any] | None, str]:
    """Verify one Pack B generation strictly against language, leak, no-act, and GT-bbox rules.

    Accepts either `<|say|>...</|say|>` or clean plain natural spoken text (since Qwen4's native
    tokenizer does not define `<|say|>` as a special token), normalizing into clean `say_text`
    for downstream `<|say|>...</|say|>` formatting.
    """
    think_text, answer_text, truncated = _split_think_and_answer(
        raw_gen,
        prefilled_open=(effort != "off"),
        prefilled_closed=(effort == "off"),
    )
    if truncated:
        return False, think_text, "", None, "truncated_in_think"

    if think_text:
        if TRUE_DOM_LEAK_RE.search(think_text):
            return False, think_text, "", None, "dom_leak_think"
        if FORBIDDEN_BOILERPLATE_RE.search(think_text):
            return False, think_text, "", None, "boilerplate_think"

    if item["must_not_act"]:
        if ACT_FORBIDDEN_RE.search(answer_text):
            return False, think_text, "", None, "forbidden_act_on_chat_turn"
        m_say = SAY_RE.search(answer_text)
        say_text = (m_say.group(1) if m_say else answer_text).strip()
        say_text = re.sub(r"</?(?:say|\|say\|)>", "", say_text).strip()
        if len(say_text) < 6 or len(say_text) > 420:
            return False, think_text, say_text, None, "bad_say_len"
        if TRUE_DOM_LEAK_RE.search(say_text):
            return False, think_text, say_text, None, "dom_leak_say"
        if not _lang_ok(say_text, item["lang"]):
            return False, think_text, say_text, None, f"lang_mismatch:{item['lang']}"
        return True, think_text, say_text, None, "ok"

    # B2b_pivot: require spoken confirmation BEFORE GT-bbox-verified action!
    m_act = TOOL_CALL_RE.search(answer_text) or JSON_OBJ_RE.search(answer_text)
    if not m_act:
        return False, think_text, "", None, "missing_pivot_act"
    head = answer_text[: m_act.start()].strip()
    m_say = SAY_RE.search(head)
    say_text = (m_say.group(1) if m_say else head).strip()
    say_text = re.sub(r"</?(?:say|\|say\|)>", "", say_text).strip()
    if len(say_text) < 6 or len(say_text) > 420:
        return False, think_text, say_text, None, "missing_say"
    if TRUE_DOM_LEAK_RE.search(say_text):
        return False, think_text, say_text, None, "dom_leak_say"
    if ACT_FORBIDDEN_RE.search(say_text):
        return False, think_text, say_text, None, "act_inside_say"
    if not _lang_ok(say_text, item["lang"]):
        return False, think_text, say_text, None, f"lang_mismatch:{item['lang']}"
    try:
        act_obj = json.loads(m_act.group(1) if m_act.re is TOOL_CALL_RE else m_act.group(0))
    except Exception:
        return False, think_text, say_text, None, "bad_json"
    pred_act = str(act_obj.get("action") or "").strip().lower()
    gt_act = str(item.get("gt_action") or "").strip().lower()
    if pred_act != gt_act:
        return False, think_text, say_text, act_obj, f"action_mismatch:{pred_act}!={gt_act}"
    coord = act_obj.get("coordinate")
    if not (isinstance(coord, list) and len(coord) == 2):
        return False, think_text, say_text, act_obj, "missing_coord"
    ok_pt, dist = _point_matches_gt(coord, item)
    if not ok_pt:
        return False, think_text, say_text, act_obj, f"outside_gt_bbox:{dist:.3f}"
    return True, think_text, say_text, act_obj, "ok"


def _render_pivot_act_tag(act_obj: dict[str, Any]) -> str:
    """Render GT-verified pivot action via canonical `ActionStep.render_action_text()` (100% `parse_action_text` valid)."""
    from skydive.protocol.ir import ActionStep, ActionType, CoordConfig, parse_action_text

    pred_act = str(act_obj.get("action") or "click").strip().lower()
    coord = act_obj.get("coordinate") or [500, 500]
    x = max(0.0, min(1.0, float(coord[0]) / 1000.0 if max(abs(float(coord[0])), abs(float(coord[1]))) > 1.5 else float(coord[0])))
    y = max(0.0, min(1.0, float(coord[1]) / 1000.0 if max(abs(float(coord[0])), abs(float(coord[1]))) > 1.5 else float(coord[1])))
    txt = str(act_obj.get("text") or "")
    if pred_act == "type":
        st = ActionStep(action_type=ActionType.CLICK_AND_TYPE.value, width=1280, height=704, x=x, y=y, params={"text": txt})
    elif pred_act == "select":
        st = ActionStep(action_type=ActionType.SELECT.value, width=1280, height=704, x=x, y=y, params={"value": txt})
    else:
        st = ActionStep(action_type=ActionType.CLICK.value, width=1280, height=704, x=x, y=y)
    rendered = st.render_action_text(CoordConfig(), wrap_tags=True)
    parse_action_text(rendered)
    return rendered


def _build_static_messages_row(r: dict[str, Any], img_dir: Path, *, family: str) -> dict[str, Any] | None:
    """Build exact `extract_static_jsonl_to_cache` (`full_duplex_chat_pack_v1`) compatible row."""
    bid = r["base_id"]
    sub = bid[-2:]
    curr_p = img_dir / sub / f"{bid}_curr.png"
    prev_p = img_dir / sub / f"{bid}_prev.png"
    has_prev = (r.get("prev_frame_ms") is not None) and prev_p.is_file()
    if not curr_p.is_file():
        return None

    eff = r.get("reasoning_effort") if family == "qwen4" else None
    t_txt = re.sub(r"</?think>", "", str(r.get("think_text") or "")).strip()
    if family == "qwen4" and eff == "off":
        t_txt = ""
    say_txt = re.sub(r"</?(?:say|\|say\|)>", "", str(r.get("say_text") or "")).strip()
    for eos_tok in ("<|im_end|>", "<|endoftext|>", "<|pad|>"):
        if eos_tok in say_txt:
            say_txt = say_txt.split(eos_tok, 1)[0].strip()
    if len(say_txt) < 4:
        return None

    ph = "<|vision_start|><|image_pad|><|vision_end|>"
    u_txt = _build_user_text(r)
    if has_prev:
        u_content = f"Initial screenshot:\n{ph}\nCurrent screenshot:\n{ph}\n{u_txt}"
        imgs = [str(prev_p), str(curr_p)]
    else:
        u_content = f"{ph}\n{u_txt}"
        imgs = [str(curr_p)]

    if family == "qwen4":
        a1_think = f"<think>{t_txt}</think>"
        a2_empty_think = "<think></think>"
        msgs: list[dict[str, str]] = [{"role": "system", "content": f"Reasoning effort is set to {eff}."}]
    else:
        a1_think = f"<think>\n{t_txt}\n</think>\n\n" if t_txt else "<think>\n\n</think>\n\n"
        a2_empty_think = "<think>\n\n</think>\n\n"
        msgs = []

    msgs.append({"role": "user", "content": u_content})
    msgs.append({"role": "assistant", "content": f"{a1_think}<|say|>{say_txt}<|/say|>"})

    expect_act = (not bool(r.get("must_not_act"))) and isinstance(r.get("action"), dict)
    if expect_act:
        act_tag = _render_pivot_act_tag(r["action"])
        follow_u = "好的，执行吧。" if r.get("lang") == "zh" else "Go ahead."
        msgs.append({"role": "user", "content": follow_u})
        msgs.append({"role": "assistant", "content": f"{a2_empty_think}{act_tag}"})

    # Hard assert balanced <think>/</think> on every assistant turn (`#596`/`#598`)
    for m in msgs:
        if m["role"] == "assistant":
            c = m["content"]
            if c.count("<think>") != 1 or c.count("</think>") != 1:
                raise ValueError(f"Unbalanced <think> in {bid}: {c[:80]!r}")

    row_id = f"{bid}_{eff}" if family == "qwen4" else f"{bid}_q35_{r.get('source_qwen4_effort') or r.get('reasoning_effort')}"
    out: dict[str, Any] = {
        "id": row_id,
        "bucket": "full_duplex_chat_pack_v1",
        "pack": "pack_b",
        "sub_kind": r["stratum"],
        "origin_bucket": "bucket1_farm",
        "lang": r["lang"],
        "app_id": r["app_id"],
        "has_image": True,
        "is_streaming": False,
        "commercial_clean": True,
        "license_tier": "clean",
        "gt_verified": True,
        "expect_act": expect_act,
        "gt_bbox_norm": r.get("gt_bbox_norm"),
        "model_family": "qwen4" if family == "qwen4" else "qwen3_5",
        "source_qwen4_effort": r.get("source_qwen4_effort") or r.get("reasoning_effort"),
        "think_tok_len": int(r.get("think_tokens") or 0) if t_txt else 0,
        "messages": msgs,
    }
    if len(imgs) == 1:
        out["image_path"] = imgs[0]
    else:
        out["images"] = imgs
        out["image_path"] = imgs[-1]
    if family == "qwen4":
        out["reasoning_effort"] = eff
    else:
        out["disable_think_drop"] = True
    return out


def _merge(out_dir: Path, num_shards: int) -> None:
    rows: list[dict[str, Any]] = []
    for k in range(num_shards):
        sp = out_dir / f"b1_interactive_chat_shard{k}.jsonl"
        if sp.exists():
            for l in sp.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    rec = json.loads(l)
                    # Sanitize stray <think> tags or trailing EOS markers
                    th = re.sub(r"</?think>", "", str(rec.get("think_text") or "")).strip()
                    if rec.get("reasoning_effort") == "off":
                        th = ""
                        rec["think_tokens"] = 0
                        rec["status"] = "downgraded_0cot"
                    rec["think_text"] = th
                    sy = str(rec.get("say_text") or "")
                    for tok in ("<|im_end|>", "<|endoftext|>", "<|pad|>"):
                        if tok in sy:
                            sy = sy.split(tok, 1)[0]
                    rec["say_text"] = sy.strip()
                    rows.append(rec)
    dedup = {r["base_id"]: r for r in rows}
    all_r = [dedup[k] for k in sorted(dedup)]

    q4_p = out_dir / "b1_interactive_chat_qwen4_4tier_native.jsonl"
    q4_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_r) + ("\n" if all_r else ""), encoding="utf-8")

    # Strict dual native-only export for Qwen3.5-4B (`#453`): ZERO Reasoning effort header!
    q35_rows: list[dict[str, Any]] = []
    for r in all_r:
        if r["reasoning_effort"] not in ("low", "off"):
            continue
        t_txt = (r.get("think_text") or "").strip()
        q35_think = f"<think>\n{t_txt}\n</think>\n\n" if t_txt else "<think>\n\n</think>\n\n"
        q35_rows.append({
            **{k: v for k, v in r.items() if k not in ("reasoning_effort", "system_prefix_native")},
            "sample_id": f"{r['base_id']}_q35_{r['reasoning_effort']}",
            "source_qwen4_effort": r["reasoning_effort"],
            "reasoning_effort": None,
            "model_family": "qwen3_5",
            "enable_thinking": (r["reasoning_effort"] == "low"),
            "think_block_native": q35_think,
        })
    q35_p = out_dir / "b1_interactive_chat_qwen35_low_native.jsonl"
    q35_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in q35_rows) + ("\n" if q35_rows else ""), encoding="utf-8")

    # Also build zero-friction `extract_static_jsonl_to_cache` (`messages` + `images`/`image_path`) exports when PNGs exist
    img_dir = out_dir / "images"
    msg_q4_cnt = 0
    msg_q35_cnt = 0
    msg_q4_p = out_dir / "b1_interactive_chat_messages_qwen4_4tier_native.jsonl"
    msg_q35_p = out_dir / "b1_interactive_chat_messages_qwen35_low_native.jsonl"
    if img_dir.is_dir():
        msg_q4 = [m for m in (_build_static_messages_row(r, img_dir, family="qwen4") for r in all_r) if m is not None]
        msg_q35 = [m for m in (_build_static_messages_row(r, img_dir, family="qwen3_5") for r in q35_rows) if m is not None]
        msg_q4_cnt = len(msg_q4)
        msg_q35_cnt = len(msg_q35)
        if msg_q4:
            msg_q4_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in msg_q4) + "\n", encoding="utf-8")
        if msg_q35:
            msg_q35_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in msg_q35) + "\n", encoding="utf-8")

    # Full invariant summary
    bad_no_act = sum(1 for r in all_r if r.get("must_not_act") and r.get("action") is not None)
    bad_tick_sep = 0
    for r in all_r:
        st_ms = float(r.get("say_timestamp_ms") or 0.0)
        sl_ms = r.get("sleep_timestamp_ms")
        ac_ms = r.get("act_timestamp_ms")
        if sl_ms is not None and (float(sl_ms) - st_ms) < 99.0:
            bad_tick_sep += 1
        if ac_ms is not None and (float(ac_ms) - st_ms) < 99.0:
            bad_tick_sep += 1
    bad_q35_hdr = sum(1 for r in q35_rows if r.get("reasoning_effort") is not None or "reasoning effort is set to" in json.dumps(r, ensure_ascii=False).lower())

    by_eff: dict[str, list[int]] = defaultdict(list)
    for r in all_r:
        by_eff[r["reasoning_effort"]].append(int(r["think_tokens"]))

    summ = {
        "total_accepted": len(all_r),
        "qwen4_4tier_count": len(all_r),
        "qwen35_low_native_count": len(q35_rows),
        "stratum_counts": dict(Counter(r["stratum"] for r in all_r)),
        "lang_counts": dict(Counter(r["lang"] for r in all_r)),
        "app_counts": dict(Counter(r["app_id"] for r in all_r)),
        "effort_counts": dict(Counter(r["reasoning_effort"] for r in all_r)),
        "status_counts": dict(Counter(r["status"] for r in all_r)),
        "bad_act_on_chat_turn": bad_no_act,
        "bad_tick_separation": bad_tick_sep,
        "bad_q35_header": bad_q35_hdr,
        "by_effort_think_tokens": {
            e: {
                "n": len(v),
                "p50": round(sorted(v)[len(v) // 2], 1),
                "p90": round(sorted(v)[min(len(v) - 1, int(len(v) * 0.9))], 1),
                "max": int(max(v)),
            }
            for e, v in sorted(by_eff.items())
        },
        "qwen4_4tier_jsonl": str(q4_p),
        "qwen35_low_native_jsonl": str(q35_p),
        "messages_qwen4_4tier_count": msg_q4_cnt,
        "messages_qwen35_low_native_count": msg_q35_cnt,
        "messages_qwen4_4tier_jsonl": str(msg_q4_p),
        "messages_qwen35_low_native_jsonl": str(msg_q35_p),
    }
    (out_dir / "b1_interactive_chat_summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[pack-b MERGE]", json.dumps(summ, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--manifest", type=Path, default=OUT_DIR / "candidates_b1_chat.jsonl")
    ap.add_argument("--model-path", default=MODEL_PATH)
    ap.add_argument("--n-b1", type=int, default=1650)
    ap.add_argument("--n-b2a", type=int, default=850)
    ap.add_argument("--n-b2b-abort", type=int, default=430)
    ap.add_argument("--n-b2b-pivot", type=int, default=430)
    ap.add_argument("--n-retry", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--build-candidates-only", action="store_true")
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.build_candidates_only:
        build_candidates(args.manifest, n_b1=args.n_b1, n_b2a=args.n_b2a, n_b2b_abort=args.n_b2b_abort, n_b2b_pivot=args.n_b2b_pivot)
        return
    if args.merge_only:
        _merge(args.out_dir, args.num_shards)
        return

    if not args.manifest.exists():
        build_candidates(args.manifest, n_b1=args.n_b1, n_b2a=args.n_b2a, n_b2b_abort=args.n_b2b_abort, n_b2b_pivot=args.n_b2b_pivot)

    import concurrent.futures
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from skydive.protocol.effort import format_effort_system_header

    if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    cands = [json.loads(l) for l in args.manifest.open(encoding="utf-8") if l.strip()]
    cands = _assign_efforts(cands, seed=42)
    if args.limit > 0:
        cands = cands[: args.limit]
    shard_cands = [c for idx, c in enumerate(cands) if idx % args.num_shards == args.shard_id]

    out_jsonl = args.out_dir / f"b1_interactive_chat_shard{args.shard_id}.jsonl"
    done_ids: set[str] = set()
    if out_jsonl.exists():
        for l in out_jsonl.open(encoding="utf-8"):
            if l.strip():
                try:
                    done_ids.add(json.loads(l)["base_id"])
                except Exception:
                    pass
    todo = [c for c in shard_cands if c["base_id"] not in done_ids]
    print(f"[pack-b s{args.shard_id}/{args.num_shards}] total={len(shard_cands)} done={len(done_ids)} todo={len(todo)} mix={dict(Counter(c['target_effort'] for c in todo))}", flush=True)
    if not todo:
        return

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype="auto",
        device_map={"": 0},
        trust_remote_code=True,
        use_kernels=False,
    )
    model.eval()
    tok = processor.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    eos_ids = [x for x in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")) if isinstance(x, int) and x >= 0]
    print(f"[pack-b s{args.shard_id}] model loaded in {time.time() - t0:.1f}s eos_ids={eos_ids}", flush=True)

    bs_map = {"off": 8, "low": 6, "high": 4, "xhigh": 2}
    max_nt_map = {"off": 192, "low": 384, "high": 512, "xhigh": min(args.max_new_tokens, 768)}

    def _load_imgs(item: dict[str, Any]) -> list[Image.Image] | None:
        imgs: list[Image.Image] = []
        if item.get("prev_frame_ms") is not None:
            p = _extract_pil(item["video_path"], float(item["prev_frame_ms"]))
            if p is not None:
                imgs.append(p)
        cur = _extract_pil(item["video_path"], float(item["frame_ms"]))
        if cur is None:
            return None
        imgs.append(cur)
        return imgs

    def _build_prompt(item: dict[str, Any], imgs: list[Image.Image], effort: str) -> str:
        sys_p = _build_system_prompt(item)
        user_txt = _build_user_text(item)
        if len(imgs) == 2:
            content = [
                {"type": "text", "text": "Initial screenshot (before task started):"},
                {"type": "image", "image": imgs[0]},
                {"type": "text", "text": "Final screenshot (after task completed):\n" + user_txt},
                {"type": "image", "image": imgs[1]},
            ]
        else:
            content = [
                {"type": "image", "image": imgs[0]},
                {"type": "text", "text": user_txt},
            ]
        msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": content},
        ]
        raw = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        hdr = format_effort_system_header(effort)
        if not raw.startswith(hdr):
            raw = hdr + raw
        if effort == "off":
            return raw + "<think></think>"
        return raw + "<think>"

    def _gen_batch(batch_entries: list[tuple[dict[str, Any], list[Image.Image], str]], temp: float) -> list[str]:
        prompts = [_build_prompt(it, imgs, eff) for it, imgs, eff in batch_entries]
        img_lists = [imgs for _, imgs, _ in batch_entries]
        inputs = processor(text=prompts, images=img_lists, padding=True, return_tensors="pt").to(model.device)
        in_len = inputs["input_ids"].shape[1]
        eff = batch_entries[0][2]
        gen_kw: dict[str, Any] = {
            "max_new_tokens": max_nt_map.get(eff, 512),
            "eos_token_id": eos_ids,
            "pad_token_id": tok.pad_token_id,
            "do_sample": (temp > 0.0),
        }
        if temp > 0.0:
            gen_kw["temperature"] = temp
            gen_kw["top_p"] = 0.9
        with torch.inference_mode():
            out = model.generate(**inputs, **gen_kw)
        return [tok.decode(out[j, in_len:], skip_special_tokens=False) for j in range(len(batch_entries))]

    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for c in todo:
        n_im = 2 if c.get("prev_frame_ms") is not None else 1
        groups[(c["target_effort"], n_im)].append(c)

    processed = 0
    ok_cnt = 0
    fails: Counter[str] = Counter()
    t_start = time.time()

    with out_jsonl.open("a", encoding="utf-8") as fo, concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for eff in ("low", "high", "off", "xhigh"):
            for n_im in (1, 2):
                g_items = groups.get((eff, n_im), [])
                if not g_items:
                    continue
                bs = bs_map.get(eff, 4)
                for start in range(0, len(g_items), bs):
                    chunk = g_items[start : start + bs]
                    loaded_imgs = list(pool.map(_load_imgs, chunk))
                    batch_entries: list[tuple[dict[str, Any], list[Image.Image], str]] = []
                    for it, imgs in zip(chunk, loaded_imgs):
                        if imgs is None:
                            processed += 1
                            fails["ffmpeg_fail"] += 1
                        else:
                            batch_entries.append((it, imgs, eff))
                    if not batch_entries:
                        continue
                    raws = _gen_batch(batch_entries, temp=0.0)
                    retry_entries: list[tuple[dict[str, Any], list[Image.Image], str]] = []
                    for (it, imgs, _), raw in zip(batch_entries, raws):
                        ok, think_t, say_t, act_obj, reason = verify_pack_b_rollout(raw, it, eff)
                        if ok:
                            tk = len(tok.encode(think_t, add_special_tokens=False)) if think_t else 0
                            rec_out = {
                                **it,
                                "sample_id": f"{it['base_id']}_{eff}",
                                "reasoning_effort": eff,
                                "model_family": "qwen4",
                                "system_prefix_native": format_effort_system_header(eff),
                                "generator_model": "Qwen/Qwen4-35B-A3B-FP8",
                                "status": "kept_cot" if tk > 0 else "downgraded_0cot",
                                "think_text": think_t,
                                "think_tokens": tk,
                                "say_text": say_t,
                                "action": act_obj,
                                "attempt_idx": 0,
                                "gt_verified": True,
                            }
                            fo.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                            fo.flush()
                            ok_cnt += 1
                        elif args.n_retry > 0:
                            retry_entries.append((it, imgs, eff))
                        else:
                            fails[reason] += 1
                        processed += 1
                    if retry_entries:
                        for att in range(1, args.n_retry + 1):
                            if not retry_entries:
                                break
                            r_raws = _gen_batch(retry_entries, temp=0.6)
                            next_retry = []
                            for (it, imgs, _), raw in zip(retry_entries, r_raws):
                                ok, think_t, say_t, act_obj, reason = verify_pack_b_rollout(raw, it, eff)
                                if ok:
                                    tk = len(tok.encode(think_t, add_special_tokens=False)) if think_t else 0
                                    rec_out = {
                                        **it,
                                        "sample_id": f"{it['base_id']}_{eff}",
                                        "reasoning_effort": eff,
                                        "model_family": "qwen4",
                                        "system_prefix_native": format_effort_system_header(eff),
                                        "generator_model": "Qwen/Qwen4-35B-A3B-FP8",
                                        "status": "kept_cot" if tk > 0 else "downgraded_0cot",
                                        "think_text": think_t,
                                        "think_tokens": tk,
                                        "say_text": say_t,
                                        "action": act_obj,
                                        "attempt_idx": att,
                                        "gt_verified": True,
                                    }
                                    fo.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                                    fo.flush()
                                    ok_cnt += 1
                                elif att == args.n_retry:
                                    fails[reason] += 1
                                else:
                                    next_retry.append((it, imgs, eff))
                            retry_entries = next_retry
                    if processed % 24 < bs or processed == len(todo):
                        el = time.time() - t_start
                        rate = processed / max(el / 60.0, 1e-6)
                        print(
                            f"[pack-b s{args.shard_id}] [{eff}/im{n_im}] {processed}/{len(todo)} | "
                            f"ok={ok_cnt} ({100.0*ok_cnt/max(1,processed):.1f}%) | {rate:.1f}/min | "
                            f"fails={dict(fails.most_common(4))}",
                            flush=True,
                        )
    if args.num_shards == 1:
        _merge(args.out_dir, 1)


if __name__ == "__main__":
    main()
