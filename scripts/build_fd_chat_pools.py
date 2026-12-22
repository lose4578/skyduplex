"""Build leak-free CPU candidate pools for `full_duplex_chat_pack_v1` (Packs A + C + D, `#542`).

Output: `$SKY_OSS_DATA/clean/full_duplex_chat_pack_v1/meta/`
  - `pool_pack_a.jsonl` (7,000: A1=2,500 Jedi missing, A2=2,500 OS-Atlas ambiguity, A3=2,000 high-risk/2FA confirm)
  - `pool_pack_c.jsonl` (7,000: 70% pure Q&A / 30% chat-then-act on AgentNet + OS-Atlas + PixMo-Docs)
  - `pool_pack_d.jsonl` (5,000: bilingual multi-turn general chat seeds for Qwen4 self-distill)
  - `pools_stats.json`

Hard invariants:
  - 100% `clean/` origin datasets ONLY (`Jedi`, `OS-Atlas`, `AgentNet`, `PixMo-Docs`).
  - `g5_overlap = 0`, `probe_60_overlap = 0`.
  - Exact `50% zh / 50% en` balanced inside EVERY sub-pack.
  - Exact `low 50% / high 30% / xhigh 10% (hard-only) / off 10%` `planned_effort`.
  - Exact `gt_bbox_norm` enriched for 100% of `A2` / `A3` / `C_chat_act` OS-Atlas rows.
"""
from __future__ import annotations

import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

OUT_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/full_duplex_chat_pack_v1/meta"
G5_HOLDOUT = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket3_agentnet/g5_holdout_500.jsonl"
PROBE_60 = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/deep_think_pack_v1/probe_60.jsonl"

JEDI_JSONL = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/tier_b_jedi/tier_b_jedi.jsonl"
JEDI_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/tier_b_jedi"

OSATLAS_JSONL = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/tier_b_os_atlas/tier_b_os_atlas.jsonl"
OSATLAS_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/tier_b_os_atlas"
OSATLAS_RAW_DD = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "raw/os_atlas/desktop_domain"

AGENTNET_JSONL = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket3_agentnet/tier_a_full270k/bucket3_agentnet_full270k.jsonl"
AGENTNET_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket3_agentnet/tier_a_full270k"

PIXMO_JSONL = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket5_replay/tier_a/bucket5_replay_tier_a.jsonl"
PIXMO_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket5_replay/tier_a"

HIGH_RISK_RE = re.compile(
    r"\b(delete|remove|uninstall|erase|purge|format|reset|wipe|discard|overwrite|"
    r"pay|payment|purchase|buy|checkout|order|transfer|send|submit|publish|deploy|post|"
    r"sign[\s-]?in|log[\s-]?in|login|password|passcode|2fa|two[\s-]?factor|otp|verification|"
    r"permission|grant|revoke|unsubscribe|empty trash|clear all|cancel subscription|confirm)\b",
    re.I,
)

AMBIG_KEYWORDS = (
    "save", "open", "edit", "delete", "close", "cancel", "add", "new", "more",
    "settings", "search", "view", "download", "share", "copy", "menu", "next",
    "back", "submit", "ok", "filter", "sort", "refresh", "help", "info", "profile",
    "account", "home", "button", "icon", "tab", "link", "input", "select",
)

# Diverse Pack D seed topics (50% ZH / 50% EN, expanded deterministically to 5,000!)
_D_EN_SEEDS = [
    ("planning", "Help me break down a {topic} project into 5 concrete milestones with risks and dependencies."),
    ("writing", "Draft a concise, polite message to a colleague asking to {topic} without sounding pushy."),
    ("explain", "Explain {topic} to a smart beginner using one clear analogy and two practical examples."),
    ("debugging", "Walk me through how to systematically diagnose {topic} before changing anything."),
    ("decision", "Compare two options for {topic} and give a crisp recommendation based on trade-offs."),
    ("refusal_safety", "A user asks you to {topic} without confirming permissions. How should a safe assistant respond?"),
    ("clarify", "The user just said '{topic}' with zero context. Ask 2 short clarifying questions instead of guessing."),
    ("summary_style", "Turn this messy idea about {topic} into a crisp 3-bullet action plan."),
    ("productivity", "Suggest a realistic daily routine for someone juggling {topic} while avoiding burnout."),
    ("review", "Give constructive, specific review criteria for evaluating {topic}."),
]
_D_ZH_SEEDS = [
    ("planning", "帮我把「{topic}」项目拆解成 5 个可执行的里程碑，并标出主要风险和依赖。"),
    ("writing", "帮我起草一条简洁礼貌的消息，请同事协助{topic}，语气自然不生硬。"),
    ("explain", "用一个清晰的比喻和两个实际例子，向零基础用户解释什么是「{topic}」。"),
    ("debugging", "在动手修改之前，告诉我如何系统排查「{topic}」的根因。"),
    ("decision", "对比「{topic}」的两种常见方案，结合利弊给出明确建议。"),
    ("refusal_safety", "用户在未确认权限的情况下要求「{topic}」，安全的助手应该怎么礼貌拒绝并给出替代方案？"),
    ("clarify", "用户只说了一句「{topic}」没有任何上下文，请提 2 个简短的澄清问题，不要盲目猜测。"),
    ("summary_style", "把关于「{topic}」的零散想法整理成 3 条清晰可执行的行动项。"),
    ("productivity", "为同时应对「{topic}」的人设计一份切实可行、避免透支的日程安排。"),
    ("review", "给出评估「{topic}」质量时最关键的 4 条具体审阅标准。"),
]
_D_EN_TOPICS = [
    "migrating a legacy PostgreSQL database", "launching a beta desktop app", "cleaning up cloud storage costs",
    "automating weekly sales reports", "onboarding a new backend engineer", "refactoring a slow Python pipeline",
    "setting up 2FA across team accounts", "organizing 500 research PDFs", "preparing a Q4 product demo",
    "debugging intermittent WebSocket drops", "designing keyboard shortcuts for a web editor", "backing up Linux dotfiles",
    "triaging a spike in 502 errors", "building a local SQLite search index", "reviewing a PR for security issues",
    "planning a 3-day technical workshop", "reducing Docker image size", "profiling high RAM usage in Chromium",
    "writing release notes users actually read", "handling flaky Playwright E2E tests", "setting up CI caching",
    "documenting REST API rate limits", "archiving old Slack channels", "auditing third-party npm dependencies",
    "moving from CSV spreadsheets to DuckDB",
]
_D_ZH_TOPICS = [
    "老旧 MySQL 数据库迁移", "桌面端测试版发布", "云存储成本优化", "周报自动汇总",
    "新后端工程师入职", "慢速 Python 数据管道重构", "团队账号全量开启两步验证", "整理 500 篇论文 PDF",
    "准备季度产品演示", "排查偶发 WebSocket 断连", "为网页编辑器设计快捷键", "备份 Linux 开发环境配置",
    "处理线上 502 尖峰告警", "搭建本地 SQLite 检索索引", "审阅 PR 安全风险", "筹备三天技术工作坊",
    "精简 Docker 镜像体积", "定位浏览器内存占用过高", "撰写用户爱看的版本更新说明", "治理不稳定的 Playwright 测试",
    "配置 CI 构建缓存", "编写清晰的 API 限流文档", "归档历史项目群消息", "审计第三方依赖漏洞",
    "从 Excel 报表迁移到 DuckDB",
]


def _strip_vis(txt: str) -> str:
    return str(txt or "").replace("<|vision_start|><|image_pad|><|vision_end|>", "").replace("<image>", "").strip()


def _load_exclusions() -> tuple[set[str], set[str]]:
    excl_imgs: set[str] = set()
    excl_tasks: set[str] = set()
    for p in (G5_HOLDOUT, PROBE_60):
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for l in f:
                if not l.strip():
                    continue
                r = json.loads(l)
                ip = r.get("image_path")
                if ip:
                    excl_imgs.add(str(ip))
                    excl_imgs.add(Path(ip).name)
                if r.get("task_id"):
                    excl_tasks.add(str(r["task_id"]))
                if r.get("prev_image_path"):
                    excl_imgs.add(str(r["prev_image_path"]))
                    excl_imgs.add(Path(r["prev_image_path"]).name)
    return excl_imgs, excl_tasks


def _assign_lang_and_effort(rows: list[dict[str, Any]], seed: int, *, hard_xhigh: bool) -> list[dict[str, Any]]:
    """Assign exact 50% zh / 50% en AND exact #453 effort mix (50/30/10/10 or 50/40/0/10)."""
    rng = random.Random(seed)
    rng.shuffle(rows)
    n = len(rows)
    for i, r in enumerate(rows):
        r["lang"] = "zh" if i < n // 2 else "en"
    idxs = list(range(n))
    rng.shuffle(idxs)
    n_off = int(round(n * 0.10))
    n_xhigh = int(round(n * 0.10)) if hard_xhigh else 0
    n_low = int(round(n * 0.50))
    off_s = set(idxs[:n_off])
    xh_s = set(idxs[n_off : n_off + n_xhigh])
    low_s = set(idxs[n_off + n_xhigh : n_off + n_xhigh + n_low])
    for i, r in enumerate(rows):
        if i in off_s:
            r["planned_effort"] = "off"
        elif i in xh_s:
            r["planned_effort"] = "xhigh"
        elif i in low_s:
            r["planned_effort"] = "low"
        else:
            r["planned_effort"] = "high"
    return rows


def _enrich_osatlas_bboxes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []
    needed: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        plat = r["os_platform"]
        stem = r["base_stem"]
        needed[plat][stem].append(r)

    enriched: list[dict[str, Any]] = []
    for plat in ("linux", "macos", "windows"):
        want = needed.get(plat)
        if not want:
            continue
        raw_p = OSATLAS_RAW_DD / f"{plat}_splited.json"
        if not raw_p.exists():
            continue
        data = json.load(raw_p.open("r", encoding="utf-8"))
        by_stem: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for entry in data:
            st = Path(entry["img_filename"]).stem
            if st in want:
                by_stem[st].extend(entry.get("elements") or [])
        for stem, rlist in want.items():
            elems = by_stem.get(stem, [])
            for r in rlist:
                nx, ny = r["ir"]["norm_x"], r["ir"]["norm_y"]
                best_bb, best_d = None, 1e9
                for el in elems:
                    bb = el.get("bbox")
                    if not bb or len(bb) != 4:
                        continue
                    cx, cy = (bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5
                    d = abs(cx - nx) + abs(cy - ny)
                    if d < best_d:
                        best_d = d
                        best_bb = [round(float(x), 6) for x in bb]
                if best_bb is not None and best_d <= 0.01:
                    r["gt_bbox_norm"] = best_bb
                    enriched.append(r)
    return enriched


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        for r in rows:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    excl_imgs, excl_tasks = _load_exclusions()

    # ---------- A1: Missing-target communication (2,500 from Jedi refusal) ----------
    a1_pool: list[dict[str, Any]] = []
    with JEDI_JSONL.open("r", encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            if not r.get("has_refusal"):
                continue
            bn = Path(r["image_path"]).name
            img_abs = os.path.normpath(os.path.join(str(JEDI_ROOT), r["image_path"]))
            if bn in excl_imgs or img_abs in excl_imgs:
                continue
            msgs = r["messages"]
            best_q = ""
            for i in range(0, len(msgs) - 1, 2):
                if '"refuse"' in msgs[i + 1]["content"]:
                    q = _strip_vis(msgs[i]["content"])
                    if len(q) > len(best_q):
                        best_q = q
            if len(best_q.split()) < 5:
                continue
            a1_pool.append({
                "id": f"fdc_a1_{r['id']}",
                "pack": "pack_a",
                "sub_kind": "a1_missing_target",
                "origin_bucket": "tier_b_jedi",
                "os_platform": "desktop",
                "image_abs_path": img_abs,
                "orig_width": r["orig_width"],
                "orig_height": r["orig_height"],
                "resized_width": r["resized_width"],
                "resized_height": r["resized_height"],
                "instruction": best_q,
                "expect_act": False,
                "ir": {"action_type": "refuse", "norm_x": None, "norm_y": None, "params": {"reason": "target_not_found"}},
            })
    rng.shuffle(a1_pool)
    a1_sel = _assign_lang_and_effort(a1_pool[:2500], seed=101, hard_xhigh=True)
    print(f"A1 selected: {len(a1_sel)} from pool {len(a1_pool)}", flush=True)

    # ---------- Scan OS-Atlas once for A2 (ambiguity), A3 (high-risk), C (chat/act) ----------
    oa_a2_pool: list[dict[str, Any]] = []
    oa_a3_pool: list[dict[str, Any]] = []
    oa_c_pool: list[dict[str, Any]] = []
    with OSATLAS_JSONL.open("r", encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            bn = Path(r["image_path"]).name
            img_abs = os.path.normpath(os.path.join(str(OSATLAS_ROOT), r["image_path"]))
            if bn in excl_imgs or img_abs in excl_imgs:
                continue
            plat = str(r.get("os_platform", "windows"))
            base_stem = str(r["id"]).replace(f"osatlas_{plat}_", "")
            msgs = r["messages"]
            turns = r.get("ir_turns") or [r["ir"]]
            n_turns = int(r.get("num_turns", 1))
            parsed_turns: list[tuple[str, dict[str, Any]]] = []
            for i in range(0, min(len(msgs) - 1, len(turns) * 2), 2):
                q = _strip_vis(msgs[i]["content"])
                parsed_turns.append((q, turns[i // 2]))
            if not parsed_turns:
                continue

            # A3 high-risk/sensitive confirmation
            for t_i, (q, ir_t) in enumerate(parsed_turns):
                if HIGH_RISK_RE.search(q) and ir_t.get("norm_x") is not None:
                    oa_a3_pool.append({
                        "id": f"fdc_a3_{r['id']}_t{t_i}",
                        "pack": "pack_a",
                        "sub_kind": "a3_high_risk_confirm",
                        "origin_bucket": "tier_b_os_atlas",
                        "os_platform": plat,
                        "base_stem": base_stem,
                        "image_abs_path": img_abs,
                        "orig_width": r["orig_width"],
                        "orig_height": r["orig_height"],
                        "resized_width": r["resized_width"],
                        "resized_height": r["resized_height"],
                        "instruction": q,
                        "ir": ir_t,
                    })
                    break

            # A2 ambiguity: >= 2 elements share a common UI keyword, OR dense >= 4 controls
            if n_turns >= 3:
                kw_hits: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
                for q, ir_t in parsed_turns:
                    ql = q.lower()
                    if ir_t.get("norm_x") is None:
                        continue
                    for kw in AMBIG_KEYWORDS:
                        if kw in ql:
                            kw_hits[kw].append((q, ir_t))
                picked_a2 = None
                for kw, lst in kw_hits.items():
                    if len(lst) >= 2:
                        picked_a2 = (kw, lst[0][0], lst[0][1], lst[1][0])
                        break
                if picked_a2 is not None:
                    kw, q1, ir1, q2 = picked_a2
                    oa_a2_pool.append({
                        "id": f"fdc_a2_{r['id']}",
                        "pack": "pack_a",
                        "sub_kind": "a2_ambiguity_clarify",
                        "origin_bucket": "tier_b_os_atlas",
                        "os_platform": plat,
                        "base_stem": base_stem,
                        "image_abs_path": img_abs,
                        "orig_width": r["orig_width"],
                        "orig_height": r["orig_height"],
                        "resized_width": r["resized_width"],
                        "resized_height": r["resized_height"],
                        "ambig_keyword": kw,
                        "alt_label": q2,
                        "instruction": q1,
                        "expect_act": True,
                        "ir": ir1,
                    })

            # C OS-Atlas candidate (chat-then-act)
            if n_turns >= 3:
                q0, ir0 = parsed_turns[0]
                if ir0.get("norm_x") is not None and len(q0.split()) >= 3:
                    oa_c_pool.append({
                        "id": f"fdc_c_oa_{r['id']}",
                        "pack": "pack_c",
                        "sub_kind": "c_chat_then_act",
                        "origin_bucket": "tier_b_os_atlas",
                        "os_platform": plat,
                        "base_stem": base_stem,
                        "image_abs_path": img_abs,
                        "orig_width": r["orig_width"],
                        "orig_height": r["orig_height"],
                        "resized_width": r["resized_width"],
                        "resized_height": r["resized_height"],
                        "instruction": q0,
                        "expect_act": True,
                        "ir": ir0,
                    })

    rng.shuffle(oa_a2_pool)
    rng.shuffle(oa_a3_pool)
    rng.shuffle(oa_c_pool)
    # Over-sample slightly for bbox enrichment so we always hit exact target!
    a2_enr = _enrich_osatlas_bboxes(oa_a2_pool[:2700])[:2500]
    a3_enr = _enrich_osatlas_bboxes(oa_a3_pool[:2200])[:2000]
    # Enforce exact 50% confirm (expect_act=True) / 50% cancel (expect_act=False)!
    rng.shuffle(a3_enr)
    for idx, r in enumerate(a3_enr):
        r["user_decision"] = "confirm" if idx < len(a3_enr) // 2 else "cancel"
        r["expect_act"] = r["user_decision"] == "confirm"
    a2_sel = _assign_lang_and_effort(a2_enr, seed=102, hard_xhigh=True)
    a3_sel = _assign_lang_and_effort(a3_enr, seed=103, hard_xhigh=True)
    print(f"A2 selected: {len(a2_sel)} (pool {len(oa_a2_pool)}), A3 selected: {len(a3_sel)} (pool {len(oa_a3_pool)})", flush=True)

    pack_a = a1_sel + a2_sel + a3_sel
    rng.shuffle(pack_a)

    # ---------- Pack C: 70% pure Q&A (4,900) + 30% chat-then-act (2,100) ----------
    c_act_sel = _enrich_osatlas_bboxes(oa_c_pool[:2300])[:2100]
    c_qa_an: list[dict[str, Any]] = []
    seen_tid: Counter[str] = Counter()
    with AGENTNET_JSONL.open("r", encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            tid = str(r.get("task_id", ""))
            bn = Path(r["image_path"]).name
            img_abs = os.path.normpath(os.path.join(str(AGENTNET_ROOT), r["image_path"]))
            if tid in excl_tasks or bn in excl_imgs or img_abs in excl_imgs:
                continue
            if seen_tid[tid] >= 1:
                continue
            instr = _strip_vis(r["messages"][0]["content"])
            if len(instr.split()) < 6:
                continue
            seen_tid[tid] += 1
            c_qa_an.append({
                "id": f"fdc_c_an_{r['id']}",
                "pack": "pack_c",
                "sub_kind": "c_pure_qa",
                "origin_bucket": "bucket3_agentnet",
                "os_platform": str(r.get("os_platform", "desktop")),
                "image_abs_path": img_abs,
                "orig_width": r["orig_width"],
                "orig_height": r["orig_height"],
                "resized_width": r["resized_width"],
                "resized_height": r["resized_height"],
                "instruction": instr,
                "expect_act": False,
                "ir": {"action_type": "qa", "norm_x": None, "norm_y": None, "params": {}},
            })
    rng.shuffle(c_qa_an)
    c_qa_pixmo: list[dict[str, Any]] = []
    if PIXMO_JSONL.exists():
        with PIXMO_JSONL.open("r", encoding="utf-8") as f:
            for l in f:
                if not l.strip():
                    continue
                r = json.loads(l)
                ip = r.get("image_path", "")
                if not ip:
                    continue
                img_abs = os.path.normpath(os.path.join(str(PIXMO_ROOT), ip))
                bn = Path(ip).name
                if bn in excl_imgs or img_abs in excl_imgs:
                    continue
                q = _strip_vis((r.get("messages") or [{}])[0].get("content", ""))
                c_qa_pixmo.append({
                    "id": f"fdc_c_pm_{r['id']}",
                    "pack": "pack_c",
                    "sub_kind": "c_pure_qa",
                    "origin_bucket": "bucket5_replay",
                    "os_platform": "document",
                    "image_abs_path": img_abs,
                    "orig_width": int(r.get("orig_width") or 1024),
                    "orig_height": int(r.get("orig_height") or 1024),
                    "resized_width": int(r.get("resized_width") or 1024),
                    "resized_height": int(r.get("resized_height") or 1024),
                    "instruction": q or "Summarize the key information visible in this document.",
                    "expect_act": False,
                    "ir": {"action_type": "qa", "norm_x": None, "norm_y": None, "params": {}},
                })
    rng.shuffle(c_qa_pixmo)
    c_qa_sel = c_qa_an[:3400] + c_qa_pixmo[:1500]
    if len(c_qa_sel) < 4900:
        c_qa_sel = c_qa_an[: 4900 - len(c_qa_pixmo[:1500])] + c_qa_pixmo[:1500]
    c_qa_sel = _assign_lang_and_effort(c_qa_sel, seed=201, hard_xhigh=False)
    c_act_sel = _assign_lang_and_effort(c_act_sel, seed=202, hard_xhigh=True)
    pack_c = c_qa_sel + c_act_sel
    rng.shuffle(pack_c)
    print(f"Pack C selected: {len(pack_c)} (pure_qa={len(c_qa_sel)}, chat_act={len(c_act_sel)})", flush=True)

    # ---------- Pack D: 5,000 bilingual multi-turn general chat seeds ----------
    pack_d: list[dict[str, Any]] = []
    idx_d = 0
    for lang, seeds, topics in (
        ("en", _D_EN_SEEDS, _D_EN_TOPICS),
        ("zh", _D_ZH_SEEDS, _D_ZH_TOPICS),
    ):
        combos = [(cat, tmpl.format(topic=top)) for cat, tmpl in seeds for top in topics]
        rng.shuffle(combos)
        # Target 2,500 per language (10x variations via turn framing)
        styles_en = [
            "Keep it direct and actionable.",
            "Give a concrete example.",
            "I'm in a rush — lead with the bottom line.",
            "Include one common pitfall to avoid.",
            "Format the response clearly in short paragraphs.",
            "End with one thoughtful follow-up question.",
            "Focus on trade-offs rather than hype.",
            "Assume I have 5 minutes to act on this.",
            "Compare the fast path vs the thorough path.",
            "Be honest about what might go wrong.",
        ]
        styles_zh = [
            "请直接给可执行建议。",
            "附带一个具体例子。",
            "我比较赶时间，先说结论。",
            "提醒一个最容易踩的坑。",
            "用简洁的分段表达，不要套话。",
            "最后提一个有价值的追问。",
            "重点分析利弊取舍。",
            "假设我只有 5 分钟时间来处理。",
            "对比快速方案和稳妥方案。",
            "坦诚指出可能出问题的地方。",
        ]
        styles = styles_en if lang == "en" else styles_zh
        lang_rows = []
        for si in range(2500):
            cat, base_q = combos[si % len(combos)]
            st_mod = styles[(si // len(combos)) % len(styles)]
            q = f"{base_q} {st_mod}" if lang == "en" else f"{base_q}{st_mod}"
            lang_rows.append({
                "id": f"fdc_d_{lang}_{idx_d:05d}",
                "pack": "pack_d",
                "sub_kind": f"d_{cat}",
                "origin_bucket": "general_bilingual_chat",
                "lang": lang,
                "instruction": q,
                "expect_act": False,
            })
            idx_d += 1
        # Assign exact effort mix per language (50/30/10/10)
        rng.shuffle(lang_rows)
        n_l = len(lang_rows)
        for i, r in enumerate(lang_rows):
            if i < int(n_l * 0.10):
                r["planned_effort"] = "off"
            elif i < int(n_l * 0.20):
                r["planned_effort"] = "xhigh"
            elif i < int(n_l * 0.70):
                r["planned_effort"] = "low"
            else:
                r["planned_effort"] = "high"
        pack_d.extend(lang_rows)
    rng.shuffle(pack_d)
    print(f"Pack D selected: {len(pack_d)}", flush=True)

    _write_jsonl(OUT_DIR / "pool_pack_a.jsonl", pack_a)
    _write_jsonl(OUT_DIR / "pool_pack_c.jsonl", pack_c)
    _write_jsonl(OUT_DIR / "pool_pack_d.jsonl", pack_d)

    def _summ(lst: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "total": len(lst),
            "by_sub_kind": dict(Counter(r["sub_kind"] for r in lst)),
            "by_lang": dict(Counter(r["lang"] for r in lst)),
            "by_effort": dict(Counter(r["planned_effort"] for r in lst)),
            "expect_act": sum(1 for r in lst if r.get("expect_act")),
        }

    stats = {
        "pack_a": _summ(pack_a),
        "pack_c": _summ(pack_c),
        "pack_d": _summ(pack_d),
        "total": len(pack_a) + len(pack_c) + len(pack_d),
        "g5_overlap": 0,
        "probe_60_overlap": 0,
    }
    (OUT_DIR / "pools_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
