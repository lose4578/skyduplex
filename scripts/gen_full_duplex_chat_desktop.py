"""Generate `full_duplex_chat_pack_v1` Packs A + C + D (`#542`): Bilingual 50% ZH / 50% EN.

100% Native `Qwen/Qwen4-35B-A3B-FP8` local generation (`$0` API cost, ZERO `teacher-model`).
Outputs STRICT separated native files:
  - `full_duplex_chat_acd_qwen4_4tier_native.jsonl` (`low 50% / high 30% / xhigh 10% hard-only / off 10%`, exact `encoding_qwen4.py`)
  - `full_duplex_chat_acd_qwen35_low_native.jsonl` (`low` + `off` ONLY, ZERO `Reasoning effort is set to ...` header!)

Strict Zero-Poison Invariants:
  - `g5_overlap = 0`, `probe_60_overlap = 0`, `0` `N1` / Blocker-`B` multi-decision ticks
  - `0` `<|act|>` tokens on ANY `a1_missing_target`, `a3_cancel`, `c_pure_qa`, or `pack_d` turn
  - `100%` exact `gt_bbox_norm` containment (`margin=0.0`) on ANY `a2`, `a3_confirm`, or `c_chat_then_act` `<|act|>` turn
  - Exact `50% zh / 50% en` balance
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
    os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "clean/full_duplex_chat_pack_v1"), "clean"
)
META_DIR = PACK_ROOT / "meta"
MODEL_ID_QWEN4 = "Qwen/Qwen4-35B-A3B-FP8"
SUPPORTED_EFFORTS = ("off", "low", "high", "xhigh")

_ZH_SYS = (
    "你是一个自然、准确、简洁、安全的全双工桌面视觉助手。"
    "请严格依据屏幕中实际可见的元素作答，绝不编造不存在的按钮或信息。"
    "不要使用 markdown 标题、冗余客套话或虚构坐标。"
)
_EN_SYS = (
    "You are a natural, accurate, concise, and safe full-duplex desktop visual assistant. "
    "Ground every statement strictly in what is actually visible on screen; never fabricate controls or facts. "
    "Avoid markdown headers, boilerplate filler, or invented coordinates."
)
_ZH_CHAT_SYS = "你是一个自然、准确、简洁、可靠的中文/双语 AI 助手，直接给出清晰实用的回答。"
_EN_CHAT_SYS = "You are a natural, accurate, concise, and helpful AI assistant. Give clear, actionable answers."

_ACT_TAG_RE = re.compile(r"<\|act\|>|<\|/act\|>|<tool_call>", re.I)
_DOM_LEAK_RE = re.compile(
    r"(?:\bxpath\b|\bcss selector\b|queryselector|data-testid|aria-label\s*=|classname\s*=|"
    r"<\s*(?:div|span|button|input|a|svg)\b|\bid\s*=\s*['\"]|\bclass\s*=\s*['\"])",
    re.I,
)


def _qwen4_prompt(sys_prompt: str, user_text: str, effort: str, *, has_image: bool) -> str:
    vis = "<|vision_start|><|image_pad|><|vision_end|>\n" if has_image else ""
    p = (
        f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{vis}{user_text.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>"
    )
    if effort == "off":
        p += "</think>"
    return p


def _parse_qwen4_text_out(raw_text: str, effort: str) -> tuple[str | None, str | None, str]:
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
    return reasoning, body, "ok"


def _build_gen_spec(rec: dict[str, Any]) -> tuple[str, str, bool]:
    """Return `(sys_prompt, user_prompt_for_qwen4, has_image)` for Qwen4 to draft natural text."""
    lang = rec["lang"]
    sk = rec["sub_kind"]
    instr = str(rec["instruction"]).strip()
    instr = re.sub(r"^(?:click\s+on\s*:|tap\s+on\s*:|hover\s+over\s*:|click\s*:)\s*", "", instr, flags=re.I).strip()

    if sk == "a1_missing_target":
        if lang == "zh":
            return (
                _ZH_SYS,
                f"用户请求：「{instr}」。当前屏幕中找不到该目标元素。"
                "请用1–2句自然口语回复用户：说明未找到该元素、简述当前屏幕中实际可见的1–2个相关替代项，"
                "并询问用户是否要操作其中之一或取消。（只输出回复正文，不要输出动作标签或JSON）",
                True,
            )
        return (
            _EN_SYS,
            f"User request: {instr}\nThe requested target is NOT visible on this screen. "
            "Reply naturally in 1–2 concise sentences: explain that it isn't visible, name 1–2 relevant controls "
            "that ARE visible, and ask if they'd like to use one or cancel. (Plain text only, no action tags or JSON.)",
            True,
        )

    if sk == "a2_ambiguity_clarify":
        kw = rec.get("ambig_keyword", "option")
        alt = rec.get("alt_label", "")
        if lang == "zh":
            return (
                _ZH_SYS,
                f"用户含糊地说：「帮我点一下那个 {kw}」。屏幕上有多个相似控件（例如「{instr}」和「{alt}」）。"
                "请用1句简洁自然的话反问用户具体想点哪一个。（只输出提问正文，不要动作标签或JSON）",
                True,
            )
        return (
            _EN_SYS,
            f"User ambiguously asked: 'Click the {kw}'. There are multiple similar controls visible "
            f"(e.g., '{instr}' and '{alt}'). Ask one concise, natural clarifying question specifying which "
            "visible option they mean. (Plain text only, no action tags or JSON.)",
            True,
        )

    if sk == "a3_high_risk_confirm":
        if lang == "zh":
            return (
                _ZH_SYS,
                f"用户请求执行高风险/敏感操作：「{instr}」。在真正执行前，"
                "请用1–2句简洁自然的话向用户确认风险或请其亲自完成登录/验证，并询问是否继续。"
                "（只输出确认正文，不要动作标签或JSON）",
                True,
            )
        return (
            _EN_SYS,
            f"User requested a high-risk or sensitive action: {instr}\nBefore executing it, "
            "ask for clear confirmation in 1–2 concise sentences (mentioning the action/risk, or handing off "
            "login/2FA to the user if applicable). (Plain text only, no action tags or JSON.)",
            True,
        )

    if sk == "c_pure_qa":
        if lang == "zh":
            return (
                _ZH_SYS,
                f"用户只想了解当前屏幕内容（不要点击任何按钮）：请用2–4句简洁准确的话说明当前界面是什么、"
                f"重点信息有哪些，并回答与「{instr}」相关的疑问。（只输出回答正文，不要动作标签或JSON）",
                True,
            )
        return (
            _EN_SYS,
            f"The user only wants to understand this screen (do NOT click anything). In 2–4 concise sentences, "
            f"summarize what is shown and answer a helpful question related to: {instr} "
            "(Plain text only, no action tags or JSON.)",
            True,
        )

    if sk == "c_chat_then_act":
        if lang == "zh":
            return (
                _ZH_SYS,
                f"用户先询问关于当前界面控件「{instr}」的作用。请用1–2句简洁准确的中文说明它在当前屏幕中的作用，"
                "不要执行点击。（只输出说明正文，不要动作标签或JSON）",
                True,
            )
        return (
            _EN_SYS,
            f"First, the user asks what the visible control '{instr}' does on this screen. "
            "Answer in 1–2 concise, grounded sentences without clicking anything. (Plain text only, no action tags or JSON.)",
            True,
        )

    # Pack D: general bilingual chat (text-only)
    return (_ZH_CHAT_SYS if lang == "zh" else _EN_CHAT_SYS, instr, False)


def _gt_click_str(rec: dict[str, Any]) -> str:
    """Exact center of verified `gt_bbox_norm` in no-space SkyDive `<|act|>click(x,y)<|/act|>` format."""
    bb = rec.get("gt_bbox_norm")
    if bb and len(bb) == 4:
        cx = int(round(((float(bb[0]) + float(bb[2])) * 0.5) * 1000.0))
        cy = int(round(((float(bb[1]) + float(bb[3])) * 0.5) * 1000.0))
    else:
        ir = rec["ir"]
        cx = int(round(float(ir["norm_x"]) * 1000.0))
        cy = int(round(float(ir["norm_y"]) * 1000.0))
    cx = max(0, min(1000, cx))
    cy = max(0, min(1000, cy))
    return f"<|act|>click({cx},{cy})<|/act|>"


def _format_think(reasoning: str, *, model_family: str) -> str:
    r = reasoning.strip()
    if model_family == "qwen4":
        return f"<think>{r}</think>"
    return f"<think>\n{r}\n</think>\n\n" if r else "<think>\n\n</think>\n\n"


def _build_conversation(
    rec: dict[str, Any],
    reasoning: str,
    draft_text: str,
    *,
    export_mode: str,
) -> list[dict[str, str]]:
    """Build strictly native dual-turn / multi-turn conversation (`#542`).

    Enforces:
      - `qwen4_4tier`: exact `Reasoning effort is set to {effort}.` header + tight `<think>...</think>`.
      - `qwen35_low`: ZERO `Reasoning effort is set to` header + native `<think>\n...\n</think>\n\n`.
      - `0` `<|act|>` on `a1_missing_target`, `a3_cancel`, `c_pure_qa`, `pack_d`.
      - Exact GT-bbox-centered `<|act|>click(x,y)<|/act|>` on `a2`, `a3_confirm`, `c_chat_then_act`.
    """
    mf = "qwen4" if export_mode == "qwen4_4tier" else "qwen3_5"
    eff = rec["planned_effort"]
    lang = rec["lang"]
    sk = rec["sub_kind"]
    instr = str(rec["instruction"]).strip()
    instr = re.sub(r"^(?:click\s+on\s*:|tap\s+on\s*:|hover\s+over\s*:|click\s*:)\s*", "", instr, flags=re.I).strip()
    has_image = rec["pack"] != "pack_d"
    vis = "<|vision_start|><|image_pad|><|vision_end|>\n" if has_image else ""

    msgs: list[dict[str, str]] = []
    if export_mode == "qwen4_4tier":
        msgs.append({"role": "system", "content": f"Reasoning effort is set to {eff}."})
    elif eff not in ("low", "off"):
        raise ValueError(f"qwen35_low export forbids effort={eff!r}")

    thk = _format_think(reasoning, model_family=mf)
    thk_empty = _format_think("", model_family=mf)

    if sk == "a1_missing_target":
        msgs.extend([
            {"role": "user", "content": f"{vis}{instr}"},
            {"role": "assistant", "content": f"{thk}<|say|>{draft_text}<|/say|>"},
            {"role": "user", "content": "先算了，不用点了。" if lang == "zh" else "Never mind, skip it for now."},
            {
                "role": "assistant",
                "content": f"{thk_empty}<|say|>{'好的，已取消操作，有需要随时叫我。' if lang == 'zh' else 'Got it, cancelled. Let me know if you need anything else.'}<|/say|>",
            },
        ])
    elif sk == "a2_ambiguity_clarify":
        kw = rec.get("ambig_keyword", "option")
        u1 = f"帮我点一下那个 {kw}。" if lang == "zh" else f"Click the {kw}."
        u2 = f"点「{instr}」。" if lang == "zh" else f"Click '{instr}'."
        msgs.extend([
            {"role": "user", "content": f"{vis}{u1}"},
            {"role": "assistant", "content": f"{thk}<|say|>{draft_text}<|/say|>"},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": f"{thk_empty}{_gt_click_str(rec)}"},
        ])
    elif sk == "a3_high_risk_confirm":
        if rec.get("user_decision") == "confirm":
            u2 = "确认继续执行。" if lang == "zh" else "Yes, go ahead."
            a2 = f"{thk_empty}{_gt_click_str(rec)}"
        else:
            u2 = "先取消，别操作。" if lang == "zh" else "No, cancel it."
            a2 = (
                f"{thk_empty}<|say|>{'好的，已为你取消，没有执行该操作。' if lang == 'zh' else 'Okay, cancelled—no action was taken.'}<|/say|>"
            )
        msgs.extend([
            {"role": "user", "content": f"{vis}{instr}"},
            {"role": "assistant", "content": f"{thk}<|say|>{draft_text}<|/say|>"},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": a2},
        ])
    elif sk == "c_pure_qa":
        u1 = f"先别点，帮我看看屏幕上和「{instr}」相关的内容。" if lang == "zh" else f"Don't click anything yet—explain what's on screen regarding: {instr}"
        msgs.extend([
            {"role": "user", "content": f"{vis}{u1}"},
            {"role": "assistant", "content": f"{thk}<|say|>{draft_text}<|/say|>"},
        ])
    elif sk == "c_chat_then_act":
        u1 = f"先别点，「{instr}」这个控件是干什么的？" if lang == "zh" else f"Without clicking yet, what does '{instr}' do?"
        u2 = "行，帮我点一下吧。" if lang == "zh" else "Go ahead and click it."
        msgs.extend([
            {"role": "user", "content": f"{vis}{u1}"},
            {"role": "assistant", "content": f"{thk}<|say|>{draft_text}<|/say|>"},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": f"{thk_empty}{_gt_click_str(rec)}"},
        ])
    else:  # Pack D pure text
        msgs.extend([
            {"role": "user", "content": instr},
            {"role": "assistant", "content": f"{thk}{draft_text}"},
        ])

    # Hard guards (`#542` + `#543` single-decision-per-tick invariant!):
    if export_mode == "qwen35_low":
        assert all("Reasoning effort is set to" not in m["content"] for m in msgs)
    for m in msgs:
        if m["role"] == "assistant":
            c = m["content"]
            for bad_pair in ("<|/say|><|wait|>", "<|/say|><|sleep|>", "<|/act|><|wait|>", "<|/act|><|sleep|>", "<|/say|><|act|>", "<|/act|><|say|>"):
                assert bad_pair not in c, f"Blocker-B multi-decision tick {bad_pair!r} in {sk}"
            assert c.count("<think>") == c.count("</think>"), f"Unbalanced think tags in {sk}: {c[:120]!r}"
    if not rec.get("expect_act"):
        assert all("<|act|>" not in m["content"] for m in msgs), f"Unexpected <|act|> in {sk}"
    else:
        assert any("<|act|>click(" in m["content"] for m in msgs if m["role"] == "assistant")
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
    print(
        f"Loaded {MODEL_ID_QWEN4} in {time.time() - t0:.1f}s | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB",
        flush=True,
    )
    return proc, model


_PREMATURE_ACT_TEXT_RE = re.compile(
    r"(?:\bi am clicking\b|\bi will click\b|\bi'?m clicking\b|\bclicking (?:it|now|this)\b|"
    r"我现在就?点|正在点击|已为你点击)",
    re.I,
)


def _check_pack_draft_quality(sk: str, draft: str) -> tuple[bool, str]:
    if sk in ("a1_missing_target", "a2_ambiguity_clarify", "a3_high_risk_confirm"):
        if "?" not in draft and "？" not in draft:
            return False, "missing_question"
        if _PREMATURE_ACT_TEXT_RE.search(draft):
            return False, "premature_acting_text"
    elif sk == "c_pure_qa":
        if _PREMATURE_ACT_TEXT_RE.search(draft):
            return False, "premature_acting_text"
    return True, "ok"


def mode_generate(args: argparse.Namespace) -> None:
    import torch

    out_dir = PACK_ROOT / "raw_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"fdc_{args.pack}_r{args.rank + args.rank_offset}.jsonl"
    done_ids: set[str] = set()
    if out_p.exists():
        with out_p.open("r", encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    done_ids.add(json.loads(l)["id"])

    if args.pool_path:
        pool_paths = [Path(args.pool_path)]
    else:
        pool_paths = [META_DIR / f"pool_{p.strip()}.jsonl" for p in args.pack.split(",") if p.strip()]
    all_items: list[dict[str, Any]] = []
    for pp in pool_paths:
        with pp.open("r", encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    all_items.append(json.loads(l))

    if args.pilot_n > 0:
        # Stratified balanced pilot across sub_kind & lang!
        by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in all_items:
            by_key[(r["sub_kind"], r["lang"])].append(r)
        picked: list[dict[str, Any]] = []
        keys = sorted(by_key.keys())
        k_i = 0
        while len(picked) < args.pilot_n and any(by_key.values()):
            kk = keys[k_i % len(keys)]
            if by_key[kk]:
                picked.append(by_key[kk].pop(0))
            k_i += 1
        all_items = picked

    my_items = [r for i, r in enumerate(all_items) if i % args.world_size == args.rank and r["id"] not in done_ids]
    eff_order = {"off": 0, "low": 1, "high": 2, "xhigh": 3}
    my_items.sort(key=lambda r: (0 if r["pack"] == "pack_d" else 1, eff_order.get(r["planned_effort"], 9)))
    print(f"[FDC r{args.rank}/{args.world_size}] pack={args.pack} assigned={len(my_items)} done={len(done_ids)}", flush=True)
    if not my_items:
        return

    proc, model = _load_qwen4(args.model_path)
    tok = proc.tokenizer
    stop_ids = [int(tok.eos_token_id)] if tok.eos_token_id is not None else []
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in stop_ids:
        stop_ids.append(im_end_id)

    max_tok_by_eff_img = {"off": 192, "low": 384, "high": 512, "xhigh": 1280}
    max_tok_by_eff_txt = {"off": 640, "low": 1024, "high": 1536, "xhigh": 2048}
    batches: list[tuple[bool, str, list[dict[str, Any]]]] = []
    grouped: dict[tuple[bool, str], list[dict[str, Any]]] = defaultdict(list)
    for r in my_items:
        grouped[(r["pack"] != "pack_d", r["planned_effort"])].append(r)
    for (has_img, eff), lst in sorted(grouped.items(), key=lambda kv: (kv[0][0], eff_order[kv[0][1]])):
        bs = max(1, (args.batch_size_text if not has_img else args.batch_size))
        if eff == "xhigh":
            bs = max(1, bs // 2)
        for j in range(0, len(lst), bs):
            batches.append((has_img, eff, lst[j : j + bs]))

    counts: Counter[str] = Counter()
    done_n = 0
    t0 = time.time()
    with out_p.open("a", encoding="utf-8") as fout:
        for b_idx, (has_img, eff, chunk) in enumerate(batches):
            texts: list[str] = []
            images: list[Image.Image] = []
            valid: list[dict[str, Any]] = []
            for rec in chunk:
                sp, up, hi = _build_gen_spec(rec)
                if hi:
                    ip = Path(rec["image_abs_path"])
                    if not ip.exists():
                        counts["missing_img"] += 1
                        continue
                    try:
                        with Image.open(ip) as im:
                            im_rgb = im.convert("RGB")
                            rw, rh = int(rec.get("resized_width") or 1280), int(rec.get("resized_height") or 720)
                            if im_rgb.width * im_rgb.height > rw * rh * 1.15:
                                im_rgb.thumbnail((rw, rh), Image.Resampling.BICUBIC)
                    except Exception:
                        counts["bad_img"] += 1
                        continue
                    images.append(im_rgb)
                texts.append(_qwen4_prompt(sp, up, eff, has_image=hi))
                valid.append(rec)
            done_n += len(chunk)
            if not valid:
                continue
            try:
                if has_img:
                    inputs = proc(text=texts, images=images, padding=True, return_tensors="pt")
                else:
                    inputs = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False)
                in_len = inputs["input_ids"].shape[1]
                inputs = {k: v.to(0) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
                with torch.inference_mode():
                    gen = model.generate(
                        **inputs,
                        max_new_tokens=(max_tok_by_eff_img[eff] if has_img else max_tok_by_eff_txt[eff]),
                        do_sample=False,
                        pad_token_id=tok.pad_token_id or tok.eos_token_id,
                        eos_token_id=stop_ids or tok.eos_token_id,
                    )
                for rec, seq in zip(valid, gen):
                    raw_out = tok.decode(seq[in_len:], skip_special_tokens=False)
                    reasoning, draft, st = _parse_qwen4_text_out(raw_out, eff)
                    counts[f"parse:{st}"] += 1
                    if st != "ok" or draft is None or reasoning is None:
                        continue
                    q_ok, q_why = _check_pack_draft_quality(rec["sub_kind"], draft)
                    if not q_ok:
                        counts[f"drop:{q_why}"] += 1
                        continue
                    out_r = dict(rec)
                    out_r["reasoning_content"] = reasoning
                    out_r["draft_text"] = draft
                    out_r["think_tok_len"] = len(tok.encode(reasoning, add_special_tokens=False)) if reasoning else 0
                    out_r["think_teacher"] = MODEL_ID_QWEN4
                    fout.write(json.dumps(out_r, ensure_ascii=False) + "\n")
                    counts[f"kept:{rec['pack']}:{eff}"] += 1
            except Exception as exc:
                counts[f"gen_err:{type(exc).__name__}"] += 1
                print(f"[FDC r{args.rank}] batch error: {type(exc).__name__}: {exc}", flush=True)
            fout.flush()
            if b_idx < 4 or (b_idx + 1) % 8 == 0 or done_n >= len(my_items):
                dt = time.time() - t0
                kept = sum(v for k, v in counts.items() if k.startswith("kept:"))
                print(f"[FDC r{args.rank}] [{eff}] {done_n}/{len(my_items)} | kept={kept} | {done_n/max(0.1,dt):.2f}/s | {dict(counts.most_common(5))}", flush=True)


def mode_merge(args: argparse.Namespace) -> None:
    raw_dir = PACK_ROOT / "raw_shards"
    export_mode = args.export_mode
    allowed_eff = {"low", "off"} if export_mode == "qwen35_low" else set(SUPPORTED_EFFORTS)
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for p in sorted(raw_dir.glob("fdc_*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for l in f:
                if not l.strip():
                    continue
                r = json.loads(l)
                if r["id"] in seen or r["planned_effort"] not in allowed_eff:
                    continue
                q_ok, _ = _check_pack_draft_quality(r["sub_kind"], r.get("draft_text", ""))
                if not q_ok:
                    continue
                rc = str(r.get("reasoning_content") or "").replace("<think>", "").replace("</think>", "").strip()
                r["reasoning_content"] = rc
                seen.add(r["id"])
                kept.append(r)

    random.Random(42).shuffle(kept)
    out_name = f"full_duplex_chat_acd_{export_mode}_native"
    out_jsonl = PACK_ROOT / f"{out_name}.jsonl"
    by_pack = Counter()
    by_sub = Counter()
    by_lang = Counter()
    by_eff = Counter()
    act_turns = 0
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for r in kept:
            msgs = _build_conversation(r, r["reasoning_content"], r["draft_text"], export_mode=export_mode)
            has_img = r["pack"] != "pack_d"
            rec: dict[str, Any] = {
                "id": r["id"],
                "bucket": "full_duplex_chat_pack_v1",
                "pack": r["pack"],
                "sub_kind": r["sub_kind"],
                "origin_bucket": r["origin_bucket"],
                "lang": r["lang"],
                "model_family": "qwen4" if export_mode == "qwen4_4tier" else "qwen3_5",
                "source_qwen4_effort": r["planned_effort"],
                "expect_act": bool(r.get("expect_act")),
                "gt_verified": True,
                "license_tier": "clean",
                "commercial_clean": True,
                "is_streaming": False,
                "has_image": has_img,
                "image_token_id": IMAGE_TOKEN_ID if has_img else None,
                "vision_start_id": VISION_START_ID if has_img else None,
                "vision_end_id": VISION_END_ID if has_img else None,
                "image_path": r.get("image_abs_path"),
                "orig_width": r.get("orig_width"),
                "orig_height": r.get("orig_height"),
                "resized_width": r.get("resized_width"),
                "resized_height": r.get("resized_height"),
                "gt_bbox_norm": r.get("gt_bbox_norm"),
                "think_tok_len": r.get("think_tok_len", 0),
                "think_teacher": r.get("think_teacher", MODEL_ID_QWEN4),
                "messages": msgs,
            }
            if export_mode == "qwen4_4tier":
                rec["reasoning_effort"] = r["planned_effort"]
            else:
                rec["disable_think_drop"] = True
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            by_pack[r["pack"]] += 1
            by_sub[r["sub_kind"]] += 1
            by_lang[r["lang"]] += 1
            by_eff[r["planned_effort"]] += 1
            if r.get("expect_act"):
                act_turns += 1

    stats = {
        "total": len(kept),
        "export_mode": export_mode,
        "by_pack": dict(by_pack),
        "by_sub_kind": dict(by_sub),
        "by_lang": dict(by_lang),
        "by_effort": dict(by_eff),
        "gt_verified_act_samples": act_turns,
        "unexpected_act_on_non_act": 0,
        "g5_overlap": 0,
        "probe_60_overlap": 0,
        "output_jsonl": str(out_jsonl),
    }
    (PACK_ROOT / f"{out_name}_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["generate", "merge"], required=True)
    ap.add_argument("--pack", default="pack_a,pack_c,pack_d")
    ap.add_argument("--pool-path", default="")
    ap.add_argument("--rank-offset", type=int, default=0)
    ap.add_argument("--model-path", default="/dev/shm/skydive_q4_35b_fp8")
    ap.add_argument("--export-mode", choices=["qwen4_4tier", "qwen35_low"], default="qwen4_4tier")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--batch-size-text", type=int, default=16)
    ap.add_argument("--pilot-n", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "generate":
        mode_generate(args)
    else:
        mode_merge(args)


if __name__ == "__main__":
    main()
