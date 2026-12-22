"""Convert Bucket 3 `<tool_call>{JSON}</tool_call>` -> unified `<|act|>...</|act|>` grammar (`#549` Ablation B).

Matches `src/skydive/protocol/ir.py` byte-for-byte:
  - `click(x,y)`, `double_click(x,y)`, `right_click(x,y)`, `middle_click(x,y)`, `triple_click(x,y)`, `move(x,y)`
  - `drag(x1,y1,x2,y2)` (when `end_coordinate` present; drops endpoint-less drags when `--strict-drag`)
  - `type("...")` (`json.dumps`, UTF-8)
  - `key("enter")` / `hotkey("ctrl+a")` (clean canonical key names; zero `pyautogui.*`)
  - `scroll(x,y,dy)` (or `scroll(500,500,dy)` when point absent)
  - `refuse("target_not_found")`

Outputs a **100% paired apples-to-apples Ablation B dataset** in:
  `$SKY_OSS_DATA/clean/ablation_b_unified_act/`
    - `ablation_b_real_os_50k_unified_act.jsonl` (`25K AgentNet p110 + 15K OS-Atlas Desktop + 10K Jedi incl. refuse`)
    - `ablation_b_real_os_50k_tool_call_ctrl.jsonl` (EXACT same 50,000 IDs/images/turns in `<tool_call>` JSON!)
    - `ablation_b_stats.json`
"""
from __future__ import annotations

import os
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from skydive.datasets.dedup import assert_isolated_path

_TC_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
OUT_DIR = assert_isolated_path(
    os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "clean/ablation_b_unified_act"), "clean"
)

AGENTNET_P110 = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket3_agentnet/tier_a_full270k/bucket3_agentnet_full270k_p110.jsonl"
OSATLAS_MAIN = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/tier_b_os_atlas/tier_b_os_atlas.jsonl"
JEDI_MAIN = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/tier_b_jedi/tier_b_jedi.jsonl"


def tool_call_to_unified_act(tool_call_text: str, *, strict_drag: bool = False) -> tuple[str | None, str]:
    """Convert one `<tool_call>{...}</tool_call>` assistant response -> `<|act|>...</|act|>`."""
    m = _TC_RE.search(str(tool_call_text or ""))
    if not m:
        return None, "missing_tool_call"
    try:
        obj = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None, "bad_json"
    act = str(obj.get("action") or "").strip().lower()
    if not act or act == "other":
        return None, "other"

    if act == "refuse":
        reason = str(obj.get("reason") or "target_not_found")
        return f"<|act|>refuse({json.dumps(reason, ensure_ascii=False)})<|/act|>", "ok"

    if act in {"click", "double_click", "right_click", "middle_click", "triple_click", "move", "hover"}:
        coord = obj.get("coordinate")
        if not (isinstance(coord, list) and len(coord) == 2):
            return None, "missing_coord"
        name = "move" if act == "hover" else act
        return f"<|act|>{name}({int(coord[0])},{int(coord[1])})<|/act|>", "ok"

    if act == "drag":
        c1 = obj.get("coordinate")
        c2 = obj.get("end_coordinate")
        if isinstance(c1, list) and len(c1) == 2 and isinstance(c2, list) and len(c2) == 2:
            return f"<|act|>drag({int(c1[0])},{int(c1[1])},{int(c2[0])},{int(c2[1])})<|/act|>", "ok"
        if strict_drag:
            return None, "drag_no_end"
        if isinstance(c1, list) and len(c1) == 2:
            return f"<|act|>drag({int(c1[0])},{int(c1[1])},{int(c1[0])},{int(c1[1])})<|/act|>", "ok"
        return None, "missing_coord"

    if act == "type":
        text = str(obj.get("text", ""))
        return f"<|act|>type({json.dumps(text, ensure_ascii=False)})<|/act|>", "ok"

    if act in {"key", "hotkey"}:
        k = str(obj.get("key") or "").strip()
        if not k or "pyautogui" in k.lower():
            return None, "bad_key"
        fn = "hotkey" if "+" in k else "key"
        return f"<|act|>{fn}({json.dumps(k, ensure_ascii=False)})<|/act|>", "ok"

    if act == "scroll":
        coord = obj.get("coordinate")
        cx, cy = (int(coord[0]), int(coord[1])) if isinstance(coord, list) and len(coord) == 2 else (500, 500)
        try:
            dy = int(round(float(obj.get("delta", -6))))
        except (TypeError, ValueError):
            dy = -6
        return f"<|act|>scroll({cx},{cy},{dy})<|/act|>", "ok"

    return None, f"unsupported:{act}"


def convert_record_to_unified(rec: dict[str, Any], *, strict_drag: bool = False) -> tuple[dict[str, Any] | None, str]:
    new_rec = dict(rec)
    new_msgs = []
    for m in rec["messages"]:
        if m["role"] != "assistant":
            new_msgs.append(dict(m))
            continue
        act_s, st = tool_call_to_unified_act(m["content"], strict_drag=strict_drag)
        if act_s is None:
            return None, st
        new_msgs.append({"role": "assistant", "content": act_s})
    new_rec["messages"] = new_msgs
    new_rec["action_syntax"] = "unified_act"
    return new_rec, "ok"


def _sample_source(path: Path, target: int, img_root: Path, *, seed: int, strict_drag: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    raw_rows: list[dict[str, Any]] = []
    drops: Counter[str] = Counter()
    with path.open("r", encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            # Ensure absolute image_path so Ablation B manifests resolve directly!
            ip = str(r.get("image_path") or "")
            if ip and not ip.startswith("/"):
                r["image_path"] = str(img_root / ip)
            raw_rows.append(r)
    rng = random.Random(seed)
    rng.shuffle(raw_rows)
    ctrl_out: list[dict[str, Any]] = []
    uni_out: list[dict[str, Any]] = []
    for r in raw_rows:
        u_rec, st = convert_record_to_unified(r, strict_drag=strict_drag)
        if u_rec is None:
            drops[st] += 1
            continue
        ctrl_r = dict(r)
        ctrl_r["action_syntax"] = "tool_call"
        ctrl_out.append(ctrl_r)
        uni_out.append(u_rec)
        if len(uni_out) >= target:
            break
    return ctrl_out, uni_out, drops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-agentnet", type=int, default=25_000)
    ap.add_argument("--n-osatlas", type=int, default=15_000)
    ap.add_argument("--n-jedi", type=int, default=10_000)
    ap.add_argument("--strict-drag", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    an_c, an_u, an_d = _sample_source(AGENTNET_P110, args.n_agentnet, AGENTNET_P110.parent, seed=args.seed, strict_drag=args.strict_drag)
    oa_c, oa_u, oa_d = _sample_source(OSATLAS_MAIN, args.n_osatlas, OSATLAS_MAIN.parent, seed=args.seed + 1)
    jd_c, jd_u, jd_d = _sample_source(JEDI_MAIN, args.n_jedi, JEDI_MAIN.parent, seed=args.seed + 2)

    ctrl_all = an_c + oa_c + jd_c
    uni_all = an_u + oa_u + jd_u
    perm = list(range(len(uni_all)))
    random.Random(args.seed).shuffle(perm)

    ctrl_p = OUT_DIR / "ablation_b_real_os_50k_tool_call_ctrl.jsonl"
    uni_p = OUT_DIR / "ablation_b_real_os_50k_unified_act.jsonl"
    with ctrl_p.open("w", encoding="utf-8") as fc, uni_p.open("w", encoding="utf-8") as fu:
        for idx in perm:
            fc.write(json.dumps(ctrl_all[idx], ensure_ascii=False) + "\n")
            fu.write(json.dumps(uni_all[idx], ensure_ascii=False) + "\n")

    act_hist: Counter[str] = Counter()
    for r in uni_all:
        for m in r["messages"]:
            if m["role"] == "assistant":
                c = m["content"]
                fn = c.replace("<|act|>", "").split("(", 1)[0]
                act_hist[fn] += 1

    stats = {
        "total_paired_samples": len(uni_all),
        "by_source": {"agentnet_p110": len(an_u), "os_atlas": len(oa_u), "jedi": len(jd_u)},
        "drops": {"agentnet_p110": dict(an_d), "os_atlas": dict(oa_d), "jedi": dict(jd_d)},
        "unified_act_turn_hist": dict(act_hist),
        "ctrl_jsonl": str(ctrl_p),
        "unified_jsonl": str(uni_p),
    }
    (OUT_DIR / "ablation_b_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
