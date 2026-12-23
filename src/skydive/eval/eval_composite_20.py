"""Targeted Headless-Browser Composite Ops Eval Suite (`eval_composite_20`, `#549`).

Evaluates 20 deterministic closed-loop composite keyboard+mouse tasks across 6 categories:
  1. Search + Enter (4 tasks)
  2. Ctrl+A + Backspace + Retype (4 tasks)
  3. Keyboard Shortcuts: Ctrl+F / Escape modal dismiss (4 tasks)
  4. Delete + Confirmation Modal (3 tasks)
  5. Scroll-to-Item + Click (3 tasks)
  6. Double-Click & Right-Click Context Menu (2 tasks)

Self-contained local HTTP server + Playwright Chromium + StatefulSessionRunner, emitting exact
per-task traces and per-category pass rates for Ablation A/B/C head-to-head comparison.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from skydive.protocol.ir import ActionStep, ActionType
from skydive.runner.guard import AckStatus


@dataclass(frozen=True)
class CompositeTaskSpec:
    task_id: str
    category: str
    goal: str
    mode: str
    target_value: str
    initial_value: str = ""
    max_ticks: int = 12


def build_composite_20_tasks() -> List[CompositeTaskSpec]:
    """Return the fixed 20-task Ablation B composite keyboard/mouse evaluation suite."""
    return [
        # 1. Search + Enter (4)
        CompositeTaskSpec("comp_search_01", "search_enter", "Type 'invoice-882' into the search box and press Enter to submit.", "search_enter", "invoice-882"),
        CompositeTaskSpec("comp_search_02", "search_enter", "Search for 'quarterly report' and press Enter.", "search_enter", "quarterly report"),
        CompositeTaskSpec("comp_search_03", "search_enter", "Enter 'deploy-v4' in the search bar and hit Enter.", "search_enter", "deploy-v4"),
        CompositeTaskSpec("comp_search_04", "search_enter", "Find 'alice@acme.io' by typing it into the search field and pressing Enter.", "search_enter", "alice@acme.io"),
        # 2. Ctrl+A + Backspace + Retype (4)
        CompositeTaskSpec("comp_clear_01", "clear_retype", "Clear the existing text in the input field (Ctrl+A then Backspace) and type 'FINAL-2026'.", "clear_retype", "FINAL-2026", initial_value="DRAFT-OLD-99"),
        CompositeTaskSpec("comp_clear_02", "clear_retype", "Select all and erase the pre-filled filename, then type 'budget_q4.csv'.", "clear_retype", "budget_q4.csv", initial_value="untitled_copy_1.txt"),
        CompositeTaskSpec("comp_clear_03", "clear_retype", "Replace the current address field value with '450 Market St'.", "clear_retype", "450 Market St", initial_value="999 Wrong Rd"),
        CompositeTaskSpec("comp_clear_04", "clear_retype", "Clear the tag box completely and enter 'urgent-p0'.", "clear_retype", "urgent-p0", initial_value="stale-tag-00"),
        # 3. Keyboard Shortcuts: Ctrl+F / Escape (4)
        CompositeTaskSpec("comp_hk_01", "shortcuts", "Press Ctrl+F to open the Quick Find bar.", "shortcut_ctrl_f", "find_open"),
        CompositeTaskSpec("comp_hk_02", "shortcuts", "Use keyboard shortcut Ctrl+F to activate Quick Find.", "shortcut_ctrl_f", "find_open"),
        CompositeTaskSpec("comp_hk_03", "shortcuts", "Dismiss the blocking notification modal by pressing Escape.", "shortcut_esc", "modal_closed"),
        CompositeTaskSpec("comp_hk_04", "shortcuts", "Press Esc to close the open popup dialog.", "shortcut_esc", "modal_closed"),
        # 4. Delete + Confirmation Modal (3)
        CompositeTaskSpec("comp_del_01", "delete_confirm", "Click Delete on item 'Legacy-Cache' and confirm deletion in the dialog.", "delete_confirm", "deleted"),
        CompositeTaskSpec("comp_del_02", "delete_confirm", "Delete the entry 'Temp-Build-09' and click Confirm Delete.", "delete_confirm", "deleted"),
        CompositeTaskSpec("comp_del_03", "delete_confirm", "Remove 'Old-Snapshot' and confirm in the confirmation modal.", "delete_confirm", "deleted"),
        # 5. Scroll-to-Item + Click (3)
        CompositeTaskSpec("comp_scroll_01", "scroll_click", "Scroll down the list to find 'Item #24: Export Audit' and click it.", "scroll_click", "item_24"),
        CompositeTaskSpec("comp_scroll_02", "scroll_click", "Scroll down to locate 'Item #28: Rotate Keys' and click it.", "scroll_click", "item_28"),
        CompositeTaskSpec("comp_scroll_03", "scroll_click", "Scroll down the panel until 'Item #26: Sync Mirror' is visible and click it.", "scroll_click", "item_26"),
        # 6. Double-Click & Right-Click Context Menu (2)
        CompositeTaskSpec("comp_dbl_01", "dbl_right_click", "Double-click the file 'release_notes.md' to open it.", "double_click", "opened"),
        CompositeTaskSpec("comp_rclk_01", "dbl_right_click", "Right-click the row 'prod-db-01' and click 'Inspect' in the context menu.", "right_click", "inspected"),
    ]


def render_composite_task_html(spec: CompositeTaskSpec) -> str:
    """Render deterministic self-contained HTML app with `window.__TASK_STATE__` oracle."""
    items_html = "".join(
        f'<div class="row" id="item_{i}" onclick="onScrollItem({i})">Item #{i}: '
        + ("Export Audit" if i == 24 else ("Sync Mirror" if i == 26 else ("Rotate Keys" if i == 28 else f"Regular Entry {i}")))
        + "</div>"
        for i in range(1, 32)
    )
    init_val = json.dumps(spec.initial_value)
    target_val = json.dumps(spec.target_value)
    mode_js = json.dumps(spec.mode)
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{spec.task_id}</title>
<style>
  body {{ font-family: sans-serif; margin: 0; padding: 28px; background: #f4f6f9; color: #1a202c; }}
  .card {{ background: #fff; border: 1px solid #cbd5e0; border-radius: 10px; padding: 24px; max-width: 760px; margin: 20px auto; }}
  input {{ font-size: 18px; padding: 10px 14px; width: 420px; border: 2px solid #4a5568; border-radius: 6px; }}
  button {{ font-size: 16px; padding: 10px 18px; border-radius: 6px; border: none; cursor: pointer; background: #2b6cb0; color: #fff; }}
  button.danger {{ background: #c53030; }}
  .modal-bg {{ position: fixed; inset: 0; background: rgba(0,0,0,0.45); display: flex; align-items: center; justify-content: center; }}
  .modal {{ background: #fff; padding: 28px; border-radius: 10px; width: 420px; text-align: center; }}
  .scroll-box {{ height: 260px; overflow-y: auto; border: 2px solid #cbd5e0; border-radius: 8px; padding: 8px; background: #fff; }}
  .row {{ padding: 14px 12px; margin: 6px 0; border: 1px solid #e2e8f0; border-radius: 6px; cursor: pointer; font-size: 16px; }}
  .row:hover {{ background: #ebf8ff; }}
  .ctx-menu {{ position: fixed; background: #fff; border: 2px solid #2d3748; border-radius: 6px; padding: 6px 0; min-width: 140px; box-shadow: 0 4px 12px rgba(0,0,0,0.18); display: none; }}
  .ctx-item {{ padding: 10px 16px; cursor: pointer; font-size: 15px; }}
  .ctx-item:hover {{ background: #bee3f8; }}
  #find-bar {{ display: none; margin-top: 16px; padding: 12px; background: #fefcbf; border: 2px solid #d69e2e; border-radius: 6px; font-weight: bold; }}
</style></head>
<body>
<div class="card">
  <h2>Task Workspace ({spec.category})</h2>
  <p id="task-desc">{spec.goal}</p>
  <div id="mount"></div>
  <div id="find-bar">Quick Find Active (Ctrl+F)</div>
  <div id="status" style="margin-top:14px;font-weight:bold;color:#2b6cb0;">Status: Ready</div>
</div>
<div id="ctx" class="ctx-menu"><div class="ctx-item" id="ctx-inspect" onclick="onInspect()">Inspect</div></div>
<script>
const MODE = {mode_js};
const INIT_VAL = {init_val};
const TARGET_VAL = {target_val};
window.__TASK_STATE__ = {{ passed: false, events: [] }};

function markPass(reason) {{
  window.__TASK_STATE__.passed = true;
  window.__TASK_STATE__.events.push("PASS:" + reason);
  document.getElementById("status").textContent = "Status: COMPLETED (" + reason + ")";
}}

const mount = document.getElementById("mount");
if (MODE === "search_enter") {{
  mount.innerHTML = '<input id="search-box" placeholder="Search..." />';
  const inp = document.getElementById("search-box");
  inp.addEventListener("keydown", (e) => {{
    if (e.key === "Enter" && inp.value.trim().toLowerCase() === TARGET_VAL.toLowerCase()) {{
      markPass("search_enter");
    }}
  }});
}} else if (MODE === "clear_retype") {{
  mount.innerHTML = '<input id="edit-box" value="" />';
  const inp = document.getElementById("edit-box");
  inp.value = INIT_VAL;
  inp.addEventListener("input", () => {{
    if (inp.value.trim() === TARGET_VAL) markPass("clear_retype");
  }});
}} else if (MODE === "shortcut_ctrl_f") {{
  mount.innerHTML = '<p>Press <b>Ctrl+F</b> anywhere on this workspace to open Quick Find.</p>';
  window.addEventListener("keydown", (e) => {{
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "f") {{
      e.preventDefault();
      document.getElementById("find-bar").style.display = "block";
      markPass("ctrl_f");
    }}
  }});
}} else if (MODE === "shortcut_esc") {{
  const bg = document.createElement("div");
  bg.id = "esc-modal";
  bg.className = "modal-bg";
  bg.innerHTML = '<div class="modal"><h3>Blocking Notice</h3><p>Press Escape to dismiss this dialog.</p></div>';
  document.body.appendChild(bg);
  window.addEventListener("keydown", (e) => {{
    if (e.key === "Escape") {{
      bg.remove();
      markPass("esc_dismiss");
    }}
  }});
}} else if (MODE === "delete_confirm") {{
  mount.innerHTML = '<div class="row" style="display:flex;justify-content:space-between;align-items:center;"><span>Target Item</span><button id="del-btn" class="danger" onclick="openConfirm()">Delete</button></div>';
  window.openConfirm = function() {{
    const bg = document.createElement("div");
    bg.id = "confirm-bg";
    bg.className = "modal-bg";
    bg.innerHTML = '<div class="modal"><h3>Confirm Delete?</h3><p>This cannot be undone.</p><button id="confirm-del" class="danger" onclick="doDel()">Confirm Delete</button></div>';
    document.body.appendChild(bg);
  }};
  window.doDel = function() {{
    const bg = document.getElementById("confirm-bg");
    if (bg) bg.remove();
    markPass("delete_confirm");
  }};
}} else if (MODE === "scroll_click") {{
  mount.innerHTML = '<div class="scroll-box" id="sbox">{items_html}</div>';
  window.onScrollItem = function(i) {{
    if ("item_" + i === TARGET_VAL) markPass("scroll_item_" + i);
  }};
}} else if (MODE === "double_click") {{
  mount.innerHTML = '<div class="row" id="dbl-row" ondblclick="markPass(\\'double_click\\')">📄 release_notes.md (Double-click to open)</div>';
}} else if (MODE === "right_click") {{
  mount.innerHTML = '<div class="row" id="rclk-row">🗄️ prod-db-01 (Right-click for options)</div>';
  const r = document.getElementById("rclk-row");
  r.addEventListener("contextmenu", (e) => {{
    e.preventDefault();
    const m = document.getElementById("ctx");
    m.style.left = e.clientX + "px";
    m.style.top = e.clientY + "px";
    m.style.display = "block";
  }});
  window.onInspect = function() {{
    document.getElementById("ctx").style.display = "none";
    markPass("right_click_inspect");
  }};
}}
</script></body></html>"""


def _start_local_server(tasks: Sequence[CompositeTaskSpec]) -> Tuple[ThreadingHTTPServer, int]:
    html_by_id = {t.task_id: render_composite_task_html(t).encode("utf-8") for t in tasks}

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            tid = self.path.lstrip("/").split("?")[0]
            body = html_by_id.get(tid, b"<h1>Not Found</h1>")
            self.send_response(200 if tid in html_by_id else 404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, port


def evaluate_composite_20(
    runner: Any,
    tasks: Optional[Sequence[CompositeTaskSpec]] = None,
    width: int = 1280,
    height: int = 704,
) -> Dict[str, Any]:
    """Run all 20 composite tasks in headless Chromium against a live `StatefulSessionRunner`."""
    from playwright.sync_api import sync_playwright
    from skydive.eval.batch0_eval import _execute_playwright_action

    task_list = list(tasks) if tasks is not None else build_composite_20_tasks()
    server, port = _start_local_server(task_list)
    per_task: List[Dict[str, Any]] = []
    by_cat: Dict[str, List[bool]] = {}
    try:
        with sync_playwright() as pw:
            import os
            exec_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
            launch_kw: Dict[str, Any] = {
                "headless": True,
                "args": ["--no-sandbox", "--disable-dev-shm-usage"],
            }
            if exec_path:
                launch_kw["executable_path"] = exec_path
            browser = pw.chromium.launch(**launch_kw)
            context = browser.new_context(viewport={"width": width, "height": height})
            page = context.new_page()
            for spec in task_list:
                page.goto(f"http://127.0.0.1:{port}/{spec.task_id}", wait_until="domcontentloaded")
                page.wait_for_selector("#status", timeout=3000)
                t0 = time.monotonic()
                img0 = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                last_img = img0
                emb0 = runner.vit.encode_frame(img0)
                runner.start_session(initial_frame_embeds=emb0, timestamp_sec=0.0, user_goal=spec.goal)

                passed = False
                actions_taken: List[str] = []
                for step_i in range(spec.max_ticks):
                    out = runner.decode_micro_turn()
                    if out.parsed_action is not None:
                        if out.parsed_action.action_type == ActionType.ZOOM.value and out.parsed_action.bbox is not None:
                            from skydive.eval.batch0_eval import _crop_image_for_zoom

                            actions_taken.append(out.parsed_action.render_action_text(wrap_tags=False))
                            crop_img = _crop_image_for_zoom(last_img, out.parsed_action.bbox)
                            zoom_emb = runner.vit.encode_frame(crop_img)
                            runner.ingest_zoom_observation(
                                zoom_embeds=zoom_emb,
                                bbox=out.parsed_action.bbox,
                                timestamp_sec=time.monotonic() - t0,
                            )
                            continue
                        try:
                            step_global = runner.resolve_action_to_global(out.parsed_action)
                        except RuntimeError:
                            step_global = out.parsed_action
                        actions_taken.append(step_global.render_action_text(wrap_tags=False))
                        pre_act_embeds = (
                            runner.gate.belief_ref.detach().clone()
                            if runner.gate.belief_ref is not None
                            else None
                        )
                        from skydive.mac.console import target_pixels_changed

                        pre_img = last_img
                        page.wait_for_timeout(17)
                        fresh_img = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                        fresh_emb = runner.vit.encode_frame(fresh_img)
                        ts_guard = time.monotonic() - t0
                        px_changed = target_pixels_changed(step_global, pre_img, fresh_img)
                        dec = runner.guard.evaluate(
                            step=step_global,
                            timestamp_sec=ts_guard,
                            pre_act_embeds=pre_act_embeds,
                            fresh_embeds=fresh_emb,
                            pixel_changed_override=px_changed,
                        )
                        if dec.dispatched:
                            _execute_playwright_action(page, step_global, width, height)
                            page.wait_for_timeout(120)
                            img_post = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                            last_img = img_post
                            emb_post = runner.vit.encode_frame(img_post)
                        else:
                            last_img = fresh_img
                            emb_post = fresh_emb
                        ts_now = time.monotonic() - t0
                        runner.ingest_action_ack(ts_now, dec, fresh_frame_embeds=emb_post)
                        runner.ingest_frame_embeds(emb_post, timestamp_sec=ts_now + 0.05)
                    elif out.mode in ("wait", "sleep"):
                        ts_now = time.monotonic() - t0
                        runner.ingest_wait_heartbeat(ts_now)
                    state = page.evaluate("() => window.__TASK_STATE__")
                    if state and state.get("passed"):
                        passed = True
                        break
                per_task.append(
                    {
                        "task_id": spec.task_id,
                        "category": spec.category,
                        "passed": passed,
                        "actions": actions_taken,
                        "elapsed_s": round(time.monotonic() - t0, 3),
                    }
                )
                by_cat.setdefault(spec.category, []).append(passed)
            browser.close()
    finally:
        server.shutdown()

    passed_total = sum(1 for r in per_task if r["passed"])
    return {
        "suite": "eval_composite_20",
        "num_tasks": len(per_task),
        "passed_tasks": passed_total,
        "pass_rate": round(passed_total / float(max(len(per_task), 1)), 4),
        "by_category": {
            cat: {
                "passed": sum(vals),
                "total": len(vals),
                "pass_rate": round(sum(vals) / float(max(len(vals), 1)), 4),
            }
            for cat, vals in by_cat.items()
        },
        "per_task": per_task,
    }


def main() -> None:
    default_base = str(Path(os.environ.get("SKY_OSS_CKPT", "./checkpoints")) / "models" / "Qwen3.5-4B")
    parser = argparse.ArgumentParser(description="Skydive Composite 20-Task Headless Eval")
    parser.add_argument("--model", required=True, help="Checkpoint path")
    parser.add_argument(
        "--base-model",
        default=default_base,
        help="Base HF model path supplying frozen ViT when checkpoint dropped model.visual",
    )
    parser.add_argument("--device-map", default="cuda:0", help="cuda:0 (4B) or auto (multi-GPU Qwen4-35B-A3B)")
    parser.add_argument("--max-memory-gib", type=int, default=None)
    parser.add_argument("--reasoning-effort", default=None, choices=["off", "low", "high", "xhigh"])
    parser.add_argument("--max-uninterrupted-tokens", type=int, default=None)
    parser.add_argument("--force-corner-anchors", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    from skydive.eval.batch0_eval import (
        default_eval_max_tokens,
        detect_checkpoint_corner_anchors,
        load_eval_model_and_vit,
        make_g3_gate_config,
        resolve_eval_model_family_and_effort,
    )
    from skydive.runner.compaction import CompactionConfig
    from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner

    model, tok, pt, vit = load_eval_model_and_vit(
        args.model,
        base_model_path=args.base_model,
        device=args.device_map,
        max_memory_gib=args.max_memory_gib,
    )
    fam, eff = resolve_eval_model_family_and_effort(model, reasoning_effort=args.reasoning_effort)
    use_corners = (
        bool(args.force_corner_anchors)
        if args.force_corner_anchors is not None
        else detect_checkpoint_corner_anchors(args.model, model=model)
    )
    max_toks = (
        int(args.max_uninterrupted_tokens)
        if args.max_uninterrupted_tokens is not None
        else default_eval_max_tokens(fam, eff)
    )
    runner = StatefulSessionRunner(
        model=model,
        tokenizer=tok,
        protocol_tokens=pt,
        vit=vit,
        config=RunnerConfig(
            model_family=fam,
            reasoning_effort=eff,
            max_uninterrupted_tokens=max_toks,
            gate_config=make_g3_gate_config(force_corner_anchors=use_corners),
            compaction_config=CompactionConfig(compaction_mode="c2_watermark_rich_dialogue"),
        ),
    )
    res = evaluate_composite_20(runner)
    res["model_family"] = fam
    res["reasoning_effort"] = eff
    res["force_corner_anchors"] = use_corners
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[eval_composite_20] pass_rate={res['pass_rate']} ({res['passed_tasks']}/{res['num_tasks']})")


if __name__ == "__main__":
    main()
