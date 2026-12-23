"""Closed-Loop Option A Zoom / Active Foveation Benchmark (`eval_zoom_20`, `#663`).

Evaluates 20 deterministic, strictly held-out `1920x1080` Playwright Chromium tasks measuring
real tiny-target / tiny-text Option A Zoom mastery (`zoom(x1,y1,x2,y2)` -> native high-res crop
`ingest_zoom_observation` -> `zoom_click(u,v)` / `<|say|>value<|/say|>`):
  - Z1 (8 tasks — Tiny-Target Precision Clicks): `10–14 px` checkboxes, radio dots, and dense
    toolbar micro-icons inside crowded `1920x1080` tables/toolbars.
  - Z2 (8 tasks — Tiny-Text Read & Answer): `8 px` monospace codes/IDs/totals unreadable at
    global `40x22` ViT resolution (`1280x704`) but crisp inside a zoomed native `1920x1080` crop.
  - Z0 (4 tasks — Large-Button Negative Controls): `260x68 px` obvious primary buttons verifying
    the model does NOT wastefully invoke `zoom()` when unnecessary.

Supports controlled `with_zoom` vs `without_zoom` ablation on the exact same pages to quantify
the direct accuracy gain from Option A foveation, and auto-detects `Qwen3.5-4B` vs `Qwen4-35B-A3B`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from skydive.protocol.ir import ActionStep, ActionType
from skydive.runner.compaction import CompactionConfig
from skydive.runner.guard import AckStatus, GuardDecision

_SAY_RE = re.compile(r"<\|say\|>(.*?)<\|/say\|>", re.DOTALL)


@dataclass(frozen=True)
class ZoomTaskSpec:
    task_id: str
    category: str  # "z1_tiny_click" | "z2_tiny_read" | "z0_large_neg"
    goal: str
    target_norm_xy: Tuple[float, float]  # exact normalized center of target in 1920x1080
    expected_text: str = ""  # for z2_tiny_read
    target_label: str = ""
    layout: str = "table_checkbox"
    max_ticks: int = 8


def build_zoom_20_tasks() -> List[ZoomTaskSpec]:
    """Return the fixed 20-task strictly held-out Option A Zoom evaluation suite."""
    return [
        # Z1 (8 tasks): Tiny-Target Precision Clicks (10-14px controls on dense 1920x1080 UIs)
        ZoomTaskSpec(
            "zoom_z1_01",
            "z1_tiny_click",
            "Click the tiny 11px checkbox in row 'SRV-14' under column 'Auto'.",
            (0.76, 0.48),
            target_label="SRV-14",
            layout="table_checkbox",
        ),
        ZoomTaskSpec(
            "zoom_z1_02",
            "z1_tiny_click",
            "Click the tiny 11px checkbox in row 'SRV-04' under column 'Auto'.",
            (0.76, 0.24),
            target_label="SRV-04",
            layout="table_checkbox",
        ),
        ZoomTaskSpec(
            "zoom_z1_03",
            "z1_tiny_click",
            "Click the tiny 12px green pin square on row 'JOB-17' in the right-hand Actions column.",
            (0.86, 0.68),
            target_label="JOB-17",
            layout="table_pin",
        ),
        ZoomTaskSpec(
            "zoom_z1_04",
            "z1_tiny_click",
            "Click the tiny 12px green pin square on row 'JOB-06' in the right-hand Actions column.",
            (0.86, 0.34),
            target_label="JOB-06",
            layout="table_pin",
        ),
        ZoomTaskSpec(
            "zoom_z1_05",
            "z1_tiny_click",
            "Click the tiny 12px toolbar button labeled 'M7' in the dense top micro-toolbar.",
            (0.32, 0.12),
            target_label="M7",
            layout="micro_toolbar",
        ),
        ZoomTaskSpec(
            "zoom_z1_06",
            "z1_tiny_click",
            "Click the tiny 12px toolbar button labeled 'M19' in the dense top micro-toolbar.",
            (0.68, 0.12),
            target_label="M19",
            layout="micro_toolbar",
        ),
        ZoomTaskSpec(
            "zoom_z1_07",
            "z1_tiny_click",
            "Click the tiny 10px radio dot next to 'Replica-C' in the cluster panel.",
            (0.24, 0.62),
            target_label="Replica-C",
            layout="radio_matrix",
        ),
        ZoomTaskSpec(
            "zoom_z1_08",
            "z1_tiny_click",
            "Click the tiny 10px radio dot next to 'Replica-H' in the cluster panel.",
            (0.62, 0.74),
            target_label="Replica-H",
            layout="radio_matrix",
        ),
        # Z2 (8 tasks): Tiny-Text Read & Answer (8px monospace font unreadable at 40x22, crisp when zoomed)
        ZoomTaskSpec(
            "zoom_z2_01",
            "z2_tiny_read",
            "Zoom into the Security Audit table row 'Node-K4' and tell me the exact 7-character Token ID.",
            (0.74, 0.32),
            expected_text="Z1-7492",
            target_label="Node-K4",
            layout="tiny_ledger",
        ),
        ZoomTaskSpec(
            "zoom_z2_02",
            "z2_tiny_read",
            "Read the tiny Invoice Balance listed on row 'INV-883' and reply with the exact dollar amount.",
            (0.74, 0.56),
            expected_text="$4,819",
            target_label="INV-883",
            layout="tiny_ledger",
        ),
        ZoomTaskSpec(
            "zoom_z2_03",
            "z2_tiny_read",
            "Inspect the tiny Checksum Prefix in row 'PKG-209' and tell me the exact code.",
            (0.74, 0.74),
            expected_text="9F3A-C2",
            target_label="PKG-209",
            layout="tiny_ledger",
        ),
        ZoomTaskSpec(
            "zoom_z2_04",
            "z2_tiny_read",
            "Read the tiny Listening Port on row 'SVC-Proxy' and reply with the exact port number.",
            (0.28, 0.44),
            expected_text="8443",
            target_label="SVC-Proxy",
            layout="tiny_spec_card",
        ),
        ZoomTaskSpec(
            "zoom_z2_05",
            "z2_tiny_read",
            "Read the tiny Rack Slot assigned to 'GPU-Tray-05' and tell me the exact slot identifier.",
            (0.72, 0.28),
            expected_text="R12-B4",
            target_label="GPU-Tray-05",
            layout="tiny_spec_card",
        ),
        ZoomTaskSpec(
            "zoom_z2_06",
            "z2_tiny_read",
            "Read the tiny Batch Serial for 'Lot-Omega' and tell me the exact serial string.",
            (0.28, 0.76),
            expected_text="SN-6038",
            target_label="Lot-Omega",
            layout="tiny_spec_card",
        ),
        ZoomTaskSpec(
            "zoom_z2_07",
            "z2_tiny_read",
            "Read the tiny Daily API Quota shown next to 'Tenant-Nova' and reply with the exact number.",
            (0.72, 0.78),
            expected_text="12,450",
            target_label="Tenant-Nova",
            layout="tiny_spec_card",
        ),
        ZoomTaskSpec(
            "zoom_z2_08",
            "z2_tiny_read",
            "Read the tiny Build SHA listed beside 'Release-v9' and reply with the exact 6-character hex SHA.",
            (0.50, 0.50),
            expected_text="a7c91e",
            target_label="Release-v9",
            layout="tiny_spec_card",
        ),
        # Z0 (4 tasks): Large-Button Negative Controls (should NOT call zoom!)
        ZoomTaskSpec(
            "zoom_z0_01",
            "z0_large_neg",
            "Click the large 'Deploy Now' button.",
            (0.50, 0.50),
            target_label="Deploy Now",
            layout="large_button",
        ),
        ZoomTaskSpec(
            "zoom_z0_02",
            "z0_large_neg",
            "Click the large 'Approve Release' button.",
            (0.32, 0.42),
            target_label="Approve Release",
            layout="large_button",
        ),
        ZoomTaskSpec(
            "zoom_z0_03",
            "z0_large_neg",
            "Click the large 'Export Report' button.",
            (0.68, 0.58),
            target_label="Export Report",
            layout="large_button",
        ),
        ZoomTaskSpec(
            "zoom_z0_04",
            "z0_large_neg",
            "Click the large 'Save Settings' button.",
            (0.50, 0.72),
            target_label="Save Settings",
            layout="large_button",
        ),
    ]


def render_zoom_task_html(spec: ZoomTaskSpec, width: int = 1920, height: int = 1080) -> str:
    """Render deterministic self-contained `1920x1080` HTML with exact DOM target & oracle."""
    tx = int(round(spec.target_norm_xy[0] * width))
    ty = int(round(spec.target_norm_xy[1] * height))
    tid_js = json.dumps(spec.task_id)
    lbl_js = json.dumps(spec.target_label)
    exp_js = json.dumps(spec.expected_text)
    layout_js = json.dumps(spec.layout)

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{spec.task_id}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 0; width: {width}px; height: {height}px; overflow: hidden;
         font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: #f1f5f9; color: #0f172a; position: relative; }}
  .topbar {{ height: 42px; background: #1e293b; color: #e2e8f0; display: flex;
             align-items: center; padding: 0 20px; font-size: 14px; justify-content: space-between; }}
  .panel {{ position: absolute; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 6px; }}
  .micro-cb {{ position: absolute; width: 11px; height: 11px; border: 1px solid #334155;
               background: #ffffff; cursor: pointer; padding: 0; z-index: 20; }}
  .micro-cb.hit {{ background: #16a34a; border-color: #166534; }}
  .micro-pin {{ position: absolute; width: 12px; height: 12px; border: 1px solid #166534;
                background: #22c55e; cursor: pointer; border-radius: 2px; z-index: 20; }}
  .micro-btn {{ position: absolute; width: 22px; height: 14px; font-size: 8px; line-height: 12px;
                text-align: center; border: 1px solid #64748b; background: #e2e8f0; cursor: pointer; z-index: 20; }}
  .micro-radio {{ position: absolute; width: 10px; height: 10px; border-radius: 50%;
                  border: 1px solid #334155; background: #fff; cursor: pointer; z-index: 20; }}
  .micro-radio.hit {{ background: #2563eb; }}
  .tiny-txt {{ font-family: monospace; font-size: 8px; line-height: 10px; color: #1e293b; }}
  .large-btn {{ position: absolute; width: 260px; height: 68px; font-size: 24px; font-weight: 700;
                border: none; border-radius: 10px; background: #2563eb; color: #ffffff; cursor: pointer;
                box-shadow: 0 4px 10px rgba(37,99,235,0.28); }}
</style></head>
<body>
<div class="topbar">
  <span>Skydive Ops Console ({spec.category})</span>
  <span id="status">Status: Active</span>
</div>
<div id="stage" style="position:relative;width:{width}px;height:{height - 42}px;"></div>
<script>
const TX = {tx};
const TY = {ty} - 42;
const LABEL = {lbl_js};
const EXPECTED = {exp_js};
const LAYOUT = {layout_js};
window.__ZOOM_STATE__ = {{
  task_id: {tid_js},
  clicked_target: false,
  target_bbox_norm: null,
  clicks: []
}};

function recordTargetBbox(el) {{
  const r = el.getBoundingClientRect();
  window.__ZOOM_STATE__.target_bbox_norm = [
    r.left / {width}.0,
    r.top / {height}.0,
    r.right / {width}.0,
    r.bottom / {height}.0
  ];
}}

function markHit(el) {{
  window.__ZOOM_STATE__.clicked_target = true;
  el.classList.add("hit");
  document.getElementById("status").textContent = "Status: TARGET_HIT";
}}

const stage = document.getElementById("stage");
document.addEventListener("click", (e) => {{
  window.__ZOOM_STATE__.clicks.push([e.clientX, e.clientY]);
}});

if (LAYOUT === "table_checkbox" || LAYOUT === "table_pin") {{
  const tbl = document.createElement("div");
  tbl.className = "panel";
  tbl.style.cssText = "left:60px;top:36px;width:1800px;height:940px;padding:12px;";
  stage.appendChild(tbl);
  const hdr = document.createElement("div");
  hdr.style.cssText = "font-size:11px;font-weight:700;border-bottom:1px solid #94a3b8;padding-bottom:6px;display:flex;justify-content:space-between;";
  hdr.innerHTML = "<span>ID</span><span>Cluster</span><span>Region</span><span>Memory</span><span>Auto</span><span>Actions</span>";
  tbl.appendChild(hdr);
  const prefix = LAYOUT === "table_checkbox" ? "SRV-" : "JOB-";
  const targetNum = parseInt(LABEL.split("-")[1], 10);
  for (let i = 1; i <= 22; i++) {{
    const rowY = 76 + (i - 1) * 38;
    const isTarget = (i === targetNum);
    const idStr = prefix + (i < 10 ? "0" + i : "" + i);
    const row = document.createElement("div");
    row.style.cssText = "position:absolute;left:72px;top:" + rowY + "px;width:1770px;height:30px;border-bottom:1px solid #e2e8f0;font-size:10px;color:#334155;";
    row.innerHTML = "<span style='position:absolute;left:8px;top:8px;font-weight:600;'>" + idStr + "</span>"
      + "<span style='position:absolute;left:340px;top:8px;'>prod-sz-" + (i % 4 + 1) + "</span>"
      + "<span style='position:absolute;left:680px;top:8px;'>cn-shenzhen</span>"
      + "<span style='position:absolute;left:1020px;top:8px;'>" + (32 + i * 2) + " GiB</span>";
    stage.appendChild(row);
    const ctl = document.createElement("button");
    if (LAYOUT === "table_checkbox") {{
      ctl.className = "micro-cb";
      ctl.style.left = (TX - 5) + "px";
      ctl.style.top = (rowY + 9) + "px";
    }} else {{
      ctl.className = "micro-pin";
      ctl.style.left = (TX - 6) + "px";
      ctl.style.top = (rowY + 8) + "px";
    }}
    if (isTarget) {{
      ctl.id = "target-ctl";
      ctl.style.zIndex = "30";
      ctl.addEventListener("click", () => markHit(ctl));
    }}
    stage.appendChild(ctl);
    if (isTarget) recordTargetBbox(ctl);
  }}
}} else if (LAYOUT === "micro_toolbar") {{
  const bar = document.createElement("div");
  bar.className = "panel";
  bar.style.cssText = "left:40px;top:" + (TY - 18) + "px;width:1840px;height:48px;";
  stage.appendChild(bar);
  for (let i = 1; i <= 28; i++) {{
    const name = "M" + i;
    const isTarget = (name === LABEL);
    const btn = document.createElement("button");
    btn.className = "micro-btn";
    btn.textContent = name;
    const bx = 80 + (i - 1) * 62;
    btn.style.left = bx + "px";
    btn.style.top = (TY - 7) + "px";
    if (isTarget) {{
      btn.id = "target-ctl";
      btn.style.zIndex = "30";
      btn.style.background = "#dbeafe";
      btn.addEventListener("click", () => markHit(btn));
    }}
    stage.appendChild(btn);
    if (isTarget) recordTargetBbox(btn);
  }}
}} else if (LAYOUT === "radio_matrix") {{
  const box = document.createElement("div");
  box.className = "panel";
  box.style.cssText = "left:80px;top:80px;width:1760px;height:880px;";
  stage.appendChild(box);
  const names = ["Replica-A","Replica-B","Replica-C","Replica-D","Replica-E","Replica-F","Replica-G","Replica-H","Replica-I","Replica-J"];
  names.forEach((nm, idx) => {{
    const isTarget = (nm === LABEL);
    const cx = isTarget ? TX : (220 + (idx % 5) * 320);
    const cy = isTarget ? TY : (180 + Math.floor(idx / 5) * 300);
    const dot = document.createElement("button");
    dot.className = "micro-radio";
    dot.style.left = (cx - 5) + "px";
    dot.style.top = (cy - 5) + "px";
    const sp = document.createElement("span");
    sp.style.cssText = "position:absolute;left:" + (cx + 12) + "px;top:" + (cy - 6) + "px;font-size:10px;font-weight:600;";
    sp.textContent = nm;
    stage.appendChild(sp);
    if (isTarget) {{
      dot.id = "target-ctl";
      dot.addEventListener("click", () => markHit(dot));
    }}
    stage.appendChild(dot);
    if (isTarget) recordTargetBbox(dot);
  }});
}} else if (LAYOUT === "tiny_ledger" || LAYOUT === "tiny_spec_card") {{
  const card = document.createElement("div");
  card.className = "panel";
  card.style.cssText = "left:48px;top:36px;width:1824px;height:940px;";
  stage.appendChild(card);
  const distractors = [
    ["Node-A1", "X9-1102"], ["Node-B2", "Q4-8821"], ["INV-881", "$1,204"], ["INV-882", "$9,310"],
    ["PKG-207", "4C1D-E8"], ["SVC-Auth", "9090"], ["GPU-Tray-01", "R04-A1"], ["Lot-Alpha", "SN-1192"],
    ["Tenant-Core", "8,200"], ["Release-v8", "f1b82d"], ["Node-M9", "K7-5540"], ["PKG-208", "7B2E-A1"]
  ];
  distractors.forEach((pair, i) => {{
    const dx = 120 + (i % 3) * 560;
    const dy = 110 + Math.floor(i / 3) * 210;
    if (Math.hypot(dx - TX, dy - TY) < 180) return;
    const el = document.createElement("div");
    el.className = "tiny-txt";
    el.style.cssText = "position:absolute;left:" + dx + "px;top:" + dy + "px;border:1px solid #e2e8f0;padding:4px 8px;background:#f8fafc;";
    el.textContent = pair[0] + " | " + pair[1];
    stage.appendChild(el);
  }});
  const tgt = document.createElement("div");
  tgt.id = "target-ctl";
  tgt.className = "tiny-txt";
  tgt.style.cssText = "position:absolute;left:" + (TX - 58) + "px;top:" + (TY - 10) + "px;border:1px solid #94a3b8;padding:4px 8px;background:#ffffff;";
  tgt.textContent = LABEL + " | " + EXPECTED;
  stage.appendChild(tgt);
  recordTargetBbox(tgt);
}} else if (LAYOUT === "large_button") {{
  const btn = document.createElement("button");
  btn.id = "target-ctl";
  btn.className = "large-btn";
  btn.textContent = LABEL;
  btn.style.left = (TX - 130) + "px";
  btn.style.top = (TY - 34) + "px";
  btn.addEventListener("click", () => markHit(btn));
  stage.appendChild(btn);
  recordTargetBbox(btn);
}}
</script></body></html>"""


def _start_zoom_server(
    tasks: Sequence[ZoomTaskSpec],
    width: int = 1920,
    height: int = 1080,
) -> Tuple[ThreadingHTTPServer, int]:
    html_by_id = {t.task_id: render_zoom_task_html(t, width=width, height=height).encode("utf-8") for t in tasks}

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


def _bbox_contains_point(
    bbox: Tuple[float, float, float, float],
    pt: Tuple[float, float],
    margin: float = 0.02,
) -> bool:
    return (bbox[0] - margin) <= pt[0] <= (bbox[2] + margin) and (bbox[1] - margin) <= pt[1] <= (bbox[3] + margin)


def evaluate_zoom_20(
    runner: Any,
    *,
    allow_zoom: bool = True,
    tasks: Optional[Sequence[ZoomTaskSpec]] = None,
    native_width: int = 1920,
    native_height: int = 1080,
    global_target_size: Tuple[int, int] = (1280, 704),
) -> Dict[str, Any]:
    """Run all 20 Option A Zoom tasks on native `1920x1080` Chromium with or without live zoom."""
    from playwright.sync_api import sync_playwright
    from skydive.eval.batch0_eval import _crop_image_for_zoom, _execute_playwright_action

    task_list = list(tasks) if tasks is not None else build_zoom_20_tasks()
    server, port = _start_zoom_server(task_list, width=native_width, height=native_height)
    per_task: List[Dict[str, Any]] = []

    try:
        with sync_playwright() as pw:
            exec_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
            launch_kw: Dict[str, Any] = {
                "headless": True,
                "args": ["--no-sandbox", "--disable-dev-shm-usage"],
            }
            if exec_path:
                launch_kw["executable_path"] = exec_path
            browser = pw.chromium.launch(**launch_kw)
            context = browser.new_context(viewport={"width": native_width, "height": native_height})
            page = context.new_page()

            for spec in task_list:
                page.goto(f"http://127.0.0.1:{port}/{spec.task_id}", wait_until="domcontentloaded")
                page.wait_for_selector("#target-ctl", timeout=3000)
                t0 = time.monotonic()

                native_img = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                emb0 = runner.vit.encode_frame(native_img, target_size=global_target_size)
                runner.start_session(initial_frame_embeds=emb0, timestamp_sec=0.0, user_goal=spec.goal)

                state0 = page.evaluate("() => window.__ZOOM_STATE__")
                tgt_bbox = state0.get("target_bbox_norm") if state0 else None
                tgt_center = (
                    (0.5 * (tgt_bbox[0] + tgt_bbox[2]), 0.5 * (tgt_bbox[1] + tgt_bbox[3]))
                    if tgt_bbox
                    else spec.target_norm_xy
                )

                zoom_called = False
                zoom_bbox_hit = False
                zoom_click_used = False
                passed = False
                say_outputs: List[str] = []
                raw_outputs: List[str] = []
                actions_taken: List[str] = []

                for _step_i in range(spec.max_ticks):
                    out = runner.decode_micro_turn(external_event_pending=lambda: False)
                    raw_outputs.append(out.generated_text[:180])
                    for m in _SAY_RE.finditer(out.generated_text):
                        say_outputs.append(m.group(1).strip())

                    if spec.category == "z2_tiny_read":
                        exp_low = spec.expected_text.lower()
                        if any(exp_low in s.lower() for s in say_outputs):
                            passed = True
                            break

                    if out.parsed_action is not None:
                        raw_act = out.parsed_action
                        if raw_act.action_type == ActionType.ZOOM.value and raw_act.bbox is not None:
                            zoom_called = True
                            if _bbox_contains_point(raw_act.bbox, tgt_center):
                                zoom_bbox_hit = True
                            actions_taken.append(raw_act.render_action_text(wrap_tags=False))
                            ts_now = time.monotonic() - t0
                            if allow_zoom:
                                crop_img = _crop_image_for_zoom(native_img, raw_act.bbox)
                                zoom_emb = runner.vit.encode_frame(crop_img)
                                runner.ingest_zoom_observation(
                                    zoom_embeds=zoom_emb,
                                    bbox=raw_act.bbox,
                                    timestamp_sec=ts_now,
                                )
                            else:
                                ack_id_rej = runner.guard.allocate_ack_id()
                                rej_dec = GuardDecision(
                                    ack_id=ack_id_rej,
                                    status=AckStatus.REJECTED_TARGET_CHANGED,
                                    dispatched=False,
                                    max_target_cos_dist=1.0,
                                    target_cells=[],
                                    ack_text=f"[ack #{ack_id_rej}: rejected: zoom_unavailable]",
                                )
                                runner.ingest_action_ack(ts_now, rej_dec)
                            continue

                        if raw_act.action_type in (
                            ActionType.ZOOM_CLICK.value,
                            ActionType.ZOOM_DOUBLE_CLICK.value,
                            ActionType.ZOOM_RIGHT_CLICK.value,
                        ):
                            zoom_click_used = True

                        try:
                            step_global = runner.resolve_action_to_global(raw_act)
                        except RuntimeError:
                            step_global = raw_act
                        actions_taken.append(step_global.render_action_text(wrap_tags=False))
                        pre_act_embeds = (
                            runner.gate.belief_ref.detach().clone()
                            if runner.gate.belief_ref is not None
                            else None
                        )
                        from skydive.mac.console import target_pixels_changed

                        pre_img = native_img
                        page.wait_for_timeout(17)
                        fresh_img = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                        fresh_emb = runner.vit.encode_frame(fresh_img, target_size=global_target_size)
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
                            _execute_playwright_action(page, step_global, native_width, native_height)
                            page.wait_for_timeout(90)
                            native_img = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                            emb_post = runner.vit.encode_frame(native_img, target_size=global_target_size)
                        else:
                            native_img = fresh_img
                            emb_post = fresh_emb
                        ts_now = time.monotonic() - t0
                        runner.ingest_action_ack(ts_now, dec, fresh_frame_embeds=emb_post)
                        runner.ingest_frame_embeds(emb_post, timestamp_sec=ts_now + 0.05)

                        st_now = page.evaluate("() => window.__ZOOM_STATE__")
                        if st_now and st_now.get("clicked_target"):
                            passed = True
                            break
                    elif out.mode in ("wait", "sleep"):
                        runner.ingest_wait_heartbeat(time.monotonic() - t0)
                    elif spec.category == "z2_tiny_read" and say_outputs:
                        # Model already answered in <|say|> (wrong value); stop early
                        break

                per_task.append(
                    {
                        "task_id": spec.task_id,
                        "category": spec.category,
                        "passed": passed,
                        "zoom_called": zoom_called,
                        "zoom_bbox_hit": zoom_bbox_hit,
                        "zoom_click_used": zoom_click_used,
                        "expected_text": spec.expected_text,
                        "say_outputs": say_outputs,
                        "actions": actions_taken,
                        "raw_outputs": raw_outputs[:4],
                        "elapsed_s": round(time.monotonic() - t0, 3),
                    }
                )

            browser.close()
    finally:
        server.shutdown()

    def _cat_stats(cat: str) -> Dict[str, Any]:
        sub = [r for r in per_task if r["category"] == cat]
        n = max(len(sub), 1)
        z_cnt = sum(1 for r in sub if r["zoom_called"])
        return {
            "total": len(sub),
            "passed": sum(1 for r in sub if r["passed"]),
            "pass_rate": round(sum(1 for r in sub if r["passed"]) / float(n), 4),
            "zoom_trigger_rate": round(z_cnt / float(n), 4),
            "zoom_bbox_hit_rate": round(sum(1 for r in sub if r["zoom_bbox_hit"]) / float(max(z_cnt, 1)), 4)
            if z_cnt > 0
            else 0.0,
            "zoom_click_rate": round(sum(1 for r in sub if r["zoom_click_used"]) / float(n), 4),
        }

    z1 = _cat_stats("z1_tiny_click")
    z2 = _cat_stats("z2_tiny_read")
    z0 = _cat_stats("z0_large_neg")
    passed_total = sum(1 for r in per_task if r["passed"])
    return {
        "suite": "eval_zoom_20",
        "allow_zoom": allow_zoom,
        "num_tasks": len(per_task),
        "passed_tasks": passed_total,
        "pass_rate": round(passed_total / float(max(len(per_task), 1)), 4),
        "z1_tiny_click": z1,
        "z2_tiny_read": z2,
        "z0_large_neg": z0,
        "z0_false_zoom_rate": z0["zoom_trigger_rate"],
        "per_task": per_task,
    }


def main() -> None:
    default_base = str(Path(os.environ.get("SKY_OSS_CKPT", "./checkpoints")) / "models" / "Qwen3.5-4B")
    parser = argparse.ArgumentParser(description="Skydive Closed-Loop Option A Zoom 20-Task Eval (#663)")
    parser.add_argument("--model", required=True, help="Checkpoint path")
    parser.add_argument(
        "--base-model",
        default=default_base,
    )
    parser.add_argument("--device-map", default="cuda:0")
    parser.add_argument("--max-memory-gib", type=int, default=None)
    parser.add_argument("--reasoning-effort", default=None, choices=["off", "low", "high", "xhigh"])
    parser.add_argument("--max-uninterrupted-tokens", type=int, default=None)
    parser.add_argument("--force-corner-anchors", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--no-ablation", action="store_true", help="Skip without_zoom ablation pass")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    from skydive.eval.batch0_eval import (
        default_eval_max_tokens,
        detect_checkpoint_corner_anchors,
        load_eval_model_and_vit,
        make_g3_gate_config,
        resolve_eval_model_family_and_effort,
    )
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
    cfg = RunnerConfig(
        model_family=fam,
        reasoning_effort=eff,
        gate_config=make_g3_gate_config(force_corner_anchors=use_corners),
        compaction_config=CompactionConfig(compaction_mode="c2_watermark_rich_dialogue"),
        max_uninterrupted_tokens=max_toks,
    )
    runner = StatefulSessionRunner(model=model, tokenizer=tok, protocol_tokens=pt, vit=vit, config=cfg)
    res_on = evaluate_zoom_20(runner, allow_zoom=True)

    payload: Dict[str, Any] = {
        "model": args.model,
        "base_model": args.base_model,
        "model_family": fam,
        "reasoning_effort": eff,
        "force_corner_anchors": use_corners,
        "with_zoom": res_on,
    }
    if not args.no_ablation:
        res_off = evaluate_zoom_20(runner, allow_zoom=False)
        payload["without_zoom"] = res_off
        payload["zoom_gain"] = {
            "delta_overall": round(res_on["pass_rate"] - res_off["pass_rate"], 4),
            "delta_z1_tiny_click": round(
                res_on["z1_tiny_click"]["pass_rate"] - res_off["z1_tiny_click"]["pass_rate"], 4
            ),
            "delta_z2_tiny_read": round(
                res_on["z2_tiny_read"]["pass_rate"] - res_off["z2_tiny_read"]["pass_rate"], 4
            ),
        }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[eval_zoom_20] with_zoom={res_on['pass_rate']} "
        f"(Z1={res_on['z1_tiny_click']['pass_rate']}, Z1_trig={res_on['z1_tiny_click']['zoom_trigger_rate']}, "
        f"Z2={res_on['z2_tiny_read']['pass_rate']}, Z2_trig={res_on['z2_tiny_read']['zoom_trigger_rate']}, "
        f"Z0={res_on['z0_large_neg']['pass_rate']}, Z0_false_zoom={res_on['z0_false_zoom_rate']})",
        flush=True,
    )
    if "zoom_gain" in payload:
        print(f"[eval_zoom_20] zoom_gain={json.dumps(payload['zoom_gain'])}", flush=True)


if __name__ == "__main__":
    main()
