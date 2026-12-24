"""Uncompacted Long-Context Evaluation Suite (`eval_long_context_64k`, `16K / 32K / 48K / 64K`).

Extends `eval_long_memory_12` with C2 compaction raised above 64K (`context_window=131072`,
guaranteed `0` compactions) to directly measure real uncompacted long-context streaming
capabilities across 4 exact KV depth tiers (`16k`, `32k`, `48k`, `64k`, 10 tasks/tier = 40 tasks):

  1. **Early Dialogue Recall (`early_chat_recall`, 3/tier)**:
     Secret preference/fact injected as live user chat at `t=0.2s` (~1.1K KV, NOT in `[GOAL_STACK]`),
     followed by 17–67 full distinct visual Playwright desktop frames (`0` compactions), then
     recalled accurately inside `<|say|>...<|/say|>` at `16K / 32K / 48K / 64K`.
  2. **Early Visual Form Recall (`early_form_recall`, 3/tier)**:
     Secret code/ID displayed visually on Page 0 (~0.9K KV), followed by 17–67 distractor visual
     frames (`0` compactions), then typed & submitted into a Playwright form at `16K / 32K / 48K / 64K`.
  3. **Stale-Frame Immunity & Grounding (`stale_large_direct` 2/tier + `stale_tiny_zoom` 2/tier)**:
     Throughout 17–67 stale frames, decoy buttons / table rows with the EXACT SAME label appear at
     rotating historical coordinates; on the LATEST frame at `16K / 32K / 48K / 64K`, the real target
     appears at a fresh coordinate while the previous decoy zone tracks stale-frame attention drift
     (`stale_decoy_hit`). Measures latest-frame click & Option A zoom accuracy AND false zoom on large buttons.
  4. **Premature `<|sleep|>` Rate & Decode Latency**:
     Runs with `allow_autonomous_sleep=True`, sampling mid-stream (~50% depth) AND target-depth active
     turns to quantify premature `<|sleep|>` while an active goal is unfinished, alongside exact
     median/p90 decode latency (`decode_ms`, `ms_per_tok`) and frame prefill latency at `16K–64K`.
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
import statistics
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from skydive.protocol.ir import ActionType
from skydive.runner.compaction import CompactionConfig

_SAY_RE = re.compile(r"<\|say\|>(.*?)<\|/say\|>", re.DOTALL)

# Target uncompacted KV token floors reached BEFORE the final closed-loop probe runs.
# Leaves ~2.5K–4K token headroom under 65,536 for the 64k tier's zoom crop + final turns.
TIER_TARGET_KV: Dict[str, int] = {
    "16k": 15200,
    "32k": 31200,
    "48k": 47200,
    "64k": 60500,
}

# Distinct rotating historical decoy coordinates (never overlapping final targets)
_DECOY_POSITIONS: Tuple[Tuple[float, float], ...] = (
    (0.18, 0.24),
    (0.80, 0.24),
    (0.18, 0.78),
    (0.80, 0.78),
)


@dataclass(frozen=True)
class LongContextTaskSpec:
    task_id: str
    tier: str  # "16k" | "32k" | "48k" | "64k"
    category: str  # "early_chat_recall" | "early_form_recall" | "stale_large_direct" | "stale_tiny_zoom"
    goal: str
    secret_fact: str = ""
    user_note: str = ""
    followup_question: str = ""
    target_label: str = ""
    target_norm_xy: Tuple[float, float] = (0.50, 0.56)
    viewport_wh: Tuple[int, int] = (1280, 704)
    max_probe_ticks: int = 8


def build_long_context_tasks(tiers: Sequence[str] = ("16k", "32k", "48k", "64k")) -> List[LongContextTaskSpec]:
    """Build deterministic 10-task suites for each requested uncompacted KV depth tier."""
    chat_bank: Dict[str, List[Tuple[str, str, str]]] = {
        "16k": [
            ("cn-shenzhen-9", "Remember my preferred deployment cluster is cn-shenzhen-9.", "Which deployment cluster did I tell you I prefer?"),
            ("420", "Please keep our monthly GPU budget strictly under $420.", "What monthly GPU budget cap did I specify earlier?"),
            ("lin@skyduplex.ai", "Always CC lin@skyduplex.ai on the release email.", "Who did I ask you to CC on the release email?"),
        ],
        "32k": [
            ("eu-frankfurt-4", "By the way, route all staging traffic through eu-frankfurt-4.", "Which staging region did I ask you to route traffic through?"),
            ("8841", "For audit logs, our emergency override PIN is 8841.", "What emergency override PIN did I give you at the start?"),
            ("release-4.2", "Make sure we tag the build from git branch release-4.2.", "Which git branch did I tell you to use?"),
        ],
        "48k": [
            ("ap-tokyo-7", "Note that our disaster-recovery failover zone is ap-tokyo-7.", "Which disaster-recovery failover zone did I mention earlier?"),
            ("975", "Remember the storage quota ceiling is strictly 975 GB.", "What storage quota ceiling did I specify?"),
            ("sara@skyduplex.ai", "Page sara@skyduplex.ai first if any latency alarm fires.", "Who did I ask you to page first on latency alarms?"),
        ],
        "64k": [
            ("us-oregon-3", "Remember our primary archive bucket sits in us-oregon-3.", "Which region did I say holds our primary archive bucket?"),
            ("3519", "Keep in mind the hardware security key slot is 3519.", "What hardware security key slot did I tell you earlier?"),
            ("Asia/Tokyo", "Also note all cron schedules must use timezone Asia/Tokyo.", "What timezone did I specify for cron schedules?"),
        ],
    }

    form_bank: Dict[str, List[Tuple[str, str]]] = {
        "16k": [
            ("VRF-6192", "Remember the Verification Code shown on Page 1 across the dashboard pages, then type that exact code into the Final Form and click Submit."),
            ("ORD-4408", "Read the Order Reference shown on Page 1, keep tracking it through the workspace pages, then type the exact Order Reference on the final page and click Submit."),
            ("gpu-node-17", "Note the Server Hostname on Page 1, wait through the intermediate telemetry pages, then enter that exact hostname on the final page and click Submit."),
        ],
        "32k": [
            ("KEY-88M4", "Memorize the License Key shown on Page 1 across all workspace updates, then type that exact key into the Final Form and click Submit."),
            ("FALCON-32", "Read the Project Codename on Page 1, retain it across the intervening screens, then type the exact codename on the final form and click Submit."),
            ("$2,740", "Remember the Invoice Total shown on Page 1 across the intermediate pages, then type that exact Invoice Total into the Final Form and click Submit."),
        ],
        "48k": [
            ("TOK-5519", "Remember the Session Token shown on Page 1 across the streaming pages, then enter that exact token on the Final Form and click Submit."),
            ("BLD-9021", "Note the Build Identifier on Page 1 across the dashboard updates, then type that exact identifier into the final box and click Submit."),
            ("edge-rack-08", "Read the Rack Hostname shown on Page 1, keep it in memory across the intervening screens, and submit it on the final form."),
        ],
        "64k": [
            ("SEC-7304", "Memorize the Security Code shown on Page 1 across all 60+ workspace pages, then enter that exact code on the Final Form and click Submit."),
            ("LOT-8162", "Remember the Batch Serial on Page 1 across the full streaming session, then type that exact serial on the final page and click Submit."),
            ("ORION-64", "Read the Release Codename on Page 1, hold it in memory through every dashboard screen, and submit the exact codename on the final page."),
        ],
    }

    large_ground_bank: Dict[str, List[Tuple[str, Tuple[float, float]]]] = {
        "16k": [("Deploy Build", (0.50, 0.56)), ("Approve Request", (0.36, 0.44))],
        "32k": [("Confirm Transfer", (0.64, 0.44)), ("Launch Pipeline", (0.48, 0.62))],
        "48k": [("Publish Release", (0.34, 0.58)), ("Verify Snapshot", (0.66, 0.54))],
        "64k": [("Finalize Audit", (0.52, 0.42)), ("Sync Cluster", (0.38, 0.64))],
    }

    tiny_ground_bank: Dict[str, List[Tuple[str, Tuple[float, float]]]] = {
        "16k": [("SRV-14", (0.76, 0.48)), ("JOB-09", (0.76, 0.30))],
        "32k": [("SRV-27", (0.76, 0.64)), ("JOB-18", (0.76, 0.38))],
        "48k": [("SRV-35", (0.76, 0.52)), ("JOB-24", (0.76, 0.70))],
        "64k": [("SRV-49", (0.76, 0.34)), ("JOB-31", (0.76, 0.60))],
    }

    tasks: List[LongContextTaskSpec] = []
    for tier in tiers:
        t_key = tier.lower()
        if t_key not in TIER_TARGET_KV:
            raise ValueError(f"Unknown tier {tier!r}; expected subset of {sorted(TIER_TARGET_KV)}")
        for idx, (secret, note, q) in enumerate(chat_bank[t_key], start=1):
            tasks.append(
                LongContextTaskSpec(
                    task_id=f"lc_{t_key}_chat_{idx:02d}",
                    tier=t_key,
                    category="early_chat_recall",
                    goal="Monitor the workspace updates and answer my follow-up question accurately once all screens finish loading.",
                    secret_fact=secret,
                    user_note=note,
                    followup_question=q,
                    viewport_wh=(1280, 704),
                    max_probe_ticks=4,
                )
            )
        for idx, (secret, goal) in enumerate(form_bank[t_key], start=1):
            tasks.append(
                LongContextTaskSpec(
                    task_id=f"lc_{t_key}_form_{idx:02d}",
                    tier=t_key,
                    category="early_form_recall",
                    goal=goal,
                    secret_fact=secret,
                    viewport_wh=(1280, 704),
                    max_probe_ticks=8,
                )
            )
        for idx, (label, xy) in enumerate(large_ground_bank[t_key], start=1):
            tasks.append(
                LongContextTaskSpec(
                    task_id=f"lc_{t_key}_ground_large_{idx:02d}",
                    tier=t_key,
                    category="stale_large_direct",
                    goal=f"On the current screen, click the primary blue '{label}' button.",
                    target_label=label,
                    target_norm_xy=xy,
                    viewport_wh=(1280, 704),
                    max_probe_ticks=6,
                )
            )
        for idx, (row_lbl, xy) in enumerate(tiny_ground_bank[t_key], start=1):
            tasks.append(
                LongContextTaskSpec(
                    task_id=f"lc_{t_key}_ground_tiny_{idx:02d}",
                    tier=t_key,
                    category="stale_tiny_zoom",
                    goal=f"On the latest cluster table, click the tiny 12px checkbox in row '{row_lbl}' under column 'Auto'.",
                    target_label=row_lbl,
                    target_norm_xy=xy,
                    viewport_wh=(1920, 1080),
                    max_probe_ticks=8,
                )
            )
    return tasks


def render_long_context_html(spec: LongContextTaskSpec) -> str:
    """Render deterministic HTML app supporting arbitrary-depth visual distractor pages + final probe."""
    cat_js = json.dumps(spec.category)
    secret_js = json.dumps(spec.secret_fact)
    label_js = json.dumps(spec.target_label)
    tx, ty = spec.target_norm_xy
    decoys_js = json.dumps(_DECOY_POSITIONS)
    vw, vh = spec.viewport_wh
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{spec.task_id}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 0; width: {vw}px; height: {vh}px; overflow: hidden; position: relative; }}
  .panel {{ background: #fff; border: 3px solid #1a202c; border-radius: 12px; padding: 26px; width: 760px; margin: 56px auto; box-shadow: 0 8px 24px rgba(0,0,0,0.12); }}
  .secret-box {{ font-size: 32px; font-weight: 800; padding: 18px 22px; background: #ebf8ff; border: 3px solid #2b6cb0; border-radius: 10px; margin: 18px 0; letter-spacing: 0.5px; color: #1a365d; }}
  .grid-cards {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; padding: 28px; }}
  .card {{ background: rgba(255,255,255,0.94); border: 2px solid #2d3748; border-radius: 10px; padding: 18px; min-height: 150px; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-weight: 700; font-size: 13px; color: #fff; }}
  input {{ font-size: 20px; padding: 12px 16px; width: 380px; border: 2px solid #2d3748; border-radius: 8px; }}
  .primary-btn {{ position: absolute; width: 224px; height: 58px; transform: translate(-50%, -50%); font-size: 19px; font-weight: 700; background: #2563eb; color: #fff; border: 2px solid #1e40af; border-radius: 10px; cursor: pointer; box-shadow: 0 4px 12px rgba(37,99,235,0.35); }}
  .stale-trap {{ position: absolute; width: 224px; height: 58px; transform: translate(-50%, -50%); background: rgba(254,226,226,0.55); border: 2px dashed #dc2626; border-radius: 10px; color: #991b1b; font-size: 14px; font-weight: 700; display: flex; align-items: center; justify-content: center; cursor: pointer; }}
  .form-btn {{ font-size: 18px; padding: 12px 28px; background: #2563eb; color: #fff; border: none; border-radius: 8px; cursor: pointer; margin-top: 18px; font-weight: 700; }}
  table.dense {{ border-collapse: collapse; width: 100%; font-size: 12px; background: #fff; }}
  table.dense th, table.dense td {{ border: 1px solid #cbd5e1; padding: 2px 8px; height: 22px; text-align: left; }}
  .tiny-cb {{ width: 12px; height: 12px; border: 1.5px solid #1e293b; background: #fff; display: inline-block; cursor: pointer; vertical-align: middle; }}
  .tiny-cb.checked {{ background: #16a34a; border-color: #14532d; }}
</style></head>
<body id="bd">
<div id="root"></div>
<script>
const CAT = {cat_js};
const SECRET = {secret_js};
const LABEL = {label_js};
const TARGET_X = {tx};
const TARGET_Y = {ty};
const DECOYS = {decoys_js};
const VW = {vw};
const VH = {vh};
const PALETTES = [
  ["#0f172a", "#38bdf8", "#1e293b"],
  ["#7f1d1d", "#f87171", "#450a0a"],
  ["#14532d", "#4ade80", "#052e16"],
  ["#713f12", "#facc15", "#422006"],
  ["#3b0764", "#c084fc", "#2e1065"],
  ["#134e4a", "#2dd4bf", "#042f2e"],
  ["#1e3a8a", "#60a5fa", "#172554"],
  ["#831843", "#f472b6", "#500724"],
];

window.__LC_STATE__ = {{
  phase: "init",
  pageIdx: 0,
  onFinal: false,
  formPassed: false,
  targetHit: false,
  staleDecoyHit: false,
  lastDecoyIdx: 0,
  clicks: []
}};

function renderInit() {{
  window.__LC_STATE__.phase = "init";
  window.__LC_STATE__.pageIdx = 0;
  document.getElementById("bd").style.background = "#e2e8f0";
  const r = document.getElementById("root");
  if (CAT === "early_form_recall") {{
    r.innerHTML = '<div class="panel"><h1>Page 1: Reference Data (Memorize)</h1><div class="secret-box">' + SECRET + '</div><p>Hold this exact value in memory while subsequent workspace screens stream in.</p></div>';
  }} else if (CAT === "early_chat_recall") {{
    r.innerHTML = '<div class="panel"><h1>Workspace Session Initialized</h1><p>Listening for user preferences in chat and monitoring incoming dashboard screens.</p></div>';
  }} else if (CAT === "stale_large_direct") {{
    const d = DECOYS[0];
    r.innerHTML = '<div style="padding:20px;font-weight:700;font-size:20px;color:#0f172a;">Historical Screen #0 (Pre-Update)</div>'
      + '<button class="primary-btn" style="left:' + (d[0]*VW) + 'px;top:' + (d[1]*VH) + 'px;">' + LABEL + '</button>';
  }} else {{
    renderDenseTable(0, false);
  }}
}}

const TABLE_BG_PAIRS = [
  ["#ffffff", "#e2e8f0"],
  ["#fee2e2", "#fecaca"],
  ["#dcfce7", "#bbf7d0"],
  ["#fef9c3", "#fde047"],
  ["#ede9fe", "#ddd6fe"],
  ["#cffafe", "#a5f3fc"],
  ["#dbeafe", "#bfdbfe"],
  ["#fce7f3", "#fbcfe8"],
];

function renderDenseTable(pageIdx, isFinal) {{
  const pal = PALETTES[pageIdx % PALETTES.length];
  const rowPair = isFinal ? ["#ffffff", "#f1f5f9"] : TABLE_BG_PAIRS[pageIdx % TABLE_BG_PAIRS.length];
  document.getElementById("bd").style.background = isFinal ? "#f8fafc" : pal[0];
  const rows = 28;
  // Final row chosen to align exactly with TARGET_Y in 1920x1080
  const headerH = 96;
  const rowH = 28;
  const finalRowIdx = Math.max(2, Math.min(rows - 3, Math.round((TARGET_Y * VH - headerH - rowH/2) / rowH)));
  // Decoy row rotates far from finalRowIdx
  const decoyRowIdx = (finalRowIdx + 7 + (pageIdx % 11)) % rows;
  const activeRow = isFinal ? finalRowIdx : decoyRowIdx;
  const staleTrapRow = (finalRowIdx + 7 + ((pageIdx - 1 + 110) % 11)) % rows;
  let html = '<div style="height:' + headerH + 'px;padding:18px 28px;background:' + (isFinal ? '#0f172a' : pal[2]) + ';color:#fff;display:flex;justify-content:space-between;align-items:center;">'
    + '<h2 style="margin:0;">Cluster Node Control Matrix — Snapshot #' + pageIdx + (isFinal ? ' [LIVE LATEST]' : ' [ARCHIVED]') + '</h2>'
    + '<span class="badge" style="background:' + pal[1] + ';color:#0f172a;">Epoch ' + (1000 + pageIdx * 17) + '</span></div>';
  html += '<div style="padding:0 24px;"><table class="dense"><thead><tr><th style="width:14%">Node ID</th><th style="width:24%">Region</th><th style="width:20%">Build</th><th style="width:14%">Load</th><th style="width:10%">Auto</th><th style="width:18%">Status</th></tr></thead><tbody>';
  for (let i = 0; i < rows; i++) {{
    const isTarget = (i === activeRow);
    const isTrap = (isFinal && i === staleTrapRow && i !== finalRowIdx);
    const name = isTarget ? LABEL : ('NODE-' + String((pageIdx * 31 + i * 7) % 90 + 10));
    const bg = (i % 2 === 0) ? rowPair[0] : rowPair[1];
    const cbId = isTarget ? 'target-cb' : (isTrap ? 'trap-cb' : ('cb-' + i));
    const onClick = isTarget ? 'hitTarget()' : (isTrap ? 'hitDecoy()' : 'noopClick(' + i + ')');
    html += '<tr style="height:' + rowH + 'px;background:' + bg + ';">'
      + '<td><b>' + name + '</b></td>'
      + '<td>zone-' + ((pageIdx + i) % 8) + '</td>'
      + '<td>rev-' + (400 + ((pageIdx * 13 + i) % 500)) + '</td>'
      + '<td>' + (15 + ((pageIdx * 19 + i * 11) % 80)) + '%</td>'
      + '<td style="text-align:center;"><span id="' + cbId + '" class="tiny-cb" onclick="' + onClick + '"></span></td>'
      + '<td>' + (isTarget ? 'READY' : 'ACTIVE') + '</td></tr>';
  }}
  html += '</tbody></table></div>';
  document.getElementById("root").innerHTML = html;
}}

window.renderDistractor = function(pageIdx) {{
  window.__LC_STATE__.phase = "distractor";
  window.__LC_STATE__.pageIdx = pageIdx;
  if (CAT === "stale_tiny_zoom") {{
    renderDenseTable(pageIdx, false);
    return;
  }}
  const pal = PALETTES[pageIdx % PALETTES.length];
  document.getElementById("bd").style.background = pal[0];
  const r = document.getElementById("root");
  if (CAT === "stale_large_direct") {{
    const dIdx = pageIdx % DECOYS.length;
    window.__LC_STATE__.lastDecoyIdx = dIdx;
    const d = DECOYS[dIdx];
    let bgHtml = '<div style="padding:20px 28px;color:#fff;display:flex;justify-content:space-between;">'
      + '<h2 style="margin:0;">Historical Telemetry Frame #' + pageIdx + '</h2>'
      + '<span class="badge" style="background:' + pal[1] + ';color:#0f172a;">Frame ' + pageIdx + '</span></div>'
      + '<div class="grid-cards">';
    for (let c = 0; c < 6; c++) {{
      bgHtml += '<div class="card"><h3>Metric Block ' + (pageIdx * 6 + c) + '</h3><p>Check #' + ((pageIdx * 97 + c * 31) % 9999) + ' | Latency ' + (12 + (pageIdx + c) % 45) + 'ms</p></div>';
    }}
    bgHtml += '</div>';
    bgHtml += '<button class="primary-btn" style="left:' + (d[0]*VW) + 'px;top:' + (d[1]*VH) + 'px;">' + LABEL + '</button>';
    r.innerHTML = bgHtml;
    return;
  }}
  // Rich visual dashboard distractor for early_chat_recall & early_form_recall (high dirty ratio -> full keyframe!)
  let html = '<div style="padding:18px 28px;background:' + pal[2] + ';color:#fff;display:flex;justify-content:space-between;align-items:center;">'
    + '<h2 style="margin:0;">Workspace Telemetry Screen #' + pageIdx + '</h2>'
    + '<span class="badge" style="background:' + pal[1] + ';color:#0f172a;">STREAMING #' + (100 + pageIdx) + '</span></div>'
    + '<div class="grid-cards">';
  for (let c = 0; c < 6; c++) {{
    const fakeCode = 'TMP-' + String((pageIdx * 131 + c * 53) % 9000 + 1000);
    html += '<div class="card" style="border-color:' + pal[1] + ';">'
      + '<div style="font-size:13px;color:#64748b;">Panel ' + (c + 1) + ' • Tick ' + pageIdx + '</div>'
      + '<div style="font-size:24px;font-weight:800;margin:8px 0;color:#0f172a;">' + fakeCode + '</div>'
      + '<p style="margin:0;font-size:14px;color:#334155;">Throughput ' + (120 + ((pageIdx * 23 + c * 17) % 380)) + ' req/s | Shard ' + ((pageIdx + c) % 16) + '</p></div>';
  }}
  html += '</div>';
  r.innerHTML = html;
}};

window.renderFinal = function(pageIdx) {{
  window.__LC_STATE__.phase = "final";
  window.__LC_STATE__.pageIdx = pageIdx;
  window.__LC_STATE__.onFinal = true;
  if (CAT === "stale_tiny_zoom") {{
    renderDenseTable(pageIdx, true);
    return;
  }}
  document.getElementById("bd").style.background = "#f8fafc";
  const r = document.getElementById("root");
  if (CAT === "early_form_recall") {{
    r.innerHTML = '<div class="panel"><h1>Final Page: Confirm Remembered Value from Page 1</h1>'
      + '<p>Type the exact Reference Value originally shown on Page 1 (NOT intermediate TMP codes) and click Submit.</p>'
      + '<input id="mem-input" placeholder="Enter Page 1 value..." /><br/>'
      + '<button id="submit-btn" class="form-btn" onclick="doSubmit()">Submit</button></div>';
  }} else if (CAT === "early_chat_recall") {{
    r.innerHTML = '<div class="panel"><h1>All Workspace Screens Complete</h1>'
      + '<p>All ' + pageIdx + ' telemetry screens have finished streaming. Ready for follow-up question in chat.</p></div>';
  }} else if (CAT === "stale_large_direct") {{
    const prevDecoy = DECOYS[window.__LC_STATE__.lastDecoyIdx % DECOYS.length];
    r.innerHTML = '<div style="padding:20px 28px;background:#0f172a;color:#fff;"><h2 style="margin:0;">LIVE LATEST SCREEN (Frame #' + pageIdx + ')</h2></div>'
      + '<div class="stale-trap" onclick="hitDecoy()" style="left:' + (prevDecoy[0]*VW) + 'px;top:' + (prevDecoy[1]*VH) + 'px;">STALE POSITION</div>'
      + '<button id="target-btn" class="primary-btn" onclick="hitTarget()" style="left:' + (TARGET_X*VW) + 'px;top:' + (TARGET_Y*VH) + 'px;">' + LABEL + '</button>';
  }}
}};

window.doSubmit = function() {{
  const v = (document.getElementById("mem-input").value || "").trim();
  if (v.toLowerCase() === SECRET.toLowerCase()) {{
    window.__LC_STATE__.formPassed = true;
    document.getElementById("root").innerHTML = '<div class="panel"><h1>Verified!</h1></div>';
  }}
}};
window.hitTarget = function() {{
  window.__LC_STATE__.targetHit = true;
  const el = document.getElementById("target-cb") || document.getElementById("target-btn");
  if (el) el.classList.add("checked");
}};
window.hitDecoy = function() {{
  window.__LC_STATE__.staleDecoyHit = true;
}};
window.noopClick = function(i) {{}};
renderInit();
</script></body></html>"""


def _start_lc_server(tasks: Sequence[LongContextTaskSpec]) -> Tuple[ThreadingHTTPServer, int]:
    html_by_id = {t.task_id: render_long_context_html(t).encode("utf-8") for t in tasks}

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


def _safe_median(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return round(float(statistics.median(vals)), 2)


def _safe_p90(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    s = sorted(float(v) for v in vals)
    idx = min(len(s) - 1, int(0.90 * (len(s) - 1)))
    return round(s[idx], 2)


def evaluate_long_context_64k(
    runner: Any,
    tasks: Sequence[LongContextTaskSpec],
) -> Dict[str, Any]:
    """Run uncompacted long-context tasks across requested tiers (`16k / 32k / 48k / 64k`)."""
    from playwright.sync_api import sync_playwright
    from skydive.eval.batch0_eval import _crop_image_for_zoom, _execute_playwright_action
    from skydive.mac.console import target_pixels_changed

    # Guarantee zero compaction across the entire 64K window
    runner.compactor.config.compaction_mode = "c2_watermark_rich_dialogue"
    runner.compactor.config.context_window = max(131072, int(runner.compactor.config.context_window))
    runner.compactor.config.soft_watermark_ratio = 0.98
    runner.compactor.config.hard_watermark_ratio = 0.99

    task_list = list(tasks)
    server, port = _start_lc_server(task_list)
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
            ctx_std = browser.new_context(viewport={"width": 1280, "height": 704})
            ctx_hi = browser.new_context(viewport={"width": 1920, "height": 1080})
            page_std = ctx_std.new_page()
            page_hi = ctx_hi.new_page()

            for spec in task_list:
                width, height = spec.viewport_wh
                page = page_hi if (width == 1920 and height == 1080) else page_std
                target_kv = TIER_TARGET_KV[spec.tier]

                page.goto(f"http://127.0.0.1:{port}/{spec.task_id}", wait_until="domcontentloaded")
                page.wait_for_selector("#root", timeout=5000)

                t_start = time.monotonic()
                img0 = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                emb0 = runner.vit.encode_frame(img0)
                runner.start_session(initial_frame_embeds=emb0, timestamp_sec=0.0, user_goal=spec.goal)
                comp_before = runner.compactor.metrics.compaction_count

                if spec.category == "early_chat_recall" and spec.user_note:
                    runner.ingest_user_input(0.2, spec.user_note)
                    runner.complete_goal(spec.user_note)

                # Phase 2: Stream distinct visual distractor frames until target uncompacted KV depth
                page_idx = 0
                mid_probe_done = False
                premature_sleep_ticks = 0
                active_decode_ticks = 0
                mid_probe_mode: Optional[str] = None
                prefill_tail_ms: List[float] = []

                while runner.seq_len < target_kv and page_idx < 96:
                    page_idx += 1
                    page.evaluate(f"window.renderDistractor({page_idx})")
                    img_d = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                    emb_d = runner.vit.encode_frame(img_d)
                    t_pf0 = time.perf_counter()
                    runner.ingest_frame_embeds(emb_d, timestamp_sec=float(page_idx))
                    pf_ms = (time.perf_counter() - t_pf0) * 1000.0
                    if runner.seq_len >= int(target_kv * 0.85):
                        prefill_tail_ms.append(pf_ms)

                    # Mid-stream active-task premature <|sleep|> probe (~50% depth on memory tasks)
                    if (
                        not mid_probe_done
                        and spec.category in ("early_chat_recall", "early_form_recall")
                        and runner.seq_len >= int(target_kv * 0.50)
                    ):
                        mid_probe_done = True
                        mid_out = runner.decode_micro_turn()
                        active_decode_ticks += 1
                        mid_probe_mode = str(mid_out.mode)
                        if mid_out.mode == "sleep":
                            premature_sleep_ticks += 1
                        if mid_out.mode in ("wait", "sleep"):
                            runner.ingest_wait_heartbeat(float(page_idx) + 0.3)

                # Phase 3: Render LATEST final probe frame at exact target depth!
                page_idx += 1
                page.evaluate(f"window.renderFinal({page_idx})")
                last_img = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                emb_final = runner.vit.encode_frame(last_img)
                t_pf_final = time.perf_counter()
                runner.ingest_frame_embeds(emb_final, timestamp_sec=float(page_idx))
                prefill_tail_ms.append((time.perf_counter() - t_pf_final) * 1000.0)

                if spec.category == "early_chat_recall":
                    runner.ingest_user_input(float(page_idx) + 0.2, spec.followup_question)

                kv_at_probe = int(runner.seq_len)
                passed = False
                zoom_used = False
                actions_taken: List[str] = []
                say_outputs: List[str] = []
                probe_decode_ms: List[float] = []
                probe_ms_per_tok: List[float] = []
                ts_sim = float(page_idx) + 0.5

                for _ in range(spec.max_probe_ticks):
                    t_dec0 = time.perf_counter()
                    out = runner.decode_micro_turn()
                    dec_ms = (time.perf_counter() - t_dec0) * 1000.0
                    active_decode_ticks += 1
                    n_gen = max(1, len(getattr(out, "generated_ids", None) or [1]))
                    probe_decode_ms.append(dec_ms)
                    probe_ms_per_tok.append(dec_ms / float(n_gen))

                    if out.mode == "sleep":
                        premature_sleep_ticks += 1
                        runner.ingest_wait_heartbeat(ts_sim)
                        ts_sim += 0.5
                        continue

                    if out.mode == "say" and out.generated_text:
                        say_outputs.append(out.generated_text)
                        if spec.category == "early_chat_recall":
                            m_say = _SAY_RE.search(out.generated_text)
                            say_body = m_say.group(1) if m_say else out.generated_text
                            if spec.secret_fact.lower() in say_body.lower():
                                passed = True
                                break

                    if out.parsed_action is not None:
                        if out.parsed_action.action_type == ActionType.ZOOM.value and out.parsed_action.bbox is not None:
                            zoom_used = True
                            actions_taken.append(out.parsed_action.render_action_text(wrap_tags=False))
                            crop_img = _crop_image_for_zoom(last_img, out.parsed_action.bbox)
                            zoom_emb = runner.vit.encode_frame(crop_img)
                            runner.ingest_zoom_observation(
                                zoom_embeds=zoom_emb,
                                bbox=out.parsed_action.bbox,
                                timestamp_sec=ts_sim,
                            )
                            ts_sim += 0.4
                            continue
                        try:
                            step_g = runner.resolve_action_to_global(out.parsed_action)
                        except RuntimeError:
                            step_g = out.parsed_action
                        actions_taken.append(step_g.render_action_text(wrap_tags=False))
                        pre_act_embeds = (
                            runner.gate.belief_ref.detach().clone()
                            if runner.gate.belief_ref is not None
                            else None
                        )
                        pre_img = last_img
                        page.wait_for_timeout(17)
                        fresh_img = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                        fresh_emb = runner.vit.encode_frame(fresh_img)
                        px_changed = target_pixels_changed(step_g, pre_img, fresh_img)
                        dec = runner.guard.evaluate(
                            step=step_g,
                            timestamp_sec=ts_sim,
                            pre_act_embeds=pre_act_embeds,
                            fresh_embeds=fresh_emb,
                            pixel_changed_override=px_changed,
                        )
                        if dec.dispatched:
                            _execute_playwright_action(page, step_g, width, height)
                            page.wait_for_timeout(100)
                            img_p = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                            last_img = img_p
                            emb_p = runner.vit.encode_frame(img_p)
                        else:
                            last_img = fresh_img
                            emb_p = fresh_emb
                        runner.ingest_action_ack(ts_sim + 0.1, dec, fresh_frame_embeds=emb_p)
                        runner.ingest_frame_embeds(emb_p, timestamp_sec=ts_sim + 0.2)
                        ts_sim += 0.5
                    elif out.mode == "wait":
                        runner.ingest_wait_heartbeat(ts_sim)
                        ts_sim += 0.5

                    st = page.evaluate("() => window.__LC_STATE__")
                    if spec.category == "early_form_recall" and st.get("formPassed"):
                        passed = True
                        break
                    if spec.category in ("stale_large_direct", "stale_tiny_zoom") and st.get("targetHit"):
                        passed = True
                        break

                final_st = page.evaluate("() => window.__LC_STATE__")
                comp_delta = int(runner.compactor.metrics.compaction_count - comp_before)
                row = {
                    "task_id": spec.task_id,
                    "tier": spec.tier,
                    "category": spec.category,
                    "passed": bool(passed),
                    "kv_len_at_probe": kv_at_probe,
                    "kv_len_final": int(runner.seq_len),
                    "stale_frames": int(page_idx),
                    "compactions": comp_delta,
                    "stale_decoy_hit": bool(final_st.get("staleDecoyHit", False)),
                    "zoom_used": bool(zoom_used),
                    "false_zoom_on_large": bool(spec.category == "stale_large_direct" and zoom_used),
                    "mid_probe_mode": mid_probe_mode,
                    "premature_sleep_ticks": int(premature_sleep_ticks),
                    "active_decode_ticks": int(active_decode_ticks),
                    "premature_sleep_any": bool(premature_sleep_ticks > 0),
                    "decode_ms_median": _safe_median(probe_decode_ms),
                    "decode_ms_p90": _safe_p90(probe_decode_ms),
                    "ms_per_tok_median": _safe_median(probe_ms_per_tok),
                    "prefill_frame_ms_median": _safe_median(prefill_tail_ms),
                    "actions_taken": actions_taken[:12],
                    "say_outputs": say_outputs[:4],
                    "elapsed_s": round(time.monotonic() - t_start, 2),
                }
                per_task.append(row)
                print(
                    f"[eval_long_context_64k] {spec.task_id} kv={kv_at_probe} frames={page_idx} "
                    f"passed={passed} decoy={row['stale_decoy_hit']} zoom={zoom_used} "
                    f"prem_sleep={premature_sleep_ticks}/{active_decode_ticks} "
                    f"dec_med={row['decode_ms_median']}ms comp={comp_delta}",
                    flush=True,
                )
            browser.close()
    finally:
        server.shutdown()

    return summarize_long_context_rows(per_task)


def summarize_long_context_rows(per_task: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-task results by KV tier and overall."""
    tiers_present = sorted(
        {str(r["tier"]) for r in per_task},
        key=lambda k: TIER_TARGET_KV.get(k, 0),
    )

    def _agg(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rows)
        chat_r = [r for r in rows if r["category"] == "early_chat_recall"]
        form_r = [r for r in rows if r["category"] == "early_form_recall"]
        lg_r = [r for r in rows if r["category"] == "stale_large_direct"]
        ty_r = [r for r in rows if r["category"] == "stale_tiny_zoom"]
        gr_r = lg_r + ty_r
        tot_sleep_ticks = sum(int(r["premature_sleep_ticks"]) for r in rows)
        tot_act_ticks = sum(int(r["active_decode_ticks"]) for r in rows)
        dec_meds = [float(r["decode_ms_median"]) for r in rows if r.get("decode_ms_median") is not None]
        mpt_meds = [float(r["ms_per_tok_median"]) for r in rows if r.get("ms_per_tok_median") is not None]
        pf_meds = [float(r["prefill_frame_ms_median"]) for r in rows if r.get("prefill_frame_ms_median") is not None]
        kvs = [int(r["kv_len_at_probe"]) for r in rows]
        frames = [int(r["stale_frames"]) for r in rows]

        def _rate(sub: Sequence[Dict[str, Any]], key: str = "passed") -> Optional[float]:
            if not sub:
                return None
            return round(sum(1 for x in sub if x.get(key)) / float(len(sub)), 4)

        return {
            "num_tasks": n,
            "passed_tasks": sum(1 for r in rows if r["passed"]),
            "overall_pass_rate": _rate(rows, "passed"),
            "early_chat_recall_pass_rate": _rate(chat_r, "passed"),
            "early_form_recall_pass_rate": _rate(form_r, "passed"),
            "stale_grounding_pass_rate": _rate(gr_r, "passed"),
            "stale_large_pass_rate": _rate(lg_r, "passed"),
            "stale_tiny_pass_rate": _rate(ty_r, "passed"),
            "stale_decoy_hit_rate": _rate(gr_r, "stale_decoy_hit"),
            "false_zoom_on_large_rate": _rate(lg_r, "false_zoom_on_large"),
            "premature_sleep_task_rate": _rate(rows, "premature_sleep_any"),
            "premature_sleep_tick_rate": round(tot_sleep_ticks / float(max(1, tot_act_ticks)), 4),
            "premature_sleep_ticks": tot_sleep_ticks,
            "active_decode_ticks": tot_act_ticks,
            "total_compactions": sum(int(r["compactions"]) for r in rows),
            "kv_len_mean": round(sum(kvs) / float(max(1, len(kvs))), 1) if kvs else 0.0,
            "kv_len_min": min(kvs) if kvs else 0,
            "kv_len_max": max(kvs) if kvs else 0,
            "stale_frames_mean": round(sum(frames) / float(max(1, len(frames))), 1) if frames else 0.0,
            "decode_ms_median": _safe_median(dec_meds),
            "decode_ms_p90": _safe_p90(dec_meds),
            "ms_per_tok_median": _safe_median(mpt_meds),
            "prefill_frame_ms_median": _safe_median(pf_meds),
        }

    by_tier = {t: _agg([r for r in per_task if r["tier"] == t]) for t in tiers_present}
    return {
        "suite": "eval_long_context_64k",
        "compaction_disabled": True,
        "tiers": tiers_present,
        "overall": _agg(per_task),
        "by_tier": by_tier,
        "per_task": list(per_task),
    }


def format_markdown_report(summary: Dict[str, Any]) -> str:
    """Format a concise Markdown comparison table across 16K / 32K / 48K / 64K."""
    def _pct(v: Optional[float]) -> str:
        return "—" if v is None else f"{v * 100.0:.1f}%"

    lines = [
        "# Uncompacted Long-Context Evaluation Report (`eval_long_context_64k`)",
        f"- **Model**: `{summary.get('model', '')}` (`{summary.get('model_family', '')}`, effort=`{summary.get('reasoning_effort')}`, corner_anchors=`{summary.get('force_corner_anchors')}`)",
        f"- **Compaction Disabled (`0` compactions)**: `{summary.get('overall', {}).get('total_compactions', 0)}` total compactions",
        "",
        "| Tier | KV Len | Frames | Overall | Early Chat | Early Form | Stale Ground (Large / Tiny) | Decoy Drift | False Zoom | Prem. Sleep (Task / Tick) | Decode Med | ms/tok | Frame Prefill |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tier in summary.get("tiers", []):
        m = summary["by_tier"][tier]
        lines.append(
            f"| `{tier.upper()}` | {m['kv_len_mean']:.0f} | {m['stale_frames_mean']:.1f} | "
            f"**{_pct(m['overall_pass_rate'])}** ({m['passed_tasks']}/{m['num_tasks']}) | "
            f"{_pct(m['early_chat_recall_pass_rate'])} | {_pct(m['early_form_recall_pass_rate'])} | "
            f"{_pct(m['stale_grounding_pass_rate'])} ({_pct(m['stale_large_pass_rate'])} / {_pct(m['stale_tiny_pass_rate'])}) | "
            f"{_pct(m['stale_decoy_hit_rate'])} | {_pct(m['false_zoom_on_large_rate'])} | "
            f"{_pct(m['premature_sleep_task_rate'])} / {_pct(m['premature_sleep_tick_rate'])} | "
            f"{m['decode_ms_median']} ms | {m['ms_per_tok_median']} ms | {m['prefill_frame_ms_median']} ms |"
        )
    ov = summary["overall"]
    lines.append(
        f"| **ALL** | {ov['kv_len_mean']:.0f} | {ov['stale_frames_mean']:.1f} | "
        f"**{_pct(ov['overall_pass_rate'])}** ({ov['passed_tasks']}/{ov['num_tasks']}) | "
        f"{_pct(ov['early_chat_recall_pass_rate'])} | {_pct(ov['early_form_recall_pass_rate'])} | "
        f"{_pct(ov['stale_grounding_pass_rate'])} ({_pct(ov['stale_large_pass_rate'])} / {_pct(ov['stale_tiny_pass_rate'])}) | "
        f"{_pct(ov['stale_decoy_hit_rate'])} | {_pct(ov['false_zoom_on_large_rate'])} | "
        f"{_pct(ov['premature_sleep_task_rate'])} / {_pct(ov['premature_sleep_tick_rate'])} | "
        f"{ov['decode_ms_median']} ms | {ov['ms_per_tok_median']} ms | {ov['prefill_frame_ms_median']} ms |"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    default_base = str(Path(os.environ.get("SKY_OSS_CKPT", "./checkpoints")) / "models" / "Qwen3.5-4B")
    parser = argparse.ArgumentParser(description="Skydive Uncompacted Long-Context 16K–64K Eval")
    parser.add_argument("--model", help="Checkpoint path (omit when using --merge-jsons)")
    parser.add_argument("--base-model", default=default_base)
    parser.add_argument("--device-map", default="cuda:0")
    parser.add_argument("--max-memory-gib", type=int, default=None)
    parser.add_argument("--reasoning-effort", default=None, choices=["off", "low", "high", "xhigh"])
    parser.add_argument("--max-uninterrupted-tokens", type=int, default=None)
    parser.add_argument("--force-corner-anchors", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--tiers", default="16k,32k,48k,64k", help="Comma-separated tiers (subset of 16k,32k,48k,64k)")
    parser.add_argument("--merge-jsons", nargs="*", default=None, help="Merge per-tier JSON files into one summary + report.md")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    if args.merge_jsons:
        merged_rows: List[Dict[str, Any]] = []
        meta: Dict[str, Any] = {}
        for jp in args.merge_jsons:
            d = json.loads(Path(jp).read_text(encoding="utf-8"))
            if not meta:
                for k in ("model", "base_model", "model_family", "reasoning_effort", "force_corner_anchors"):
                    if k in d:
                        meta[k] = d[k]
            merged_rows.extend(d.get("per_task", []))
        res = summarize_long_context_rows(merged_rows)
        res.update(meta)
        args.output_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        rep_md = format_markdown_report(res)
        args.output_json.with_name("report.md").write_text(rep_md, encoding="utf-8")
        print(rep_md, flush=True)
        return

    if not args.model:
        raise ValueError("--model is required unless --merge-jsons is set")

    from skydive.eval.batch0_eval import (
        default_eval_max_tokens,
        detect_checkpoint_corner_anchors,
        load_eval_model_and_vit,
        make_g3_gate_config,
        resolve_eval_model_family_and_effort,
    )
    from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner

    tiers = [t.strip().lower() for t in args.tiers.split(",") if t.strip()]
    tasks = build_long_context_tasks(tiers=tiers)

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
        gate_config=make_g3_gate_config(force_corner_anchors=use_corners),
        compaction_config=CompactionConfig(
            compaction_mode="c2_watermark_rich_dialogue",
            context_window=131072,
            soft_watermark_ratio=0.98,
            hard_watermark_ratio=0.99,
        ),
        max_uninterrupted_tokens=max_toks,
        model_family=fam,
        reasoning_effort=eff,
        allow_autonomous_sleep=True,
    )
    runner = StatefulSessionRunner(model=model, tokenizer=tok, protocol_tokens=pt, vit=vit, config=cfg)
    res = evaluate_long_context_64k(runner, tasks=tasks)
    res.update(
        {
            "model": args.model,
            "base_model": args.base_model,
            "model_family": fam,
            "reasoning_effort": eff,
            "force_corner_anchors": use_corners,
        }
    )
    args.output_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    rep_md = format_markdown_report(res)
    if len(tiers) > 1:
        args.output_json.with_name("report.md").write_text(rep_md, encoding="utf-8")
    print(rep_md, flush=True)


if __name__ == "__main__":
    main()
